//! End-to-end STEP screen-space refinement viewer.
//!
//! Parses a STEP file once with `parse_step_file_with_session`, binds every
//! `ScreenSpace` node to the asynchronous refinement runtime and forwards
//! request/response documents to a worker thread that owns the parsed B-Rep
//! shapes. The worker only calls `StepRefinementSession::handle_request`.
//!
//! Usage: cargo run -p rc3d-examples --example step_refine_viewer -- <file.step|file.stp> [--step-deflection=<value>] [--step-min-scale=<scale>] [--high-contrast=on|off]

use std::collections::HashMap;
use std::env;
use std::path::Path;
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use rayon::prelude::*;

use rc3d_actions::{fit_camera_to_scene, CameraFitConfig};
use rc3d_core::geometry_spec::{
    GeometrySpec, GeometrySpecRequestDocument, GeometrySpecResponseDocument, RefinementMode,
};
use rc3d_core::{DisplayMode, NodeId};
use rc3d_engine_api::{
    apply_scene_presentation, CameraController, Engine, EventRouteOpts, RefinementApplyOutcome,
    ScenePresentationConfig,
};
use rc3d_examples::common::run_app;
use rc3d_io::{
    parse_step_file_with_session, StepDeflection, StepImportOptions, StepRefinementOptions,
};
use rc3d_scene::node_data::NodeData;
use rc3d_scene::SceneGraph;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::WindowAttributes;

#[derive(Clone, Debug, Default)]
struct RefineHudState {
    shapes: usize,
    requests_sent: usize,
    responses_applied: usize,
    responses_unchanged: usize,
    responses_rejected: usize,
    triangles: usize,
}

struct StepRefineApp {
    engine: Option<Engine>,
    window: Option<winit::window::Window>,
    pending_graph: Option<SceneGraph>,
    base_deflections: Vec<(u64, f64)>,
    request_tx: Option<Sender<GeometrySpecRequestDocument>>,
    response_rx: Receiver<GeometrySpecResponseDocument>,
    worker: Option<JoinHandle<()>>,
    hud: Arc<Mutex<RefineHudState>>,
}

impl StepRefineApp {
    fn pump_refinement(&mut self) {
        let Some(engine) = self.engine.as_mut() else {
            return;
        };
        let requests = engine.take_refinement_requests();
        if let Some(tx) = self.request_tx.as_ref() {
            for request in requests {
                if let Ok(mut hud) = self.hud.lock() {
                    hud.requests_sent += 1;
                }
                let _ = tx.send(request);
            }
        }

        let mut responses = Vec::new();
        while responses.len() < MAX_REFINE_RESPONSES_PER_FRAME {
            match self.response_rx.try_recv() {
                Ok(response) => responses.push(response),
                Err(_) => break,
            }
        }
        for response in responses {
            let outcome = engine.submit_refinement_response(response);
            record_outcome(&self.hud, &outcome);
            match outcome {
                RefinementApplyOutcome::Applied {
                    node,
                    spec_id,
                    source_revision,
                } => {
                    if let Some(spec) = spec_of_node(engine.scene(), node) {
                        let triangles = spec.indices.len() / 3;
                        if let Ok(mut hud) = self.hud.lock() {
                            hud.triangles = triangles;
                        }
                        log::info!(
                            "STEP refine applied: node={node:?} spec={spec_id} revision={source_revision} triangles={triangles}"
                        );
                    }
                }
                RefinementApplyOutcome::Unchanged { .. } => {}
                RefinementApplyOutcome::Stale => {
                    log::debug!("STEP refine response discarded as stale");
                }
                RefinementApplyOutcome::SpecIdMismatch { expected, found } => {
                    log::warn!("STEP refine spec mismatch: expected {expected}, found {found}");
                }
                RefinementApplyOutcome::InvalidSpec(err) => {
                    log::warn!("STEP refine response rejected: {err}");
                }
            }
        }
    }
}

impl Drop for StepRefineApp {
    fn drop(&mut self) {
        // Close the request channel first so the worker loop terminates, then
        // join it to avoid leaking the B-Rep session thread.
        self.request_tx.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl ApplicationHandler for StepRefineApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let window = event_loop
            .create_window(WindowAttributes::default().with_title("STEP Refine Viewer"))
            .expect("failed to create window");
        let mut engine = Engine::new(&window);

        let Some(graph) = self.pending_graph.take() else {
            return;
        };
        engine.load_scene(graph);
        let (target, orbit_radius) =
            fit_camera_to_scene(engine.scene_mut(), CameraFitConfig::default());
        engine.controller = CameraController::new(target, orbit_radius);
        engine.set_display_mode(DisplayMode::ShadedWithEdges);
        engine.continuous_redraw = true;

        let mut targets = Vec::new();
        for &root in engine.scene().roots() {
            collect_screen_space_nodes(engine.scene(), root, &mut targets);
        }
        for &(node, _spec_id) in &targets {
            engine.geometry_refinement_mut().bind_async(node);
        }

        {
            let hud = self.hud.clone();
            let base_deflections = self.base_deflections.clone();
            engine.hud_text_hook =
                Some(Box::new(move || format_refine_hud(&hud, &base_deflections)));
        }

        self.engine = Some(engine);
        self.window = Some(window);
        if let Some(window) = self.window.as_ref() {
            window.request_redraw();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: winit::window::WindowId,
        event: WindowEvent,
    ) {
        if let WindowEvent::KeyboardInput { event: key_event, .. } = &event {
            if let PhysicalKey::Code(KeyCode::Escape) = key_event.physical_key {
                event_loop.exit();
                return;
            }
        }
        match event {
            WindowEvent::RedrawRequested => {
                if let Some(engine) = self.engine.as_mut() {
                    engine.render();
                }
                self.pump_refinement();
                if let Some(window) = self.window.as_ref() {
                    window.request_redraw();
                }
            }
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(engine) = self.engine.as_mut() {
                    engine.resize(size.width, size.height);
                }
            }
            other => {
                self.route_window_event(&other);
            }
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = self.window.as_ref() {
            window.request_redraw();
        }
    }
}

impl StepRefineApp {
    fn route_window_event(&mut self, event: &WindowEvent) {
        let Some(engine) = self.engine.as_mut() else {
            return;
        };
        let routed = engine.handle_window_event(
            event,
            EventRouteOpts {
                pick_on_click: engine.on_pick.is_some() || engine.on_pick_hit.is_some(),
                pick_on_move: false,
                ..EventRouteOpts::default()
            },
        );
        if routed.redraw {
            if let Some(window) = self.window.as_ref() {
                window.request_redraw();
            }
        }
    }
}

fn spec_of_node(graph: &SceneGraph, node: NodeId) -> Option<&GeometrySpec> {
    let entry = graph.get(node)?;
    if let NodeData::IndexedFaceSet(ifs) = &entry.data {
        ifs.geometry_spec.as_ref()
    } else {
        None
    }
}

fn record_outcome(hud: &Arc<Mutex<RefineHudState>>, outcome: &RefinementApplyOutcome) {
    let Ok(mut hud) = hud.lock() else {
        return;
    };
    match outcome {
        RefinementApplyOutcome::Applied { .. } => hud.responses_applied += 1,
        RefinementApplyOutcome::Unchanged { .. } => hud.responses_unchanged += 1,
        RefinementApplyOutcome::Stale => {}
        RefinementApplyOutcome::SpecIdMismatch { .. }
        | RefinementApplyOutcome::InvalidSpec(_) => hud.responses_rejected += 1,
    }
}

fn format_refine_hud(hud: &Arc<Mutex<RefineHudState>>, base_deflections: &[(u64, f64)]) -> String {
    let Ok(hud) = hud.lock() else {
        return String::new();
    };
    let base = base_deflections.first().map(|(_, d)| *d).unwrap_or(0.0);
    format!(
        "STEP refine: shapes={} base_deflection={:.6} requests={} applied={} unchanged={} rejected={} triangles={}",
        hud.shapes,
        base,
        hud.requests_sent,
        hud.responses_applied,
        hud.responses_unchanged,
        hud.responses_rejected,
        hud.triangles
    )
}

fn collect_screen_space_nodes(graph: &SceneGraph, node: NodeId, out: &mut Vec<(NodeId, u64)>) {
    let Some(entry) = graph.get(node) else {
        return;
    };
    if let NodeData::IndexedFaceSet(ifs) = &entry.data {
        if let Some(spec) = &ifs.geometry_spec {
            if spec.refinement == RefinementMode::ScreenSpace {
                out.push((node, spec.spec_id));
            }
        }
    }
    for &child in &entry.children {
        collect_screen_space_nodes(graph, child, out);
    }
}

fn count_scene_triangles(graph: &SceneGraph) -> usize {
    let mut total = 0usize;
    let mut stack: Vec<NodeId> = graph.roots().to_vec();
    while let Some(node) = stack.pop() {
        let Some(entry) = graph.get(node) else {
            continue;
        };
        if let NodeData::IndexedFaceSet(ifs) = &entry.data {
            if let Some(spec) = &ifs.geometry_spec {
                total += spec.indices.len() / 3;
            }
        }
        stack.extend(entry.children.iter().copied());
    }
    total
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn,rc3d=info"))
        .init();

    let args: Vec<String> = env::args().collect();
    let Some(path_arg) = args.iter().skip(1).find(|arg| !arg.starts_with("--")) else {
        eprintln!(
            "Usage: step_refine_viewer <file.step|file.stp> [--step-deflection=<value>] [--step-min-scale=<scale>] [--high-contrast=on|off]"
        );
        return;
    };
    let path = Path::new(path_arg);

    let mut import = StepImportOptions::default();
    if let Some(value) = parse_step_deflection(&args) {
        import.deflection = StepDeflection::Absolute(value);
    }
    let refinement = StepRefinementOptions {
        import,
        min_deflection_scale: parse_min_scale(&args).unwrap_or(0.1),
        anchor_override: None,
    };
    if let Err(err) = refinement.validate() {
        eprintln!("Invalid STEP refinement options: {err}");
        return;
    }

    let (mut graph, session) = match parse_step_file_with_session(path, refinement.clone()) {
        Ok(pair) => pair,
        Err(err) => {
            eprintln!("STEP import error: {err}");
            return;
        }
    };
    println!("Loaded STEP: {}", path.display());

    let base_deflections: Vec<(u64, f64)> = session
        .spec_ids()
        .filter_map(|spec_id| session.base_deflection(spec_id).map(|d| (spec_id, d)))
        .collect();
    let shape_count = session.shape_count();

    let high_contrast = parse_high_contrast(&args);
    let presentation = ScenePresentationConfig::cad_default().with_high_contrast(high_contrast);
    if let Err(err) = apply_scene_presentation(&mut graph, &presentation) {
        eprintln!("Scene presentation error: {err}");
        return;
    }

    let initial_triangles = count_scene_triangles(&graph);
    let hud = Arc::new(Mutex::new(RefineHudState {
        shapes: shape_count,
        triangles: initial_triangles,
        ..RefineHudState::default()
    }));

    let (request_tx, request_rx) = channel::<GeometrySpecRequestDocument>();
    let (response_tx, response_rx) = channel::<GeometrySpecResponseDocument>();
    let worker_handle = std::thread::Builder::new()
        .name("step-refine-worker".to_string())
        .spawn(move || {
            let response_tx = Mutex::new(response_tx);
            while let Ok(first) = request_rx.recv() {
                let batch = drain_latest_refine_requests(first, &request_rx);
                batch.into_par_iter().for_each(|request| {
                    let request_id = request.request_id;
                    let spec_id = request.spec_id;
                    match session.handle_request(&request) {
                        Ok(response) => {
                            if let Ok(tx) = response_tx.lock() {
                                let _ = tx.send(response);
                            }
                        }
                        Err(err) => {
                            log::warn!(
                                "worker refinement failed for request {} (spec {}): {err}",
                                request_id,
                                spec_id
                            );
                        }
                    }
                });
            }
        })
        .expect("spawn step refinement worker");

    println!(
        "STEP refine: shapes={} base_deflection={:.6} min_scale={:.3} initial_triangles={}",
        shape_count,
        base_deflections.first().map(|(_, d)| *d).unwrap_or(0.0),
        refinement.min_deflection_scale,
        initial_triangles
    );

    run_app(StepRefineApp {
        engine: None,
        window: None,
        pending_graph: Some(graph),
        base_deflections,
        request_tx: Some(request_tx),
        response_rx,
        worker: Some(worker_handle),
        hud,
    });
}

fn parse_step_deflection(args: &[String]) -> Option<f64> {
    for arg in args.iter().skip(1) {
        if let Some(value) = arg.strip_prefix("--step-deflection=") {
            if let Ok(parsed) = value.parse::<f64>() {
                if parsed.is_finite() && parsed > 0.0 {
                    return Some(parsed);
                }
            }
            eprintln!("Ignoring invalid --step-deflection value: {value}");
        }
    }
    None
}

fn parse_min_scale(args: &[String]) -> Option<f64> {
    for arg in args.iter().skip(1) {
        if let Some(value) = arg.strip_prefix("--step-min-scale=") {
            if let Ok(parsed) = value.parse::<f64>() {
                if parsed.is_finite() && (0.0..=1.0).contains(&parsed) {
                    return Some(parsed);
                }
            }
            eprintln!("Ignoring invalid --step-min-scale value: {value}");
        }
    }
    None
}

fn parse_high_contrast(args: &[String]) -> bool {
    for arg in args.iter().skip(1) {
        if let Some(value) = arg.strip_prefix("--high-contrast=") {
            return matches!(value, "on" | "true" | "1");
        }
    }
    false
}

/// Upper bound of refined documents applied to the scene per frame.
const MAX_REFINE_RESPONSES_PER_FRAME: usize = 8;

/// Keep only the newest queued request for each `spec_id` so a camera move
/// does not wait behind an obsolete full-scene remesh batch.
fn drain_latest_refine_requests(
    first: GeometrySpecRequestDocument,
    request_rx: &Receiver<GeometrySpecRequestDocument>,
) -> Vec<GeometrySpecRequestDocument> {
    let mut latest = HashMap::new();
    latest.insert(first.spec_id, first);
    loop {
        match request_rx.try_recv() {
            Ok(request) => {
                latest.insert(request.spec_id, request);
            }
            Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => break,
        }
    }
    latest.into_values().collect()
}

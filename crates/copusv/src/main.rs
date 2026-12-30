//! CoPuSV — desktop 3D geometry model viewer (Mayo-style).
//!
//! Migrated from the import_viewer example. The window and HUD appear
//! immediately; a model can be passed on the command line, dropped onto the
//! window, or opened while running via Ctrl+O / O. Models are parsed on a
//! background worker thread while a progress bar is rendered, then applied to
//! the scene and swapped in place of any previous model.

#![cfg_attr(windows, windows_subsystem = "windows")]

mod animation;
mod app;
mod cli;
mod console;
mod gui;
mod i18n;
mod loader;
mod record;
mod scene_helpers;
mod shortcuts;
mod viewer;
mod viewer_camera;
mod viewer_measure;
mod viewer_pointer;
mod viewer_runtime;
mod viewer_scene;

use std::collections::HashMap;
use std::env;
use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::sync::{Arc, Mutex};

use rayon::prelude::*;

use rc3d_core::geometry_spec::{
    GeometrySpecRequestDocument, GeometrySpecResponseDocument,
};
use rc3d_core::{DisplayMode, NodeId};
use rc3d_scene::{NodeData, SceneGraph};
use rc3d_editor::{preset_for_import_viewer_panel, RenderFeaturePanelState};
use rc3d_engine::EngineRegistry;
use rc3d_engine_api::background::BackgroundSettings;
use rc3d_engine_api::{Engine, RefinementBridge};
use rc3d_io::StepImportOptions;
use winit::keyboard::PhysicalKey;

use crate::animation::ModelAnimationEngine;
use crate::app::{pick_model_file_dialog, run_copusv_app, AppShared};
use crate::cli::{
    parse_aa_mode, parse_adaptive_quality_mode, parse_explode_factor, parse_high_contrast,
    parse_step_angular_deflection, parse_step_deflection, parse_step_min_scale,
    parse_step_refine_mode, parse_viewer_state, print_copusv_help, print_scene_stats,
    StepRefineMode,
};
use crate::gui::GuiShared;
use crate::i18n::tf;
use crate::loader::{spawn_loader, LoadProgress, LoadRequest, LoadedModel};
use crate::shortcuts::apply_copusv_shortcut;
use crate::viewer::{DisplayPreset, MeasureMode, StatusMsg, ViewerRuntime};
use crate::viewer_pointer::apply_viewer_pointer;
use crate::viewer_scene::{bbox_result_text, build_bbox_annotation, subtree_world_aabb};

fn cli_u32(args: &[String], flag: &str, default: u32) -> u32 {
    for (index, arg) in args.iter().enumerate() {
        if arg == flag {
            if let Some(value) = args.get(index + 1).and_then(|v| v.parse::<u32>().ok()) {
                return value.max(1);
            }
        } else if let Some(value) = arg
            .strip_prefix(flag)
            .and_then(|rest| rest.strip_prefix('='))
        {
            if let Ok(parsed) = value.parse::<u32>() {
                return parsed.max(1);
            }
        }
    }
    default
}

fn display_name(path: &PathBuf) -> String {
    path.file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("model")
        .to_string()
}

fn extension_is_step(path: &PathBuf) -> bool {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    ext.eq_ignore_ascii_case("step") || ext.eq_ignore_ascii_case("stp")
}

fn build_step_options(args: &[String]) -> StepImportOptions {
    StepImportOptions {
        deflection: match parse_step_deflection(args) {
            Some(value) => rc3d_io::StepDeflection::Absolute(value),
            None => rc3d_io::StepDeflection::Prs3dHeuristic,
        },
        angular_deflection_deg: parse_step_angular_deflection(args)
            .unwrap_or(rc3d_io::DEFAULT_STEP_ANGULAR_DEFLECTION_DEG),
        // OCCT's viewer paints unstyled shapes with its default white-gray
        // appearance; match that instead of the generic importer fallback.
        fallback_style_color: [1.0, 1.0, 1.0],
        ..Default::default()
    }
}

fn apply_loaded_model(
    engine: &mut Engine,
    payload: LoadedModel,
    step_refine: StepRefineMode,
    panel_state: &Arc<Mutex<RenderFeaturePanelState>>,
) -> usize {
    let LoadedModel {
        graph,
        step_session,
        refine_targets,
        headlight_node,
        anim_root,
        debug_overlay_root,
        brep_edges_root,
        exploded_views,
        clip_plane_node: _,
        scene_bounds: _,
        controller,
        decoded_specs,
    } = payload;
    let refine_target_count = refine_targets.len();
    engine.hidden_nodes.clear();
    engine.load_scene(graph);
    {
        let cache = &mut engine.world.collector.geometry_spec_cache;
        for (key, decoded) in decoded_specs {
            cache.insert_decoded(key, decoded);
        }
    }
    if let Some(node) = headlight_node {
        engine.attach_camera_headlight(node);
    }
    match step_refine {
        StepRefineMode::Off => {}
        StepRefineMode::Sync => {
            if let Some(session) = step_session {
                let session = Arc::new(session);
                for &(node, spec_id) in &refine_targets {
                    engine
                        .geometry_refinement_mut()
                        .bind_brep_shape(node, spec_id, session.clone());
                }
            }
        }
        StepRefineMode::Async => {
            if let Some(session) = step_session {
                let (request_tx, request_rx) = channel::<GeometrySpecRequestDocument>();
                let (response_tx, response_rx) = channel::<GeometrySpecResponseDocument>();
                std::thread::Builder::new()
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
                                    Err(err) => log::warn!(
                                        "STEP refinement failed for request {} (spec {}): {err}",
                                        request_id,
                                        spec_id
                                    ),
                                }
                            });
                        }
                    })
                    .expect("spawn step refinement worker");
                for &(node, _spec_id) in &refine_targets {
                    engine.geometry_refinement_mut().bind_async(node);
                }
                engine.set_refinement_bridge(RefinementBridge::new(
                    move |requests| {
                        for request in requests {
                            let _ = request_tx.send(request);
                        }
                    },
                    move || {
                        let mut responses = Vec::new();
                        while responses.len() < MAX_REFINE_RESPONSES_PER_FRAME {
                            match response_rx.try_recv() {
                                Ok(response) => responses.push(response),
                                Err(_) => break,
                            }
                        }
                        responses
                    },
                ));
            }
        }
    }
    panel_state
        .lock()
        .expect("panel state lock")
        .deactivate_all();
    engine.controller = controller;
    let mut engines = EngineRegistry::new();
    engines.add(ModelAnimationEngine::new(
        anim_root,
        debug_overlay_root,
        brep_edges_root,
        exploded_views,
        panel_state.clone(),
    ));
    engine.world_mut().engines = Some(engines);
    refine_target_count
}

pub(crate) fn timing_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RC3D_TIMING").is_some())
}

pub(crate) fn timing_ms() -> f64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_secs_f64() * 1000.0
}

fn main() {
    let args: Vec<String> = env::args().collect();
    console::setup(args.len() > 1);
    if timing_on() {
        let _ = timing_ms();
        eprintln!("[TIME] main start {:.1}", timing_ms());
    }
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn"))
        .init();
    print_copusv_help();

    let no_panel = args.iter().skip(1).any(|arg| arg == "--no-panel");
    let adaptive_control = parse_adaptive_quality_mode(&args);
    let aa_mode = parse_aa_mode(&args);
    let path_arg = args
        .iter()
        .skip(1)
        .find(|arg| !arg.starts_with("--"))
        .cloned();
    let has_model = path_arg.is_some();
    if !has_model {
        println!(
            "No model path given; starting with an empty scene. Open a model with Ctrl+O, drop a file onto the window, or press O."
        );
    }

    let path = path_arg
        .as_deref()
        .map(PathBuf::from)
        .unwrap_or_default();
    let high_contrast = parse_high_contrast(&args, &path);
    let is_step = extension_is_step(&path);
    let step_refine = if is_step {
        parse_step_refine_mode(&args)
    } else {
        StepRefineMode::Off
    };
    let step_options = build_step_options(&args);
    let step_min_scale = parse_step_min_scale(&args).unwrap_or(0.1);
    let capture_width = cli_u32(&args, "--screenshot-width", 800);
    let capture_height = cli_u32(&args, "--screenshot-height", 600);
    let record_request = record::parse_record_request(&args, capture_width, capture_height);
    let cam_override: Option<[f32; 6]> = env::var("RC3D_CAM").ok().and_then(|value| {
        let v: Vec<f32> = value
            .split(',')
            .filter_map(|part| part.trim().parse::<f32>().ok())
            .collect();
        if v.len() == 6 {
            Some([v[0], v[1], v[2], v[3], v[4], v[5]])
        } else {
            None
        }
    });
    let capture_aspect = capture_width as f32 / capture_height as f32;

    let panel_preset = preset_for_import_viewer_panel();
    let panel_title = panel_preset.config.title.clone();
    let mut initial_panel_state = panel_preset.state;
    initial_panel_state.explode_factor = parse_explode_factor(&args).unwrap_or(0.0);
    let panel_state = Arc::new(Mutex::new(initial_panel_state));

    if no_panel {
        println!("Panel: disabled | title: {panel_title}");
    } else {
        println!("Panel: enabled (embedded) | title: {panel_title}");
    }
    println!("Adaptive quality mode: {:?}", adaptive_control);

    let file_label = Arc::new(Mutex::new(if has_model {
        display_name(&path)
    } else {
        "No model loaded".to_string()
    }));
    let load_progress = Arc::new(Mutex::new(LoadProgress {
        fraction: 0.0,
        stage: if has_model {
            "Starting".to_string()
        } else {
            "No model".to_string()
        },
        error: None,
        active: has_model,
    }));
    let mut request = if has_model {
        Some(LoadRequest {
            path: path.clone(),
            is_step,
            step_refine,
            step_options,
            min_deflection_scale: step_min_scale,
            high_contrast,
            no_panel,
            capture_aspect,
        })
    } else {
        None
    };
    let mut initial_viewer_state = parse_viewer_state(&args);
    if std::env::var_os("RC3D_NO_EDGES").is_some() {
        initial_viewer_state.display = DisplayPreset::Shaded;
    }
    let initial_locale = initial_viewer_state.locale;
    let initial_title = if has_model {
        let name = display_name(&path);
        tf(initial_locale, "title.loading", &[("name", &name)])
    } else {
        "CoPuSV".to_string()
    };
    let panel_for_setup = panel_state.clone();
    let panel_for_tick = panel_state.clone();
    let panel_for_gui = panel_state.clone();
    let progress_for_tick = load_progress.clone();
    let progress_for_gui = load_progress.clone();
    let viewer_state = Arc::new(Mutex::new(initial_viewer_state));
    let viewer_for_tick = viewer_state.clone();
    let viewer_for_gui = viewer_state.clone();
    let viewer_for_key = viewer_state.clone();
    let viewer_for_mouse = viewer_state.clone();
    let viewer_for_pick = viewer_state.clone();
    let file_label_gui = file_label.clone();
    let pending_open = Arc::new(Mutex::new(None::<PathBuf>));
    let pending_open_tick = pending_open.clone();
    let window_title = Arc::new(Mutex::new(initial_title));
    let window_title_tick = window_title.clone();
    let scene_root_shared: Arc<Mutex<Option<NodeId>>> = Arc::new(Mutex::new(None));
    let scene_bounds_shared: Arc<std::sync::Mutex<Option<rc3d_core::aabb::Aabb>>> =
        Arc::new(Mutex::new(None));
    let scene_root_pick = scene_root_shared.clone();
    let scene_bounds_pick = scene_bounds_shared.clone();
    let mut viewer_runtime = ViewerRuntime::new();

    let mut loader_rx: Option<Receiver<Result<LoadedModel, String>>> =
        request.take().map(|req| spawn_loader(req, progress_for_tick.clone()));
    let mut loader_started = loader_rx.is_some();
    let mut applied = false;
    let mut upload_frame_pending = false;
    let mut loaded_print_pending = false;
    let mut loaded_refine_targets = 0usize;
    let args_for_tick = args.clone();
    let mut current_path = path.clone();
    let mut current_step_refine = step_refine;

    run_copusv_app(
        "CoPuSV",
        move |engine| {
            engine.set_background(BackgroundSettings::mayo_light_gradient());
            panel_for_setup
                .lock()
                .expect("panel state lock")
                .deactivate_all();
            engine.set_display_mode(if std::env::var_os("RC3D_NO_EDGES").is_some() {
                DisplayMode::Shaded
            } else {
                DisplayMode::ShadedWithEdges
            });
            engine.set_adaptive_quality(adaptive_control);
            engine.continuous_redraw = true;
            if let Some(ref mut r) = engine.renderer {
                r.set_hud_enabled(false);
                r.set_cad_plaster_shading(true);
                r.set_feature_edge_color([0.14, 0.15, 0.17, 1.0]);
                let edge_width = std::env::var("RC3D_EDGE_WIDTH")
                    .ok()
                    .and_then(|v| v.parse::<f32>().ok())
                    .unwrap_or(0.5);
                r.set_feature_edge_width(edge_width);
                match aa_mode {
                    Some("fxaa") => r.set_ldr_fxaa(true),
                    Some("smaa") => r.set_ldr_smaa(true),
                    Some("msaa") => r.set_ldr_msaa(true),
                    Some("off") => {
                        r.set_ldr_fxaa(false);
                        r.set_ldr_smaa(false);
                        r.set_ldr_msaa(false);
                    }
                    _ => {}
                }
                if aa_mode.is_none() {
                    r.hdr_post_processing = false;
                }
            }

            engine.on_pick = Some(Box::new(move |graph, node, point| {
                graph.clear_selection();
                graph.select(node);
                let root = *scene_root_pick.lock().expect("scene root lock");
                let Some(root) = root else {
                    return;
                };
                let mut v = viewer_for_pick.lock().expect("viewer state lock");
                if !v.measure {
                    return;
                }
                let mode = v.measure_mode;
                if mode == MeasureMode::BoundingBox {
                    let bounds = scene_bounds_pick
                        .lock()
                        .expect("scene bounds lock")
                        .clone();
                    let Some(bbox) = subtree_world_aabb(graph, node) else {
                        v.status = StatusMsg::MeasureBboxNoBounds;
                        return;
                    };
                    if let Some(set) = build_bbox_annotation(&bbox, bounds.as_ref()) {
                        let child = graph.add_child(root, NodeData::AnnotationSet(set));
                        if let Some(entry) = graph.get_mut(child) {
                            entry.name = Some("ViewerMeasure".to_string());
                        }
                    }
                    v.status = bbox_result_text(&bbox);
                    return;
                }
                v.measure_points.push(point);
                let needed = mode.point_count();
                if v.measure_points.len() < needed {
                    v.status = StatusMsg::MeasurePick {
                        mode,
                        point: v.measure_points.len() + 1,
                    };
                    return;
                }
                let points = std::mem::take(&mut v.measure_points);
                let bounds = scene_bounds_pick
                    .lock()
                    .expect("scene bounds lock")
                    .clone();
                if let Some(set) =
                    viewer::build_measure_annotation(mode, &points, bounds.as_ref())
                {
                    let child = graph.add_child(root, NodeData::AnnotationSet(set));
                    if let Some(entry) = graph.get_mut(child) {
                        entry.name = Some("ViewerMeasure".to_string());
                    }
                    v.status = viewer::measure_result_text(mode, &points);
                }
            }));

            engine.panel_overlay_key_hook = Some(Box::new(move |key: PhysicalKey| -> bool {
                apply_copusv_shortcut(&panel_for_setup, &viewer_for_key, key);
                false
            }));
            engine.panel_overlay_pointer_hook = Some(Box::new(move |phase, x, y, _w, _h| {
                apply_viewer_pointer(&viewer_for_mouse, phase, x, y)
            }));
        },
        move |engine| {
            let dropped = {
                let mut slot = pending_open_tick.lock().expect("pending open lock");
                slot.take()
            };
            let (want_open, want_reload) = {
                let mut v = viewer_for_tick.lock().expect("viewer state lock");
                (
                    std::mem::take(&mut v.open_file_requested),
                    std::mem::take(&mut v.reload_requested),
                )
            };
            let mut open_path = dropped;
            if open_path.is_none() && want_open {
                let loc = viewer_for_tick
                    .lock()
                    .map(|v| v.locale)
                    .unwrap_or_default();
                open_path = pick_model_file_dialog(loc);
            }
            if open_path.is_none() && want_reload && !current_path.as_os_str().is_empty() {
                open_path = Some(current_path.clone());
            }
            if let Some(new_path) = open_path {
                let new_is_step = extension_is_step(&new_path);
                let new_refine_mode = if new_is_step {
                    parse_step_refine_mode(&args_for_tick)
                } else {
                    StepRefineMode::Off
                };
                let new_high_contrast = parse_high_contrast(&args_for_tick, &new_path);
                let name = display_name(&new_path);
                let locale = viewer_for_tick
                    .lock()
                    .map(|v| v.locale)
                    .unwrap_or_default();
                current_path = new_path.clone();
                current_step_refine = new_refine_mode;
                if let Ok(mut label) = file_label.lock() {
                    *label = name.clone();
                }
                if let Ok(mut title) = window_title_tick.lock() {
                    *title = tf(locale, "title.loading", &[("name", &name)]);
                }
                if let Ok(mut state) = progress_for_tick.lock() {
                    state.fraction = 0.0;
                    state.stage = "Starting".to_string();
                    state.error = None;
                    state.active = true;
                }
                viewer_runtime.reset_for_new_scene();
                engine.hidden_nodes.clear();
                engine.overlay_line_batches.clear();
                engine.overlay_triangle_batches.clear();
                engine.load_scene(SceneGraph::default());
                if let Ok(mut v) = viewer_for_tick.lock() {
                    v.measure_points.clear();
                    v.selection_stats.clear();
                    v.selection_info.clear();
                    v.selected = None;
                    v.tree_entries.clear();
                    v.scene_stats.clear();
                    v.scene_bounds = None;
                    v.section_drag = false;
                    v.section_hovered = false;
                    v.status = StatusMsg::Loading(name.clone());
                }
                request = Some(LoadRequest {
                    path: new_path,
                    is_step: new_is_step,
                    step_refine: new_refine_mode,
                    step_options: build_step_options(&args_for_tick),
                    min_deflection_scale: step_min_scale,
                    high_contrast: new_high_contrast,
                    no_panel,
                    capture_aspect,
                });
                loader_rx = None;
                loader_started = false;
                applied = false;
                upload_frame_pending = false;
                loaded_print_pending = false;
            }

            viewer_runtime.sync(engine, &viewer_for_tick);
            if applied {
                if let Some(c) = cam_override {
                    engine.controller.look_from(
                        rc3d_core::math::Vec3::new(c[0], c[1], c[2]),
                        rc3d_core::math::Vec3::new(c[3], c[4], c[5]),
                        rc3d_core::math::Vec3::Y,
                    );
                }
                if loaded_print_pending {
                    if engine.world.cached_draw_calls.is_empty() {
                        return false;
                    }
                    if timing_on() {
                        eprintln!("[TIME] title set {:.1}", timing_ms());
                    }
                    println!("Loaded: {}", current_path.display());
                    print_scene_stats(&engine.world.graph);
                    if current_step_refine != StepRefineMode::Off {
                        println!(
                            "STEP refinement: {:?} | targets={} | min_scale={:.3}",
                            current_step_refine,
                            loaded_refine_targets,
                            step_min_scale
                        );
                    }
                    loaded_print_pending = false;
                    if let Ok(mut state) = progress_for_tick.lock() {
                        state.active = false;
                    }
                    upload_frame_pending = false;
                    let name = display_name(&current_path);
                    if let Ok(mut title) = window_title_tick.lock() {
                        *title = format!("CoPuSV - {name}");
                    }
                    if let Some(ref request) = record_request {
                        record::run_record(
                            engine,
                            request,
                            &panel_for_tick,
                            &mut viewer_runtime,
                            &viewer_for_tick,
                        );
                    }
                    return true;
                }
                if upload_frame_pending {
                    upload_frame_pending = false;
                    if let Ok(mut state) = progress_for_tick.lock() {
                        state.active = false;
                    }
                }
                return true;
            }
            if !loader_started {
                loader_started = true;
                if let Some(req) = request.take() {
                    loader_rx = Some(spawn_loader(req, progress_for_tick.clone()));
                }
            }
            let Some(rx) = loader_rx.as_ref() else {
                // Empty startup scene: no deferred work pending, the frame is
                // ready to render (and `--screenshot` can capture it).
                return true;
            };
            let outcome = match rx.try_recv() {
                Ok(result) => result,
                Err(TryRecvError::Empty) => return false,
                Err(TryRecvError::Disconnected) => Err("Loader thread disconnected".to_string()),
            };
            match outcome {
                Ok(payload) => {
                    if timing_on() {
                        eprintln!("[TIME] payload received {:.1}", timing_ms());
                    }
                    let loaded_anim_root = payload.anim_root;
                    let loaded_debug_overlay_root = payload.debug_overlay_root;
                    let loaded_clip_node = payload.clip_plane_node;
                    let loaded_bounds = payload.scene_bounds.clone();
                    *scene_root_shared.lock().expect("scene root lock") =
                        Some(loaded_anim_root);
                    *scene_bounds_shared.lock().expect("scene bounds lock") =
                        loaded_bounds.clone();
                    viewer_runtime.bind_scene(
                        loaded_clip_node,
                        loaded_anim_root,
                        loaded_debug_overlay_root,
                        loaded_bounds,
                    );
                    let t_apply = std::time::Instant::now();
                    loaded_refine_targets = apply_loaded_model(
                        engine,
                        payload,
                        current_step_refine,
                        &panel_for_tick,
                    );
                    viewer_runtime.sync(engine, &viewer_for_tick);
                    if timing_on() {
                        eprintln!(
                            "[TIME] apply_loaded_model {:.1} ms (t={:.1})",
                            t_apply.elapsed().as_secs_f64() * 1000.0,
                            timing_ms()
                        );
                    }
                    if let Ok(mut state) = progress_for_tick.lock() {
                        state.fraction = 1.0;
                        state.stage = "Uploading to GPU".to_string();
                        state.active = true;
                        state.error = None;
                    }
                    upload_frame_pending = true;
                    loaded_print_pending = true;
                    applied = true;
                    return false;
                }
                Err(err) => {
                    eprintln!("Import error: {err}");
                    if let Ok(mut state) = progress_for_tick.lock() {
                        state.error = Some(err);
                        state.stage = "Failed".to_string();
                        state.active = false;
                    }
                    let locale = viewer_for_tick
                        .lock()
                        .map(|v| v.locale)
                        .unwrap_or_default();
                    let name = display_name(&current_path);
                    if let Ok(mut title) = window_title_tick.lock() {
                        *title = tf(locale, "title.load_failed", &[("name", &name)]);
                    }
                    if std::env::args().any(|a| a == "--screenshot-exit") {
                        std::process::exit(1);
                    }
                }
            }
            applied = true;
            false
        },
        AppShared {
            pending_open: pending_open.clone(),
            window_title: window_title.clone(),
            viewer_state: viewer_state.clone(),
            gui: GuiShared {
                panel: panel_for_gui,
                viewer: viewer_for_gui,
                progress: progress_for_gui,
                file_label: file_label_gui,
            },
        },
    );
}

/// Upper bound of refined documents applied to the scene per frame. Applying a
/// full remesh batch in one frame stalls traversal, GPU upload and input.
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

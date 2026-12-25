//! Import viewer — loads and displays 3D models with an embedded control panel.
//!
//! Usage: cargo run -p rc3d-examples --example import_viewer -- <file.stl|file.obj|file.gltf|file.glb|file.fbx|file.step|file.stp> [--step-deflection=<value>] [--step-refine=off|sync|async] [--step-min-scale=<scale>] [--high-contrast=on|off] [--no-panel] [--adaptive-quality=off|on|auto-idle-lock]

#[path = "import_viewer/animation.rs"]
mod animation;
#[path = "import_viewer/cli.rs"]
mod cli;
#[path = "import_viewer/panel.rs"]
mod panel;
#[path = "import_viewer/scene_helpers.rs"]
mod scene_helpers;

use std::env;
use std::path::Path;
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex};

use rc3d_actions::{fit_camera_to_scene, CameraFitConfig};
use rc3d_core::geometry_spec::{
    GeometrySpecRequestDocument, GeometrySpecResponseDocument,
};
use rc3d_core::{DisplayMode, NodeId};
use rc3d_editor::preset_for_import_viewer_panel;
use rc3d_engine::EngineRegistry;
use rc3d_engine_api::{
    apply_scene_presentation, CameraController, RefinementBridge, ScenePresentationConfig,
};
use rc3d_examples::common::run_example_with_hooks;
use rc3d_io::{
    parse_step_file_with_session, StepImportOptions, StepRefinementOptions, StepRefinementSession,
};
use winit::keyboard::PhysicalKey;

use crate::animation::ModelAnimationEngine;
use crate::cli::{
    parse_aa_mode, parse_adaptive_quality_mode, parse_high_contrast, parse_step_deflection,
    parse_step_min_scale, parse_step_refine_mode, print_import_viewer_help, print_scene_stats,
    StepRefineMode,
};
use crate::panel::{
    apply_import_viewer_panel_key, apply_import_viewer_panel_mouse,
    build_import_viewer_panel_overlay_with_selection,
};
use crate::scene_helpers::{
    attach_import_debug_overlay, collect_refine_targets, find_brep_edges_transform,
    insert_animation_root,
};

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn,rc3d=info"))
        .init();
    print_import_viewer_help();

    let args: Vec<String> = env::args().collect();
    let no_panel = args.iter().skip(1).any(|arg| arg == "--no-panel");
    let adaptive_control = parse_adaptive_quality_mode(&args);
    let aa_mode = parse_aa_mode(&args);
    let Some(path_arg) = args.iter().skip(1).find(|arg| !arg.starts_with("--")) else {
        eprintln!(
            "Usage: import_viewer <file.stl|file.obj|file.gltf|file.glb|file.fbx|file.step|file.stp> [--step-deflection=<value>] [--step-refine=off|sync|async] [--step-min-scale=<scale>] [--high-contrast=on|off]"
        );
        return;
    };

    let path = Path::new(path_arg);
    let high_contrast = parse_high_contrast(&args, path);
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    let is_step = ext.eq_ignore_ascii_case("step") || ext.eq_ignore_ascii_case("stp");
    let step_refine = if is_step {
        parse_step_refine_mode(&args)
    } else {
        StepRefineMode::Off
    };

    let mut step_session: Option<StepRefinementSession> = None;
    let loaded = if is_step {
        let options = StepImportOptions {
            deflection: match parse_step_deflection(&args) {
                Some(value) => rc3d_io::StepDeflection::Absolute(value),
                None => rc3d_io::StepDeflection::Prs3dHeuristic,
            },
            ..Default::default()
        };
        if step_refine == StepRefineMode::Off {
            rc3d_io::parse_step_file_with_options(path, options).map_err(|e| e.to_string())
        } else {
            let refinement = StepRefinementOptions {
                import: options,
                min_deflection_scale: parse_step_min_scale(&args).unwrap_or(0.1),
                anchor_override: None,
            };
            match parse_step_file_with_session(path, refinement) {
                Ok((graph, session)) => {
                    step_session = Some(session);
                    Ok(graph)
                }
                Err(err) => Err(err.to_string()),
            }
        }
    } else {
        rc3d_io::import_file(path).map_err(|e| e.to_string())
    };
    let graph = match loaded {
        Ok(g) => {
            println!("Loaded: {}", path.display());
            print_scene_stats(&g);
            g
        }
        Err(e) => {
            eprintln!("Import error: {e}");
            return;
        }
    };

    let mut graph = graph;
    let presentation = ScenePresentationConfig::cad_default().with_high_contrast(high_contrast);
    if let Err(err) = apply_scene_presentation(&mut graph, &presentation) {
        eprintln!("Scene presentation error: {err}");
        return;
    }
    let anim_root = insert_animation_root(&mut graph);
    let mut refine_targets: Vec<(NodeId, u64)> = Vec::new();
    if let Some(session) = step_session.as_ref() {
        for &root in graph.roots() {
            collect_refine_targets(&graph, root, session, &mut refine_targets);
        }
    }
    if step_refine != StepRefineMode::Off && refine_targets.is_empty() {
        eprintln!("No ScreenSpace STEP nodes found for refinement");
        return;
    }
    if step_refine != StepRefineMode::Off {
        println!(
            "STEP refinement: {:?} | targets={} | min_scale={:.3}",
            step_refine,
            refine_targets.len(),
            parse_step_min_scale(&args).unwrap_or(0.1)
        );
    }
    let (target, orbit_radius) =
        fit_camera_to_scene(&mut graph, CameraFitConfig::default());
    let debug_overlay_root =
        attach_import_debug_overlay(&mut graph, anim_root, target, orbit_radius);
    let brep_edges_root = find_brep_edges_transform(&graph);
    let ctrl = CameraController::new(target, orbit_radius);

    let panel_preset = preset_for_import_viewer_panel();
    let panel_title = panel_preset.config.title.clone();
    let panel_state = Arc::new(Mutex::new(panel_preset.state));

    if no_panel {
        println!("Panel: disabled | title: {panel_title}");
    } else {
        println!("Panel: enabled (embedded) | title: {panel_title}");
    }
    println!("Adaptive quality mode: {:?}", adaptive_control);

    let mut engines = EngineRegistry::new();
    engines.add(ModelAnimationEngine::new(
        anim_root,
        debug_overlay_root,
        brep_edges_root,
        panel_state.clone(),
    ));

    run_example_with_hooks("Import Viewer", move |engine| {
        engine.load_scene(graph);
        match step_refine {
            StepRefineMode::Off => {}
            StepRefineMode::Sync => {
                if let Some(session) = step_session.take() {
                    let session = Arc::new(session);
                    for &(node, spec_id) in &refine_targets {
                        engine
                            .geometry_refinement_mut()
                            .bind_brep_shape(node, spec_id, session.clone());
                    }
                }
            }
            StepRefineMode::Async => {
                if let Some(session) = step_session.take() {
                    let (request_tx, request_rx) = channel::<GeometrySpecRequestDocument>();
                    let (response_tx, response_rx) = channel::<GeometrySpecResponseDocument>();
                    std::thread::Builder::new()
                        .name("step-refine-worker".to_string())
                        .spawn(move || {
                            while let Ok(request) = request_rx.recv() {
                                match session.handle_request(&request) {
                                    Ok(response) => {
                                        if response_tx.send(response).is_err() {
                                            break;
                                        }
                                    }
                                    Err(err) => log::warn!(
                                        "STEP refinement failed for request {} (spec {}): {err}",
                                        request.request_id,
                                        request.spec_id
                                    ),
                                }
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
                            while let Ok(response) = response_rx.try_recv() {
                                responses.push(response);
                            }
                            responses
                        },
                    ));
                }
            }
        }
        engine.controller = ctrl;
        engine.world_mut().engines = Some(engines);
        engine.set_display_mode(DisplayMode::ShadedWithEdges);
        engine.set_adaptive_quality(adaptive_control);
        engine.continuous_redraw = true;
        if let Some(ref mut r) = engine.renderer {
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
            // Explicit --aa modes exercise the LDR film path; the default
            // viewer mode keeps HDR post-processing enabled.
            if aa_mode.is_none() {
                r.hdr_post_processing = true;
            }
        }

        engine.on_pick = Some(Box::new(|graph, node, _point| {
            graph.clear_selection();
            graph.select(node);
        }));

        if !no_panel {
            let panel_for_text = panel_state.clone();
            let panel_for_key = panel_state.clone();
            let selected = Arc::new(Mutex::new(0usize));
            let selected_for_text = selected.clone();
            let selected_for_key = selected.clone();
            let selected_for_mouse = selected.clone();
            let panel_for_mouse = panel_for_key.clone();

            engine.hud_text_hook = Some(Box::new(move || {
                let sel = *selected_for_text.lock().expect("panel selected lock");
                build_import_viewer_panel_overlay_with_selection(&panel_for_text, sel)
            }));
            engine.panel_overlay_key_hook = Some(Box::new(move |key: PhysicalKey| -> bool {
                apply_import_viewer_panel_key(&panel_for_key, &selected_for_key, key);
                false
            }));
            engine.panel_overlay_mouse_hook = Some(Box::new(
                move |x, y, w, h| {
                    apply_import_viewer_panel_mouse(
                        &panel_for_mouse,
                        &selected_for_mouse,
                        x, y, w, h,
                    )
                },
            ));
        }
    });
}

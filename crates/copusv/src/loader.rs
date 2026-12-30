use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};

use rayon::prelude::*;
use rc3d_actions::{fit_camera_to_scene, CameraFitConfig};
use rc3d_core::aabb::Aabb;
use rc3d_core::geometry_spec::{GeometrySpec, GeometrySpecKey};
use rc3d_core::NodeId;
use rc3d_engine_api::{
    apply_scene_presentation, CameraController, ScenePresentationConfig, StandardView,
};
use rc3d_io::{
    import_file_with_progress, parse_step_file_with_options_and_progress,
    parse_step_file_with_session_progress, StepImportOptions, StepRefinementOptions,
    StepRefinementSession,
};
use rc3d_render::{decode_geometry_spec, DecodedGeometrySpec};
use rc3d_scene::{
    GetBoundingBoxAction, NodeData, OrthographicCameraNode, SceneGraph, SectionPlaneNode,
    TransformNode,
};

use crate::cli::StepRefineMode;
use crate::scene_helpers::{
    attach_import_debug_overlay, collect_refine_targets, find_brep_edges_transform,
    insert_animation_root, insert_exploded_view_root,
};

#[derive(Clone)]
pub(crate) struct LoadProgress {
    pub fraction: f32,
    pub stage: String,
    pub error: Option<String>,
    pub active: bool,
}

pub(crate) struct LoadRequest {
    pub path: PathBuf,
    pub is_step: bool,
    pub step_refine: StepRefineMode,
    pub step_options: StepImportOptions,
    pub min_deflection_scale: f64,
    pub high_contrast: bool,
    pub no_panel: bool,
    pub capture_aspect: f32,
}

pub(crate) struct LoadedModel {
    pub graph: SceneGraph,
    pub step_session: Option<StepRefinementSession>,
    pub refine_targets: Vec<(NodeId, u64)>,
    pub headlight_node: Option<NodeId>,
    pub anim_root: NodeId,
    pub debug_overlay_root: NodeId,
    pub brep_edges_root: Option<NodeId>,
    pub exploded_views: Vec<NodeId>,
    pub clip_plane_node: NodeId,
    pub scene_bounds: Option<Aabb>,
    pub controller: CameraController,
    pub decoded_specs: Vec<(GeometrySpecKey, Arc<DecodedGeometrySpec>)>,
}

fn find_first_directional_light(graph: &SceneGraph) -> Option<NodeId> {
    let mut stack: Vec<NodeId> = graph.roots().to_vec();
    while let Some(node) = stack.pop() {
        let Some(entry) = graph.get(node) else {
            continue;
        };
        if matches!(entry.data, NodeData::DirectionalLight(_)) {
            return Some(node);
        }
        stack.extend(entry.children.iter().copied());
    }
    None
}

fn find_first_camera(graph: &SceneGraph) -> Option<NodeId> {
    let mut stack: Vec<NodeId> = graph.roots().to_vec();
    while let Some(node) = stack.pop() {
        let Some(entry) = graph.get(node) else {
            continue;
        };
        if matches!(
            entry.data,
            NodeData::PerspectiveCamera(_) | NodeData::OrthographicCamera(_)
        ) {
            return Some(node);
        }
        stack.extend(entry.children.iter().copied());
    }
    None
}

fn ensure_orthographic_camera(graph: &mut SceneGraph) {
    let Some(node) = find_first_camera(graph) else {
        return;
    };
    let converted = match graph.get(node).map(|entry| &entry.data) {
        Some(NodeData::PerspectiveCamera(cam)) => Some(OrthographicCameraNode {
            position: cam.position,
            orientation: cam.orientation,
            height: 2.0,
            near: cam.near,
            far: cam.far,
            aspect: cam.aspect,
            reverse_depth: cam.reverse_depth,
        }),
        _ => None,
    };
    if let (Some(cam), Some(entry)) = (converted, graph.get_mut(node)) {
        entry.data = NodeData::OrthographicCamera(cam);
    }
}

fn report(progress: &Arc<Mutex<LoadProgress>>, fraction: f32, stage: &str) {
    if let Ok(mut state) = progress.lock() {
        state.fraction = state.fraction.max(fraction.clamp(0.0, 1.0));
        state.stage = stage.to_string();
    }
}

fn collect_geometry_specs(graph: &SceneGraph) -> Vec<&GeometrySpec> {
    fn walk<'a>(graph: &'a SceneGraph, node: NodeId, out: &mut Vec<&'a GeometrySpec>) {
        let Some(entry) = graph.get(node) else {
            return;
        };
        if let NodeData::IndexedFaceSet(ifs) = &entry.data {
            if let Some(spec) = &ifs.geometry_spec {
                if !spec.is_empty() {
                    out.push(spec);
                }
            }
        }
        for &child in &entry.children {
            walk(graph, child, out);
        }
    }
    let mut out = Vec::new();
    for &root in graph.roots() {
        walk(graph, root, &mut out);
    }
    out
}

fn predecode_geometry_specs(
    graph: &SceneGraph,
    progress: &Arc<Mutex<LoadProgress>>,
    base_fraction: f32,
    label: &str,
) -> Vec<(GeometrySpecKey, Arc<DecodedGeometrySpec>)> {
    let specs = collect_geometry_specs(graph);
    if specs.is_empty() {
        return Vec::new();
    }
    let total = specs.len();
    let done = std::sync::atomic::AtomicUsize::new(0);
    let mut decoded: Vec<(GeometrySpecKey, Arc<DecodedGeometrySpec>)> = specs
        .par_iter()
        .map(|spec| {
            let (key, decoded) = rayon::join(
                || spec.key(),
                || Arc::new(decode_geometry_spec(spec)),
            );
            let finished = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if finished == 1 || finished == total || finished % 8 == 0 {
                let fraction = base_fraction + 0.04 * (finished as f32 / total as f32);
                report(progress, fraction, label);
            }
            (key, decoded)
        })
        .collect();
    decoded.sort_by(|a, b| {
        let size_a = a.1.vertices.len() + a.1.indices.len();
        let size_b = b.1.vertices.len() + b.1.indices.len();
        size_b.cmp(&size_a)
    });
    decoded
}

fn load_model(
    request: &LoadRequest,
    progress: &Arc<Mutex<LoadProgress>>,
) -> Result<LoadedModel, String> {
    report(progress, 0.0, "Starting");
    let import_progress = |fraction: f32, stage: &str| {
        report(progress, fraction.clamp(0.0, 1.0) * 0.85, stage);
    };

    let mut step_session: Option<StepRefinementSession> = None;
    let mut graph = if request.is_step {
        if request.step_refine == StepRefineMode::Off {
            parse_step_file_with_options_and_progress(
                &request.path,
                request.step_options.clone(),
                &import_progress,
            )
            .map_err(|e| e.to_string())?
        } else {
            let refinement = StepRefinementOptions {
                import: request.step_options.clone(),
                min_deflection_scale: request.min_deflection_scale,
                anchor_override: None,
            };
            match parse_step_file_with_session_progress(
                &request.path,
                refinement,
                &import_progress,
            ) {
                Ok((graph, session)) => {
                    step_session = Some(session);
                    graph
                }
                Err(err) => return Err(err.to_string()),
            }
        }
    } else {
        import_file_with_progress(&request.path, &import_progress)
            .map_err(|e| e.to_string())?
    };

    let prof = std::env::var_os("RC3D_PROF").is_some();
    let t_loaded = std::time::Instant::now();
    report(progress, 0.86, "Preparing presentation");
    let iso_direction = StandardView::Iso.direction();
    let headlight_direction = [
        -iso_direction.x,
        -iso_direction.y,
        -iso_direction.z,
    ];
    let presentation = ScenePresentationConfig::mayo_plaster(headlight_direction)
        .with_high_contrast(request.high_contrast);
    apply_scene_presentation(&mut graph, &presentation)
        .map_err(|err| format!("Scene presentation error: {err}"))?;
    if prof {
        eprintln!("[PROF][loader] presentation: {:.1}ms", t_loaded.elapsed().as_secs_f64() * 1000.0);
    }
    let t_scene = std::time::Instant::now();

    report(progress, 0.90, "Preparing scene");
    let headlight_node = find_first_directional_light(&graph);
    ensure_orthographic_camera(&mut graph);
    let anim_root = insert_animation_root(&mut graph);
    let scene_aabb = GetBoundingBoxAction::compute_scene_aabb(&graph);
    let exploded_views = insert_exploded_view_root(
        &mut graph,
        anim_root,
        scene_aabb
            .as_ref()
            .map(|a| a.center())
            .unwrap_or(rc3d_core::math::Vec3::ZERO),
    );
    let clip_plane_node = graph.add_child(
        anim_root,
        NodeData::SectionPlane(SectionPlaneNode {
            enabled: false,
            cap_enabled: false,
            ..SectionPlaneNode::default()
        }),
    );
    if let Some(entry) = graph.get_mut(clip_plane_node) {
        entry.name = Some("ViewerClipPlane".to_string());
    }
    let mut refine_targets: Vec<(NodeId, u64)> = Vec::new();
    if let Some(session) = step_session.as_ref() {
        for &root in graph.roots() {
            collect_refine_targets(&graph, root, session, &mut refine_targets);
        }
    }
    if request.step_refine != StepRefineMode::Off && refine_targets.is_empty() {
        return Err("No ScreenSpace STEP nodes found for refinement".to_string());
    }

    if prof {
        eprintln!("[PROF][loader] scene_setup: {:.1}ms", t_scene.elapsed().as_secs_f64() * 1000.0);
    }
    let t_fit = std::time::Instant::now();
    report(progress, 0.93, "Fitting camera");
    let (target, orbit_radius) =
        fit_camera_to_scene(&mut graph, CameraFitConfig::default());
    let debug_overlay_root = if request.no_panel {
        graph.add_child(anim_root, NodeData::Transform(TransformNode::default()))
    } else {
        attach_import_debug_overlay(&mut graph, anim_root, target, orbit_radius)
    };
    let brep_edges_root = find_brep_edges_transform(&graph);
    let mut controller = CameraController::new(target, orbit_radius);
    const MAYO_FIT_MARGIN: f32 = 0.01;
    if let Some(ref aabb) = scene_aabb {
        controller.fit_standard_view_orthographic(
            StandardView::Iso,
            aabb,
            request.capture_aspect,
            MAYO_FIT_MARGIN,
        );
    } else {
        controller.set_standard_view(StandardView::Iso, None);
    }
    if prof {
        eprintln!("[PROF][loader] fit_camera_overlay: {:.1}ms", t_fit.elapsed().as_secs_f64() * 1000.0);
    }
    let t_decode = std::time::Instant::now();
    report(progress, 0.95, "Decoding geometry");
    let decoded_specs = predecode_geometry_specs(&graph, progress, 0.95, "Decoding geometry");
    if prof {
        eprintln!("[PROF][loader] predecode_specs: {:.1}ms", t_decode.elapsed().as_secs_f64() * 1000.0);
    }
    report(progress, 1.0, "Ready");
    Ok(LoadedModel {
        graph,
        step_session,
        refine_targets,
        headlight_node,
        anim_root,
        debug_overlay_root,
        brep_edges_root,
        exploded_views,
        clip_plane_node,
        scene_bounds: scene_aabb,
        controller,
        decoded_specs,
    })
}

pub(crate) fn spawn_loader(
    request: LoadRequest,
    progress: Arc<Mutex<LoadProgress>>,
) -> Receiver<Result<LoadedModel, String>> {
    let (tx, rx) = mpsc::channel();
    let progress_worker = progress.clone();
    std::thread::Builder::new()
        .name("model-loader".to_string())
        .spawn(move || {
            if crate::timing_on() {
                eprintln!("[TIME] loader start {:.1}", crate::timing_ms());
            }
            let result = load_model(&request, &progress_worker);
            if crate::timing_on() {
                eprintln!("[TIME] loader finished {:.1}", crate::timing_ms());
            }
            if let Ok(mut state) = progress_worker.lock() {
                match &result {
                    Ok(_) => {
                        state.fraction = 1.0;
                        state.stage = "Ready".to_string();
                    }
                    Err(err) => {
                        state.error = Some(err.clone());
                        state.stage = "Failed".to_string();
                    }
                }
            }
            let _ = tx.send(result);
        })
        .expect("spawn model loader");
    rx
}

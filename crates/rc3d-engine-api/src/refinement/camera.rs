//! Camera snapshots and stable view keys for GeometrySpec refinement.

use std::collections::hash_map::DefaultHasher;
use std::collections::HashSet;
use std::hash::{Hash, Hasher};

use rc3d_core::math::{Mat4, Vec3};
use rc3d_core::NodeId;
use rc3d_render::viewport::ViewportLayout;
use rc3d_scene::node_data::NodeData;
use rc3d_scene::{NodeEntry, SceneGraph};

/// Camera snapshot used to build data-only refinement requests.
#[derive(Clone, Copy, Debug)]
pub struct RefinementCamera {
    pub view: Mat4,
    pub projection: Mat4,
    pub camera_pos: Vec3,
    pub viewport: (f32, f32),
    pub light_dir: Vec3,
}

impl RefinementCamera {
    pub fn view_projection(&self) -> Mat4 {
        self.projection * self.view
    }
}

/// First directional light direction in the scene, or a stable fallback.
pub fn scene_light_direction(graph: &SceneGraph) -> Vec3 {
    let mut found: Option<Vec3> = None;
    for root in graph.roots() {
        visit_scene_nodes(graph, *root, &mut |_node, entry| {
            if found.is_some() {
                return;
            }
            if let NodeData::DirectionalLight(light) = &entry.data {
                let d = light.direction;
                if d.length_squared() > 1e-12 {
                    found = Some(d.normalize());
                }
            }
        });
        if found.is_some() {
            break;
        }
    }
    found.unwrap_or_else(|| Vec3::new(-0.5, -1.0, -0.3).normalize())
}

/// Build a request camera snapshot from one camera node in the scene graph.
pub fn camera_from_node(
    graph: &SceneGraph,
    camera_node: NodeId,
    viewport: (f32, f32),
    light_dir: Vec3,
) -> Option<RefinementCamera> {
    let entry = graph.get(camera_node)?;
    match &entry.data {
        NodeData::PerspectiveCamera(cam) => Some(RefinementCamera {
            view: cam.view_matrix(),
            projection: cam.projection_matrix(),
            camera_pos: cam.position,
            viewport,
            light_dir,
        }),
        NodeData::OrthographicCamera(cam) => Some(RefinementCamera {
            view: cam.view_matrix(),
            projection: cam.projection_matrix(),
            camera_pos: cam.position,
            viewport,
            light_dir,
        }),
        _ => None,
    }
}

/// Collect the first scene camera into a request camera snapshot.
pub fn scene_refinement_camera(
    graph: &SceneGraph,
    viewport: (f32, f32),
) -> Option<RefinementCamera> {
    let light_dir = scene_light_direction(graph);
    let mut camera_node: Option<NodeId> = None;
    for root in graph.roots() {
        visit_scene_nodes(graph, *root, &mut |node, entry| {
            if camera_node.is_some() {
                return;
            }
            if matches!(
                entry.data,
                NodeData::PerspectiveCamera(_) | NodeData::OrthographicCamera(_)
            ) {
                camera_node = Some(node);
            }
        });
        if camera_node.is_some() {
            break;
        }
    }
    camera_from_node(graph, camera_node?, viewport, light_dir)
}

/// Collect one refinement camera per layout viewport, falling back to the
/// first scene camera when no viewport cameras are bound.
pub fn layout_refinement_cameras(
    graph: &SceneGraph,
    layout: &ViewportLayout,
    viewport_cameras: &crate::viewport::ViewportCameraSet,
) -> Vec<RefinementCamera> {
    let light_dir = scene_light_direction(graph);
    let mut cameras = Vec::new();
    let mut seen = HashSet::new();
    for vp in &layout.viewports {
        let node = viewport_cameras
            .find(vp.id)
            .map(|vc| vc.camera_node)
            .or(vp.camera_node);
        let Some(node) = node else {
            continue;
        };
        let size = (vp.rect.width.max(1) as f32, vp.rect.height.max(1) as f32);
        if let Some(camera) = camera_from_node(graph, node, size, light_dir) {
            let key = camera_identity_key(&camera);
            if seen.insert(key) {
                cameras.push(camera);
            }
        }
    }
    if cameras.is_empty() {
        let fallback_viewport = layout
            .viewports
            .iter()
            .find(|vp| vp.is_active)
            .map(|vp| (vp.rect.width.max(1) as f32, vp.rect.height.max(1) as f32))
            .unwrap_or_else(|| {
                (
                    layout.region.width.max(1) as f32,
                    layout.region.height.max(1) as f32,
                )
            });
        if let Some(camera) = scene_refinement_camera(graph, fallback_viewport) {
            cameras.push(camera);
        }
    }
    cameras
}

fn visit_scene_nodes(graph: &SceneGraph, node: NodeId, f: &mut impl FnMut(NodeId, &NodeEntry)) {
    let Some(entry) = graph.get(node) else {
        return;
    };
    f(node, entry);
    let children = entry.children.clone();
    for child in children {
        visit_scene_nodes(graph, child, f);
    }
}

fn quantized_mat4_hash(m: &Mat4, h: &mut impl Hasher) {
    const Q: f32 = 1.0e-4;
    for v in m.to_cols_array() {
        ((v / Q).round() as i64).hash(h);
    }
}

fn camera_identity_key(camera: &RefinementCamera) -> u64 {
    let mut h = DefaultHasher::new();
    quantized_mat4_hash(&camera.view, &mut h);
    quantized_mat4_hash(&camera.projection, &mut h);
    for c in camera.camera_pos.to_array() {
        ((c / 1.0e-4).round() as i64).hash(&mut h);
    }
    ((camera.viewport.0 / 16.0).round() as i64).hash(&mut h);
    ((camera.viewport.1 / 16.0).round() as i64).hash(&mut h);
    h.finish()
}

pub(super) fn cameras_view_key(cameras: &[RefinementCamera], quality_scale: f32) -> u64 {
    let mut h = DefaultHasher::new();
    cameras.len().hash(&mut h);
    for camera in cameras {
        camera_identity_key(camera).hash(&mut h);
    }
    quality_scale.to_bits().hash(&mut h);
    h.finish()
}

//! Bridge from `rc3d-scene-api` and `rc3d-effects` to the low-level engine.
//!
//! Converts `Scene` → `SceneGraph`, stores `RenderConfig` / `EffectGraph`,
//! and provides file import conveniences.

use rc3d_core::fidelity::FidelityPolicy;
use rc3d_core::geometry_spec::{GeometrySpec, GeometrySpecRequest};
use rc3d_core::math::{Mat4, Vec3};
use rc3d_nurbs::NurbsGeometrySpecBuilder;
use rc3d_scene::SceneGraph;

// ══════════════════════════════════════════════════════════════════════════════
// Dynamic NURBS surface with view-dependent re-tessellation
// ══════════════════════════════════════════════════════════════════════════════

/// A NURBS surface that re-tessellates when the camera settles.
///
/// During camera interaction (orbit/pan/zoom), tessellation is frozen to maintain FPS.
/// Once the camera has been still for `settle_frames`, the surface re-tessellates
/// with screen-space criteria. This avoids the per-frame CPU + GPU churn of dynamic
/// subdivision during continuous camera movement.
pub struct DynamicSurface {
    builder: NurbsGeometrySpecBuilder,
    coord_node: rc3d_core::NodeId,
    normal_node: rc3d_core::NodeId,
    ifs_node: rc3d_core::NodeId,
    last_tess_eye: Vec3,
    light_dir: Vec3,
    still_frames: u32,
    settle_frames: u32,
    move_threshold: f32,
    policy: FidelityPolicy,
}

fn geometry_points(geometry: &GeometrySpec) -> (Vec<Vec3>, Vec<Vec3>) {
    let positions = geometry
        .vertices
        .iter()
        .map(|v| Vec3::from_array(v.position))
        .collect();
    let normals = geometry
        .vertices
        .iter()
        .map(|v| Vec3::from_array(v.normal))
        .collect();
    (positions, normals)
}

fn apply_geometry_spec(
    ifs: &mut rc3d_scene::node_data::IndexedFaceSetNode,
    spec: &GeometrySpec,
) {
    ifs.fidelity = Some(spec.fidelity);
    ifs.feature_edges = spec.feature_edges();
    ifs.wire_edges = spec.wire_edges();
    ifs.geometry_spec = Some(spec.clone());
}


impl DynamicSurface {
    /// Create a new dynamic surface and add its scene-graph nodes under `parent`.
    ///
    /// The nodes (Separator + Coordinate3 + Normal + IndexedFaceSet) are created
    /// with an initial tessellation and will be updated each frame as the camera moves.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        graph: &mut SceneGraph,
        parent: rc3d_core::NodeId,
        surface: rc3d_nurbs::NurbsRenderSurface,
        camera_pos: Vec3,
        light_dir: Vec3,
        mvp: &Mat4,
        viewport: (f32, f32),
        settle_frames: u32,
        move_threshold: f32,
        max_px: f32,
        silhouette_px: f32,
        terminator_px: f32,
        angle_tol: f32,
        max_depth: usize,
    ) -> Self {
        use rc3d_scene::node_data::*;

        let policy = FidelityPolicy {
            max_px,
            silhouette_px,
            terminator_px,
            angle_tol,
            max_depth,
            ..Default::default()
        };
        let builder = NurbsGeometrySpecBuilder::new(surface);
        let request = GeometrySpecRequest {
            mvp: *mvp,
            viewport,
            camera_pos,
            light_dir,
            policy,
            quality_scale: 1.0,
        };
        let spec = builder.build_spec(&request);
        let (positions, normals) = geometry_points(&spec);
        let coord_index = triangle_indices_to_coord_index(&spec.indices);
        let mut ifs_node = IndexedFaceSetNode::from_coord_index(coord_index);
        apply_geometry_spec(&mut ifs_node, &spec);

        let sep = graph.add_child(parent, NodeData::Separator(SeparatorNode));
        let coord = graph.add_child(
            sep,
            NodeData::Coordinate3(Coordinate3Node::from_points(positions)),
        );
        let normal = graph.add_child(
            sep,
            NodeData::Normal(NormalNode::from_vectors(normals)),
        );
        let ifs = graph.add_child(sep, NodeData::IndexedFaceSet(ifs_node));

        Self {
            builder,
            coord_node: coord,
            normal_node: normal,
            ifs_node: ifs,
            last_tess_eye: camera_pos,
            light_dir,
            still_frames: 0,
            settle_frames,
            move_threshold,
            policy,
        }
    }

    /// Re-tessellate only when the camera has settled.
    ///
    /// `camera_moved` should be true during active interaction (orbit/pan/zoom).
    /// When false for `settle_frames` consecutive frames AND the camera has moved
    /// more than `move_threshold` since the last tessellation, the surface is
    /// re-tessellated.
    pub fn update(
        &mut self,
        graph: &mut SceneGraph,
        camera_pos: Vec3,
        mvp: &Mat4,
        viewport: (f32, f32),
        camera_moved: bool,
    ) {
        if camera_moved {
            self.still_frames = 0;
            return;
        }
        self.still_frames += 1;
        if self.still_frames < self.settle_frames {
            return;
        }
        // Reset to avoid re-tessellating every frame after settling
        self.still_frames = 0;

        let dist = (camera_pos - self.last_tess_eye).length();
        if dist < self.move_threshold {
            return;
        }
        self.last_tess_eye = camera_pos;

        let request = GeometrySpecRequest {
            mvp: *mvp,
            viewport,
            camera_pos,
            light_dir: self.light_dir,
            policy: self.policy,
            quality_scale: 1.0,
        };
        let spec = self.builder.build_spec(&request);
        let (positions, normals) = geometry_points(&spec);

        // Update Coordinate3 in-place
        if let Some(entry) = graph.get_mut(self.coord_node) {
            if let rc3d_scene::node_data::NodeData::Coordinate3(coord) = &mut entry.data {
                coord.point = positions;
                entry.dirty_flags |= rc3d_scene::node_entry::dirty_flags::GEOMETRY;
            }
        }

        // Update Normal in-place
        if let Some(entry) = graph.get_mut(self.normal_node) {
            if let rc3d_scene::node_data::NodeData::Normal(normal) = &mut entry.data {
                normal.vector = normals;
                entry.dirty_flags |= rc3d_scene::node_entry::dirty_flags::GEOMETRY;
            }
        }

        // Update IndexedFaceSet indices, provenance and exact topological edges
        if let Some(entry) = graph.get_mut(self.ifs_node) {
            if let rc3d_scene::node_data::NodeData::IndexedFaceSet(ifs) = &mut entry.data {
                ifs.coord_index = triangle_indices_to_coord_index(&spec.indices);
                apply_geometry_spec(ifs, &spec);
                entry.dirty_flags |= rc3d_scene::node_entry::dirty_flags::GEOMETRY;
            }
        }
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// File import conveniences
// ══════════════════════════════════════════════════════════════════════════════

/// Import an STL file into a `SceneGraph` (thin wrapper over `rc3d_io::stl`).
///
/// Usage:
/// ```ignore
/// let graph = load_stl("model.stl")?;
/// let mut scene = Scene::new();
/// scene.merge(graph);
/// ```
pub fn load_stl_file(path: &std::path::Path) -> Result<SceneGraph, String> {
    rc3d_io::stl::parse_stl_file(path).map_err(|e| format!("STL parse error: {e}"))
}

/// Import STL from bytes.
pub fn load_stl_bytes(data: &[u8]) -> Result<SceneGraph, String> {
    rc3d_io::stl::parse_stl(data).map_err(|e| format!("STL parse error: {e}"))
}

/// Import an OBJ file into a `SceneGraph`.
pub fn load_obj_file(path: &std::path::Path) -> Result<SceneGraph, String> {
    rc3d_io::obj::parse_obj_file(path).map_err(|e| format!("OBJ parse error: {e}"))
}

/// Import OBJ from text.
pub fn load_obj_str(text: &str) -> Result<SceneGraph, String> {
    rc3d_io::obj::parse_obj(text).map_err(|e| format!("OBJ parse error: {e}"))
}

/// Import a glTF/GLB file into a `SceneGraph`.
pub fn load_gltf_file(path: &std::path::Path) -> Result<SceneGraph, String> {
    rc3d_io::gltf::parse_gltf_file(path).map_err(|e| format!("glTF parse error: {e}"))
}

/// Ensure the scene graph has at least one camera and one directional light.
///
/// Prevents render-blocking failures when using `App::from_scene` with an incomplete scene:
/// - No camera → identity projection → all geometry outside NDC → invisible
/// - No light → zero illumination → black screen
pub fn ensure_camera_and_light(graph: &mut SceneGraph) {
    use rc3d_scene::node_data::*;

    let mut has_camera = false;
    let mut has_light = false;

    for &root in graph.roots() {
        check_camera_light_recursive(graph, root, &mut has_camera, &mut has_light);
        if has_camera && has_light {
            break;
        }
    }

    if !has_camera || !has_light {
        let root = graph.roots().first().copied().unwrap_or_else(|| {
            graph.add_root(NodeData::Separator(SeparatorNode))
        });

        if !has_camera {
            graph.add_child(
                root,
                NodeData::PerspectiveCamera(PerspectiveCameraNode::look_at(
                    Vec3::new(0.0, 2.0, 8.0),
                    Vec3::ZERO,
                    Vec3::Y,
                    std::f32::consts::FRAC_PI_4,
                    800.0 / 600.0,
                )),
            );
        }
        if !has_light {
            graph.add_child(
                root,
                NodeData::DirectionalLight(DirectionalLightNode {
                    direction: Vec3::new(-0.5, -1.0, -0.3).normalize(),
                    color: Vec3::ONE,
                    intensity: 1.0,
                    light_group: None,
                }),
            );
        }
    }
}

fn check_camera_light_recursive(
    graph: &SceneGraph,
    node: rc3d_core::NodeId,
    has_camera: &mut bool,
    has_light: &mut bool,
) {
    let Some(entry) = graph.get(node) else { return };
    match &entry.data {
        rc3d_scene::node_data::NodeData::PerspectiveCamera(_)
        | rc3d_scene::node_data::NodeData::OrthographicCamera(_) => *has_camera = true,
        rc3d_scene::node_data::NodeData::DirectionalLight(_)
        | rc3d_scene::node_data::NodeData::PointLight(_)
        | rc3d_scene::node_data::NodeData::SpotLight(_)
        | rc3d_scene::node_data::NodeData::AreaLight(_)
        | rc3d_scene::node_data::NodeData::HemisphereLight(_)
        | rc3d_scene::node_data::NodeData::LightProbe(_) => *has_light = true,
        _ => {}
    }
    if *has_camera && *has_light {
        return;
    }
    for &child in &entry.children {
        check_camera_light_recursive(graph, child, has_camera, has_light);
        if *has_camera && *has_light {
            return;
        }
    }
}

/// Convert flat triangle indices `[i0, i1, i2, i3, i4, i5, ...]` into
/// Open Inventor coord_index format `[i0, i1, i2, -1, i3, i4, i5, -1, ...]`.
pub fn triangle_indices_to_coord_index(tri_indices: &[u32]) -> Vec<i32> {
    let tri_count = tri_indices.len() / 3;
    let mut coord_index = Vec::with_capacity(tri_count * 4);
    for tri in tri_indices.chunks_exact(3) {
        coord_index.push(tri[0] as i32);
        coord_index.push(tri[1] as i32);
        coord_index.push(tri[2] as i32);
        coord_index.push(-1);
    }
    coord_index
}

//! Corner coordinate triad overlay (CAD X/Y/Z axes) for viewports.
//!
//! Renders three colored arrows with billboard axis labels in an independent
//! overlay world that follows the main camera orientation. OcCT/FreeCAD use a
//! Z-up CAD frame, while the renderer is Y-up, so CAD Y maps to render -Z.

use rc3d_core::math::Vec3;
use rc3d_scene::node_data::{
    Coordinate3Node, DirectionalLightNode, FaceMaterialGroup, HemisphereLightNode,
    IndexedFaceSetNode, MaterialNode, NodeData, SeparatorNode, Text3Node,
};
use rc3d_scene::SceneGraph;

use crate::overlay::OverlayViewport;

/// Overlay name for the corner axis triad.
pub const OVERLAY_AXIS_TRIAD: &str = "axis_triad";
/// Default axis triad pixel size (logical pixels).
pub const AXIS_TRIAD_SIZE: f32 = 84.0;
/// Default axis triad margin from the viewport edge (logical pixels).
pub const AXIS_TRIAD_MARGIN: f32 = 10.0;
/// Default axis label font size (logical pixels).
pub const AXIS_TRIAD_LABEL_SIZE: f32 = 13.0;

pub const AXIS_COLOR_X: Vec3 = Vec3::new(0.94, 0.27, 0.24);
pub const AXIS_COLOR_Y: Vec3 = Vec3::new(0.27, 0.78, 0.34);
pub const AXIS_COLOR_Z: Vec3 = Vec3::new(0.30, 0.46, 0.96);

const SHAFT_END: f32 = 0.66;
const SHAFT_HALF: f32 = 0.032;
const HEAD_RADIUS: f32 = 0.105;
const HEAD_TIP: f32 = 1.0;
const LABEL_RADIUS: f32 = 1.24;

/// Build the independent overlay world for the corner coordinate triad.
pub fn build_overlay() -> OverlayViewport {
    let mut graph = SceneGraph::new();
    let root = graph.add_root(NodeData::Separator(SeparatorNode));
    let light_id = graph.add_child(
        root,
        NodeData::DirectionalLight(DirectionalLightNode {
            direction: Vec3::new(0.0, 0.0, -1.0),
            color: Vec3::ONE,
            intensity: 1.05,
            light_group: None,
        }),
    );
    graph.add_child(
        root,
        NodeData::HemisphereLight(HemisphereLightNode {
            sky_color: Vec3::new(0.95, 0.96, 1.0),
            ground_color: Vec3::new(0.55, 0.56, 0.60),
            intensity: 0.6,
            direction: Vec3::Y,
        }),
    );

    let axes = [
        (Vec3::X, AXIS_COLOR_X, "X"),
        (Vec3::new(0.0, 0.0, -1.0), AXIS_COLOR_Y, "Y"),
        (Vec3::Y, AXIS_COLOR_Z, "Z"),
    ];

    let mut points: Vec<Vec3> = Vec::new();
    let mut coord_index: Vec<i32> = Vec::new();
    let mut tri_slots: Vec<u32> = Vec::new();
    let mut materials: Vec<MaterialNode> = Vec::with_capacity(3);

    for (slot, &(dir, color, _)) in axes.iter().enumerate() {
        materials.push(axis_material(color));
        let (u, v) = axis_basis(dir);

        // Square shaft prism.
        let base = [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
        let ring = |along: f32, radius: f32| -> Vec<Vec3> {
            base.iter()
                .map(|&(cu, cv)| {
                    dir * along + u * (cu * radius) + v * (cv * radius)
                })
                .collect()
        };
        let bottom = ring(0.0, SHAFT_HALF);
        let top = ring(SHAFT_END, SHAFT_HALF);
        for i in 0..4 {
            let j = (i + 1) % 4;
            add_quad(
                &mut points,
                &mut coord_index,
                &mut tri_slots,
                [bottom[i], bottom[j], top[j], top[i]],
                slot as u32,
            );
        }
        add_quad(
            &mut points,
            &mut coord_index,
            &mut tri_slots,
            [top[0], top[1], top[2], top[3]],
            slot as u32,
        );

        // Cone arrow head.
        let segments = 12usize;
        let base_ring: Vec<Vec3> = (0..segments)
            .map(|i| {
                let a = std::f32::consts::TAU * i as f32 / segments as f32;
                dir * (SHAFT_END - 0.01) + u * (a.cos() * HEAD_RADIUS) + v * (a.sin() * HEAD_RADIUS)
            })
            .collect();
        let tip = dir * HEAD_TIP;
        for i in 0..segments {
            let j = (i + 1) % segments;
            add_tri(
                &mut points,
                &mut coord_index,
                &mut tri_slots,
                [base_ring[i], base_ring[j], tip],
                slot as u32,
            );
        }
    }

    graph.add_child(
        root,
        NodeData::Coordinate3(Coordinate3Node::from_points(points)),
    );
    graph.add_child(
        root,
        NodeData::IndexedFaceSet(IndexedFaceSetNode {
            coord_index,
            material_groups: FaceMaterialGroup::compact_from_triangle_slots(&tri_slots),
            materials,
            face_ids: Vec::new(),
            ..Default::default()
        }),
    );

    for &(dir, color, label) in &axes {
        let text_id = graph.add_child(
            root,
            NodeData::Text3(Text3Node {
                string: label.to_string(),
                position: dir * LABEL_RADIUS,
                size: AXIS_TRIAD_LABEL_SIZE,
                color: [color.x, color.y, color.z, 1.0],
                plane_aligned: false,
                world_height: 0.0,
            }),
        );
        if let Some(e) = graph.get_mut(text_id) {
            e.name = Some(format!("axis.{label}"));
        }
    }

    let mut ov = OverlayViewport::new(OVERLAY_AXIS_TRIAD, graph);
    ov.light_id = Some(light_id);
    ov.follow_main_camera = true;
    ov.orthographic = true;
    ov.ortho_half = 1.55;
    ov.eye_distance = 4.0;
    ov
}

/// Scale the X/Y/Z axis labels for the current display DPI/window pixel size.
pub fn set_label_size(ov: &mut OverlayViewport, size_px: f32) {
    let size = size_px.clamp(8.0, 64.0);
    let mut stack: Vec<rc3d_core::NodeId> = ov.world.graph.roots().to_vec();
    while let Some(id) = stack.pop() {
        let kids = ov
            .world
            .graph
            .get(id)
            .map(|e| e.children.clone())
            .unwrap_or_default();
        let is_axis_label = ov
            .world
            .graph
            .get(id)
            .and_then(|e| e.name.as_deref())
            .is_some_and(|name| name.starts_with("axis."));
        if is_axis_label {
            if let Some(entry) = ov.world.graph.get_mut(id) {
                if let NodeData::Text3(text) = &mut entry.data {
                    text.size = size;
                }
            }
        }
        stack.extend(kids);
    }
}

fn axis_basis(dir: Vec3) -> (Vec3, Vec3) {
    let dir = dir.normalize_or_zero();
    let helper = if dir.y.abs() > 0.8 { Vec3::X } else { Vec3::Y };
    let u = helper.cross(dir).normalize_or_zero();
    let u = if u.length_squared() < 1.0e-8 { Vec3::X } else { u };
    let v = dir.cross(u).normalize_or_zero();
    (u, v)
}

fn axis_material(color: Vec3) -> MaterialNode {
    let mut mat = MaterialNode::from_diffuse(color);
    mat.roughness = 0.45;
    mat.metallic = 0.0;
    mat.emissive_color = color * 0.35;
    mat
}

fn add_quad(
    points: &mut Vec<Vec3>,
    coord_index: &mut Vec<i32>,
    tri_slots: &mut Vec<u32>,
    quad: [Vec3; 4],
    slot: u32,
) {
    add_tri(points, coord_index, tri_slots, [quad[0], quad[1], quad[2]], slot);
    add_tri(points, coord_index, tri_slots, [quad[0], quad[2], quad[3]], slot);
}

fn add_tri(
    points: &mut Vec<Vec3>,
    coord_index: &mut Vec<i32>,
    tri_slots: &mut Vec<u32>,
    tri: [Vec3; 3],
    slot: u32,
) {
    let base = points.len() as i32;
    points.extend_from_slice(&tri);
    coord_index.extend_from_slice(&[base, base + 1, base + 2, -1]);
    tri_slots.push(slot);
}

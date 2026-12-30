//! FreeCAD-style 26-face navigation cube overlay and hit testing.
//!
//! Host-agnostic widget core shared by egui editors and embedded viewport
//! hosts. The cube is rendered as an independent overlay world
//! ([`OverlayViewport`]) that follows the main camera orientation; pointer
//! hit testing maps clicks to one of 6 faces, 12 edges or 8 corners.

use std::sync::OnceLock;

use rc3d_core::math::{Mat4, Vec3};
use rc3d_render::viewport::ViewportRect;
use rc3d_scene::node_data::{
    Coordinate3Node, DirectionalLightNode, FaceMaterialGroup, HemisphereLightNode,
    IndexedFaceSetNode, IndexedLineSetNode, MaterialNode, NodeData, SeparatorNode, Text3Node,
    TransformNode,
};
use rc3d_scene::SceneGraph;
use serde::{Deserialize, Serialize};

use crate::overlay::{OverlayViewport, OVERLAY_NAV_CUBE};

/// Default nav cube pixel size (logical pixels).
pub const NAV_CUBE_SIZE: f32 = 118.0;
/// Default nav cube margin from the viewport edge (logical pixels).
pub const NAV_CUBE_MARGIN: f32 = 10.0;
/// Default nav cube label font size (logical pixels).
pub const NAV_CUBE_LABEL_SIZE: f32 = 13.0;
/// Yaw/pitch orbit scale for dragging on the nav cube.
pub const NAV_CUBE_ORBIT_SCALE: f32 = 0.012;
/// Orthographic half-extent of the nav cube overlay world.
pub const NAV_CUBE_ORTHO_HALF: f32 = 1.55;

/// Chamfer width as a fraction of the cube half extent. Kept narrow so the
/// bevel strips read as borders instead of competing with the main faces.
const CHAMFER: f32 = 0.32;
/// Half extent of the six main faces; each face spans `FACE_SPAN`.
const FACE_HALF: f32 = 1.0 - CHAMFER;
const FACE_SPAN: f32 = FACE_HALF * 2.0;
/// Projected half extent matching `ortho_half` (see `NAV_CUBE_ORTHO_HALF`).
const HALF_FRACTION: f32 = 0.5 / NAV_CUBE_ORTHO_HALF;
const LABEL_COLOR: [f32; 4] = [0.015, 0.02, 0.03, 1.0];
/// Small bias above the face plane so labels win depth tests without floating.
const LABEL_FACE_OFFSET: f32 = 0.003;
/// Surface-locked label height in world units, proportional to the main face.
const LABEL_WORLD_HEIGHT: f32 = FACE_SPAN * 0.42;
/// Maximum painted label width in world units, kept inside the main face.
const LABEL_WORLD_MAX_WIDTH: f32 = FACE_SPAN * 0.72;

fn label_world_height(label: &str) -> f32 {
    // Conservative per-character aspect bound so multi-character labels stay
    // inside the face while single glyphs use the full target height.
    let cells = label.chars().count().max(1) as f32;
    LABEL_WORLD_HEIGHT.min(LABEL_WORLD_MAX_WIDTH / cells)
}

/// Localized face labels shown on the six main cube faces.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct NavCubeLabels {
    pub front: String,
    pub back: String,
    pub top: String,
    pub bottom: String,
    pub left: String,
    pub right: String,
}

impl Default for NavCubeLabels {
    fn default() -> Self {
        Self {
            front: "FRONT".to_string(),
            back: "BACK".to_string(),
            top: "TOP".to_string(),
            bottom: "BOTTOM".to_string(),
            left: "LEFT".to_string(),
            right: "RIGHT".to_string(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NavLabel {
    Front,
    Back,
    Top,
    Bottom,
    Right,
    Left,
}

impl NavLabel {
    pub fn name(self) -> &'static str {
        match self {
            Self::Front => "front",
            Self::Back => "back",
            Self::Top => "top",
            Self::Bottom => "bottom",
            Self::Right => "right",
            Self::Left => "left",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::Front => "nav.front",
            Self::Back => "nav.back",
            Self::Top => "nav.top",
            Self::Bottom => "nav.bottom",
            Self::Right => "nav.right",
            Self::Left => "nav.left",
        }
    }
}

impl NavCubeLabels {
    pub fn get(&self, label: NavLabel) -> &str {
        match label {
            NavLabel::Front => &self.front,
            NavLabel::Back => &self.back,
            NavLabel::Top => &self.top,
            NavLabel::Bottom => &self.bottom,
            NavLabel::Right => &self.right,
            NavLabel::Left => &self.left,
        }
    }

    pub fn set(&mut self, label: NavLabel, value: impl Into<String>) {
        let value = value.into();
        match label {
            NavLabel::Front => self.front = value,
            NavLabel::Back => self.back = value,
            NavLabel::Top => self.top = value,
            NavLabel::Bottom => self.bottom = value,
            NavLabel::Right => self.right = value,
            NavLabel::Left => self.left = value,
        }
    }
}

/// One projectile face of the nav cube (6 faces + 12 edges + 8 corners).
pub struct NavFace {
    pub verts: Vec<Vec3>,
    pub normal: Vec3,
    pub label: Option<NavLabel>,
}

fn faces() -> &'static [NavFace] {
    static FACES: OnceLock<Vec<NavFace>> = OnceLock::new();
    FACES.get_or_init(build_faces)
}

fn build_faces() -> Vec<NavFace> {
    let t = FACE_HALF;
    let mut out = Vec::with_capacity(26);

    let face_spec = [
        (2usize, 1.0f32, Some(NavLabel::Front)),
        (2, -1.0, Some(NavLabel::Back)),
        (1, 1.0, Some(NavLabel::Top)),
        (1, -1.0, Some(NavLabel::Bottom)),
        (0, 1.0, Some(NavLabel::Right)),
        (0, -1.0, Some(NavLabel::Left)),
    ];
    for &(axis, sign, label) in &face_spec {
        let (u, v) = match axis {
            0 => (1, 2),
            1 => (2, 0),
            _ => (0, 1),
        };
        let corners = [(-t, -t), (t, -t), (t, t), (-t, t)];
        let mut verts = Vec::with_capacity(4);
        for &(cu, cv) in &corners {
            let mut p = [0.0f32; 3];
            p[axis] = sign;
            p[u] = cu;
            p[v] = cv;
            verts.push(Vec3::from_array(p));
        }
        if sign < 0.0 {
            verts.reverse();
        }
        push_face(&mut out, verts, label);
    }

    for a in 0..3 {
        for b in (a + 1)..3 {
            for &sa in &[-1.0f32, 1.0] {
                for &sb in &[-1.0f32, 1.0] {
                    let k = 3 - a - b;
                    let mk = |ca: f32, cb: f32, ck: f32| {
                        let mut p = [0.0f32; 3];
                        p[a] = ca;
                        p[b] = cb;
                        p[k] = ck;
                        Vec3::from_array(p)
                    };
                    let verts = vec![
                        mk(sa, sb * t, -t),
                        mk(sa, sb * t, t),
                        mk(sa * t, sb, t),
                        mk(sa * t, sb, -t),
                    ];
                    push_face(&mut out, verts, None);
                }
            }
        }
    }

    for &sx in &[-1.0f32, 1.0] {
        for &sy in &[-1.0f32, 1.0] {
            for &sz in &[-1.0f32, 1.0] {
                let verts = vec![
                    Vec3::new(sx * t, sy * t, sz),
                    Vec3::new(sx * t, sy, sz * t),
                    Vec3::new(sx, sy * t, sz * t),
                ];
                push_face(&mut out, verts, None);
            }
        }
    }

    debug_assert_eq!(out.len(), 26);
    out
}

fn push_face(out: &mut Vec<NavFace>, verts: Vec<Vec3>, label: Option<NavLabel>) {
    if verts.len() < 3 {
        return;
    }
    let mut n = (verts[1] - verts[0]).cross(verts[2] - verts[0]);
    if n.length_squared() < 1.0e-10 {
        return;
    }
    n = n.normalize();
    let center: Vec3 = verts.iter().copied().sum::<Vec3>() / verts.len() as f32;
    // Convex cube at the origin: the centroid direction is the outward face normal.
    let outward = center.normalize_or_zero();
    if outward.length_squared() < 1.0e-10 {
        return;
    }
    let mut verts = verts;
    if n.dot(outward) < 0.0 {
        verts.reverse();
    }
    out.push(NavFace {
        verts,
        normal: outward,
        label,
    });
}

fn face_kind_color(kind: u8) -> Vec3 {
    match kind {
        0 => Vec3::new(0.82, 0.86, 0.92),
        1 => Vec3::new(0.60, 0.66, 0.76),
        _ => Vec3::new(0.46, 0.53, 0.65),
    }
}

fn face_kind(face: &NavFace) -> u8 {
    if face.label.is_some() {
        0
    } else if face.verts.len() == 3 {
        2
    } else {
        1
    }
}

fn face_material(color: Vec3, hover: bool) -> MaterialNode {
    let mut mat = MaterialNode::from_diffuse(color);
    mat.roughness = 0.55;
    mat.metallic = 0.0;
    if hover {
        mat.base_color = color * 0.35 + Vec3::new(0.20, 0.48, 0.94) * 0.65;
        mat.diffuse_color = mat.base_color;
        mat.emissive_color = Vec3::new(0.14, 0.32, 0.68);
    } else {
        mat.emissive_color = color * 0.06;
    }
    mat
}

fn face_basis(n: Vec3) -> (Vec3, Vec3) {
    let n = n.normalize_or_zero();
    let mut bit = Vec3::Y - n * n.dot(Vec3::Y);
    if bit.length_squared() < 0.04 {
        bit = -Vec3::Z - n * n.dot(-Vec3::Z);
    }
    let bit = bit.normalize_or_zero();
    let tan = bit.cross(n).normalize_or_zero();
    (tan, bit)
}

fn nav_label_from_key(key: &str) -> Option<NavLabel> {
    match key {
        "nav.front" => Some(NavLabel::Front),
        "nav.back" => Some(NavLabel::Back),
        "nav.top" => Some(NavLabel::Top),
        "nav.bottom" => Some(NavLabel::Bottom),
        "nav.left" => Some(NavLabel::Left),
        "nav.right" => Some(NavLabel::Right),
        _ => None,
    }
}

fn visit_nodes(graph: &mut SceneGraph, mut visit: impl FnMut(&mut rc3d_scene::NodeEntry)) {
    let mut stack: Vec<rc3d_core::NodeId> = graph.roots().to_vec();
    while let Some(id) = stack.pop() {
        let kids = graph
            .get(id)
            .map(|e| e.children.clone())
            .unwrap_or_default();
        if let Some(e) = graph.get_mut(id) {
            visit(e);
        }
        stack.extend(kids);
    }
}

/// Build an independent overlay world for the navigation cube.
pub fn build_overlay(labels: &NavCubeLabels) -> OverlayViewport {
    let mut graph = SceneGraph::new();
    let root = graph.add_root(NodeData::Separator(SeparatorNode));
    // Fixed studio-style key light so the three visible cube faces keep
    // distinct shading instead of all matching the camera headlight.
    graph.add_child(
        root,
        NodeData::DirectionalLight(DirectionalLightNode {
            direction: Vec3::new(-0.40, -0.58, -0.72).normalize(),
            color: Vec3::ONE,
            intensity: 1.10,
            light_group: None,
        }),
    );
    graph.add_child(
        root,
        NodeData::HemisphereLight(HemisphereLightNode {
            sky_color: Vec3::new(0.92, 0.94, 0.98),
            ground_color: Vec3::new(0.42, 0.44, 0.48),
            intensity: 0.46,
            direction: Vec3::Y,
        }),
    );

    let mut points = Vec::new();
    let mut coord_index = Vec::new();
    let mut tri_slots = Vec::new();
    let mut materials = Vec::with_capacity(26);
    for (slot, face) in faces().iter().enumerate() {
        let base = points.len() as i32;
        points.extend_from_slice(&face.verts);
        let n = face.verts.len();
        for i in 0..n {
            coord_index.push(base + i as i32);
        }
        coord_index.push(-1);
        let kind = face_kind(face);
        materials.push(face_material(face_kind_color(kind), false));
        let tri_count = n.saturating_sub(2);
        for _ in 0..tri_count {
            tri_slots.push(slot as u32);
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

    // Crisp facet borders like FreeCAD's nav cube: every polygon boundary is
    // emitted as an explicit line-set so facets stay readable on any background.
    let mut edge_points = Vec::new();
    let mut edge_index = Vec::new();
    for face in faces() {
        let n = face.verts.len();
        for i in 0..n {
            let a = face.verts[i];
            let b = face.verts[(i + 1) % n];
            let base = edge_points.len() as i32;
            edge_points.push(a * 1.003);
            edge_points.push(b * 1.003);
            edge_index.push(base);
            edge_index.push(base + 1);
        }
    }
    graph.add_child(
        root,
        NodeData::Coordinate3(Coordinate3Node::from_points(edge_points)),
    );
    graph.add_child(
        root,
        NodeData::IndexedLineSet(IndexedLineSetNode {
            coord_index: edge_index,
            line_width: 1.0,
            color: [0.14, 0.17, 0.23, 0.92],
        }),
    );

    for face in faces() {
        let Some(label) = face.label else {
            continue;
        };
        let center: Vec3 = face.verts.iter().copied().sum::<Vec3>() / face.verts.len() as f32;
        let (tan, bit) = face_basis(face.normal);
        let rotation = Mat4::from_cols(
            tan.extend(0.0),
            bit.extend(0.0),
            face.normal.extend(0.0),
            Vec3::ZERO.extend(1.0),
        );
        let isol = graph.add_child(root, NodeData::Separator(SeparatorNode));
        let tf = graph.add_child(
            isol,
            NodeData::Transform(TransformNode::from_trs(
                center + face.normal * LABEL_FACE_OFFSET,
                rotation,
                Vec3::ONE,
            )),
        );
        let text = labels.get(label);
        let text_id = graph.add_child(
            tf,
            NodeData::Text3(Text3Node {
                string: text.to_string(),
                position: Vec3::ZERO,
                size: NAV_CUBE_LABEL_SIZE,
                color: LABEL_COLOR,
                plane_aligned: true,
                world_height: label_world_height(text),
            }),
        );
        if let Some(e) = graph.get_mut(text_id) {
            e.name = Some(label.key().to_string());
        }
    }

    let mut ov = OverlayViewport::new(OVERLAY_NAV_CUBE, graph);
    // Keep the key light fixed in the overlay world (see studio light above).
    ov.light_id = None;
    ov.follow_main_camera = true;
    ov.orthographic = true;
    ov.ortho_half = NAV_CUBE_ORTHO_HALF;
    ov.eye_distance = 4.0;
    ov
}

/// Scale the six face labels for the current display DPI/window pixel size.
pub fn set_label_size(ov: &mut OverlayViewport, size_px: f32) {
    let size = size_px.clamp(8.0, 64.0);
    visit_nodes(&mut ov.world.graph, |entry| {
        if entry.name.as_deref().and_then(nav_label_from_key).is_none() {
            return;
        }
        if let NodeData::Text3(text) = &mut entry.data {
            text.size = size;
        }
    });
}

/// Update overlay labels and hover highlight materials before GPU render.
pub fn sync_overlay(ov: &mut OverlayViewport, labels: &NavCubeLabels, hover_slot: Option<u32>) {
    visit_nodes(&mut ov.world.graph, |entry| match &mut entry.data {
        NodeData::IndexedFaceSet(ifs) => {
            for (i, mat) in ifs.materials.iter_mut().enumerate() {
                let kind = if i < 6 {
                    0
                } else if i < 18 {
                    1
                } else {
                    2
                };
                *mat = face_material(face_kind_color(kind), hover_slot == Some(i as u32));
            }
        }
        NodeData::Text3(text) => {
            if let Some(label) = entry
                .name
                .as_deref()
                .and_then(nav_label_from_key)
            {
                let value = labels.get(label);
                text.string = value.to_string();
                text.world_height = label_world_height(value);
                text.color = LABEL_COLOR;
            }
        }
        _ => {}
    });
}

fn view_matrix(from: Vec3, up: Vec3) -> Mat4 {
    let eye = from.normalize_or_zero();
    if eye.length_squared() < 1.0e-8 {
        return Mat4::look_at_rh(Vec3::Z, Vec3::ZERO, Vec3::Y);
    }
    let mut up = up.normalize_or_zero();
    if up.length_squared() < 1.0e-8 || eye.dot(up).abs() > 0.999 {
        up = if eye.y.abs() > 0.5 { -Vec3::Z } else { Vec3::Y };
    }
    Mat4::look_at_rh(eye, Vec3::ZERO, up)
}

fn project(v: Vec3, view: Mat4, origin: (f32, f32), half: f32) -> ((f32, f32), f32) {
    let p = view.transform_point3(v);
    ((origin.0 + p.x * half, origin.1 - p.y * half), p.z)
}

fn point_in_poly(p: (f32, f32), verts: &[(f32, f32)]) -> bool {
    if verts.len() < 3 {
        return false;
    }
    let mut sign = 0i32;
    for i in 0..verts.len() {
        let a = verts[i];
        let b = verts[(i + 1) % verts.len()];
        let z = (b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0);
        let s = if z > 1.0e-4 {
            1
        } else if z < -1.0e-4 {
            -1
        } else {
            0
        };
        if s == 0 {
            continue;
        }
        if sign == 0 {
            sign = s;
        } else if s != sign {
            return false;
        }
    }
    true
}

/// Result of hitting a nav cube region with the pointer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavCubeHit {
    /// 0..6 faces, 6..18 edges, 18..26 corners.
    pub slot: u32,
    /// World direction from target toward eye for the clicked region.
    pub direction: Vec3,
    /// True for the six main labeled faces.
    pub is_face: bool,
}

/// Hit test the nav cube overlay rect with a window-pixel cursor position.
///
/// `from` is the main camera direction from target to eye and `up` the camera
/// up vector. Returns the nearest visible face/edge/corner under the cursor.
pub fn hit_test(
    rect: ViewportRect,
    cursor: (f32, f32),
    from: Vec3,
    up: Vec3,
) -> Option<NavCubeHit> {
    if rect.width == 0 || rect.height == 0 {
        return None;
    }
    let inside = cursor.0 >= rect.x as f32
        && cursor.0 <= (rect.x + rect.width) as f32
        && cursor.1 >= rect.y as f32
        && cursor.1 <= (rect.y + rect.height) as f32;
    if !inside {
        return None;
    }
    let from_dir = from.normalize_or_zero();
    if from_dir.length_squared() < 1.0e-8 {
        return None;
    }
    let view = view_matrix(from_dir, up);
    let origin = (
        rect.x as f32 + rect.width as f32 * 0.5,
        rect.y as f32 + rect.height as f32 * 0.5,
    );
    let half = rect.width.min(rect.height) as f32 * HALF_FRACTION;

    struct Drawn {
        pts: Vec<(f32, f32)>,
        depth: f32,
        dir: Vec3,
        slot: u32,
        is_face: bool,
    }

    let mut drawn = Vec::with_capacity(26);
    for (slot, face) in faces().iter().enumerate() {
        if face.normal.dot(from_dir) <= 0.04 {
            continue;
        }
        let mut pts = Vec::with_capacity(face.verts.len());
        let mut depth = 0.0f32;
        for &v in &face.verts {
            let (p, z) = project(v, view, origin, half);
            pts.push(p);
            depth += z;
        }
        depth /= face.verts.len() as f32;
        drawn.push(Drawn {
            pts,
            depth,
            dir: face.normal,
            slot: slot as u32,
            is_face: face.label.is_some(),
        });
    }
    drawn.sort_by(|a, b| {
        a.depth
            .partial_cmp(&b.depth)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for f in drawn.iter().rev() {
        if point_in_poly(cursor, &f.pts) {
            return Some(NavCubeHit {
                slot: f.slot,
                direction: f.dir,
                is_face: f.is_face,
            });
        }
    }
    None
}

//! Scene queries, measurement annotations and section-widget helpers.

use std::collections::HashSet;

use rc3d_actions::Ray;
use rc3d_core::aabb::Aabb;
use rc3d_core::math::{Mat4, Vec3};
use rc3d_core::NodeId;
use rc3d_render::LineVertex;
use rc3d_scene::node_data::*;
use rc3d_scene::{GetBoundingBoxAction, SceneGraph};

use crate::i18n::{t, tf, Locale};
use crate::viewer::{ClipAxis, ViewerState};

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TreeEntry {
    pub node: NodeId,
    pub label: String,
    pub depth: usize,
    pub hidden: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct TreeSkeletonEntry {
    pub node: NodeId,
    pub label: String,
    pub depth: usize,
}

fn is_geometry_leaf(data: &NodeData) -> bool {
    matches!(
        data,
        NodeData::IndexedFaceSet(_)
            | NodeData::Cube(_)
            | NodeData::Sphere(_)
            | NodeData::Cone(_)
            | NodeData::Cylinder(_)
            | NodeData::Torus(_)
            | NodeData::Triangle(_)
            | NodeData::BatchedMesh(_)
    )
}

fn is_excluded_tree_data(data: &NodeData) -> bool {
    matches!(
        data,
        NodeData::AnnotationSet(_)
            | NodeData::PerspectiveCamera(_)
            | NodeData::OrthographicCamera(_)
            | NodeData::DirectionalLight(_)
            | NodeData::PointLight(_)
            | NodeData::SpotLight(_)
            | NodeData::HemisphereLight(_)
            | NodeData::LightProbe(_)
            | NodeData::Material(_)
            | NodeData::Coordinate3(_)
            | NodeData::Normal(_)
            | NodeData::TextureCoordinate2(_)
            | NodeData::Texture2Transform(_)
            | NodeData::ShapeHints(_)
            | NodeData::SectionPlane(_)
            | NodeData::Markup(_)
            | NodeData::Measurement(_)
            | NodeData::EventCallback(_)
    )
}

fn subtree_has_geometry(graph: &SceneGraph, node: NodeId, skip: &[NodeId]) -> bool {
    if skip.contains(&node) {
        return false;
    }
    let Some(entry) = graph.get(node) else {
        return false;
    };
    if is_geometry_leaf(&entry.data) {
        return true;
    }
    if is_excluded_tree_data(&entry.data) {
        return false;
    }
    entry
        .children
        .iter()
        .any(|&child| subtree_has_geometry(graph, child, skip))
}

fn walk_tree_skeleton(
    graph: &SceneGraph,
    node: NodeId,
    depth: usize,
    skip: &[NodeId],
    locale: Locale,
    unnamed: &mut usize,
    out: &mut Vec<TreeSkeletonEntry>,
) {
    if skip.contains(&node) {
        return;
    }
    let Some(entry) = graph.get(node) else {
        return;
    };
    if is_excluded_tree_data(&entry.data) {
        return;
    }
    if is_geometry_leaf(&entry.data) {
        *unnamed += 1;
        let index = *unnamed;
        let label = entry.name.clone().unwrap_or_else(|| {
            if index == 1 {
                t(locale, "tree.mesh").to_string()
            } else {
                let value = index.to_string();
                tf(locale, "tree.mesh_n", &[("n", &value)])
            }
        });
        out.push(TreeSkeletonEntry { node, label, depth });
        return;
    }
    if !subtree_has_geometry(graph, node, skip) {
        return;
    }
    if matches!(entry.data, NodeData::ExplodedView(_)) {
        for &child in &entry.children {
            walk_tree_skeleton(graph, child, depth, skip, locale, unnamed, out);
        }
        return;
    }
    let child_depth = if let Some(name) = entry.name.clone() {
        out.push(TreeSkeletonEntry { node, label: name, depth });
        depth + 1
    } else {
        depth
    };
    for &child in &entry.children {
        walk_tree_skeleton(graph, child, child_depth, skip, locale, unnamed, out);
    }
}

pub(crate) fn build_tree_skeleton(
    graph: &SceneGraph,
    anim_root: NodeId,
    skip: &[NodeId],
    locale: Locale,
) -> Vec<TreeSkeletonEntry> {
    let mut out = Vec::new();
    let mut unnamed = 0usize;
    if let Some(children) = graph.children(anim_root) {
        for &child in children {
            walk_tree_skeleton(graph, child, 0, skip, locale, &mut unnamed, &mut out);
        }
    }
    out
}

pub(crate) fn node_effectively_hidden(
    graph: &SceneGraph,
    node: NodeId,
    hidden: &HashSet<NodeId>,
) -> bool {
    let mut current = Some(node);
    while let Some(id) = current {
        if hidden.contains(&id) {
            return true;
        }
        current = graph.parent(id);
    }
    false
}

pub(crate) fn selection_label(
    graph: &SceneGraph,
    selected_ids: &[NodeId],
    locale: Locale,
) -> String {
    let mut names: Vec<String> = selected_ids
        .iter()
        .map(|id| {
            graph
                .get(*id)
                .and_then(|entry| entry.name.clone())
                .unwrap_or_else(|| format!("{:?}", id))
        })
        .collect();
    names.sort();
    if names.is_empty() {
        return t(locale, "selection.none").to_string();
    }
    let joined = names.join(", ");
    if joined.chars().count() > 22 {
        format!("{}...", joined.chars().take(19).collect::<String>())
    } else {
        joined
    }
}

#[derive(Default)]
struct PartStats {
    triangles: usize,
    vertices: usize,
    area: f64,
    volume: f64,
    aabb: Option<Aabb>,
}

fn union_point(aabb: &mut Option<Aabb>, p: Vec3) {
    *aabb = Some(match aabb.take() {
        Some(existing) => existing.union(&Aabb::from_point(p)),
        None => Aabb::from_point(p),
    });
}

fn add_triangle(a: Vec3, b: Vec3, c: Vec3, stats: &mut PartStats) {
    let cross = (b - a).cross(c - a);
    stats.area += 0.5 * cross.length() as f64;
    stats.volume += a.dot(b.cross(c)) as f64 / 6.0;
    stats.triangles += 1;
    union_point(&mut stats.aabb, a);
    union_point(&mut stats.aabb, b);
    union_point(&mut stats.aabb, c);
}

fn for_each_polygon_triangle(coord_index: &[i32], mut emit: impl FnMut(u32, u32, u32)) {
    let mut first: Option<u32> = None;
    let mut prev: Option<u32> = None;
    for &raw in coord_index {
        if raw < 0 {
            first = None;
            prev = None;
            continue;
        }
        let v = raw as u32;
        match (first, prev) {
            (None, _) => {
                first = Some(v);
                prev = None;
            }
            (Some(_), None) => {
                prev = Some(v);
            }
            (Some(f), Some(p)) => {
                emit(f, p, v);
                prev = Some(v);
            }
        }
    }
}

fn scope_coordinate_points<'a>(
    graph: &'a SceneGraph,
    scopes: &[Option<NodeId>],
) -> Option<&'a [Vec3]> {
    let coord_id = (*scopes.last()?)?;
    match graph.get(coord_id).map(|entry| &entry.data) {
        Some(NodeData::Coordinate3(coord)) => Some(&coord.point),
        _ => None,
    }
}

fn accumulate_ifs(
    graph: &SceneGraph,
    ifs: &IndexedFaceSetNode,
    scopes: &[Option<NodeId>],
    model: Mat4,
    stats: &mut PartStats,
) {
    if let Some(spec) = &ifs.geometry_spec {
        if spec.indices.len() < 3 {
            return;
        }
        let world: Vec<Vec3> = spec
            .vertices
            .iter()
            .map(|v| model.transform_point3(Vec3::from_array(v.position)))
            .collect();
        stats.vertices += world.len();
        for tri in spec.indices.chunks_exact(3) {
            let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if a < world.len() && b < world.len() && c < world.len() {
                add_triangle(world[a], world[b], world[c], stats);
            }
        }
        return;
    }
    let Some(points) = scope_coordinate_points(graph, scopes) else {
        return;
    };
    if points.is_empty() || ifs.coord_index.len() < 3 {
        return;
    }
    let world: Vec<Vec3> = points
        .iter()
        .map(|p| model.transform_point3(*p))
        .collect();
    stats.vertices += world.len();
    for_each_polygon_triangle(&ifs.coord_index, |a, b, c| {
        let (a, b, c) = (a as usize, b as usize, c as usize);
        if a < world.len() && b < world.len() && c < world.len() {
            add_triangle(world[a], world[b], world[c], stats);
        }
    });
}

fn walk_part_stats(
    graph: &SceneGraph,
    node: NodeId,
    parent_model: Mat4,
    scopes: &mut Vec<Option<NodeId>>,
    stats: &mut PartStats,
) {
    let Some(entry) = graph.get(node) else {
        return;
    };
    let local = entry.data.local_matrix().unwrap_or(Mat4::IDENTITY);
    let model = parent_model * local;
    let is_separator = matches!(entry.data, NodeData::Separator(_));
    if is_separator {
        scopes.push(None);
    }
    match &entry.data {
        NodeData::Coordinate3(_) => {
            if let Some(top) = scopes.last_mut() {
                *top = Some(node);
            }
        }
        NodeData::IndexedFaceSet(ifs) => {
            accumulate_ifs(graph, ifs, scopes, model, stats);
        }
        _ => {}
    }
    for &child in &entry.children {
        walk_part_stats(graph, child, model, scopes, stats);
    }
    if is_separator {
        scopes.pop();
    }
}

fn compute_part_stats(graph: &SceneGraph, node: NodeId) -> PartStats {
    let mut stats = PartStats::default();
    let mut scopes: Vec<Option<NodeId>> = vec![None];
    walk_part_stats(graph, node, Mat4::IDENTITY, &mut scopes, &mut stats);
    stats
}

fn fallback_aabb(graph: &SceneGraph, node: NodeId) -> Option<Aabb> {
    let mut action = GetBoundingBoxAction::new();
    action.apply(graph, node);
    let b = action.bounding_box;
    if b.min.x.is_finite() && b.max.x.is_finite() && b.min.x <= b.max.x {
        Some(b)
    } else {
        None
    }
}

pub(crate) fn subtree_world_aabb(graph: &SceneGraph, node: NodeId) -> Option<Aabb> {
    let stats = compute_part_stats(graph, node);
    stats.aabb.or_else(|| fallback_aabb(graph, node))
}

pub(crate) fn selection_stats_lines(
    graph: &SceneGraph,
    node: NodeId,
    locale: Locale,
) -> Vec<String> {
    let stats = compute_part_stats(graph, node);
    let aabb = stats.aabb.or_else(|| fallback_aabb(graph, node));
    let bbox_label = t(locale, "stat.bbox");
    let bbox_line = match aabb {
        Some(b) => {
            let s = b.size();
            format!("{}: {:.2} x {:.2} x {:.2}", bbox_label, s.x, s.y, s.z)
        }
        None => format!("{}: -", bbox_label),
    };
    let tris = stats.triangles.to_string();
    let verts = stats.vertices.to_string();
    let counts_line = tf(
        locale,
        "stat.counts",
        &[("tris", &tris), ("verts", &verts)],
    );
    let area_line = if stats.triangles > 0 && stats.area.is_finite() {
        let area = format!("{:.2}", stats.area);
        let vol = format!("{:.2}", stats.volume.abs());
        tf(locale, "stat.area_vol", &[("area", &area), ("vol", &vol)])
    } else {
        format!(
            "{}: - | {}: -",
            t(locale, "stat.area"),
            t(locale, "stat.vol")
        )
    };
    vec![bbox_line, counts_line, area_line]
}

pub(crate) use crate::viewer_measure::{
    bbox_result_text, build_bbox_annotation, build_measure_annotation, measure_prompt,
    measure_result_text,
};

pub(crate) fn update_clip_node(
    graph: &mut SceneGraph,
    node: NodeId,
    bounds: Option<&Aabb>,
    enabled: bool,
    axis: ClipAxis,
    offset: f32,
    flip: bool,
    cap: bool,
    hatch: bool,
) {
    let (plane, spacing) = if let Some(bounds) = bounds {
        let normal = axis.normal();
        let (min_a, max_a) = axis.extent(bounds);
        let t = offset.clamp(0.0, 1.0);
        let c = min_a + (max_a - min_a) * t;
        // Keep the half-space behind the plane (negative axis side) by default
        // so the cut face opens toward a camera on the positive axis side.
        let plane = if flip {
            [normal.x, normal.y, normal.z, -c]
        } else {
            [-normal.x, -normal.y, -normal.z, c]
        };
        let diag = bounds.size().length().max(1.0e-3);
        (plane, (diag * 0.015).max(1.0e-3))
    } else {
        ([0.0, 1.0, 0.0, 0.0], 0.12)
    };
    if let Some(entry) = graph.get_mut(node) {
        if let NodeData::SectionPlane(sp) = &mut entry.data {
            sp.plane = plane;
            sp.enabled = enabled;
            sp.cap_enabled = cap;
            sp.hatch_enabled = hatch;
            sp.cap_color = [0.82, 0.36, 0.28, 1.0];
            sp.hatch_color = [0.14, 0.06, 0.05, 1.0];
            sp.hatch_spacing = spacing;
            // ISO 128 / GB/T 4457.5: single family of parallel hatching lines
            // at 45 degrees on section caps; cross hatch is reserved for
            // adjacent components in assembly drawings.
            sp.hatch_angle_deg = 45.0;
            sp.hatch_width = 0.20;
            sp.hatch_cross = false;
        }
    }
    rc3d_render::dirty_flags::mark_node_dirty(
        graph,
        node,
        rc3d_scene::node_entry::dirty_flags::TRANSFORM,
    );
}

pub(crate) struct SectionWidget {
    pub center: Vec3,
    pub normal: Vec3,
    pub axis: Vec3,
    pub u: Vec3,
    pub v: Vec3,
    pub half_u: f32,
    pub half_v: f32,
}

pub(crate) fn section_widget(
    axis: ClipAxis,
    offset: f32,
    flip: bool,
    bounds: &Aabb,
) -> Option<SectionWidget> {
    let axis_dir = axis.normal();
    let (min_a, max_a) = axis.extent(bounds);
    let c = min_a + (max_a - min_a) * offset.clamp(0.0, 1.0);
    let normal = if flip { axis_dir } else { -axis_dir };
    let scene_center = bounds.center();
    let center = scene_center - axis_dir * (axis_dir.dot(scene_center) - c);
    let perp = if normal.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    let u = normal.cross(perp).normalize();
    let v = normal.cross(u).normalize();
    // Size the plane from the model's projected half-extents so it always
    // covers the full cross-section, with a 15% margin around the model.
    let mut max_u = 0.0f32;
    let mut max_v = 0.0f32;
    for i in 0..8 {
        let corner = Vec3::new(
            if i & 1 == 0 { bounds.min.x } else { bounds.max.x },
            if i & 2 == 0 { bounds.min.y } else { bounds.max.y },
            if i & 4 == 0 { bounds.min.z } else { bounds.max.z },
        );
        let d = corner - center;
        max_u = max_u.max(d.dot(u).abs());
        max_v = max_v.max(d.dot(v).abs());
    }
    let extent = bounds.size().length().max(1.0e-4);
    let margin = 1.15;
    let min_half = extent * 0.05;
    let half_u = (max_u * margin).max(min_half);
    let half_v = (max_v * margin).max(min_half);
    Some(SectionWidget {
        center,
        normal,
        axis: axis_dir,
        u,
        v,
        half_u,
        half_v,
    })
}

fn section_widget_corners(widget: &SectionWidget) -> [Vec3; 4] {
    let hu = widget.u * widget.half_u;
    let hv = widget.v * widget.half_v;
    [
        widget.center + hu + hv,
        widget.center + hu - hv,
        widget.center - hu - hv,
        widget.center - hu + hv,
    ]
}

pub(crate) fn section_widget_lines(widget: &SectionWidget) -> Vec<LineVertex> {
    let corners = section_widget_corners(widget);
    let mut lines = Vec::with_capacity(8);
    for i in 0..4 {
        let next = (i + 1) % 4;
        lines.push(LineVertex {
            position: corners[i].to_array(),
        });
        lines.push(LineVertex {
            position: corners[next].to_array(),
        });
    }
    lines
}

/// Two triangles covering the section plane quad for the translucent fill.
pub(crate) fn section_widget_triangles(widget: &SectionWidget) -> Vec<LineVertex> {
    let c = section_widget_corners(widget);
    let order = [0usize, 1, 2, 0, 2, 3];
    order
        .iter()
        .map(|&i| LineVertex {
            position: c[i].to_array(),
        })
        .collect()
}

fn ray_hit_quad(
    ray: &Ray,
    origin: Vec3,
    normal: Vec3,
    u: Vec3,
    v: Vec3,
    half_u: f32,
    half_v: f32,
) -> Option<f32> {
    let denom = ray.direction.dot(normal);
    if denom.abs() < 1e-6 {
        return None;
    }
    let t = (origin - ray.origin).dot(normal) / denom;
    if t <= 0.0 {
        return None;
    }
    let p = ray.origin + ray.direction * t;
    let d = p - origin;
    if d.dot(u).abs() <= half_u && d.dot(v).abs() <= half_v {
        Some(t)
    } else {
        None
    }
}

fn closest_point_on_axis(ray: &Ray, origin: Vec3, axis: Vec3) -> Vec3 {
    let d1 = ray.direction;
    let d2 = axis;
    let r = ray.origin - origin;
    let a = d1.dot(d1);
    let b = d1.dot(d2);
    let c = d2.dot(d2);
    let d = d1.dot(r);
    let e = d2.dot(r);
    let denom = a * c - b * b;
    let t2 = if denom.abs() < 1e-10 {
        0.0
    } else {
        (a * e - b * d) / denom
    };
    origin + d2 * t2
}

pub(crate) fn hit_section_widget(ray: &Ray, state: &ViewerState, bounds: &Aabb) -> Option<f32> {
    if !state.clip_enabled {
        return None;
    }
    let w = section_widget(state.clip_axis, state.clip_offset, state.clip_flip, bounds)?;
    ray_hit_quad(ray, w.center, w.normal, w.u, w.v, w.half_u, w.half_v)
}

pub(crate) fn drag_section_offset(
    ray: &Ray,
    state: &ViewerState,
    bounds: &Aabb,
) -> Option<f32> {
    let w = section_widget(state.clip_axis, state.clip_offset, state.clip_flip, bounds)?;
    let pt = closest_point_on_axis(ray, w.center, w.axis);
    let c = w.axis.dot(pt);
    let (min_a, max_a) = state.clip_axis.extent(bounds);
    let span = (max_a - min_a).max(1.0e-6);
    Some(((c - min_a) / span).clamp(0.0, 1.0))
}

pub(crate) fn is_geometry_node(data: &NodeData) -> bool {
    matches!(
        data,
        NodeData::Coordinate3(_)
            | NodeData::IndexedFaceSet(_)
            | NodeData::Cube(_)
            | NodeData::Sphere(_)
            | NodeData::Cone(_)
            | NodeData::Cylinder(_)
            | NodeData::Torus(_)
            | NodeData::Triangle(_)
            | NodeData::BatchedMesh(_)
    )
}

pub(crate) fn collect_geometry_leaves(
    graph: &SceneGraph,
    node: NodeId,
    skip: &[NodeId],
    out: &mut Vec<NodeId>,
) {
    if skip.contains(&node) {
        return;
    }
    let Some(entry) = graph.get(node) else {
        return;
    };
    match &entry.data {
        NodeData::IndexedFaceSet(_)
        | NodeData::Cube(_)
        | NodeData::Sphere(_)
        | NodeData::Cone(_)
        | NodeData::Cylinder(_)
        | NodeData::Torus(_)
        | NodeData::Triangle(_)
        | NodeData::BatchedMesh(_) => {
            out.push(node);
            return;
        }
        data if is_geometry_node(data) => return,
        _ => {}
    }
    for &child in &entry.children {
        collect_geometry_leaves(graph, child, skip, out);
    }
}

pub(crate) fn leaf_kept_by_selection(
    graph: &SceneGraph,
    leaf: NodeId,
    selected: &[NodeId],
) -> bool {
    let mut cur = Some(leaf);
    while let Some(node) = cur {
        if selected.contains(&node) {
            return true;
        }
        cur = graph.parent(node);
    }
    false
}

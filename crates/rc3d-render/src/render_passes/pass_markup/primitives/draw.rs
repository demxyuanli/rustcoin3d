use crate::vertex::MarkupVertex;
use crate::world_label::{
    angle_dimension_label_basis, extent_label_basis, leader_label_basis,
    linear_dimension_label_basis, normalize3, resolve_label_height_world, WorldLabelCommand,
};
use glyphon::{Attrs, Buffer, FontSystem, Metrics, Shaping};
use rc3d_scene::annotation::{
    angle_dimension_label_point, angle_dimension_lines, angle_degrees,
    diameter_dimension_points, distance_3d, linear_dimension_points, radial_dimension_points,
    resolve_angle_label, resolve_diameter_label, resolve_length_label, resolve_radius_label,
    AnnotationLabelMode, AnnotationStyle,
};
use rc3d_scene::node_data::{GdtMaterialCondition, GdtSymbol};

use crate::render_passes::pass_markup::projection::leader_label_local_3d;

/// Per-frame context for world label height (screen-pixel floor).
pub(super) struct LabelCtx<'a> {
    pub(super) model: glam::Mat4,
    pub(super) scene_vp: glam::Mat4,
    pub(super) screen_w: f32,
    pub(super) screen_h: f32,
    pub(super) depth_reversed_z: bool,
    pub(super) _marker: std::marker::PhantomData<&'a ()>,
}

pub(super) fn offset_point_along(dir: [f32; 3], from: [f32; 3], distance: f32) -> [f32; 3] {
    let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt().max(1e-6);
    let s = distance / len;
    [
        from[0] + dir[0] * s,
        from[1] + dir[1] * s,
        from[2] + dir[2] * s,
    ]
}

pub(super) fn tangent_xyz(from: [f32; 3], to: [f32; 3]) -> [f32; 3] {
    [to[0] - from[0], to[1] - from[1], to[2] - from[2]]
}

pub(super) fn push_line_ndc(out: &mut Vec<MarkupVertex>, a: [f32; 3], b: [f32; 3], color: [f32; 4]) {
    out.push(MarkupVertex { position: a, color });
    out.push(MarkupVertex { position: b, color });
}

pub(super) fn push_segment_3d(
    out: &mut Vec<MarkupVertex>,
    proj: &impl Fn(&[f32; 3]) -> Option<[f32; 3]>,
    a: [f32; 3],
    b: [f32; 3],
    color: [f32; 4],
) -> bool {
    let (Some(sa), Some(sb)) = (proj(&a), proj(&b)) else {
        return false;
    };
    push_line_ndc(out, sa, sb, color);
    true
}

pub(super) fn project_points_3d(
    proj: &impl Fn(&[f32; 3]) -> Option<[f32; 3]>,
    points: &[[f32; 3]],
) -> Option<Vec<[f32; 3]>> {
    let mut ndc = Vec::with_capacity(points.len());
    for p in points {
        ndc.push(proj(p)?);
    }
    Some(ndc)
}

pub(super) fn push_circle_3d(
    out: &mut Vec<MarkupVertex>,
    proj: &impl Fn(&[f32; 3]) -> Option<[f32; 3]>,
    center: [f32; 3],
    radius: f32,
    color: [f32; 4],
    segments: u32,
) {
    let n = segments.max(8);
    let mut prev = proj(&[center[0] + radius, center[1], center[2]]);
    for i in 1..=n {
        let a = (i as f32 / n as f32) * std::f32::consts::TAU;
        let p = [
            center[0] + radius * a.cos(),
            center[1] + radius * a.sin(),
            center[2],
        ];
        let curr = proj(&p);
        if let (Some(pa), Some(pb)) = (prev, curr) {
            push_line_ndc(out, pa, pb, color);
        }
        prev = curr;
    }
}

/// Screen-stable world height of a label, used to keep dimension text clear
/// of the dimension line it annotates.
fn label_height_world(
    ctx: &LabelCtx<'_>,
    style: &AnnotationStyle,
    extension_len: f32,
    at: [f32; 3],
    bitangent: [f32; 3],
) -> f32 {
    resolve_label_height_world(
        extension_len,
        style.label_height_factor,
        style.font_size,
        at,
        bitangent,
        ctx.model,
        ctx.scene_vp,
        ctx.screen_w,
        ctx.screen_h,
        ctx.depth_reversed_z,
    )
}

pub(super) fn push_world_label(
    labels: &mut Vec<WorldLabelCommand>,
    ctx: &LabelCtx<'_>,
    style: &AnnotationStyle,
    extension_len: f32,
    text: String,
    at: [f32; 3],
    tangent: [f32; 3],
    bitangent: [f32; 3],
    color: [f32; 4],
) {
    if text.is_empty() {
        return;
    }
    let tangent = normalize3(tangent, [1.0, 0.0, 0.0]);
    let bitangent = normalize3(bitangent, [0.0, 1.0, 0.0]);
    let height_world = resolve_label_height_world(
        extension_len,
        style.label_height_factor,
        style.font_size,
        at,
        bitangent,
        ctx.model,
        ctx.scene_vp,
        ctx.screen_w,
        ctx.screen_h,
        ctx.depth_reversed_z,
    );
    labels.push(WorldLabelCommand {
        string: text,
        model_matrix: ctx.model,
        at,
        tangent,
        bitangent,
        height_world,
        screen_height_px: style.font_size,
        surface_locked: false,
        color,
        font_name: String::new(),
        font_style: rc3d_scene::node_data::FontStyle::Sans,
    });
}

/// Measure text width in world-space units given font size in screen pixels.
/// Returns (world_width, world_height) or None if measurement fails.
pub(super) fn measure_text_world(
    text: &str,
    font_size: f32,
    font_system: &mut FontSystem,
    label_attrs: &Attrs<'_>,
    at: [f32; 3],
    up_axis: [f32; 3],
    model: glam::Mat4,
    scene_vp: glam::Mat4,
    screen_w: f32,
    screen_h: f32,
    depth_reversed_z: bool,
    extension_len: f32,
    label_height_factor: f32,
) -> Option<(f32, f32)> {
    let mut buffer = Buffer::new(font_system, Metrics::new(font_size, 1.0));
    buffer.set_text(text, label_attrs, Shaping::Advanced, None);
    buffer.shape_until_scroll(font_system, false);

    let max_line_w = buffer
        .layout_runs()
        .map(|run| run.line_w)
        .fold(0.0f32, |a, b| if a > b { a } else { b });

    if max_line_w <= 0.0 {
        return None;
    }

    let world_h = resolve_label_height_world(
        extension_len,
        label_height_factor,
        font_size,
        at,
        up_axis,
        model,
        scene_vp,
        screen_w,
        screen_h,
        depth_reversed_z,
    );
    let world_w = world_h * (max_line_w / font_size);

    Some((world_w, world_h))
}

pub(super) fn draw_linear_dimension(
    out: &mut Vec<MarkupVertex>,
    labels: &mut Vec<WorldLabelCommand>,
    proj: &impl Fn(&[f32; 3]) -> Option<[f32; 3]>,
    ctx: &LabelCtx<'_>,
    start: [f32; 3],
    end: [f32; 3],
    offset_dir: [f32; 3],
    extension_len: f32,
    arrow_size: f32,
    label: &str,
    label_mode: &AnnotationLabelMode,
    color: [f32; 4],
    style: &AnnotationStyle,
) {
    let points = linear_dimension_points(start, end, offset_dir, extension_len, arrow_size);
    let Some(v) = project_points_3d(proj, &points) else {
        return;
    };
    if v.len() < 12 {
        return;
    }
    let ndc: [[f32; 3]; 12] = std::array::from_fn(|i| v[i]);

    push_line_ndc(out, ndc[4], ndc[5], color);
    push_line_ndc(out, ndc[0], ndc[2], color);
    push_line_ndc(out, ndc[1], ndc[3], color);
    push_line_ndc(out, ndc[4], ndc[6], color);
    push_line_ndc(out, ndc[4], ndc[7], color);
    push_line_ndc(out, ndc[6], ndc[10], color);
    push_line_ndc(out, ndc[7], ndc[10], color);
    push_line_ndc(out, ndc[5], ndc[8], color);
    push_line_ndc(out, ndc[5], ndc[9], color);
    push_line_ndc(out, ndc[8], ndc[11], color);
    push_line_ndc(out, ndc[9], ndc[11], color);

    let dist = distance_3d(start, end);
    let text = resolve_length_label(label, label_mode, dist, style);
    let mid_3d = [
        (points[4][0] + points[5][0]) * 0.5,
        (points[4][1] + points[5][1]) * 0.5,
        (points[4][2] + points[5][2]) * 0.5,
    ];
    let tangent = tangent_xyz(points[4], points[5]);
    let (_, bitangent) = linear_dimension_label_basis(start, end, offset_dir);
    let text_h = label_height_world(ctx, style, extension_len, mid_3d, bitangent);
    let label_at = offset_point_along(offset_dir, mid_3d, text_h * 0.68);
    push_world_label(
        labels,
        ctx,
        style,
        extension_len,
        text,
        label_at,
        tangent,
        bitangent,
        color,
    );
}

pub(super) fn draw_angle_dimension(
    out: &mut Vec<MarkupVertex>,
    labels: &mut Vec<WorldLabelCommand>,
    proj: &impl Fn(&[f32; 3]) -> Option<[f32; 3]>,
    ctx: &LabelCtx<'_>,
    center: [f32; 3],
    arm1: [f32; 3],
    arm2: [f32; 3],
    radius: f32,
    label: &str,
    label_mode: &AnnotationLabelMode,
    color: [f32; 4],
    style: &AnnotationStyle,
) {
    for (a, b) in angle_dimension_lines(center, arm1, arm2, radius, style.arc_segments) {
        push_segment_3d(out, proj, a, b, color);
    }
    let deg = angle_degrees(center, arm1, arm2);
    let text = resolve_angle_label(label, label_mode, deg, style);
    let label_pt = angle_dimension_label_point(center, arm1, arm2, radius);
    let (tangent, bitangent) = angle_dimension_label_basis(center, arm1, arm2);
    push_world_label(
        labels,
        ctx,
        style,
        style.extension_len,
        text,
        label_pt,
        tangent,
        bitangent,
        color,
    );
}

pub(super) fn draw_radial_dimension(
    out: &mut Vec<MarkupVertex>,
    labels: &mut Vec<WorldLabelCommand>,
    proj: &impl Fn(&[f32; 3]) -> Option<[f32; 3]>,
    ctx: &LabelCtx<'_>,
    center: [f32; 3],
    perimeter: [f32; 3],
    arrow_size: f32,
    label: &str,
    label_mode: &AnnotationLabelMode,
    color: [f32; 4],
    style: &AnnotationStyle,
) {
    let pts = radial_dimension_points(center, perimeter, arrow_size);
    let Some(scr) = project_points_3d(proj, &pts) else {
        return;
    };
    if scr.len() < 6 {
        return;
    }
    push_line_ndc(out, scr[0], scr[1], color);
    push_line_ndc(out, scr[2], scr[3], color);
    push_line_ndc(out, scr[4], scr[5], color);

    let r = distance_3d(center, perimeter);
    let text = resolve_radius_label(label, label_mode, r, style);
    let mid = [
        (center[0] + perimeter[0]) * 0.5,
        (center[1] + perimeter[1]) * 0.5,
        (center[2] + perimeter[2]) * 0.5,
    ];
    let (tangent, bitangent) = extent_label_basis(center, perimeter);
    let text_h = label_height_world(ctx, style, style.extension_len, mid, bitangent);
    let label_at = offset_point_along(bitangent, mid, text_h * 0.68);
    push_world_label(
        labels,
        ctx,
        style,
        style.extension_len,
        text,
        label_at,
        tangent,
        bitangent,
        color,
    );
}

pub(super) fn draw_diameter_dimension(
    out: &mut Vec<MarkupVertex>,
    labels: &mut Vec<WorldLabelCommand>,
    proj: &impl Fn(&[f32; 3]) -> Option<[f32; 3]>,
    ctx: &LabelCtx<'_>,
    center: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    arrow_size: f32,
    label: &str,
    label_mode: &AnnotationLabelMode,
    color: [f32; 4],
    style: &AnnotationStyle,
) {
    let pts = diameter_dimension_points(center, p1, p2, arrow_size);
    let Some(scr) = project_points_3d(proj, &pts) else {
        return;
    };
    if scr.len() < 10 {
        return;
    }
    push_line_ndc(out, scr[0], scr[1], color);
    push_line_ndc(out, scr[2], scr[3], color);
    push_line_ndc(out, scr[4], scr[5], color);
    push_line_ndc(out, scr[6], scr[7], color);
    push_line_ndc(out, scr[8], scr[9], color);

    let d = distance_3d(p1, p2);
    let text = resolve_diameter_label(label, label_mode, d, style);
    let mid = [(p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5, (p1[2] + p2[2]) * 0.5];
    let (tangent, bitangent) = extent_label_basis(p1, p2);
    let text_h = label_height_world(ctx, style, style.extension_len, mid, bitangent);
    let label_at = offset_point_along(bitangent, mid, text_h * 0.68);
    push_world_label(
        labels,
        ctx,
        style,
        style.extension_len,
        text,
        label_at,
        tangent,
        bitangent,
        color,
    );
}

pub(super) fn draw_leader(
    out: &mut Vec<MarkupVertex>,
    labels: &mut Vec<WorldLabelCommand>,
    proj: &impl Fn(&[f32; 3]) -> Option<[f32; 3]>,
    ctx: &LabelCtx<'_>,
    anchor: [f32; 3],
    label_offset: [f32; 2],
    leader_offset_scale: f32,
    text: &str,
    color: [f32; 4],
    style: &AnnotationStyle,
    callout_radius: Option<f32>,
    arc_segments: u32,
) {
    let label_3d = leader_label_local_3d(anchor, label_offset, leader_offset_scale);
    let Some(ap) = proj(&anchor) else {
        return;
    };
    let Some(label_ndc) = proj(&label_3d) else {
        return;
    };
    push_line_ndc(out, ap, label_ndc, color);
    let dot_r = 0.03;
    push_circle_3d(out, proj, anchor, dot_r, color, 8);
    if let Some(r) = callout_radius {
        let world_r = r * leader_offset_scale;
        push_circle_3d(out, proj, label_3d, world_r, color, arc_segments);
    }
    if !text.is_empty() {
        let leader_tangent = tangent_xyz(anchor, label_3d);
        let (tangent, bitangent) = leader_label_basis(leader_tangent);
        push_world_label(
            labels,
            ctx,
            style,
            style.extension_len,
            text.to_string(),
            label_3d,
            tangent,
            bitangent,
            color,
        );
    }
}

pub(super) fn gdt_symbol_text(sym: GdtSymbol) -> &'static str {
    match sym {
        GdtSymbol::Straightness => "\u{2014}",
        GdtSymbol::Flatness => "\u{230F}",
        GdtSymbol::Circularity => "\u{25CB}",
        GdtSymbol::Cylindricity => "\u{232D}",
        GdtSymbol::ProfileOfLine => "\u{2312}",
        GdtSymbol::ProfileOfSurface => "\u{2313}",
        GdtSymbol::Angularity => "\u{2220}",
        GdtSymbol::Perpendicularity => "\u{22A5}",
        GdtSymbol::Parallelism => "\u{2225}",
        GdtSymbol::Position => "\u{2316}",
        GdtSymbol::Concentricity => "\u{25CE}",
        GdtSymbol::Symmetry => "\u{232F}",
        GdtSymbol::CircularRunout => "R",
        GdtSymbol::TotalRunout => "TR",
    }
}

pub(super) fn gdt_mc_text(mc: GdtMaterialCondition) -> &'static str {
    match mc {
        GdtMaterialCondition::MaximumMaterial => "\u{24C2}",
        GdtMaterialCondition::LeastMaterial => "\u{24C1}",
        GdtMaterialCondition::RegardlessOfFeature => "\u{24C8}",
    }
}

/// Draw a wireframe rectangle with a vertical compartment divider for FCF / datum area.
pub(super) fn draw_fcf_frame(
    out: &mut Vec<MarkupVertex>,
    proj: &impl Fn(&[f32; 3]) -> Option<[f32; 3]>,
    center: [f32; 3],
    half_w: f32,
    half_h: f32,
    color: [f32; 4],
) {
    let corners = [
        [center[0] - half_w, center[1] - half_h, center[2]], // BL
        [center[0] + half_w, center[1] - half_h, center[2]], // BR
        [center[0] + half_w, center[1] + half_h, center[2]], // TR
        [center[0] - half_w, center[1] + half_h, center[2]], // TL
    ];
    for i in 0..4 {
        let j = (i + 1) % 4;
        push_segment_3d(out, proj, corners[i], corners[j], color);
    }
    // Vertical divider between symbol and tolerance compartments
    let div_start = [
        center[0] - half_w * 0.3,
        center[1] - half_h,
        center[2],
    ];
    let div_end = [
        center[0] - half_w * 0.3,
        center[1] + half_h,
        center[2],
    ];
    push_segment_3d(out, proj, div_start, div_end, color);
}

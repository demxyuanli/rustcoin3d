//! Configurable reference grid and origin trihedron (OCCT/Mayo grid parity).
//!
//! The grid lives in a privileged work plane (XY / XZ / YZ), supports
//! rectangular and circular layouts, line or point draw modes, independent
//! origin/step/size/rotation and base/tenth colors.

use crate::vertex::LineVertex;
use glam::{Mat4, Vec3, Vec4};
use rc3d_core::aabb::Aabb;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum GridPlane {
    #[default]
    Xz,
    Xy,
    Yz,
}

impl GridPlane {
    pub const ALL: [GridPlane; 3] = [GridPlane::Xz, GridPlane::Xy, GridPlane::Yz];

    pub fn label(self) -> &'static str {
        match self {
            GridPlane::Xz => "XZ",
            GridPlane::Xy => "XY",
            GridPlane::Yz => "YZ",
        }
    }

    /// In-plane basis (u, v) and their axis colors (X red, Y green, Z blue).
    pub fn basis(self) -> (Vec3, Vec3, [f32; 4], [f32; 4]) {
        const RED: [f32; 4] = [0.9, 0.2, 0.2, 0.85];
        const GREEN: [f32; 4] = [0.22, 0.72, 0.28, 0.85];
        const BLUE: [f32; 4] = [0.2, 0.32, 0.92, 0.85];
        match self {
            GridPlane::Xz => (Vec3::X, Vec3::Z, RED, BLUE),
            GridPlane::Xy => (Vec3::X, Vec3::Y, RED, GREEN),
            GridPlane::Yz => (Vec3::Y, Vec3::Z, GREEN, BLUE),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum GridKind {
    #[default]
    Rectangular,
    Circular,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum GridDrawMode {
    #[default]
    Lines,
    Points,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GridSettings {
    pub kind: GridKind,
    pub plane: GridPlane,
    pub draw_mode: GridDrawMode,
    // Rectangular grid (Mayo/OCCT RectangularGridValues + GraphicValues).
    pub rect_origin: [f32; 2],
    pub rect_step: [f32; 2],
    pub rect_size: [f32; 2],
    pub rect_rotation_deg: f32,
    /// Every Nth line uses `color_base` (OCCT "base" vs "tenth" lines).
    pub major_every: u32,
    // Circular grid (Mayo/OCCT CircularGridValues + GraphicValues).
    pub circular_origin: [f32; 2],
    pub circular_radius: f32,
    pub circular_radius_step: f32,
    pub circular_divisions: u32,
    pub circular_rotation_deg: f32,
    pub color_base: [f32; 4],
    pub color_tenth: [f32; 4],
    /// Optional override for the first in-plane axis color.
    pub axis_u_color: Option<[f32; 4]>,
    /// Optional override for the second in-plane axis color.
    pub axis_v_color: Option<[f32; 4]>,
    /// Fit rectangular grid origin/extent/step to the loaded scene bounds.
    pub auto_fit: bool,
    /// Expand the rectangular grid to cover the visible work-plane footprint.
    pub fill_viewport: bool,
}

impl Default for GridSettings {
    fn default() -> Self {
        Self {
            kind: GridKind::Rectangular,
            plane: GridPlane::Xz,
            draw_mode: GridDrawMode::Lines,
            rect_origin: [0.0, 0.0],
            rect_step: [0.1, 0.1],
            rect_size: [40.0, 40.0],
            rect_rotation_deg: 0.0,
            major_every: 10,
            circular_origin: [0.0, 0.0],
            circular_radius: 50.0,
            circular_radius_step: 1.0,
            circular_divisions: 12,
            circular_rotation_deg: 0.0,
            color_base: [0.42, 0.42, 0.42, 0.6],
            color_tenth: [0.26, 0.26, 0.26, 0.30],
            axis_u_color: None,
            axis_v_color: None,
            auto_fit: false,
            fill_viewport: false,
        }
    }
}

fn finite_bounds(bounds: &Aabb) -> bool {
    let (min, max) = (bounds.min, bounds.max);
    min.is_finite()
        && max.is_finite()
        && min.x <= max.x
        && min.y <= max.y
        && min.z <= max.z
}

fn bounds_reach(bounds: &Aabb) -> f32 {
    let (min, max) = (bounds.min, bounds.max);
    min.x
        .abs()
        .max(max.x.abs())
        .max(min.y.abs())
        .max(max.y.abs())
        .max(min.z.abs())
        .max(max.z.abs())
}

fn nice_grid_step(raw: f32) -> f32 {
    if !raw.is_finite() || raw <= 0.0 {
        return 0.1;
    }
    let exp = raw.log10().floor();
    let base = 10f32.powf(exp);
    let frac = raw / base;
    let mult = if frac < 1.5 {
        1.0
    } else if frac < 3.5 {
        2.0
    } else if frac < 7.5 {
        5.0
    } else {
        10.0
    };
    mult * base
}

/// Resolve grid settings for rendering. With `auto_fit` and valid scene
/// bounds, a rectangular grid is centered on the bounds' in-plane projection
/// and sized/stepped so it stays visible around the model at any CAD scale.
pub fn effective_grid_settings(base: &GridSettings, bounds: Option<&Aabb>) -> GridSettings {
    let mut out = base.clone();
    if !base.auto_fit || base.kind != GridKind::Rectangular {
        return out;
    }
    let Some(bounds) = bounds.filter(|b| finite_bounds(b)) else {
        return out;
    };
    let (u, v, _, _) = base.plane.basis();
    let (min, max) = (bounds.min, bounds.max);
    let mut u_min = f32::MAX;
    let mut u_max = f32::MIN;
    let mut v_min = f32::MAX;
    let mut v_max = f32::MIN;
    for ix in 0..2 {
        let x = if ix == 0 { min.x } else { max.x };
        for iy in 0..2 {
            let y = if iy == 0 { min.y } else { max.y };
            for iz in 0..2 {
                let z = if iz == 0 { min.z } else { max.z };
                let p = Vec3::new(x, y, z);
                let pu = p.dot(u);
                let pv = p.dot(v);
                u_min = u_min.min(pu);
                u_max = u_max.max(pu);
                v_min = v_min.min(pv);
                v_max = v_max.max(pv);
            }
        }
    }
    let span_u = (u_max - u_min).max(1.0e-4);
    let span_v = (v_max - v_min).max(1.0e-4);
    let major = span_u.max(span_v);
    out.rect_origin = [(u_min + u_max) * 0.5, (v_min + v_max) * 0.5];
    out.rect_size = [
        (span_u * 1.2).max(major * 0.25),
        (span_v * 1.2).max(major * 0.25),
    ];
    let step = nice_grid_step(major * 1.2 / 20.0);
    out.rect_step = [step, step];
    out.rect_rotation_deg = 0.0;
    out
}

const FILL_VIEWPORT_MARGIN: f32 = 1.2;
const FILL_VIEWPORT_MAX_HALF_LINES: f32 = 512.0;
const FILL_VIEWPORT_SAMPLES: [f32; 5] = [-1.0, -0.5, 0.0, 0.5, 1.0];

/// Intersect the view frustum with the work plane and return the in-plane
/// bounding box `[min_u, min_v], [max_u, max_v]` of the visible footprint.
fn view_plane_footprint(
    plane: GridPlane,
    vp: Mat4,
    depth_reversed_z: bool,
) -> Option<([f32; 2], [f32; 2])> {
    if !vp.is_finite() {
        return None;
    }
    let inv = vp.inverse();
    if !inv.is_finite() {
        return None;
    }
    let (u, v, _, _) = plane.basis();
    let normal = u.cross(v).normalize_or_zero();
    if normal.length_squared() < 0.5 {
        return None;
    }
    let (near_z, far_z) = if depth_reversed_z { (1.0, 0.0) } else { (0.0, 1.0) };
    let unproject = |nx: f32, ny: f32, nz: f32| -> Option<Vec3> {
        let world = inv * Vec4::new(nx, ny, nz, 1.0);
        if !world.is_finite() || world.w.abs() < 1.0e-7 {
            return None;
        }
        let point = world.truncate() / world.w;
        point.is_finite().then_some(point)
    };
    let mut min_u = f32::INFINITY;
    let mut min_v = f32::INFINITY;
    let mut max_u = f32::NEG_INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut found = false;
    for &ny in &FILL_VIEWPORT_SAMPLES {
        for &nx in &FILL_VIEWPORT_SAMPLES {
            let Some(near) = unproject(nx, ny, near_z) else {
                continue;
            };
            let Some(far) = unproject(nx, ny, far_z) else {
                continue;
            };
            let dir = far - near;
            let denom = normal.dot(dir);
            if denom.abs() < 1.0e-7 {
                continue;
            }
            // The plane footprint is independent of the camera near/far range:
            // reference overlays clamp clip-space depth in the shader, so rays
            // are extended past the fitted clip planes to cover the viewport.
            let t = -normal.dot(near) / denom;
            let hit = near + dir * t;
            if !hit.is_finite() {
                continue;
            }
            let clip = vp * hit.extend(1.0);
            if !clip.is_finite() || clip.w <= 1.0e-6 {
                continue;
            }
            let pu = hit.dot(u);
            let pv = hit.dot(v);
            if !pu.is_finite() || !pv.is_finite() {
                continue;
            }
            min_u = min_u.min(pu);
            max_u = max_u.max(pu);
            min_v = min_v.min(pv);
            max_v = max_v.max(pv);
            found = true;
        }
    }
    found.then_some(([min_u, min_v], [max_u, max_v]))
}

/// Resolve grid settings for the current view. When `fill_viewport` is set,
/// the rectangular grid expands to cover the visible work-plane footprint and
/// coarsens its step in decades if the requested line count exceeds budget.
pub fn effective_grid_settings_for_view(
    base: &GridSettings,
    bounds: Option<&Aabb>,
    vp: Mat4,
    depth_reversed_z: bool,
) -> GridSettings {
    let mut out = effective_grid_settings(base, bounds);
    if !out.fill_viewport || out.kind != GridKind::Rectangular {
        return out;
    }
    let Some((mut min_uv, mut max_uv)) =
        view_plane_footprint(out.plane, vp, depth_reversed_z)
    else {
        return out;
    };
    let existing_min = [
        out.rect_origin[0] - out.rect_size[0] * 0.5,
        out.rect_origin[1] - out.rect_size[1] * 0.5,
    ];
    let existing_max = [
        out.rect_origin[0] + out.rect_size[0] * 0.5,
        out.rect_origin[1] + out.rect_size[1] * 0.5,
    ];
    for axis in 0..2 {
        min_uv[axis] = min_uv[axis].min(existing_min[axis]);
        max_uv[axis] = max_uv[axis].max(existing_max[axis]);
    }
    let span_u = (max_uv[0] - min_uv[0]).max(1.0e-4);
    let span_v = (max_uv[1] - min_uv[1]).max(1.0e-4);
    let center_u = (min_uv[0] + max_uv[0]) * 0.5;
    let center_v = (min_uv[1] + max_uv[1]) * 0.5;
    let size_u = span_u * FILL_VIEWPORT_MARGIN;
    let size_v = span_v * FILL_VIEWPORT_MARGIN;
    let half_extent = size_u.max(size_v) * 0.5;
    let mut step = out
        .rect_step[0]
        .abs()
        .max(out.rect_step[1].abs())
        .max(1.0e-4);
    while half_extent / step > FILL_VIEWPORT_MAX_HALF_LINES {
        step *= 10.0;
    }
    out.rect_origin = [center_u, center_v];
    out.rect_step = [step, step];
    out.rect_size = [size_u, size_v];
    out.rect_rotation_deg = 0.0;
    out
}

/// Resolve the world-space origin trihedron axis length. With `auto_fit` the
/// trihedron grows with the loaded scene bounds but never shrinks below the
/// configured base size.
pub fn effective_origin_trihedron_size(
    base: f32,
    auto_fit: bool,
    bounds: Option<&Aabb>,
) -> f32 {
    let base = base.max(1.0e-3);
    if !auto_fit {
        return base;
    }
    let Some(bounds) = bounds.filter(|b| finite_bounds(b)) else {
        return base;
    };
    let reach = bounds_reach(bounds);
    base.max((reach * 0.12).max(1.0e-3))
}

pub struct GridGeometry {
    pub base: Vec<LineVertex>,
    pub tenth: Vec<LineVertex>,
    pub axis_u: Vec<LineVertex>,
    pub axis_v: Vec<LineVertex>,
    pub axis_u_color: [f32; 4],
    pub axis_v_color: [f32; 4],
}

const MAX_SEGMENTS_PER_GROUP: usize = 32768;
const POINT_CROSS_BUDGET: usize = 60_000;

fn to_world(u: Vec3, v: Vec3, a: f32, b: f32) -> [f32; 3] {
    let p = u * a + v * b;
    [p.x, p.y, p.z]
}

fn push_point_segment(out: &mut Vec<LineVertex>, u: Vec3, v: Vec3, a0: f32, b0: f32, a1: f32, b1: f32) {
    if out.len() + 2 > MAX_SEGMENTS_PER_GROUP * 2 {
        return;
    }
    out.push(LineVertex { position: to_world(u, v, a0, b0) });
    out.push(LineVertex { position: to_world(u, v, a1, b1) });
}

fn is_major(index: i32, major_every: u32) -> bool {
    major_every > 0 && index.rem_euclid(major_every as i32) == 0
}

/// Build the grid line/point geometry in world space for the current settings.
pub fn build_grid_lines(s: &GridSettings) -> GridGeometry {
    let (u, v, default_u_color, default_v_color) = s.plane.basis();
    let axis_u_color = s.axis_u_color.unwrap_or(default_u_color);
    let axis_v_color = s.axis_v_color.unwrap_or(default_v_color);
    let mut base = Vec::new();
    let mut tenth = Vec::new();
    let mut axis_u = Vec::new();
    let mut axis_v = Vec::new();

    match s.kind {
        GridKind::Rectangular => {
            let sx = s.rect_step[0].abs().max(1e-4);
            let sy = s.rect_step[1].abs().max(1e-4);
            let size_x = s.rect_size[0].abs().max(0.0);
            let size_y = s.rect_size[1].abs().max(0.0);
            let nx = ((size_x * 0.5) / sx).round().clamp(1.0, 4096.0) as i32;
            let ny = ((size_y * 0.5) / sy).round().clamp(1.0, 4096.0) as i32;
            let ox = s.rect_origin[0];
            let oy = s.rect_origin[1];
            let rot = s.rect_rotation_deg.to_radians();
            let (cr, sr) = (rot.cos(), rot.sin());

            let world = |a: f32, b: f32| -> [f32; 3] {
                let la = a * cr - b * sr;
                let lb = a * sr + b * cr;
                to_world(u, v, ox + la, oy + lb)
            };
            let seg = |out: &mut Vec<LineVertex>, a0: f32, b0: f32, a1: f32, b1: f32| {
                if out.len() + 2 > MAX_SEGMENTS_PER_GROUP * 2 {
                    return;
                }
                out.push(LineVertex { position: world(a0, b0) });
                out.push(LineVertex { position: world(a1, b1) });
            };

            match s.draw_mode {
                GridDrawMode::Lines => {
                    let b0 = -(ny as f32) * sy;
                    let b1 = ny as f32 * sy;
                    for i in -nx..=nx {
                        let a = i as f32 * sx;
                        let out = if is_major(i, s.major_every) { &mut base } else { &mut tenth };
                        seg(out, a, b0, a, b1);
                    }
                    let a0 = -(nx as f32) * sx;
                    let a1 = nx as f32 * sx;
                    for j in -ny..=ny {
                        let b = j as f32 * sy;
                        let out = if is_major(j, s.major_every) { &mut base } else { &mut tenth };
                        seg(out, a0, b, a1, b);
                    }
                }
                GridDrawMode::Points => {
                    let mut stride = 1i32;
                    while stride < 256 && u64::from(((2 * nx) / stride + 1) as u32)
                        * u64::from(((2 * ny) / stride + 1) as u32)
                        > POINT_CROSS_BUDGET as u64
                    {
                        stride += 1;
                    }
                    let half = (sx.min(sy) * 0.12).max(1e-5);
                    for i in (-nx..=nx).step_by(stride as usize) {
                        for j in (-ny..=ny).step_by(stride as usize) {
                            let a = i as f32 * sx;
                            let b = j as f32 * sy;
                            let out = if is_major(i, s.major_every) && is_major(j, s.major_every) {
                                &mut base
                            } else {
                                &mut tenth
                            };
                            seg(out, a - half, b, a + half, b);
                            seg(out, a, b - half, a, b + half);
                        }
                    }
                }
            }

            // World axes lying in the work plane through the origin.
            let extent = (nx as f32 * sx).max(1.0);
            axis_u.push(LineVertex { position: to_world(u, v, -extent, 0.0) });
            axis_u.push(LineVertex { position: to_world(u, v, extent, 0.0) });
            let extent_v = (ny as f32 * sy).max(1.0);
            axis_v.push(LineVertex { position: to_world(u, v, 0.0, -extent_v) });
            axis_v.push(LineVertex { position: to_world(u, v, 0.0, extent_v) });
        }
        GridKind::Circular => {
            let ox = s.circular_origin[0];
            let oy = s.circular_origin[1];
            let radius = s.circular_radius.abs().max(1e-4);
            let step = s.circular_radius_step.abs().max(1e-4);
            let rings = (radius / step).round().clamp(1.0, 512.0) as i32;
            let divisions = s.circular_divisions.clamp(2, 720) as usize;
            let rot = s.circular_rotation_deg.to_radians();
            let ring_segments = divisions.max(32) * 2;

            match s.draw_mode {
                GridDrawMode::Lines => {
                    for r in 1..=rings {
                        let rr = r as f32 * step;
                        let out = if is_major(r, s.major_every) { &mut base } else { &mut tenth };
                        for k in 0..ring_segments {
                            let a0 = k as f32 / ring_segments as f32 * std::f32::consts::TAU + rot;
                            let a1 = (k + 1) as f32 / ring_segments as f32 * std::f32::consts::TAU + rot;
                            push_point_segment(
                                out, u, v,
                                ox + rr * a0.cos(), oy + rr * a0.sin(),
                                ox + rr * a1.cos(), oy + rr * a1.sin(),
                            );
                        }
                    }
                    for k in 0..divisions {
                        let ang = k as f32 / divisions as f32 * std::f32::consts::TAU + rot;
                        push_point_segment(
                            &mut tenth, u, v,
                            ox, oy,
                            ox + radius * ang.cos(), oy + radius * ang.sin(),
                        );
                    }
                }
                GridDrawMode::Points => {
                    let mut ring_stride = 1i32;
                    while ring_stride < 64
                        && rings as u64 * divisions as u64 / ring_stride as u64
                            > POINT_CROSS_BUDGET as u64
                    {
                        ring_stride += 1;
                    }
                    let half_base = (step * 0.15).max(1e-5);
                    for r in (1..=rings).step_by(ring_stride as usize) {
                        let rr = r as f32 * step;
                        let out = if is_major(r, s.major_every) { &mut base } else { &mut tenth };
                        for k in 0..divisions {
                            let ang = k as f32 / divisions as f32 * std::f32::consts::TAU + rot;
                            let (ca, sa) = (ang.cos(), ang.sin());
                            let half = half_base.min(
                                (std::f32::consts::TAU * rr / divisions as f32 * 0.25).max(1e-5),
                            );
                            let pa = ox + rr * ca;
                            let pb = oy + rr * sa;
                            // Radial cross arm.
                            push_point_segment(
                                out, u, v,
                                pa - ca * half, pb - sa * half,
                                pa + ca * half, pb + sa * half,
                            );
                            // Tangential cross arm.
                            push_point_segment(
                                out, u, v,
                                pa + sa * half, pb - ca * half,
                                pa - sa * half, pb + ca * half,
                            );
                        }
                    }
                }
            }

            axis_u.push(LineVertex { position: to_world(u, v, ox - radius, oy) });
            axis_u.push(LineVertex { position: to_world(u, v, ox + radius, oy) });
            axis_v.push(LineVertex { position: to_world(u, v, ox, oy - radius) });
            axis_v.push(LineVertex { position: to_world(u, v, ox, oy + radius) });
        }
    }

    GridGeometry {
        base,
        tenth,
        axis_u,
        axis_v,
        axis_u_color,
        axis_v_color,
    }
}

/// Three colored world-origin axes (X red, Y green, Z blue).
pub fn origin_trihedron_lines(size: f32) -> [(Vec<LineVertex>, [f32; 4]); 3] {
    origin_trihedron_lines_with(
        size,
        &[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )
}

/// Three colored origin axes along caller-provided directions (CAD axis mapping).
pub fn origin_trihedron_lines_with(
    size: f32,
    axes: &[[f32; 3]; 3],
) -> [(Vec<LineVertex>, [f32; 4]); 3] {
    let s = size.abs().max(1e-4);
    let colors = [
        [0.92, 0.22, 0.20, 1.0],
        [0.24, 0.76, 0.30, 1.0],
        [0.24, 0.38, 0.95, 1.0],
    ];
    let mut out: [(Vec<LineVertex>, [f32; 4]); 3] =
        std::array::from_fn(|_| (Vec::new(), [0.0; 4]));
    for (index, axis) in axes.iter().enumerate() {
        let len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        let (x, y, z) = if len > 1e-8 {
            (axis[0] / len, axis[1] / len, axis[2] / len)
        } else {
            (0.0, 0.0, 0.0)
        };
        out[index] = (
            vec![
                LineVertex { position: [0.0, 0.0, 0.0] },
                LineVertex {
                    position: [x * s, y * s, z * s],
                },
            ],
            colors[index],
        );
    }
    out
}

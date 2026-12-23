//! Configurable reference grid and origin trihedron (OCCT/Mayo grid parity).
//!
//! The grid lives in a privileged work plane (XY / XZ / YZ), supports
//! rectangular and circular layouts, line or point draw modes, independent
//! origin/step/size/rotation and base/tenth colors.

use crate::vertex::LineVertex;
use glam::Vec3;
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
        }
    }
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
    let (u, v, axis_u_color, axis_v_color) = s.plane.basis();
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
    let s = size.abs().max(1e-4);
    [
        (
            vec![
                LineVertex { position: [0.0, 0.0, 0.0] },
                LineVertex { position: [s, 0.0, 0.0] },
            ],
            [0.92, 0.22, 0.20, 1.0],
        ),
        (
            vec![
                LineVertex { position: [0.0, 0.0, 0.0] },
                LineVertex { position: [0.0, s, 0.0] },
            ],
            [0.24, 0.76, 0.30, 1.0],
        ),
        (
            vec![
                LineVertex { position: [0.0, 0.0, 0.0] },
                LineVertex { position: [0.0, 0.0, s] },
            ],
            [0.24, 0.38, 0.95, 1.0],
        ),
    ]
}

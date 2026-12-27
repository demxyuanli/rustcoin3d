//! Datum / reference plane overlays (XY, XZ, YZ principal planes).
//!
//! Reference planes are rendered as translucent colored quads with crisp
//! borders in world space, depth-tested against the CAD model without writing
//! depth. They visually frame the modeling datum planes used by sketches and
//! features.

use crate::vertex::LineVertex;
use glam::Vec3;
use rc3d_core::aabb::Aabb;
use serde::{Deserialize, Serialize};

/// Principal reference plane in render coordinates (Y-up).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferencePlane {
    /// Render XY plane (normal +Z): CAD XZ datum plane (green / CAD Y normal).
    Xy,
    /// Render XZ plane (normal +Y): CAD XY datum plane (blue / CAD Z normal).
    Xz,
    /// Render YZ plane (normal +X): CAD YZ datum plane (red / CAD X normal).
    Yz,
}

impl ReferencePlane {
    pub const ALL: [ReferencePlane; 3] = [ReferencePlane::Xy, ReferencePlane::Xz, ReferencePlane::Yz];

    pub fn label(self) -> &'static str {
        match self {
            ReferencePlane::Xy => "XY",
            ReferencePlane::Xz => "XZ",
            ReferencePlane::Yz => "YZ",
        }
    }

    /// In-plane orthonormal basis (u, v).
    pub fn basis(self) -> (Vec3, Vec3) {
        match self {
            ReferencePlane::Xy => (Vec3::X, Vec3::Y),
            ReferencePlane::Xz => (Vec3::X, Vec3::Z),
            ReferencePlane::Yz => (Vec3::Y, Vec3::Z),
        }
    }

    /// Plane color: render XZ (CAD XY) is blue, render XY (CAD XZ) is green,
    /// render YZ is red.
    pub fn color(self) -> [f32; 3] {
        match self {
            ReferencePlane::Xy => [0.26, 0.78, 0.36],
            ReferencePlane::Xz => [0.30, 0.46, 0.96],
            ReferencePlane::Yz => [0.94, 0.28, 0.26],
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ReferencePlanesSettings {
    pub enabled: bool,
    pub show_xy: bool,
    pub show_xz: bool,
    pub show_yz: bool,
    /// Half extent of each datum plane in world units.
    pub half_extent: f32,
    /// Fill opacity in 0..=1.
    pub fill_opacity: f32,
    /// Fit datum plane extent to the loaded scene bounds.
    pub auto_fit: bool,
}

impl Default for ReferencePlanesSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            show_xy: true,
            show_xz: true,
            show_yz: true,
            half_extent: 50.0,
            fill_opacity: 0.10,
            auto_fit: false,
        }
    }
}

/// Resolve datum-plane settings for rendering. With `auto_fit` and valid
/// scene bounds, the planes are enlarged around the world origin so they
/// still span the loaded model at any CAD scale.
pub fn effective_reference_planes(
    base: &ReferencePlanesSettings,
    bounds: Option<&Aabb>,
) -> ReferencePlanesSettings {
    let mut out = base.clone();
    if !base.auto_fit {
        return out;
    }
    let Some(bounds) = bounds else { return out; };
    let (min, max) = (bounds.min, bounds.max);
    if !min.is_finite()
        || !max.is_finite()
        || min.x > max.x
        || min.y > max.y
        || min.z > max.z
    {
        return out;
    }
    let reach = min
        .x
        .abs()
        .max(max.x.abs())
        .max(min.y.abs())
        .max(max.y.abs())
        .max(min.z.abs())
        .max(max.z.abs());
    out.half_extent = (reach * 1.15).clamp(1.0e-3, 1.0e5);
    out
}

impl ReferencePlanesSettings {
    pub fn shows(&self, plane: ReferencePlane) -> bool {
        match plane {
            ReferencePlane::Xy => self.show_xy,
            ReferencePlane::Xz => self.show_xz,
            ReferencePlane::Yz => self.show_yz,
        }
    }
}

/// GPU-ready triangle fill + border line batch for one datum plane.
pub struct ReferencePlaneMesh {
    pub fill: Vec<LineVertex>,
    pub border: Vec<LineVertex>,
    pub fill_color: [f32; 4],
    pub border_color: [f32; 4],
}

pub fn build_reference_planes(settings: &ReferencePlanesSettings) -> Vec<ReferencePlaneMesh> {
    if !settings.enabled {
        return Vec::new();
    }
    let half = settings.half_extent.abs().clamp(1.0e-3, 1.0e5);
    let fill_opacity = settings.fill_opacity.clamp(0.0, 1.0);
    let border_alpha = (0.25 + fill_opacity * 2.0).clamp(0.25, 0.9);
    let mut out = Vec::new();
    for plane in ReferencePlane::ALL {
        if !settings.shows(plane) {
            continue;
        }
        let (u, v) = plane.basis();
        let corner = |a: f32, b: f32| -> [f32; 3] {
            let p = u * a + v * b;
            [p.x, p.y, p.z]
        };
        let c0 = corner(-half, -half);
        let c1 = corner(half, -half);
        let c2 = corner(half, half);
        let c3 = corner(-half, half);
        let fill = if fill_opacity > 0.0 {
            vec![
                LineVertex { position: c0 },
                LineVertex { position: c1 },
                LineVertex { position: c2 },
                LineVertex { position: c0 },
                LineVertex { position: c2 },
                LineVertex { position: c3 },
            ]
        } else {
            Vec::new()
        };
        let border = vec![
            LineVertex { position: c0 },
            LineVertex { position: c1 },
            LineVertex { position: c1 },
            LineVertex { position: c2 },
            LineVertex { position: c2 },
            LineVertex { position: c3 },
            LineVertex { position: c3 },
            LineVertex { position: c0 },
        ];
        let [r, g, b] = plane.color();
        out.push(ReferencePlaneMesh {
            fill,
            border,
            fill_color: [r, g, b, fill_opacity],
            border_color: [r, g, b, border_alpha],
        });
    }
    out
}

//! Exact NURBS surface adapter producing the unified geometry data spec.
//!
//! Mirrors the B-Rep fidelity loop without requiring a full topology graph:
//! - analytic normals from surface derivatives
//! - screen-space adaptive tessellation driven by a data-only request
//! - boundary feature/wireframe edges evaluated from exact boundary curves
//!
//! The output is a [`GeometrySpec`] data document; no renderer type or trait is
//! referenced here.

use rc3d_core::fidelity::GeometryFidelity;
use rc3d_core::geometry_spec::{
    EdgeSetKind, GeometryBounds, GeometrySpec, GeometrySpecRequest, GeometryVertex, RefinementMode,
};
use rc3d_core::math::Vec3;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use crate::surface::{BoundaryEdge, NurbsRenderSurface, TessQuality};

/// Geometry-side adapter for a single NURBS surface patch.
#[derive(Clone, Debug)]
pub struct NurbsGeometrySpecBuilder {
    surface: NurbsRenderSurface,
    identity: u64,
}

impl NurbsGeometrySpecBuilder {
    pub fn new(surface: NurbsRenderSurface) -> Self {
        let mut h = DefaultHasher::new();
        surface.u_degree.hash(&mut h);
        surface.v_degree.hash(&mut h);
        for row in &surface.control_points {
            row.len().hash(&mut h);
            for cp in row {
                for c in cp {
                    c.to_bits().hash(&mut h);
                }
            }
        }
        for k in &surface.u_knots {
            k.to_bits().hash(&mut h);
        }
        for k in &surface.v_knots {
            k.to_bits().hash(&mut h);
        }
        Self {
            surface,
            identity: h.finish(),
        }
    }

    pub fn surface(&self) -> &NurbsRenderSurface {
        &self.surface
    }

    /// Stable content identity of the source surface.
    pub fn source_id(&self) -> u64 {
        self.identity
    }

    /// Evaluate the four exact boundary curves into segment pairs.
    fn boundary_edge_segments(&self, request: &GeometrySpecRequest) -> Vec<[f32; 3]> {
        let mut segments = Vec::new();
        for edge in [
            BoundaryEdge::UMin,
            BoundaryEdge::UMax,
            BoundaryEdge::VMin,
            BoundaryEdge::VMax,
        ] {
            let curve = self.surface.boundary_curve(edge);
            let mid = curve.evaluate(0.5);
            let world_tol = request.world_units_per_pixel(mid) * request.policy.pixel_error_target;
            let points = curve.tessellate_adaptive(
                world_tol.max(1e-6),
                (request.policy.angle_tol * 0.5).max(1e-4),
            );
            push_polyline_segments(&points, &mut segments);
        }
        segments
    }

    /// Evaluate interior U/V isoparametric curves adaptively into segment pairs
    /// (the data-side equivalent of OCCT `SetIsoOnTriangulation(true)`).
    fn iso_edge_segments(&self, request: &GeometrySpecRequest) -> Vec<[f32; 3]> {
        let u_lines = self.surface.u_count().saturating_sub(2).clamp(1, 4);
        let v_lines = self.surface.v_count().saturating_sub(2).clamp(1, 4);
        let max_depth = request.policy.max_depth.clamp(2, 8);
        let angle_tol = (request.policy.angle_tol * 0.5).max(1e-4);
        let mut segments = Vec::new();
        for k in 1..=u_lines {
            let u = k as f32 / (u_lines + 1) as f32;
            let mid = self.surface.evaluate(u, 0.5);
            let world_tol =
                (request.world_units_per_pixel(mid) * request.policy.pixel_error_target).max(1e-6);
            let points = tessellate_iso_curve(&self.surface, true, u, world_tol, angle_tol, max_depth);
            push_polyline_segments(&points, &mut segments);
        }
        for k in 1..=v_lines {
            let v = k as f32 / (v_lines + 1) as f32;
            let mid = self.surface.evaluate(0.5, v);
            let world_tol =
                (request.world_units_per_pixel(mid) * request.policy.pixel_error_target).max(1e-6);
            let points = tessellate_iso_curve(&self.surface, false, v, world_tol, angle_tol, max_depth);
            push_polyline_segments(&points, &mut segments);
        }
        segments
    }

    /// Evaluate the surface into a canonical [`GeometrySpec`] document for the
    /// given view/policy request.
    pub fn build_spec(&self, request: &GeometrySpecRequest) -> GeometrySpec {
        let fidelity = GeometryFidelity::nurbs_surface();
        let quality = TessQuality {
            max_px: request.effective_max_px(),
            silhouette_px: request.effective_silhouette_px(),
            terminator_px: request.effective_terminator_px(),
            angle_tol: request.policy.angle_tol,
            max_depth: request.policy.max_depth,
        };
        let tess = self.surface.tessellate_screen_space(
            &request.mvp,
            request.viewport,
            request.camera_pos,
            request.light_dir,
            &quality,
        );

        let default_tangent = [1.0f32, 0.0, 0.0, 1.0];
        let mut vertices = Vec::with_capacity(tess.positions.len());
        for (i, p) in tess.positions.iter().enumerate() {
            let n = tess.normals.get(i).copied().unwrap_or(Vec3::Y);
            let n = if n.length_squared() > 1e-20 {
                n.normalize()
            } else {
                Vec3::Y
            };
            vertices.push(GeometryVertex {
                position: [p.x, p.y, p.z],
                normal: [n.x, n.y, n.z],
                texcoord: [0.0, 0.0],
                tangent: default_tangent,
            });
        }

        let boundary_edges = self.boundary_edge_segments(request);
        let iso_edges = self.iso_edge_segments(request);
        // Refinement state is part of the document revision: a new view/screen
        // key produces a new revision consumed by the render-side cache.
        let mut h = DefaultHasher::new();
        self.identity.hash(&mut h);
        request.view_key().hash(&mut h);
        request.policy_key().hash(&mut h);
        let revision = h.finish();

        let mut spec = GeometrySpec::new(self.identity, revision, fidelity);
        spec.vertices = vertices;
        spec.indices = tess.indices;
        spec.push_edge_set(EdgeSetKind::Boundary, fidelity.edges, boundary_edges.clone());
        spec.push_edge_set(EdgeSetKind::Wireframe, fidelity.edges, boundary_edges);
        spec.push_edge_set(EdgeSetKind::Iso, fidelity.edges, iso_edges);
        spec.bounds = spec.compute_bounds();
        if spec.bounds.is_empty() {
            spec.bounds = GeometryBounds::empty();
        }
        spec.refinement = RefinementMode::ScreenSpace;
        spec
    }
}

fn push_polyline_segments(points: &[Vec3], segments: &mut Vec<[f32; 3]>) {
    for pair in points.windows(2) {
        let a = pair[0];
        let b = pair[1];
        if (b - a).length_squared() <= 1e-20 {
            continue;
        }
        segments.push([a.x, a.y, a.z]);
        segments.push([b.x, b.y, b.z]);
    }
}

fn eval_iso(surface: &NurbsRenderSurface, fixed_u: bool, constant: f32, t: f32) -> Vec3 {
    if fixed_u {
        surface.evaluate(constant, t)
    } else {
        surface.evaluate(t, constant)
    }
}

fn tessellate_iso_curve(
    surface: &NurbsRenderSurface,
    fixed_u: bool,
    constant: f32,
    world_tol: f32,
    angle_tol: f32,
    max_depth: usize,
) -> Vec<Vec3> {
    let p0 = eval_iso(surface, fixed_u, constant, 0.0);
    let p1 = eval_iso(surface, fixed_u, constant, 1.0);
    let mut out = vec![p0];
    subdivide_iso(
        surface,
        fixed_u,
        constant,
        world_tol,
        angle_tol,
        max_depth,
        0.0,
        p0,
        1.0,
        p1,
        0,
        &mut out,
    );
    out.push(p1);
    out
}

#[allow(clippy::too_many_arguments)]
fn subdivide_iso(
    surface: &NurbsRenderSurface,
    fixed_u: bool,
    constant: f32,
    world_tol: f32,
    angle_tol: f32,
    max_depth: usize,
    t0: f32,
    p0: Vec3,
    t1: f32,
    p1: Vec3,
    depth: usize,
    out: &mut Vec<Vec3>,
) {
    let tm = 0.5 * (t0 + t1);
    let pm = eval_iso(surface, fixed_u, constant, tm);
    let chord_mid = (p0 + p1) * 0.5;
    let dev = (pm - chord_mid).length();
    let turn = if depth == 0 {
        0.0
    } else {
        let a = pm - p0;
        let b = p1 - pm;
        if a.length_squared() > 1e-20 && b.length_squared() > 1e-20 {
            a.normalize().dot(b.normalize()).clamp(-1.0, 1.0).acos()
        } else {
            0.0
        }
    };
    if depth >= max_depth || (dev <= world_tol && turn <= angle_tol) {
        out.push(p1);
        return;
    }
    subdivide_iso(
        surface, fixed_u, constant, world_tol, angle_tol, max_depth,
        t0, p0, tm, pm, depth + 1, out,
    );
    subdivide_iso(
        surface, fixed_u, constant, world_tol, angle_tol, max_depth,
        tm, pm, t1, p1, depth + 1, out,
    );
}

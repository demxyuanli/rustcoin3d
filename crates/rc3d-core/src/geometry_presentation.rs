//! Geometry presentation transforms derived from a `GeometrySpec`.
//!
//! These operations do not change the underlying geometry source; they derive
//! a rendered presentation variant:
//! - [`expand_geometry_spec`] de-indexes shared vertices into a triangle soup.
//! - [`shrink_geometry_spec`] implements the `MeshVS_DMF_Shrink` display mode
//!   (`MeshVS_DA_ShrinkCoeff`): each triangle element is pulled toward its
//!   centroid so element boundaries become visually separated.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use crate::geometry_spec::{GeometryEdgeSet, GeometrySpec};

/// Clamp a shrink coefficient into `(0, 1]`; non-finite values fall back to 1.
pub fn sanitize_shrink_coeff(shrink_coeff: f32) -> f32 {
    if !shrink_coeff.is_finite() {
        return 1.0;
    }
    shrink_coeff.clamp(0.0, 1.0)
}

fn derived_identity(spec: &GeometrySpec, mode: u64, coeff: f32) -> (u64, u64) {
    let mut hasher = DefaultHasher::new();
    spec.spec_id.hash(&mut hasher);
    spec.source_revision.hash(&mut hasher);
    mode.hash(&mut hasher);
    coeff.to_bits().hash(&mut hasher);
    let id = hasher.finish();
    let revision = spec.source_revision.wrapping_add(1);
    (id, revision)
}

fn color_for(spec: &GeometrySpec, index: usize) -> Option<[f32; 4]> {
    if spec.nodal_colors.len() == spec.vertices.len() {
        spec.nodal_colors.get(index).copied()
    } else {
        None
    }
}

fn shrink_edge_sets(spec: &GeometrySpec, coeff: f32) -> Vec<GeometryEdgeSet> {
    spec.edge_sets
        .iter()
        .map(|set| {
            let mut positions = Vec::with_capacity(set.positions.len());
            for pair in set.positions.chunks_exact(2) {
                let mid = [
                    (pair[0][0] + pair[1][0]) * 0.5,
                    (pair[0][1] + pair[1][1]) * 0.5,
                    (pair[0][2] + pair[1][2]) * 0.5,
                ];
                for p in pair {
                    positions.push([
                        mid[0] + (p[0] - mid[0]) * coeff,
                        mid[1] + (p[1] - mid[1]) * coeff,
                        mid[2] + (p[2] - mid[2]) * coeff,
                    ]);
                }
            }
            GeometryEdgeSet {
                kind: set.kind,
                source: set.source,
                positions,
            }
        })
        .collect()
}

/// De-index a spec into a non-indexed triangle list where every triangle owns
/// its three vertices. Preserves normals, UVs, tangents and nodal colors.
pub fn expand_geometry_spec(spec: &GeometrySpec) -> GeometrySpec {
    let mut out = spec.clone();
    let tri_count = spec.triangle_count();
    let mut vertices = Vec::with_capacity(tri_count * 3);
    let mut indices = Vec::with_capacity(tri_count * 3);
    let has_colors = !spec.nodal_colors.is_empty();
    let mut nodal_colors = if has_colors {
        Vec::with_capacity(tri_count * 3)
    } else {
        Vec::new()
    };
    for tri in spec.indices.chunks_exact(3) {
        for &idx in tri {
            let vi = idx as usize;
            if let Some(v) = spec.vertices.get(vi) {
                vertices.push(v.clone());
                indices.push((vertices.len() - 1) as u32);
                if has_colors {
                    nodal_colors.push(color_for(spec, vi).unwrap_or([1.0; 4]));
                }
            }
        }
    }
    let (spec_id, source_revision) = derived_identity(spec, 0xE8A9_0001, 1.0);
    out.spec_id = spec_id;
    out.source_revision = source_revision;
    out.vertices = vertices;
    out.indices = indices;
    out.nodal_colors = nodal_colors;
    out.invalidate_key_cache();
    out
}

/// Apply `MeshVS_DMF_Shrink`: pull each triangle toward its centroid by
/// `shrink_coeff` in `[0, 1]` and separate shared vertices so element gaps are
/// visible. Wireframe/feature edge pairs are shrunk toward their midpoint.
pub fn shrink_geometry_spec(spec: &GeometrySpec, shrink_coeff: f32) -> GeometrySpec {
    let coeff = sanitize_shrink_coeff(shrink_coeff);
    if coeff >= 1.0 || spec.is_empty() {
        return spec.clone();
    }
    let mut out = expand_geometry_spec(spec);
    for tri in out.vertices.chunks_exact_mut(3) {
        let centroid = [
            (tri[0].position[0] + tri[1].position[0] + tri[2].position[0]) / 3.0,
            (tri[0].position[1] + tri[1].position[1] + tri[2].position[1]) / 3.0,
            (tri[0].position[2] + tri[1].position[2] + tri[2].position[2]) / 3.0,
        ];
        for v in tri.iter_mut() {
            v.position = [
                centroid[0] + (v.position[0] - centroid[0]) * coeff,
                centroid[1] + (v.position[1] - centroid[1]) * coeff,
                centroid[2] + (v.position[2] - centroid[2]) * coeff,
            ];
        }
    }
    out.edge_sets = shrink_edge_sets(spec, coeff);
    let (spec_id, source_revision) = derived_identity(spec, 0xE8A9_0002, coeff);
    out.spec_id = spec_id;
    out.source_revision = source_revision;
    out.invalidate_key_cache();
    out
}

/// Remove the effect of [`shrink_geometry_spec`] by expanding to a triangle
/// soup with unmodified element vertex positions.
pub fn unshrink_geometry_spec(original: &GeometrySpec) -> GeometrySpec {
    expand_geometry_spec(original)
}

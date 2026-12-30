//! Mesh-side geometry adapter for the unified data-specification contract.
//!
//! This module only produces [`GeometrySpec`] documents from discrete triangle
//! meshes. It owns no renderer types and exposes no callback interface: the
//! render side consumes the resulting data document through its own decoder.

pub use rc3d_core::fidelity::*;
pub use rc3d_core::geometry_spec::*;

use rc3d_core::math::Vec3;
use rc3d_core::utils::hash::FastHasher;
use rayon::prelude::*;
use std::hash::{Hash, Hasher};

use crate::topology::TriangleMesh;

fn hash_f32s(h: &mut FastHasher, values: &[f32]) {
    let mut i = 0usize;
    while i + 1 < values.len() {
        let lo = values[i].to_bits() as u64;
        let hi = values[i + 1].to_bits() as u64;
        h.write_u64(lo | (hi << 32));
        i += 2;
    }
    if i < values.len() {
        h.write_u32(values[i].to_bits());
    }
}

fn hash_mesh(mesh: &TriangleMesh, fidelity: &GeometryFidelity) -> u64 {
    let mut h = FastHasher::default();
    fidelity.hash(&mut h);
    mesh.positions.len().hash(&mut h);
    for p in &mesh.positions {
        hash_f32s(&mut h, &[p.x, p.y, p.z]);
    }
    mesh.normals.len().hash(&mut h);
    for n in &mesh.normals {
        hash_f32s(&mut h, &[n.x, n.y, n.z]);
    }
    hash_u32s(&mut h, &mesh.tri_indices);
    h.finish()
}

fn hash_u32s(h: &mut FastHasher, values: &[u32]) {
    let mut i = 0usize;
    while i + 1 < values.len() {
        h.write_u64((values[i] as u64) | ((values[i + 1] as u64) << 32));
        i += 2;
    }
    if i < values.len() {
        h.write_u32(values[i]);
    }
}

/// Options controlling how a triangle mesh is converted into a data spec.
#[derive(Clone, Debug)]
pub struct MeshSpecOptions {
    /// Crease angle used when splitting normals for meshes without authored
    /// or analytic normals.
    pub crease_angle_deg: f32,
    /// Crease angle used for feature edge extraction.
    pub feature_crease_angle_deg: f32,
    /// Explicit feature edges supplied by a topological source (trim loops).
    pub feature_edges: Option<Vec<[f32; 3]>>,
    /// Explicit wireframe edges supplied by a topological source.
    pub wire_edges: Option<Vec<[f32; 3]>>,
}

impl Default for MeshSpecOptions {
    fn default() -> Self {
        Self {
            crease_angle_deg: TriangleMesh::DEFAULT_NORMAL_CREASE_DEG,
            feature_crease_angle_deg: FidelityPolicy::default().feature_crease_deg,
            feature_edges: None,
            wire_edges: None,
        }
    }
}

fn geometry_vertices(vertices: &[[f32; 12]]) -> Vec<GeometryVertex> {
    vertices
        .par_iter()
        .map(|v| GeometryVertex {
            position: [v[0], v[1], v[2]],
            normal: [v[3], v[4], v[5]],
            texcoord: [v[6], v[7]],
            tangent: [v[8], v[9], v[10], v[11]],
        })
        .collect()
}

fn faceted_spec_vertices(mesh: &TriangleMesh) -> (Vec<GeometryVertex>, Vec<u32>) {
    let default_uv = [0.0f32, 0.0];
    let default_tangent = [1.0f32, 0.0, 0.0, 1.0];
    let count = mesh.tri_indices.len() / 3;
    let mut vertices = Vec::with_capacity(count * 3);
    let mut indices = Vec::with_capacity(count * 3);
    for tri in mesh.tri_indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        let (Some(p0), Some(p1), Some(p2)) = (
            mesh.positions.get(i0),
            mesh.positions.get(i1),
            mesh.positions.get(i2),
        ) else {
            continue;
        };
        let face = (*p1 - *p0).cross(*p2 - *p0);
        let normal = if face.length_squared() > 1e-20 {
            face.normalize()
        } else {
            Vec3::Y
        };
        for idx in [i0, i1, i2] {
            let p = mesh.positions[idx];
            let uv = mesh.texcoords.get(idx).copied().unwrap_or(default_uv);
            let tangent = mesh.tangents.get(idx).copied().unwrap_or(default_tangent);
            indices.push(vertices.len() as u32);
            vertices.push(GeometryVertex {
                position: [p.x, p.y, p.z],
                normal: [normal.x, normal.y, normal.z],
                texcoord: uv,
                tangent,
            });
        }
    }
    (vertices, indices)
}

fn spec_identity(mesh: &TriangleMesh, fidelity: &GeometryFidelity, options: &MeshSpecOptions) -> u64 {
    let mut h = FastHasher::default();
    hash_mesh(mesh, fidelity).hash(&mut h);
    options.crease_angle_deg.to_bits().hash(&mut h);
    options.feature_crease_angle_deg.to_bits().hash(&mut h);
    for edges in [options.feature_edges.as_ref(), options.wire_edges.as_ref()] {
        match edges {
            Some(list) => {
                1u8.hash(&mut h);
                list.len().hash(&mut h);
                for p in list {
                    hash_f32s(&mut h, p);
                }
            }
            None => 0u8.hash(&mut h),
        }
    }
    h.finish()
}

/// Convert a discrete triangle mesh into a canonical [`GeometrySpec`].
///
/// Authored/analytic normals are preserved as-is, missing normals are split by
/// crease angle, and feature/wireframe edges are taken from explicit
/// topological input when supplied or derived from welded mesh topology.
pub fn mesh_to_geometry_spec(
    mesh: &TriangleMesh,
    fidelity: GeometryFidelity,
    options: &MeshSpecOptions,
) -> GeometrySpec {
    let mut owned_mesh;
    let has_uv = mesh.texcoords.par_iter().any(|uv| uv[0] != 0.0 || uv[1] != 0.0);
    let derive_creased_tangents = matches!(fidelity.normals, NormalSource::CreaseSplit) && !has_uv;
    let mesh = if mesh.tangents.len() != mesh.positions.len() && !derive_creased_tangents {
        owned_mesh = mesh.clone();
        owned_mesh.compute_tangents();
        &owned_mesh
    } else {
        mesh
    };
    if mesh.positions.is_empty() {
        return GeometrySpec::new(0, 0, fidelity);
    }
    let (vertices, indices) = match fidelity.normals {
        NormalSource::ExactAnalytic | NormalSource::Authored => {
            let (raw, indices) = mesh.phong_buffers();
            (geometry_vertices(&raw), indices)
        }
        NormalSource::CreaseSplit => {
            let (raw, indices) = mesh.phong_buffers_creased(options.crease_angle_deg);
            (geometry_vertices(&raw), indices)
        }
        NormalSource::Faceted | NormalSource::NotApplicable => faceted_spec_vertices(mesh),
    };
    let feature_edges = options.feature_edges.clone().unwrap_or_else(|| {
        if matches!(fidelity.edges, EdgeSource::None) {
            Vec::new()
        } else {
            mesh.edge_line_positions_feature(options.feature_crease_angle_deg)
        }
    });
    let wire_edges = options.wire_edges.clone().unwrap_or_else(|| {
        if matches!(fidelity.edges, EdgeSource::None) {
            Vec::new()
        } else {
            mesh.edge_line_positions()
        }
    });
    let identity = spec_identity(mesh, &fidelity, options);
    let mut spec = GeometrySpec::new(identity, identity, fidelity);
    spec.bounds = GeometryBounds::from_aabb(&mesh.bounding_box());
    spec.vertices = vertices;
    spec.indices = indices;
    let edge_source = fidelity.edges;
    spec.push_edge_set(EdgeSetKind::Feature, edge_source, feature_edges);
    spec.push_edge_set(EdgeSetKind::Wireframe, edge_source, wire_edges);
    spec.refinement = if fidelity.screen_space_refinable {
        RefinementMode::ScreenSpace
    } else {
        RefinementMode::Static
    };
    spec
}

/// Decode a canonical [`GeometrySpec`] document back into a CPU triangle mesh.
///
/// This is the inverse data adapter for non-render consumers (picking,
/// intersection, physics, PDF export). Normals travel verbatim unless a
/// vertex carries a zero-length normal, in which case the mesh-computed normal
/// is kept.
pub fn geometry_spec_to_triangle_mesh(
    spec: &GeometrySpec,
) -> Result<TriangleMesh, GeometrySpecError> {
    spec.validate()?;
    let positions: Vec<Vec3> = spec
        .vertices
        .iter()
        .map(|v| Vec3::from_array(v.position))
        .collect();
    let mut mesh = TriangleMesh::from_indexed(&positions, &spec.indices);
    if spec.vertices.is_empty() {
        return Ok(mesh);
    }
    mesh.texcoords = spec.vertices.iter().map(|v| v.texcoord).collect();
    mesh.tangents = spec.vertices.iter().map(|v| v.tangent).collect();
    for (i, v) in spec.vertices.iter().enumerate() {
        let n = Vec3::from_array(v.normal);
        if n.length_squared() > 1e-20 {
            mesh.normals[i] = n.normalize();
        }
    }
    Ok(mesh)
}

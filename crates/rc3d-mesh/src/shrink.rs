//! `MeshVS_DMF_Shrink` display mode for CPU triangle meshes.
//!
//! Each triangle element is pulled toward its centroid by a shrink
//! coefficient in `[0, 1]` and de-indexed so elements visually separate with
//! visible gaps between boundaries.

use rc3d_core::utils::hash::FastHashMap;

use rc3d_core::math::Vec3;

use crate::topology::TriangleMesh;

/// Shrink every triangle of `mesh` toward its centroid and return a new mesh.
///
/// `shrink_coeff == 1.0` returns an unchanged clone. Original per-vertex
/// normals, UVs and tangents are preserved corner by corner.
pub fn shrink_mesh(mesh: &TriangleMesh, shrink_coeff: f32) -> TriangleMesh {
    let coeff = rc3d_core::geometry_presentation::sanitize_shrink_coeff(shrink_coeff);
    if coeff >= 1.0 {
        return mesh.clone();
    }
    let tri_count = mesh.tri_indices.len() / 3;
    let mut positions = Vec::with_capacity(tri_count * 3);
    let mut indices = Vec::with_capacity(tri_count * 3);
    let has_normals = mesh.normals.len() == mesh.positions.len();
    let has_uvs = mesh.texcoords.len() == mesh.positions.len();
    let has_tangents = mesh.tangents.len() == mesh.positions.len();
    let mut normals = if has_normals {
        Vec::with_capacity(tri_count * 3)
    } else {
        Vec::new()
    };
    let mut texcoords = if has_uvs {
        Vec::with_capacity(tri_count * 3)
    } else {
        Vec::new()
    };
    let mut tangents = if has_tangents {
        Vec::with_capacity(tri_count * 3)
    } else {
        Vec::new()
    };
    for tri in mesh.tri_indices.chunks_exact(3) {
        let p = [
            mesh.positions[tri[0] as usize],
            mesh.positions[tri[1] as usize],
            mesh.positions[tri[2] as usize],
        ];
        let centroid = (p[0] + p[1] + p[2]) / 3.0;
        for (corner, &idx) in tri.iter().enumerate() {
            let i = idx as usize;
            positions.push(centroid + (p[corner] - centroid) * coeff);
            indices.push((positions.len() - 1) as u32);
            if has_normals {
                normals.push(mesh.normals[i]);
            }
            if has_uvs {
                texcoords.push(mesh.texcoords[i]);
            }
            if has_tangents {
                tangents.push(mesh.tangents[i]);
            }
        }
    }
    let vert_count = positions.len();
    let mut out = TriangleMesh {
        positions,
        normals: if has_normals {
            normals
        } else {
            vec![Vec3::ZERO; vert_count]
        },
        texcoords: if has_uvs {
            texcoords
        } else {
            vec![[0.0, 0.0]; vert_count]
        },
        tri_indices: indices,
        faces: Vec::new(),
        edges: Vec::new(),
        edge_map: FastHashMap::default(),
        tangents: if has_tangents {
            tangents
        } else {
            Vec::new()
        },
    };
    out.build_topology();
    if !has_normals {
        out.compute_face_normals();
        out.compute_vertex_normals();
    }
    out
}

impl TriangleMesh {
    /// `MeshVS_DMF_Shrink`: shrink all triangle elements toward their centroids.
    pub fn shrink(&self, shrink_coeff: f32) -> TriangleMesh {
        shrink_mesh(self, shrink_coeff)
    }
}

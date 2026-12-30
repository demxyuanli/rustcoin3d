use rc3d_core::geometry_spec::GeometryVertex;
use rc3d_core::math::Vec3;
use meshopt::clusterize::{build_meshlets, compute_meshlet_bounds, Meshlet};
use meshopt::VertexDataAdapter;
use rayon::prelude::*;

const MESHLET_MAX_VERTICES: usize = 64;
const MESHLET_MAX_TRIANGLES: usize = 124;
const MESHLET_CONE_WEIGHT: f32 = 0.5;
const MESHLET_CHUNK_TRIS: usize = 40_000;

fn typed_to_bytes<T>(data: &[T]) -> &[u8] {
    let byte_count = std::mem::size_of_val(data);
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, byte_count) }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuMeshlet {
    pub index_offset: u32,
    pub index_count: u32,
    pub vertex_offset: u32,
    pub vertex_count: u32,
}

unsafe impl bytemuck::Pod for GpuMeshlet {}
unsafe impl bytemuck::Zeroable for GpuMeshlet {}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuMeshletBounds {
    pub center: [f32; 3],
    pub radius: f32,
    pub cone_axis_cutoff: [f32; 4],
}

unsafe impl bytemuck::Pod for GpuMeshletBounds {}
unsafe impl bytemuck::Zeroable for GpuMeshletBounds {}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MeshletVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub texcoord: [f32; 2],
    pub tangent: [f32; 4],
    /// Per-vertex color multiplying the material base color (white = off).
    /// Must stay in sync with the renderer `Vertex` layout: meshlet draws
    /// reuse the shared PBR pipeline (`array_stride = size_of::<Vertex>()`).
    pub color: [f32; 4],
}

#[derive(Clone, Debug)]
pub struct MeshletData {
    pub meshlets: Vec<GpuMeshlet>,
    pub meshlet_bounds: Vec<GpuMeshletBounds>,
    pub vertices: Vec<MeshletVertex>,
    pub indices: Vec<u32>,
    pub total_meshlets: u32,
    pub total_triangles: u32,
}

pub fn build_meshlets_from_mesh(
    positions: &[Vec3],
    normals: &[Vec3],
    texcoords: &[[f32; 2]],
    tangents: &[[f32; 4]],
    indices: &[u32],
) -> MeshletData {
    let vert_count = positions.len();
    if vert_count == 0 || indices.is_empty() {
        return empty_meshlet_data();
    }

    let positions_flat: Vec<[f32; 3]> = positions.iter().map(|p| p.to_array()).collect();
    let normals_flat: Vec<[f32; 3]> = if normals.len() == vert_count {
        normals.iter().map(|n| n.to_array()).collect()
    } else {
        vec![[0.0, 1.0, 0.0]; vert_count]
    };
    let default_uv = [0.0f32, 0.0];
    let texcoords_owned;
    let texcoords_flat: &[[f32; 2]] = if texcoords.len() == vert_count {
        texcoords
    } else {
        texcoords_owned = vec![default_uv; vert_count];
        &texcoords_owned
    };
    let default_tangent = [1.0f32, 0.0, 0.0, 1.0];
    let tangents_owned;
    let tangents_flat: &[[f32; 4]] = if tangents.len() == vert_count {
        tangents
    } else {
        tangents_owned = vec![default_tangent; vert_count];
        &tangents_owned
    };
    build_meshlets_from_arrays(
        &positions_flat,
        &normals_flat,
        texcoords_flat,
        tangents_flat,
        indices,
    )
}

pub fn build_meshlets_from_geometry_vertices(
    vertices: &[GeometryVertex],
    indices: &[u32],
) -> MeshletData {
    let positions_flat: Vec<[f32; 3]> = vertices.par_iter().map(|v| v.position).collect();
    build_meshlets_from_sources(
        typed_to_bytes(&positions_flat),
        std::mem::size_of::<[f32; 3]>(),
        indices,
        |gi| {
            let v = vertices[gi];
            MeshletVertex {
                position: v.position,
                normal: v.normal,
                texcoord: v.texcoord,
                tangent: v.tangent,
                color: [1.0; 4],
            }
        },
    )
}

pub fn build_meshlets_from_arrays(
    positions_flat: &[[f32; 3]],
    normals_flat: &[[f32; 3]],
    texcoords_flat: &[[f32; 2]],
    tangents_flat: &[[f32; 4]],
    indices: &[u32],
) -> MeshletData {
    build_meshlets_from_arrays_with_colors(
        positions_flat,
        normals_flat,
        texcoords_flat,
        tangents_flat,
        None,
        indices,
    )
}

pub fn build_meshlets_from_arrays_with_colors(
    positions_flat: &[[f32; 3]],
    normals_flat: &[[f32; 3]],
    texcoords_flat: &[[f32; 2]],
    tangents_flat: &[[f32; 4]],
    colors: Option<&[[f32; 4]]>,
    indices: &[u32],
) -> MeshletData {
    let colors = colors.filter(|c| c.len() == positions_flat.len());
    build_meshlets_from_sources(
        typed_to_bytes(positions_flat),
        std::mem::size_of::<[f32; 3]>(),
        indices,
        |gi| MeshletVertex {
            position: positions_flat[gi],
            normal: normals_flat[gi],
            texcoord: texcoords_flat[gi],
            tangent: tangents_flat[gi],
            color: colors.map_or([1.0; 4], |c| c[gi]),
        },
    )
}

fn empty_meshlet_data() -> MeshletData {
    MeshletData {
        meshlets: Vec::new(),
        meshlet_bounds: Vec::new(),
        vertices: Vec::new(),
        indices: Vec::new(),
        total_meshlets: 0,
        total_triangles: 0,
    }
}

fn build_meshlets_from_sources<F>(
    position_bytes: &[u8],
    position_stride: usize,
    indices: &[u32],
    pack_vertex: F,
) -> MeshletData
where
    F: Fn(usize) -> MeshletVertex + Sync,
{
    if position_bytes.is_empty() || indices.is_empty() {
        return empty_meshlet_data();
    }

    let total_triangles = indices.len() / 3;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let chunk_count = (total_triangles / MESHLET_CHUNK_TRIS).clamp(1, threads.max(1));

    let parts: Vec<MeshletData> = if chunk_count <= 1 {
        vec![build_meshlet_chunk(
            position_bytes,
            position_stride,
            indices,
            &pack_vertex,
        )]
    } else {
        let tris_per_chunk = total_triangles.div_ceil(chunk_count);
        let ranges: Vec<(usize, usize)> = (0..chunk_count)
            .map(|c| {
                let start_tri = c * tris_per_chunk;
                let end_tri = ((c + 1) * tris_per_chunk).min(total_triangles);
                (start_tri * 3, end_tri * 3)
            })
            .filter(|&(start, end)| start < end)
            .collect();
        ranges
            .par_iter()
            .map(|&(start, end)| {
                build_meshlet_chunk(
                    position_bytes,
                    position_stride,
                    &indices[start..end],
                    &pack_vertex,
                )
            })
            .collect()
    };

    if parts.len() == 1 {
        return parts.into_iter().next().unwrap();
    }

    let total_meshlets: usize = parts.iter().map(|p| p.meshlets.len()).sum();
    let total_vertices: usize = parts.iter().map(|p| p.vertices.len()).sum();
    let total_indices: usize = parts.iter().map(|p| p.indices.len()).sum();
    let mut gpu_meshlets = Vec::with_capacity(total_meshlets);
    let mut gpu_bounds = Vec::with_capacity(total_meshlets);
    let mut all_vertices = Vec::with_capacity(total_vertices);
    let mut all_indices = Vec::with_capacity(total_indices);
    let mut vertex_base = 0u32;
    let mut index_base = 0u32;
    for part in parts {
        for mut m in part.meshlets {
            m.vertex_offset += vertex_base;
            m.index_offset += index_base;
            gpu_meshlets.push(m);
        }
        gpu_bounds.extend_from_slice(&part.meshlet_bounds);
        all_vertices.extend_from_slice(&part.vertices);
        all_indices.extend(part.indices.iter().map(|&idx| idx + vertex_base));
        vertex_base += part.vertices.len() as u32;
        index_base += part.indices.len() as u32;
    }

    MeshletData {
        meshlets: gpu_meshlets,
        meshlet_bounds: gpu_bounds,
        vertices: all_vertices,
        indices: all_indices,
        total_meshlets: total_meshlets as u32,
        total_triangles: total_triangles as u32,
    }
}

fn build_meshlet_chunk<F>(
    position_bytes: &[u8],
    position_stride: usize,
    indices: &[u32],
    pack_vertex: &F,
) -> MeshletData
where
    F: Fn(usize) -> MeshletVertex,
{
    let vertex_adapter = VertexDataAdapter::new(position_bytes, position_stride, 0)
        .expect("Failed to create VertexDataAdapter");

    let result = build_meshlets(
        indices,
        &vertex_adapter,
        MESHLET_MAX_VERTICES,
        MESHLET_MAX_TRIANGLES,
        MESHLET_CONE_WEIGHT,
    );

    let total_meshlets = result.meshlets.len();
    let mut gpu_meshlets = Vec::with_capacity(total_meshlets);
    let mut gpu_bounds = Vec::with_capacity(total_meshlets);
    let mut all_vertices = Vec::new();
    let mut all_indices = Vec::new();

    for raw in &result.meshlets {
        let local_verts = &result.vertices[raw.vertex_offset as usize..][..raw.vertex_count as usize];
        let local_tris =
            &result.triangles[raw.triangle_offset as usize..][..(raw.triangle_count as usize * 3)];

        let base_vertex = all_vertices.len() as u32;
        let index_offset = all_indices.len() as u32;

        for &global_idx in local_verts {
            all_vertices.push(pack_vertex(global_idx as usize));
        }
        for &local_idx in local_tris {
            all_indices.push(base_vertex + local_idx as u32);
        }

        gpu_meshlets.push(GpuMeshlet {
            index_offset,
            index_count: raw.triangle_count * 3,
            vertex_offset: base_vertex,
            vertex_count: raw.vertex_count,
        });

        let bounds = compute_meshlet_bounds(
            Meshlet {
                vertices: local_verts,
                triangles: local_tris,
            },
            &vertex_adapter,
        );
        gpu_bounds.push(GpuMeshletBounds {
            center: bounds.center,
            radius: bounds.radius,
            cone_axis_cutoff: [
                bounds.cone_axis[0],
                bounds.cone_axis[1],
                bounds.cone_axis[2],
                bounds.cone_cutoff,
            ],
        });
    }

    MeshletData {
        meshlets: gpu_meshlets,
        meshlet_bounds: gpu_bounds,
        vertices: all_vertices,
        indices: all_indices,
        total_meshlets: total_meshlets as u32,
        total_triangles: indices.len() as u32 / 3,
    }
}

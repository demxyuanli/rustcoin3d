//! Mesh-based ray picking (GeometrySpec / IndexedFaceSet / BatchedMesh) and
//! the local-space BVH cache shared by those paths.

use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex, OnceLock};

use lru::LruCache;
use rc3d_core::geometry_spec::{GeometrySpec, GeometrySpecKey};
use rc3d_core::math::{Mat4, Vec3};
use rc3d_core::NodeId;
use rc3d_mesh::{Bvh, BvhTriangle};

use super::RayPickAction;

/// Use BVH ray cast when fan triangle count reaches this threshold.
const IFS_BVH_TRIANGLE_THRESHOLD: usize = 4096;

/// Upper bound on cached local-space BVHs built from `GeometrySpec` documents.
const MAX_CACHED_SPEC_BVHS: usize = 64;

/// Upper bound on cached local-space BVHs built from legacy `IndexedFaceSet` data.
const MAX_CACHED_IFS_BVHS: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct IfsBvhCacheKey {
    node: NodeId,
    content_hash: u64,
}

fn spec_bvh_cache() -> &'static Mutex<LruCache<GeometrySpecKey, Arc<Bvh>>> {
    static CACHE: OnceLock<Mutex<LruCache<GeometrySpecKey, Arc<Bvh>>>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let cap = NonZeroUsize::new(MAX_CACHED_SPEC_BVHS).expect("non-zero spec cache capacity");
        Mutex::new(LruCache::new(cap))
    })
}

fn ifs_bvh_cache() -> &'static Mutex<LruCache<IfsBvhCacheKey, Arc<Bvh>>> {
    static CACHE: OnceLock<Mutex<LruCache<IfsBvhCacheKey, Arc<Bvh>>>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let cap = NonZeroUsize::new(MAX_CACHED_IFS_BVHS).expect("non-zero IFS cache capacity");
        Mutex::new(LruCache::new(cap))
    })
}

fn lookup_spec_bvh(key: GeometrySpecKey) -> Option<Arc<Bvh>> {
    spec_bvh_cache()
        .lock()
        .ok()
        .and_then(|mut cache| cache.get(&key).cloned())
}

fn store_spec_bvh(key: GeometrySpecKey, bvh: Arc<Bvh>) {
    if let Ok(mut cache) = spec_bvh_cache().lock() {
        cache.put(key, bvh);
    }
}

fn lookup_ifs_bvh(key: IfsBvhCacheKey) -> Option<Arc<Bvh>> {
    ifs_bvh_cache()
        .lock()
        .ok()
        .and_then(|mut cache| cache.get(&key).cloned())
}

fn store_ifs_bvh(key: IfsBvhCacheKey, bvh: Arc<Bvh>) {
    if let Ok(mut cache) = ifs_bvh_cache().lock() {
        cache.put(key, bvh);
    }
}

/// Content fingerprint for legacy `(Coordinate3, coord_index)` picking data so
/// cached BVHs are invalidated when either element is edited in place. Also
/// counts fan triangles so callers can skip hashing small meshes.
fn hash_ifs_content(points: &[Vec3], coord_index: &[i32]) -> (u64, usize) {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = FNV_OFFSET;
    let mut mix = |value: u32| {
        hash ^= value as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
    };
    mix(points.len() as u32);
    for p in points {
        mix(p.x.to_bits());
        mix(p.y.to_bits());
        mix(p.z.to_bits());
    }
    mix(coord_index.len() as u32);
    let mut face_points = 0usize;
    let mut triangles = 0usize;
    for &idx in coord_index {
        mix(idx as u32);
        if idx < 0 {
            if face_points >= 3 {
                triangles += face_points - 2;
            }
            face_points = 0;
        } else if (idx as usize) < points.len() {
            face_points += 1;
        }
    }
    (hash, triangles)
}

fn build_spec_local_bvh(spec: &GeometrySpec) -> Bvh {
    let mut tris = Vec::with_capacity(spec.indices.len() / 3);
    for (tri_idx, tri) in spec.indices.chunks_exact(3).enumerate() {
        let (Some(v0), Some(v1), Some(v2)) = (
            spec.vertices.get(tri[0] as usize),
            spec.vertices.get(tri[1] as usize),
            spec.vertices.get(tri[2] as usize),
        ) else {
            continue;
        };
        tris.push(BvhTriangle {
            vertices: [
                Vec3::from_array(v0.position),
                Vec3::from_array(v1.position),
                Vec3::from_array(v2.position),
            ],
            id: tri_idx as u32,
        });
    }
    Bvh::from_triangles(tris)
}

fn collect_ifs_local_triangles(points: &[Vec3], coord_index: &[i32]) -> Vec<BvhTriangle> {
    let mut out = Vec::new();
    let mut face_points = Vec::new();
    let mut tri_idx = 0u32;
    for &idx in coord_index {
        if idx < 0 {
            if face_points.len() >= 3 {
                let v0 = points[face_points[0]];
                for j in 1..face_points.len() - 1 {
                    let v1 = points[face_points[j]];
                    let v2 = points[face_points[j + 1]];
                    out.push(BvhTriangle {
                        vertices: [v0, v1, v2],
                        id: tri_idx,
                    });
                    tri_idx += 1;
                }
            }
            face_points.clear();
        } else if (idx as usize) < points.len() {
            face_points.push(idx as usize);
        }
    }
    out
}

impl RayPickAction {
    /// Intersect the world-space pick ray against a local-space BVH by
    /// transforming the ray into the node's local frame and mapping the hit
    /// back to world space. Keeping the BVH local avoids rebuilding it when
    /// the node transform changes.
    pub(super) fn intersect_local_bvh_mapped(
        &mut self,
        node: NodeId,
        bvh: &Bvh,
        model: &Mat4,
        face_id_for: impl Fn(u32) -> u32,
    ) {
        let inv_model = model.inverse();
        if !inv_model.is_finite() {
            return;
        }
        let local_origin = inv_model.transform_point3(self.ray.origin);
        let local_dir = inv_model.transform_vector3(self.ray.direction);
        let local_len = local_dir.length();
        if !local_len.is_finite() || local_len <= 1e-12 {
            return;
        }
        let Some(h) = bvh.intersect_ray(local_origin, local_dir, local_len * 0.001) else {
            return;
        };
        let world_t = h.t / local_len;
        let local_point = local_origin + local_dir * world_t;
        let point = model.transform_point3(local_point);
        let mut normal = inv_model.transpose().transform_vector3(h.normal);
        if model.determinant() < 0.0 {
            normal = -normal;
        }
        let normal = rc3d_core::utils::math::safe_normalize(normal, Vec3::Y);
        let face_id = face_id_for(h.tri_id);
        self.push_hit_with_face_id(node, point, normal, world_t, h.tri_id, Some(face_id), &h.bary);
    }

    pub(super) fn pick_geometry_spec(&mut self, node: NodeId, spec: &GeometrySpec) {
        if !self.is_pickable() {
            return;
        }
        let model = self.state.model_matrix();
        if spec.indices.len() / 3 >= IFS_BVH_TRIANGLE_THRESHOLD {
            let key = spec.key();
            let bvh = match lookup_spec_bvh(key) {
                Some(bvh) => bvh,
                None => {
                    if spec.validate().is_err() {
                        return;
                    }
                    let bvh = Arc::new(build_spec_local_bvh(spec));
                    store_spec_bvh(key, bvh.clone());
                    bvh
                }
            };
            self.intersect_local_bvh_mapped(node, &bvh, &model, |tri| {
                spec.face_id_for_triangle(tri)
            });
            return;
        }
        let Ok(resolved) = rc3d_scene::resolve_face_set_from_spec(spec) else {
            return;
        };
        if resolved.positions.len() < 3 || resolved.indices.len() < 3 {
            return;
        }
        let world_positions: Vec<Vec3> = resolved
            .positions
            .iter()
            .map(|p| model.transform_point3(*p))
            .collect();
        let mut best_t = f32::MAX;
        let mut best_hit: Option<(Vec3, Vec3, u32, Vec3)> = None;
        for (tri_idx, tri) in resolved.indices.chunks_exact(3).enumerate() {
            let (Some(v0), Some(v1), Some(v2)) = (
                world_positions.get(tri[0] as usize),
                world_positions.get(tri[1] as usize),
                world_positions.get(tri[2] as usize),
            ) else {
                continue;
            };
            if let Some((t, bary)) = self.ray.intersect_triangle(*v0, *v1, *v2) {
                if t > 0.001 && t < best_t {
                    best_t = t;
                    let point = self.ray.origin + self.ray.direction * t;
                    let normal =
                        rc3d_core::utils::math::safe_normalize((*v1 - *v0).cross(*v2 - *v0), Vec3::Y);
                    best_hit = Some((point, normal, tri_idx as u32, bary));
                }
            }
        }
        if let Some((point, normal, tri_idx, bary)) = best_hit {
            let face_id = spec.face_id_for_triangle(tri_idx);
            self.push_hit_with_face_id(node, point, normal, best_t, tri_idx, Some(face_id), &bary);
        }
    }

    pub(super) fn pick_indexed_face_set(
        &mut self,
        node: NodeId,
        ifs: &rc3d_scene::node_data::IndexedFaceSetNode,
        coord_index: &[i32],
        points: &[Vec3],
    ) {
        if !self.is_pickable() || points.is_empty() {
            return;
        }
        let model = self.state.model_matrix();
        let (content_hash, tri_count) = hash_ifs_content(points, coord_index);
        if tri_count >= IFS_BVH_TRIANGLE_THRESHOLD {
            let cache_key = IfsBvhCacheKey { node, content_hash };
            let bvh = match lookup_ifs_bvh(cache_key) {
                Some(bvh) => bvh,
                None => {
                    let bvh = Arc::new(Bvh::from_triangles(collect_ifs_local_triangles(
                        points,
                        coord_index,
                    )));
                    store_ifs_bvh(cache_key, bvh.clone());
                    bvh
                }
            };
            self.intersect_local_bvh_mapped(node, &bvh, &model, |tri| ifs.face_id(tri));
            return;
        }
        let mut face_points = Vec::new();
        let mut tri_idx = 0u32;
        let mut best_t = f32::MAX;
        let mut best_hit: Option<(Vec3, Vec3, u32, Vec3)> = None;
        for &idx in coord_index {
            if idx < 0 {
                if face_points.len() >= 3 {
                    let v0 = model.transform_point3(points[face_points[0]]);
                    for j in 1..face_points.len() - 1 {
                        let v1 = model.transform_point3(points[face_points[j]]);
                        let v2 = model.transform_point3(points[face_points[j + 1]]);
                        if let Some((t, bary)) = self.ray.intersect_triangle(v0, v1, v2) {
                            if t > 0.001 && t < best_t {
                                best_t = t;
                                let point = self.ray.origin + self.ray.direction * t;
                                let c = (v1 - v0).cross(v2 - v0);
                                let normal = rc3d_core::utils::math::safe_normalize(c, Vec3::Y);
                                best_hit = Some((point, normal, tri_idx, bary));
                            }
                        }
                        tri_idx += 1;
                    }
                }
                face_points.clear();
            } else if (idx as usize) < points.len() {
                face_points.push(idx as usize);
            }
        }
        if let Some((point, normal, tri_idx, bary)) = best_hit {
            let face_id = ifs.face_id(tri_idx);
            self.push_hit_with_face_id(node, point, normal, best_t, tri_idx, Some(face_id), &bary);
        }
    }

    pub(super) fn pick_batched_mesh(
        &mut self,
        node: NodeId,
        batch: &rc3d_scene::node_data::BatchedMeshNode,
    ) {
        if !self.is_pickable() {
            return;
        }
        let parent = self.state.model_matrix();
        let mut best_t = f32::MAX;
        let mut best_hit: Option<(Vec3, Vec3, u32, Vec3)> = None;
        let mut tri_idx = 0u32;
        for inst in &batch.instances {
            if !inst.visible {
                continue;
            }
            let Some(geo) = batch.geometries.get(inst.geometry as usize) else {
                continue;
            };
            let model = parent * Mat4::from_cols_array_2d(&inst.transform);
            let start = geo.index_first as usize;
            let end = (start + geo.index_count as usize).min(batch.indices.len());
            let slice = &batch.indices[start..end];
            for tri in slice.chunks_exact(3) {
                let Some(p0) = batch.positions.get(tri[0] as usize) else {
                    tri_idx += 1;
                    continue;
                };
                let Some(p1) = batch.positions.get(tri[1] as usize) else {
                    tri_idx += 1;
                    continue;
                };
                let Some(p2) = batch.positions.get(tri[2] as usize) else {
                    tri_idx += 1;
                    continue;
                };
                let v0 = model.transform_point3(Vec3::from_array(*p0));
                let v1 = model.transform_point3(Vec3::from_array(*p1));
                let v2 = model.transform_point3(Vec3::from_array(*p2));
                if let Some((t, bary)) = self.ray.intersect_triangle(v0, v1, v2) {
                    if t > 0.001 && t < best_t {
                        best_t = t;
                        let point = self.ray.origin + self.ray.direction * t;
                        let c = (v1 - v0).cross(v2 - v0);
                        let normal = rc3d_core::utils::math::safe_normalize(c, Vec3::Y);
                        best_hit = Some((point, normal, tri_idx, bary));
                    }
                }
                tri_idx += 1;
            }
        }
        if let Some((point, normal, tri_idx, bary)) = best_hit {
            self.push_hit(node, point, normal, best_t, tri_idx, &bary);
        }
    }
}

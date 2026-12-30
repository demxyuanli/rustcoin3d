//! Render-side adapter for the canonical geometry data specification.
//!
//! The render pipeline never calls into a geometry engine or provider object.
//! It receives [`GeometrySpec`] documents and decodes them here into GPU-facing
//! vertex/index/edge buffers. Caching is keyed by the document's own identity
//! (`spec_id`, `source_revision`, schema version and content hash).

use rc3d_core::fidelity::GeometryFidelity;
use rc3d_core::geometry_spec::{GeometryPart, GeometrySpec, GeometrySpecKey};
use rc3d_core::Aabb;
use lru::LruCache;
use rayon::prelude::*;
use std::num::NonZeroUsize;
use std::sync::Arc;

use crate::vertex::Vertex;

/// Renderer-side decoded form of a [`GeometrySpec`].
#[derive(Clone, Debug)]
pub struct DecodedGeometrySpec {
    pub vertices: Arc<Vec<Vertex>>,
    pub indices: Arc<Vec<u32>>,
    pub edge_feature: Arc<Vec<[f32; 3]>>,
    pub edge_full: Arc<Vec<[f32; 3]>>,
    pub edge_silhouette: Arc<Vec<[f32; 3]>>,
    pub local_aabb: Aabb,
    pub fidelity: GeometryFidelity,
    pub parts: Vec<GeometryPart>,
    pub meshlet_data: Option<Arc<rc3d_mesh::MeshletData>>,
}

impl DecodedGeometrySpec {
    pub fn empty(fidelity: GeometryFidelity) -> Self {
        Self {
            vertices: Arc::new(Vec::new()),
            indices: Arc::new(Vec::new()),
            edge_feature: Arc::new(Vec::new()),
            edge_full: Arc::new(Vec::new()),
            edge_silhouette: Arc::new(Vec::new()),
            local_aabb: Aabb::empty(),
            fidelity,
            parts: Vec::new(),
            meshlet_data: None,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty() || self.indices.is_empty()
    }
}

/// Decode a canonical geometry document into renderer buffers.
///
/// This is the only place where the render side interprets the data contract;
/// it reads named [`GeometryVertex`](rc3d_core::geometry_spec::GeometryVertex)
/// fields and named edge sets, never the origin of the geometry.
pub fn decode_geometry_spec(spec: &GeometrySpec) -> DecodedGeometrySpec {
    if let Err(err) = spec.validate() {
        log::warn!("rejecting invalid GeometrySpec {}: {}", spec.spec_id, err);
        return DecodedGeometrySpec::empty(spec.fidelity);
    }
    let has_colors = spec.nodal_colors.len() == spec.vertices.len();
    let (indices_vec, flip_normals) = canonicalize_orientation(spec);
    let tri_count = indices_vec.len() / 3;
    let ((vertices, (edge_feature, edge_full)), meshlet_data) = rayon::join(
        || {
            rayon::join(
                || {
                    spec.vertices
                        .par_iter()
                        .enumerate()
                        .map(|(i, v)| Vertex {
                            position: v.position,
                            normal: if flip_normals {
                                [-v.normal[0], -v.normal[1], -v.normal[2]]
                            } else {
                                v.normal
                            },
                            texcoord: v.texcoord,
                            tangent: v.tangent,
                            color: if has_colors {
                                spec.nodal_colors[i]
                            } else {
                                [1.0; 4]
                            },
                        })
                        .collect::<Vec<Vertex>>()
                },
                || {
                    let edge_feature = Arc::new(spec.feature_edges());
                    let edge_full =
                        if spec.has_edge_set(rc3d_core::geometry_spec::EdgeSetKind::Wireframe) {
                            Arc::new(spec.wire_edges())
                        } else {
                            Arc::clone(&edge_feature)
                        };
                    (edge_feature, edge_full)
                },
            )
        },
        || {
            if tri_count > crate::shape_cache::MESHLET_TRIANGLE_THRESHOLD {
                let positions: Vec<[f32; 3]> = spec.vertices.par_iter().map(|v| v.position).collect();
                let normals: Vec<[f32; 3]> = spec
                    .vertices
                    .par_iter()
                    .map(|v| {
                        if flip_normals {
                            [-v.normal[0], -v.normal[1], -v.normal[2]]
                        } else {
                            v.normal
                        }
                    })
                    .collect();
                let texcoords: Vec<[f32; 2]> =
                    spec.vertices.par_iter().map(|v| v.texcoord).collect();
                let tangents: Vec<[f32; 4]> = spec.vertices.par_iter().map(|v| v.tangent).collect();
                let md = rc3d_mesh::build_meshlets_from_arrays_with_colors(
                    &positions,
                    &normals,
                    &texcoords,
                    &tangents,
                    has_colors.then_some(spec.nodal_colors.as_slice()),
                    &indices_vec,
                );
                Some(Arc::new(md))
            } else {
                None
            }
        },
    );
    let parts = if spec.parts.is_empty() {
        vec![GeometryPart {
            index_start: 0,
            index_count: spec.indices.len() as u32,
            material_slot: 0,
            face_id: 0,
        }]
    } else {
        spec.parts.clone()
    };
    DecodedGeometrySpec {
        vertices: Arc::new(vertices),
        indices: Arc::new(indices_vec),
        edge_feature,
        edge_full,
        edge_silhouette: Arc::new(spec.silhouette_edges()),
        local_aabb: spec.aabb(),
        fidelity: spec.fidelity,
        parts,
        meshlet_data,
    }
}

/// Make triangle winding agree with authored vertex normals, then orient closed
/// meshes outward (positive signed volume).
///
/// Section-cap stencil counting and back-face passes rely on outward CCW
/// winding (stencil increment/decrement assumes closed solids). Some producers
/// (notably OCCT B-Rep tessellation) emit inward-facing winding and normals
/// together; left alone, clipped solids produce inverted stencil counts and
/// lighting shades them from the inside.
///
/// Returns `(indices, flip_normals)`. When `flip_normals` is true the caller
/// must negate vertex normals so shading follows the outward winding.
fn canonicalize_orientation(spec: &GeometrySpec) -> (Vec<u32>, bool) {
    let mut indices = spec.indices.clone();
    let verts = &spec.vertices;
    if verts.is_empty() || indices.len() < 3 {
        return (indices, false);
    }
    indices.par_chunks_mut(3).for_each(|tri| {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= verts.len() || i1 >= verts.len() || i2 >= verts.len() {
            return;
        }
        let (v0, v1, v2) = (&verts[i0], &verts[i1], &verts[i2]);
        let e1 = [
            v1.position[0] - v0.position[0],
            v1.position[1] - v0.position[1],
            v1.position[2] - v0.position[2],
        ];
        let e2 = [
            v2.position[0] - v0.position[0],
            v2.position[1] - v0.position[1],
            v2.position[2] - v0.position[2],
        ];
        let geo = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let n = [
            v0.normal[0] + v1.normal[0] + v2.normal[0],
            v0.normal[1] + v1.normal[1] + v2.normal[1],
            v0.normal[2] + v1.normal[2] + v2.normal[2],
        ];
        let dot = geo[0] * n[0] + geo[1] * n[1] + geo[2] * n[2];
        if dot < 0.0 {
            tri.swap(1, 2);
        }
    });
    let center = if spec.bounds.is_empty() {
        [0.0; 3]
    } else {
        [
            0.5 * (spec.bounds.min[0] as f64 + spec.bounds.max[0] as f64),
            0.5 * (spec.bounds.min[1] as f64 + spec.bounds.max[1] as f64),
            0.5 * (spec.bounds.min[2] as f64 + spec.bounds.max[2] as f64),
        ]
    };
    let (volume, abs_volume) = indices
        .par_chunks(3)
        .map(|tri| {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= verts.len() || i1 >= verts.len() || i2 >= verts.len() {
                return (0.0, 0.0);
            }
            let p = |i: usize| {
                let q = verts[i].position;
                [
                    q[0] as f64 - center[0],
                    q[1] as f64 - center[1],
                    q[2] as f64 - center[2],
                ]
            };
            let (a, b, c) = (p(i0), p(i1), p(i2));
            let cx = b[1] * c[2] - b[2] * c[1];
            let cy = b[2] * c[0] - b[0] * c[2];
            let cz = b[0] * c[1] - b[1] * c[0];
            let signed = a[0] * cx + a[1] * cy + a[2] * cz;
            (signed, signed.abs())
        })
        .reduce(|| (0.0, 0.0), |x, y| (x.0 + y.0, x.1 + y.1));
    let flip_normals = volume < 0.0 && volume.abs() > abs_volume * 1e-4;
    if flip_normals {
        indices.par_chunks_mut(3).for_each(|tri| tri.swap(1, 2));
    }
    (indices, flip_normals)
}

/// Bounded cache of decoded geometry documents.
///
/// Keys come from the document itself, so the render side can invalidate or
/// refresh when a geometry producer delivers a new revision without knowing
/// the producer's type or implementation.
/// Default capacity: an assembly scene with thousands of shapes must fit in
/// one traversal, otherwise every frame misses the cache, re-decodes every
/// document and forces the renderer to re-upload every GPU mesh.
pub const DEFAULT_GEOMETRY_SPEC_CACHE_CAPACITY: usize = 8192;

#[derive(Debug)]
pub struct GeometrySpecCache {
    cache: LruCache<GeometrySpecKey, Arc<DecodedGeometrySpec>>,
}

impl Default for GeometrySpecCache {
    fn default() -> Self {
        Self::with_capacity(DEFAULT_GEOMETRY_SPEC_CACHE_CAPACITY)
    }
}

impl GeometrySpecCache {
    pub fn with_capacity(max_entries: usize) -> Self {
        Self {
            cache: LruCache::new(NonZeroUsize::new(max_entries.max(1)).unwrap()),
        }
    }

    pub fn len(&self) -> usize {
        self.cache.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cache.is_empty()
    }

    pub fn clear(&mut self) {
        self.cache.clear();
    }

    /// Remove every decoded entry belonging to `spec_id` (all revisions).
    pub fn invalidate_spec(&mut self, spec_id: u64) {
        let keys: Vec<GeometrySpecKey> = self
            .cache
            .iter()
            .filter(|(k, _)| k.spec_id == spec_id)
            .map(|(k, _)| *k)
            .collect();
        for key in keys {
            self.cache.pop(&key);
        }
    }

    /// Remove every revision of `spec_id` except `source_revision`.
    pub fn retain_revision(&mut self, spec_id: u64, source_revision: u64) {
        let keys: Vec<GeometrySpecKey> = self
            .cache
            .iter()
            .filter(|(k, _)| k.spec_id == spec_id && k.source_revision != source_revision)
            .map(|(k, _)| *k)
            .collect();
        for key in keys {
            self.cache.pop(&key);
        }
    }

    /// Return the decoded form of `spec`, decoding and caching it on first use.
    pub fn acquire(&mut self, spec: &GeometrySpec) -> (GeometrySpecKey, Arc<DecodedGeometrySpec>) {
        let key = spec.key();
        if let Some(hit) = self.cache.get(&key) {
            return (key, Arc::clone(hit));
        }
        let decoded = Arc::new(decode_geometry_spec(spec));
        self.cache.put(key, Arc::clone(&decoded));
        (key, decoded)
    }

    /// Insert a decoded document produced ahead of time (e.g. by a loader
    /// worker thread) so the first traversal hits the cache immediately.
    pub fn insert_decoded(&mut self, key: GeometrySpecKey, decoded: Arc<DecodedGeometrySpec>) {
        self.cache.put(key, decoded);
    }
}

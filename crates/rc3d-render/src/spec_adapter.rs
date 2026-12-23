//! Render-side adapter for the canonical geometry data specification.
//!
//! The render pipeline never calls into a geometry engine or provider object.
//! It receives [`GeometrySpec`] documents and decodes them here into GPU-facing
//! vertex/index/edge buffers. Caching is keyed by the document's own identity
//! (`spec_id`, `source_revision`, schema version and content hash).

use rc3d_core::fidelity::GeometryFidelity;
use rc3d_core::geometry_spec::{GeometryPart, GeometrySpec, GeometrySpecKey};
use rc3d_core::math::Vec3;
use rc3d_core::Aabb;
use std::collections::{HashMap, VecDeque};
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
    let vertices: Vec<Vertex> = spec
        .vertices
        .iter()
        .enumerate()
        .map(|(i, v)| Vertex {
            position: v.position,
            normal: v.normal,
            texcoord: v.texcoord,
            tangent: v.tangent,
            color: spec
                .nodal_colors
                .get(i)
                .copied()
                .unwrap_or([1.0; 4]),
        })
        .collect();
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
    // Large documents get the same meshlet acceleration as the legacy mesh
    // path so the spec path is feature-equivalent.
    let tri_count = spec.indices.len() / 3;
    let meshlet_data = if tri_count > crate::shape_cache::MESHLET_TRIANGLE_THRESHOLD {
        let positions: Vec<Vec3> = vertices
            .iter()
            .map(|v| Vec3::from_array(v.position))
            .collect();
        let normals: Vec<Vec3> = vertices.iter().map(|v| Vec3::from_array(v.normal)).collect();
        let texcoords: Vec<[f32; 2]> = vertices.iter().map(|v| v.texcoord).collect();
        let tangents: Vec<[f32; 4]> = vertices.iter().map(|v| v.tangent).collect();
        let md = rc3d_mesh::build_meshlets_from_mesh(
            &positions,
            &normals,
            &texcoords,
            &tangents,
            &spec.indices,
        );
        Some(Arc::new(md))
    } else {
        None
    };
    DecodedGeometrySpec {
        vertices: Arc::new(vertices),
        indices: Arc::new(spec.indices.clone()),
        edge_feature: Arc::new(spec.feature_edges()),
        edge_full: Arc::new(spec.wire_edges()),
        edge_silhouette: Arc::new(spec.silhouette_edges()),
        local_aabb: spec.aabb(),
        fidelity: spec.fidelity,
        parts,
        meshlet_data,
    }
}

/// Bounded cache of decoded geometry documents.
///
/// Keys come from the document itself, so the render side can invalidate or
/// refresh when a geometry producer delivers a new revision without knowing
/// the producer's type or implementation.
#[derive(Debug)]
pub struct GeometrySpecCache {
    entries: HashMap<GeometrySpecKey, Arc<DecodedGeometrySpec>>,
    order: VecDeque<GeometrySpecKey>,
    max_entries: usize,
}

impl Default for GeometrySpecCache {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            max_entries: 256,
        }
    }
}

impl GeometrySpecCache {
    pub fn with_capacity(max_entries: usize) -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            max_entries: max_entries.max(1),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
    }

    /// Remove every decoded entry belonging to `spec_id` (all revisions).
    pub fn invalidate_spec(&mut self, spec_id: u64) {
        self.entries.retain(|k, _| k.spec_id != spec_id);
        self.order.retain(|k| k.spec_id != spec_id);
    }

    /// Remove every revision of `spec_id` except `source_revision`.
    pub fn retain_revision(&mut self, spec_id: u64, source_revision: u64) {
        self.entries
            .retain(|k, _| k.spec_id != spec_id || k.source_revision == source_revision);
        self.order
            .retain(|k| k.spec_id != spec_id || k.source_revision == source_revision);
    }

    /// Return the decoded form of `spec`, decoding and caching it on first use.
    pub fn acquire(&mut self, spec: &GeometrySpec) -> (GeometrySpecKey, Arc<DecodedGeometrySpec>) {
        let key = spec.key();
        if let Some(hit) = self.entries.get(&key) {
            // Refresh recency for LRU ordering.
            if let Some(pos) = self.order.iter().position(|k| *k == key) {
                self.order.remove(pos);
                self.order.push_back(key);
            }
            return (key, Arc::clone(hit));
        }
        let decoded = Arc::new(decode_geometry_spec(spec));
        self.insert_decoded(key, Arc::clone(&decoded));
        (key, decoded)
    }

    fn insert_decoded(&mut self, key: GeometrySpecKey, decoded: Arc<DecodedGeometrySpec>) {
        while self.entries.len() >= self.max_entries {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            self.entries.remove(&oldest);
        }
        self.entries.insert(key, decoded);
        self.order.push_back(key);
    }
}

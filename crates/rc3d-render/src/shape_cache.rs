//! Shape caching module for efficient GPU mesh reuse.
//!
//! Provides shape key hashing and caching for primitive shapes (Cube, Sphere, Cone, Cylinder)
//! and indexed face sets to avoid redundant tessellation.

use rc3d_core::Aabb;
use rc3d_mesh::fidelity::GeometryFidelity;
use rc3d_mesh::MeshletData;
use std::sync::Arc;

use crate::vertex::Vertex;

/// Shape key for mesh caching - uniquely identifies a geometric shape.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ShapeKey {
    Cube {
        w: u32,
        h: u32,
        d: u32,
    },
    Sphere {
        r: u32,
        slices: u32,
        stacks: u32,
    },
    Cone {
        r: u32,
        h: u32,
        segments: u32,
    },
    Cylinder {
        r: u32,
        h: u32,
        segments: u32,
    },
    Torus {
        major_r: u32,
        minor_r: u32,
        major_segments: u32,
        minor_segments: u32,
    },
    IndexedFaceSet {
        node: u64,
        coord_len: u32,
        coord_index_len: u32,
        /// Full-content hash of coord points + indices + texcoords + normals.
        /// Replaces sampled first/last signatures — any data change invalidates cache.
        content_hash: u64,
        tex_len: u32,
        normal_len: u32,
    },
    BatchedMesh {
        node: u64,
        vert_len: u32,
        index_len: u32,
        content_hash: u64,
    },
    Quad {
        w: u32,
        h: u32,
    },
}

/// Cached renderable shape together with the provenance of its geometry.
#[derive(Clone, Debug)]
pub struct CachedShapeData {
    pub vertices: Arc<Vec<Vertex>>,
    pub indices: Arc<Vec<u32>>,
    pub edge_feature: Arc<Vec<[f32; 3]>>,
    pub edge_full: Arc<Vec<[f32; 3]>>,
    pub edge_silhouette: Arc<Vec<[f32; 3]>>,
    pub local_aabb: Aabb,
    pub meshlet_data: Option<Arc<MeshletData>>,
    pub fidelity: GeometryFidelity,
}

impl CachedShapeData {
    pub fn empty(fidelity: GeometryFidelity) -> Self {
        Self {
            vertices: Arc::new(Vec::new()),
            indices: Arc::new(Vec::new()),
            edge_feature: Arc::new(Vec::new()),
            edge_full: Arc::new(Vec::new()),
            edge_silhouette: Arc::new(Vec::new()),
            local_aabb: Aabb::empty(),
            meshlet_data: None,
            fidelity,
        }
    }
}

/// Maximum number of edge positions to prevent memory exhaustion.
pub const MAX_EDGE_POSITIONS: usize = 50_000_000;

/// Triangle count threshold above which meshlet generation is skipped.
/// Default 500K. For GPUs with >8GB VRAM, this can be raised at runtime.
pub const MESHLET_TRIANGLE_THRESHOLD: usize = 500_000;

/// Runtime-configurable meshlet triangle threshold (0 = use default).
#[allow(clippy::incompatible_msrv)]
static MESHLET_THRESHOLD_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Get the effective meshlet triangle threshold.
pub fn meshlet_triangle_threshold() -> usize {
    let ov = MESHLET_THRESHOLD_OVERRIDE.load(std::sync::atomic::Ordering::SeqCst);
    if ov > 0 { ov } else { MESHLET_TRIANGLE_THRESHOLD }
}

/// Set a runtime override for the meshlet triangle threshold.
/// Set to 0 to restore the default.
pub fn set_meshlet_triangle_threshold(max_tris: usize) {
    MESHLET_THRESHOLD_OVERRIDE.store(max_tris, std::sync::atomic::Ordering::SeqCst);
}

/// Runtime-configurable feature edge crease angle (degrees).
/// Default 30°. Set via `set_feature_crease_angle`.
#[allow(clippy::incompatible_msrv)]
static FEATURE_CREASE_ANGLE_BITS: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(30.0f32.to_bits());

/// Get the current feature edge crease angle in degrees.
pub fn feature_crease_angle() -> f32 {
    f32::from_bits(FEATURE_CREASE_ANGLE_BITS.load(std::sync::atomic::Ordering::SeqCst))
}

/// Set the feature edge crease angle in degrees.
pub fn set_feature_crease_angle(deg: f32) {
    FEATURE_CREASE_ANGLE_BITS.store(deg.to_bits(), std::sync::atomic::Ordering::SeqCst);
}

/// Clamp edge positions to MAX_EDGE_POSITIONS to prevent memory issues.
/// Returns an empty Arc if the input exceeds the limit.
pub fn clamp_edge_positions(arc: Arc<Vec<[f32; 3]>>) -> Arc<Vec<[f32; 3]>> {
    if arc.len() > MAX_EDGE_POSITIONS {
        Arc::new(Vec::new())
    } else {
        arc
    }
}

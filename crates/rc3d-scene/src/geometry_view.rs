//! CPU-side geometry resolution shared by non-render consumers.
//!
//! Bounds, picking, intersection detection and exporters consume the canonical
//! [`GeometrySpec`] data document attached to an `IndexedFaceSetNode` first.
//! Only when no document is attached do they use the legacy Coordinate3 +
//! `coord_index` path in their own visitor implementations.

use rc3d_core::geometry_spec::{GeometrySpec, GeometrySpecError};
use rc3d_core::math::Vec3;
use rc3d_core::Aabb;

/// Unpacked triangle geometry resolved from a data-spec document.
#[derive(Clone, Debug)]
pub struct ResolvedFaceSet {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub texcoords: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    pub aabb: Aabb,
}

impl ResolvedFaceSet {
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

/// Validate and unpack a [`GeometrySpec`] into plain arrays for CPU queries.
pub fn resolve_face_set_from_spec(
    spec: &GeometrySpec,
) -> Result<ResolvedFaceSet, GeometrySpecError> {
    spec.validate()?;
    let positions = spec
        .vertices
        .iter()
        .map(|v| Vec3::from_array(v.position))
        .collect();
    let normals = spec
        .vertices
        .iter()
        .map(|v| Vec3::from_array(v.normal))
        .collect();
    let texcoords = spec.vertices.iter().map(|v| v.texcoord).collect();
    Ok(ResolvedFaceSet {
        positions,
        normals,
        texcoords,
        indices: spec.indices.clone(),
        aabb: spec.aabb(),
    })
}

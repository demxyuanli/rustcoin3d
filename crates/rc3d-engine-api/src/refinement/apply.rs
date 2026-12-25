//! Response validation and scene-node writes for GeometrySpec refinement.

use rc3d_core::geometry_spec::{GeometrySpec, GeometrySpecError, RefinementMode};
use rc3d_core::math::Vec3;
use rc3d_core::NodeId;
use rc3d_scene::node_data::NodeData;
use rc3d_scene::node_entry::dirty_flags::GEOMETRY;
use rc3d_scene::SceneGraph;

/// Result of feeding a geometry-side response back into the runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefinementApplyOutcome {
    /// A new revision was validated and written into the scene node.
    Applied {
        node: NodeId,
        spec_id: u64,
        source_revision: u64,
    },
    /// The response had identical rendering content; the node was not dirtied.
    Unchanged { node: NodeId, spec_id: u64 },
    /// Unknown request id, superseded request, or node no longer matches.
    Stale,
    /// Response `spec_id` did not match the refined document.
    SpecIdMismatch { expected: u64, found: u64 },
    /// Response document failed [`GeometrySpec::validate`].
    InvalidSpec(GeometrySpecError),
}

impl RefinementApplyOutcome {
    pub fn is_applied(&self) -> bool {
        matches!(self, Self::Applied { .. })
    }
}

pub(super) struct SpecInfo {
    pub(super) spec_id: u64,
    pub(super) source_revision: u64,
    pub(super) content_hash: u64,
    pub(super) aabb: rc3d_core::Aabb,
}

pub(super) fn node_spec_info(graph: &SceneGraph, node: NodeId) -> Option<SpecInfo> {
    let entry = graph.get(node)?;
    let NodeData::IndexedFaceSet(ifs) = &entry.data else {
        return None;
    };
    let spec = ifs.geometry_spec.as_ref()?;
    if spec.refinement != RefinementMode::ScreenSpace {
        return None;
    }
    Some(SpecInfo {
        spec_id: spec.spec_id,
        source_revision: spec.source_revision,
        content_hash: spec.content_hash(),
        aabb: spec.aabb(),
    })
}

pub(super) fn apply_or_reject_returned(
    info: &SpecInfo,
    mut returned: GeometrySpec,
) -> Result<Option<GeometrySpec>, RefinementApplyOutcome> {
    if let Err(err) = returned.validate() {
        return Err(RefinementApplyOutcome::InvalidSpec(err));
    }
    if returned.spec_id == 0 {
        returned.spec_id = info.spec_id;
    } else if returned.spec_id != info.spec_id {
        return Err(RefinementApplyOutcome::SpecIdMismatch {
            expected: info.spec_id,
            found: returned.spec_id,
        });
    }
    if returned.content_hash() == info.content_hash {
        return Ok(None);
    }
    if returned.source_revision == info.source_revision {
        returned.source_revision = info.source_revision.wrapping_add(1);
        returned.invalidate_key_cache();
    }
    Ok(Some(returned))
}

/// Write a refined document back into the scene node, keeping legacy mirror
/// fields and same-scope legacy property siblings in sync.
pub fn apply_refined_spec(graph: &mut SceneGraph, node: NodeId, spec: GeometrySpec) -> bool {
    if spec.validate().is_err() {
        return false;
    }
    let coord_index: Vec<i32> = spec
        .indices
        .chunks_exact(3)
        .flat_map(|tri| [tri[0] as i32, tri[1] as i32, tri[2] as i32, -1])
        .collect();
    let positions: Vec<Vec3> = spec
        .vertices
        .iter()
        .map(|v| Vec3::from_array(v.position))
        .collect();
    let normals: Vec<Vec3> = spec
        .vertices
        .iter()
        .map(|v| Vec3::from_array(v.normal))
        .collect();
    let uvs: Vec<[f32; 2]> = spec.vertices.iter().map(|v| v.texcoord).collect();
    let feature_edges = spec.feature_edges();
    let wire_edges = spec.wire_edges();
    let fidelity = spec.fidelity;

    let Some(entry) = graph.get_mut(node) else {
        return false;
    };
    let NodeData::IndexedFaceSet(ifs) = &mut entry.data else {
        return false;
    };
    ifs.coord_index = coord_index;
    ifs.fidelity = Some(fidelity);
    ifs.feature_edges = feature_edges;
    ifs.wire_edges = wire_edges;
    ifs.geometry_spec = Some(spec);
    entry.dirty_flags |= GEOMETRY;
    let parent = entry.parent;

    if let Some(parent_id) = parent {
        let siblings: Vec<NodeId> = graph
            .get(parent_id)
            .map(|e| e.children.clone())
            .unwrap_or_default();
        let mut updated_coord = false;
        let mut updated_normal = false;
        let mut updated_tex = false;
        for sibling in siblings {
            if sibling == node {
                continue;
            }
            let Some(sibling_entry) = graph.get_mut(sibling) else {
                continue;
            };
            match &mut sibling_entry.data {
                NodeData::Coordinate3(coord) if !updated_coord => {
                    coord.point = positions.clone();
                    sibling_entry.dirty_flags |= GEOMETRY;
                    updated_coord = true;
                }
                NodeData::Normal(normal) if !updated_normal => {
                    normal.vector = normals.clone();
                    sibling_entry.dirty_flags |= GEOMETRY;
                    updated_normal = true;
                }
                NodeData::TextureCoordinate2(tex) if !updated_tex => {
                    tex.point = uvs.clone();
                    sibling_entry.dirty_flags |= GEOMETRY;
                    updated_tex = true;
                }
                _ => {}
            }
        }
    }
    true
}

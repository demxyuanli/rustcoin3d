//! File/codec transport for the canonical [`GeometrySpec`] data contract.
//!
//! Geometry engines (including external B-Rep kernels) can emit this document
//! without linking against the renderer; `rustcoin3d` reads it from disk, a
//! pipe or shared memory and feeds it to the render-side decoder.

use rc3d_core::fidelity::GeometryFidelity;
use rc3d_core::geometry_spec::{
    GeometryPart, GeometrySpec, GeometrySpecRequestDocument, GeometrySpecResponseDocument,
};
use rc3d_core::math::Vec3;
use rc3d_mesh::fidelity::{mesh_to_geometry_spec, MeshSpecOptions};
use rc3d_mesh::topology::TriangleMesh;
use rc3d_scene::node_data::{IndexedFaceSetNode, SeparatorNode};
use rc3d_scene::{NodeData, SceneGraph};
use rayon::prelude::*;
use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum GeometrySpecIoError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid geometry spec: {0}")]
    Invalid(String),
}

/// Serialize a geometry document into the transport JSON representation.
pub fn serialize_geometry_spec(spec: &GeometrySpec) -> Result<String, GeometrySpecIoError> {
    spec.validate().map_err(|e| GeometrySpecIoError::Invalid(e.to_string()))?;
    Ok(serde_json::to_string(spec)?)
}

/// Parse and validate a geometry document from JSON.
pub fn parse_geometry_spec_json(text: &str) -> Result<GeometrySpec, GeometrySpecIoError> {
    let spec: GeometrySpec = serde_json::from_str(text)?;
    spec.validate()
        .map_err(|e| GeometrySpecIoError::Invalid(e.to_string()))?;
    Ok(spec)
}

/// Read a geometry document from disk.
pub fn read_geometry_spec_file(path: &Path) -> Result<GeometrySpec, GeometrySpecIoError> {
    let text = std::fs::read_to_string(path)?;
    parse_geometry_spec_json(&text)
}

/// Write a geometry document to disk.
pub fn write_geometry_spec_file(
    path: &Path,
    spec: &GeometrySpec,
) -> Result<(), GeometrySpecIoError> {
    let text = serialize_geometry_spec(spec)?;
    std::fs::write(path, text)?;
    Ok(())
}

/// Wrap a geometry document into a minimal scene graph so the render side and
/// all CPU queries consume the same data node.
pub fn geometry_spec_to_scene_graph(spec: GeometrySpec) -> SceneGraph {
    let mut graph = SceneGraph::new();
    let root = graph.add_root(NodeData::Separator(SeparatorNode));
    graph.add_child(
        root,
        NodeData::IndexedFaceSet(IndexedFaceSetNode::from_geometry_spec(spec)),
    );
    graph
}

/// Read a geometry document from disk and wrap it into a scene graph.
pub fn load_geometry_spec_scene(path: &Path) -> Result<SceneGraph, GeometrySpecIoError> {
    let spec = read_geometry_spec_file(path)?;
    Ok(geometry_spec_to_scene_graph(spec))
}

/// Serialize a refinement request document for a worker/IPC/file transport.
pub fn serialize_geometry_spec_request(
    doc: &GeometrySpecRequestDocument,
) -> Result<String, GeometrySpecIoError> {
    Ok(serde_json::to_string(doc)?)
}

/// Parse a refinement request document from JSON.
pub fn parse_geometry_spec_request_json(
    text: &str,
) -> Result<GeometrySpecRequestDocument, GeometrySpecIoError> {
    let doc: GeometrySpecRequestDocument = serde_json::from_str(text)?;
    if !doc.request.quality_scale.is_finite() || doc.request.quality_scale <= 0.0 {
        return Err(GeometrySpecIoError::Invalid(
            "request quality_scale must be finite and positive".to_string(),
        ));
    }
    Ok(doc)
}

/// Write a refinement request document to disk.
pub fn write_geometry_spec_request_file(
    path: &Path,
    doc: &GeometrySpecRequestDocument,
) -> Result<(), GeometrySpecIoError> {
    let text = serialize_geometry_spec_request(doc)?;
    std::fs::write(path, text)?;
    Ok(())
}

/// Read a refinement request document from disk.
pub fn read_geometry_spec_request_file(
    path: &Path,
) -> Result<GeometrySpecRequestDocument, GeometrySpecIoError> {
    let text = std::fs::read_to_string(path)?;
    parse_geometry_spec_request_json(&text)
}

/// Serialize a refinement response document for a worker/IPC/file transport.
pub fn serialize_geometry_spec_response(
    doc: &GeometrySpecResponseDocument,
) -> Result<String, GeometrySpecIoError> {
    doc.spec
        .validate()
        .map_err(|e| GeometrySpecIoError::Invalid(e.to_string()))?;
    Ok(serde_json::to_string(doc)?)
}

/// Parse and validate a refinement response document from JSON.
pub fn parse_geometry_spec_response_json(
    text: &str,
) -> Result<GeometrySpecResponseDocument, GeometrySpecIoError> {
    let doc: GeometrySpecResponseDocument = serde_json::from_str(text)?;
    doc.spec
        .validate()
        .map_err(|e| GeometrySpecIoError::Invalid(e.to_string()))?;
    Ok(doc)
}

/// Write a refinement response document to disk.
pub fn write_geometry_spec_response_file(
    path: &Path,
    doc: &GeometrySpecResponseDocument,
) -> Result<(), GeometrySpecIoError> {
    let text = serialize_geometry_spec_response(doc)?;
    std::fs::write(path, text)?;
    Ok(())
}

/// Read a refinement response document from disk.
pub fn read_geometry_spec_response_file(
    path: &Path,
) -> Result<GeometrySpecResponseDocument, GeometrySpecIoError> {
    let text = std::fs::read_to_string(path)?;
    parse_geometry_spec_response_json(&text)
}

/// Indexed mesh arrays handed to the importer-side geometry data adapter.
pub struct ImportedMeshSpecInput<'a> {
    pub positions: &'a [Vec3],
    /// Authored vertex normals; preserved verbatim when they align with positions.
    pub normals: Option<&'a [Vec3]>,
    pub texcoords: Option<&'a [[f32; 2]]>,
    /// Triangle index buffer (triples).
    pub indices: &'a [u32],
    /// Optional per-triangle material slot used to build geometry parts.
    pub material_slots: Option<&'a [u32]>,
    /// True when positions are already spatially deduplicated by the importer.
    pub positions_welded: bool,
}

/// Compact consecutive per-triangle material slots into index-buffer parts.
pub fn parts_from_triangle_slots(slots: &[u32]) -> Vec<GeometryPart> {
    if slots.is_empty() {
        return Vec::new();
    }
    let mut parts = Vec::new();
    let mut start_tri = 0usize;
    let mut current = slots[0];
    for (i, &slot) in slots.iter().enumerate().skip(1) {
        if slot != current {
            parts.push(GeometryPart {
                index_start: (start_tri * 3) as u32,
                index_count: ((i - start_tri) * 3) as u32,
                material_slot: current,
                face_id: current,
            });
            start_tri = i;
            current = slot;
        }
    }
    parts.push(GeometryPart {
        index_start: (start_tri * 3) as u32,
        index_count: ((slots.len() - start_tri) * 3) as u32,
        material_slot: current,
        face_id: current,
    });
    parts
}

/// Build an imported-mesh [`GeometrySpec`] from indexed triangle arrays.
///
/// Authored normals and texture coordinates are preserved when they align
/// with the vertex array; otherwise normals are crease-split and feature edges
/// are derived from welded mesh topology.
pub fn geometry_spec_from_imported_mesh(input: ImportedMeshSpecInput<'_>) -> GeometrySpec {
    let empty_fidelity = GeometryFidelity::imported_mesh(false);
    if input.positions.is_empty() || input.indices.len() < 3 {
        return GeometrySpec::new(0, 0, empty_fidelity);
    }

    let vertex_count = input.positions.len();
    let valid_length = input.indices.len() % 3 == 0
        && input
            .indices
            .par_iter()
            .all(|&i| (i as usize) < vertex_count);
    let mut cleaned_indices;
    let mut cleaned_slots;
    let mut indices = input.indices;
    let mut slots = input.material_slots.filter(|s| s.len() == input.indices.len() / 3);
    if !valid_length {
        cleaned_indices = Vec::with_capacity(input.indices.len());
        cleaned_slots = input.material_slots.map(|_| Vec::new());
        for (tri_idx, tri) in input.indices.chunks_exact(3).enumerate() {
            if tri.iter().all(|&i| (i as usize) < vertex_count) {
                cleaned_indices.extend_from_slice(tri);
                if let (Some(src), Some(dst)) = (input.material_slots, cleaned_slots.as_mut()) {
                    if tri_idx < src.len() {
                        dst.push(src[tri_idx]);
                    }
                }
            }
        }
        if cleaned_indices.len() < 3 {
            return GeometrySpec::new(0, 0, empty_fidelity);
        }
        indices = &cleaned_indices;
        slots = cleaned_slots.as_deref();
    }

    let authored_normals = input
        .normals
        .is_some_and(|n| !n.is_empty() && n.len() == vertex_count);
    let authored_normal_slice = if authored_normals {
        input.normals
    } else {
        None
    };
    let mut mesh = TriangleMesh::from_indexed_for_spec(
        input.positions,
        indices,
        authored_normal_slice,
        input.texcoords,
        input.positions_welded,
    );
    let has_texcoords = input.texcoords.is_some_and(|tc| {
        tc.len() == vertex_count && tc.par_iter().any(|uv| uv[0] != 0.0 || uv[1] != 0.0)
    });
    if authored_normals || has_texcoords {
        mesh.compute_tangents();
    }
    let fidelity = GeometryFidelity::imported_mesh(authored_normals);
    let defaults = MeshSpecOptions::default();
    let options = MeshSpecOptions {
        // Keep mesh-derived feature lines consistent with shading: a facet
        // whose dihedral angle is smoothed by the normal crease angle must not
        // be crossed by a dark overlay line (coarse low-poly cylinders/spheres
        // would otherwise render as a wireframe on top of smooth shading).
        feature_crease_angle_deg: defaults.crease_angle_deg,
        ..defaults
    };
    let mut spec = mesh_to_geometry_spec(&mesh, fidelity, &options);
    if let Some(slots) = slots {
        if slots.len() == indices.len() / 3 {
            spec.parts = parts_from_triangle_slots(slots);
        }
    }
    spec
}

/// Unpack a validated geometry document into triangle position triples.
/// Returns an error when indices or attributes fail validation.
pub fn geometry_spec_triangle_positions(
    spec: &GeometrySpec,
) -> Result<Vec<[[f32; 3]; 3]>, rc3d_core::geometry_spec::GeometrySpecError> {
    spec.validate()?;
    let mut out = Vec::with_capacity(spec.indices.len() / 3);
    for tri in spec.indices.chunks_exact(3) {
        let p0 = spec.vertices[tri[0] as usize].position;
        let p1 = spec.vertices[tri[1] as usize].position;
        let p2 = spec.vertices[tri[2] as usize].position;
        out.push([p0, p1, p2]);
    }
    Ok(out)
}

/// Attach a canonical geometry document to an `IndexedFaceSetNode` and keep
/// its legacy mirror fields in sync. Legacy `Coordinate3` siblings stay
/// untouched so existing scene structure (skinning, LOD, inspection) remains
/// intact while render and CPU queries consume the spec.
pub fn attach_geometry_spec_to_node(ifs: &mut IndexedFaceSetNode, spec: GeometrySpec) {
    ifs.fidelity = Some(spec.fidelity);
    ifs.feature_edges = spec.feature_edges();
    ifs.wire_edges = spec.wire_edges();
    ifs.geometry_spec = Some(spec);
}

//! # rc3d-io — File Format Import/Export
//!
//! Mesh and CAD exchange layer: STL/OBJ/glTF/FBX import, GeometrySpec
//! transport codecs, and STEP B-Rep import through the dogs kernel.

pub mod fbx;
pub mod geometry_spec;
pub mod gltf;
pub mod obj;
pub mod step;
pub mod step_refine;
pub mod step_style;
pub mod stl;
mod draco;
mod ktx2;

pub use fbx::{parse_fbx_file, parse_fbx_file_with_progress, FbxError};
pub use geometry_spec::{
    attach_geometry_spec_to_node, geometry_spec_from_imported_mesh,
    geometry_spec_to_scene_graph, geometry_spec_triangle_positions, load_geometry_spec_scene,
    parse_geometry_spec_json, parse_geometry_spec_request_json,
    parse_geometry_spec_response_json, parts_from_triangle_slots, read_geometry_spec_file,
    read_geometry_spec_request_file, read_geometry_spec_response_file,
    serialize_geometry_spec, serialize_geometry_spec_request, serialize_geometry_spec_response,
    write_geometry_spec_file, write_geometry_spec_request_file,
    write_geometry_spec_response_file, GeometrySpecIoError, ImportedMeshSpecInput,
};
pub use gltf::{parse_gltf_file, parse_gltf_file_with_progress, GltfError};
pub use obj::{
    parse_obj, parse_obj_file, parse_obj_file_with_progress, parse_obj_with_base,
    serialize_obj_from_spec, write_obj_spec, ObjError,
};
pub use step::{
    convert_model_shape_to_geometry_spec, convert_model_shape_with_deflection,
    convert_shape_parts_with_styles, convert_shape_to_geometry_spec,
    convert_shape_to_geometry_spec_with_styles, convert_shape_with_deflection,
    convert_shape_with_deflection_and_styles, parse_step_file,
    parse_step_file_with_options, parse_step_file_with_options_and_progress, parse_step_model,
    resolve_step_deflection, step_shape_spec_id, BRepModel, ConvertedShape, EdgeStats, ModelShape,
    ShapeConversionStats, DEFAULT_STEP_ANGULAR_DEFLECTION_DEG, StepDeflection, StepError,
    StepImportOptions, TopoShape,
};
pub use step_style::{snapshot_model_styles, ShapeStyleSnapshot};
pub use step_refine::{
    parse_step_file_with_session, parse_step_file_with_session_progress,
    screen_space_step_deflection, step_refinement_revision, StepRefinementOptions,
    StepRefinementSession,
};
pub use stl::{
    parse_stl, parse_stl_file, parse_stl_file_with_progress, parse_stl_triangles, write_ascii_stl,
    write_ascii_stl_spec, write_binary_stl, write_binary_stl_spec, StlError,
};

use std::path::Path;
use rc3d_scene::SceneGraph;

/// Progress callback for importers: fraction in `[0, 1]` and a stage label.
pub type ImportProgress<'a> = &'a (dyn Fn(f32, &str) + Sync);

#[derive(Debug, thiserror::Error)]
pub enum ImportError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("STL error: {0}")]
    Stl(#[from] StlError),
    #[error("OBJ error: {0}")]
    Obj(#[from] ObjError),
    #[error("glTF error: {0}")]
    Gltf(#[from] GltfError),
    #[error("FBX error: {0}")]
    Fbx(#[from] FbxError),
    #[error("STEP error: {0}")]
    Step(#[from] StepError),
    #[error("Unknown format: {0}")]
    UnknownFormat(String),
}

pub fn import_file(path: &Path) -> Result<SceneGraph, ImportError> {
    import_file_with_progress(path, &|_, _| {})
}

pub fn import_file_with_progress(
    path: &Path,
    progress: ImportProgress<'_>,
) -> Result<SceneGraph, ImportError> {
    let ext = path.extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();

    match ext.as_str() {
        "stl" => Ok(parse_stl_file_with_progress(path, progress)?),
        "obj" => Ok(parse_obj_file_with_progress(path, progress)?),
        "gltf" | "glb" => Ok(parse_gltf_file_with_progress(path, progress)?),
        "fbx" => Ok(parse_fbx_file_with_progress(path, progress)?),
        "step" | "stp" => Ok(parse_step_file_with_options_and_progress(
            path,
            StepImportOptions::default(),
            progress,
        )?),
        _ => Err(ImportError::UnknownFormat(ext)),
    }
}

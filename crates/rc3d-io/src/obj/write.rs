use std::path::Path;

use super::ObjError;

/// Serialize a canonical geometry document into Wavefront OBJ text.
///
/// Vertex attributes are emitted verbatim and material partitions
/// (`GeometryPart.material_slot`) become `usemtl material_N` runs.
pub fn serialize_obj_from_spec(
    spec: &rc3d_core::geometry_spec::GeometrySpec,
) -> Result<String, rc3d_core::geometry_spec::GeometrySpecError> {
    spec.validate()?;
    let mut out = String::new();
    out.push_str("# rc3d GeometrySpec OBJ export\n");
    for v in &spec.vertices {
        out.push_str(&format!(
            "v {:.6} {:.6} {:.6}\n",
            v.position[0], v.position[1], v.position[2]
        ));
    }
    let has_uv = spec
        .vertices
        .iter()
        .any(|v| v.texcoord[0] != 0.0 || v.texcoord[1] != 0.0);
    if has_uv {
        for v in &spec.vertices {
            out.push_str(&format!("vt {:.6} {:.6}\n", v.texcoord[0], v.texcoord[1]));
        }
    }
    let has_normals = spec.vertices.iter().any(|v| {
        let n = v.normal;
        n[0] * n[0] + n[1] * n[1] + n[2] * n[2] > 1e-12
    });
    if has_normals {
        for v in &spec.vertices {
            let n = v.normal;
            let valid = n[0] * n[0] + n[1] * n[1] + n[2] * n[2] > 1e-12;
            let (nx, ny, nz) = if valid {
                (n[0], n[1], n[2])
            } else {
                (0.0, 1.0, 0.0)
            };
            out.push_str(&format!("vn {:.6} {:.6} {:.6}\n", nx, ny, nz));
        }
    }
    let tri_count = spec.indices.len() / 3;
    let mut current_slot: Option<u32> = None;
    let has_parts = !spec.parts.is_empty();
    for tri in 0..tri_count {
        let slot = spec
            .part_for_index((tri * 3) as u32)
            .map(|p| p.material_slot)
            .unwrap_or(0);
        if has_parts && current_slot != Some(slot) {
            out.push_str(&format!("usemtl material_{slot}\n"));
            current_slot = Some(slot);
        }
        let i0 = spec.indices[tri * 3] as usize + 1;
        let i1 = spec.indices[tri * 3 + 1] as usize + 1;
        let i2 = spec.indices[tri * 3 + 2] as usize + 1;
        match (has_normals, has_uv) {
            (true, true) => out.push_str(&format!(
                "f {i0}/{i0}/{i0} {i1}/{i1}/{i1} {i2}/{i2}/{i2}\n"
            )),
            (true, false) => {
                out.push_str(&format!("f {i0}//{i0} {i1}//{i1} {i2}//{i2}\n"))
            }
            (false, true) => out.push_str(&format!("f {i0}/{i0} {i1}/{i1} {i2}/{i2}\n")),
            (false, false) => out.push_str(&format!("f {i0} {i1} {i2}\n")),
        }
    }
    Ok(out)
}

/// Write a canonical geometry document as a Wavefront OBJ file.
pub fn write_obj_spec(
    path: &Path,
    spec: &rc3d_core::geometry_spec::GeometrySpec,
) -> Result<(), ObjError> {
    let text = serialize_obj_from_spec(spec).map_err(|e| ObjError::Spec(e.to_string()))?;
    std::fs::write(path, text)?;
    Ok(())
}

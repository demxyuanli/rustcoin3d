use std::collections::HashMap;
use std::path::Path;

use rayon::prelude::*;
use rc3d_core::math::Vec3;
use rc3d_core::utils::hash::FastHashMap;
use rc3d_scene::{NodeData, SceneGraph};
use rc3d_scene::node_data::{
    Coordinate3Node, FaceMaterialGroup, IndexedFaceSetNode, MaterialNode, NormalNode, SeparatorNode,
    TextureCoordinate2Node,
};

use super::lex::{parse_face_with_uv, parse_vec3, parse_vt, FaceCorner};
use super::ObjError;

#[derive(Debug, Clone, Copy)]
struct FaceRec {
    corner_start: u32,
    corner_count: u32,
    material: u32,
}

struct ObjChunk {
    positions: Vec<Vec3>,
    texcoords: Vec<[f32; 2]>,
    normals: Vec<Vec3>,
    faces: Vec<FaceRec>,
    corners_flat: Vec<FaceCorner>,
    mtllib: Option<String>,
    mat_events: Vec<(u32, String)>,
}

const PARALLEL_OBJ_BYTES: usize = 1 << 20;

pub fn parse_obj_file(path: &Path) -> Result<SceneGraph, ObjError> {
    parse_obj_file_with_progress(path, &|_, _| {})
}

pub fn parse_obj_file_with_progress(
    path: &Path,
    progress: crate::ImportProgress<'_>,
) -> Result<SceneGraph, ObjError> {
    progress(0.02, "Reading OBJ");
    let text = std::fs::read_to_string(path)?;
    progress(0.08, "Parsing OBJ");
    parse_obj_with_base_progress(&text, path.parent(), progress)
}

pub fn parse_obj(text: &str) -> Result<SceneGraph, ObjError> {
    parse_obj_with_base(text, None)
}

pub fn parse_obj_with_base(text: &str, base_dir: Option<&Path>) -> Result<SceneGraph, ObjError> {
    parse_obj_with_base_progress(text, base_dir, &|_, _| {})
}

fn parse_obj_with_base_progress(
    text: &str,
    base_dir: Option<&Path>,
    progress: crate::ImportProgress<'_>,
) -> Result<SceneGraph, ObjError> {
    let parsed = parse_obj_document(text, progress)?;
    progress(0.44, "Expanding OBJ faces");
    let (exp_positions, exp_tex, exp_normals, coord_index, tri_slots) = expand_faces_with_uv(
        &parsed.positions,
        &parsed.texcoords,
        &parsed.normals,
        &parsed.faces,
        &parsed.corners_flat,
    )?;
    progress(0.60, "Building mesh");

    let mut materials = placeholder_materials(&parsed.mat_order);
    if let (Some(lib), Some(dir)) = (parsed.mtllib.as_deref(), base_dir) {
        let mtl_path = dir.join(lib);
        if let Ok(mtl_text) = std::fs::read_to_string(&mtl_path) {
            apply_mtl(
                &mut materials,
                &parsed.mat_order,
                &mtl_text,
                mtl_path.parent().unwrap_or(dir),
            );
        }
    }

    let tri_indices = rc3d_mesh::tri_indices_from_coord_index(&coord_index);
    progress(0.66, "Building geometry spec");
    let multi_material = materials.len() > 1;
    let spec = crate::geometry_spec::geometry_spec_from_imported_mesh(
        crate::geometry_spec::ImportedMeshSpecInput {
            positions: &exp_positions,
            normals: if exp_normals.is_empty() {
                None
            } else {
                Some(&exp_normals)
            },
            texcoords: Some(&exp_tex),
            indices: &tri_indices,
            material_slots: if multi_material {
                Some(&tri_slots)
            } else {
                None
            },
            positions_welded: false,
        },
    );

    let mut graph = SceneGraph::new();
    let root = graph.add_root(NodeData::Separator(SeparatorNode));
    let default_mat = materials.first().cloned().unwrap_or_else(|| MaterialNode {
        diffuse_color: Vec3::new(0.9, 0.9, 0.9),
        ambient_color: Vec3::new(0.25, 0.25, 0.25),
        specular_color: Vec3::new(0.04, 0.04, 0.04),
        shininess: 64.0,
        base_color: Vec3::new(0.94, 0.94, 0.94),
        metallic: 0.0,
        roughness: 0.85,
        opacity: 1.0,
        ..Default::default()
    });
    graph.add_child(root, NodeData::Material(default_mat));
    graph.add_child(root, NodeData::Coordinate3(Coordinate3Node::from_points(exp_positions)));
    if !exp_normals.is_empty() {
        graph.add_child(root, NodeData::Normal(NormalNode::from_vectors(exp_normals)));
    }
    graph.add_child(
        root,
        NodeData::TextureCoordinate2(TextureCoordinate2Node::from_points(exp_tex)),
    );
    let mut ifs = IndexedFaceSetNode::from_coord_index(coord_index);
    if multi_material {
        ifs.material_groups = FaceMaterialGroup::compact_from_triangle_slots(&tri_slots);
        ifs.materials = materials;
    }
    if !spec.vertices.is_empty() {
        crate::geometry_spec::attach_geometry_spec_to_node(&mut ifs, spec);
    }
    graph.add_child(root, NodeData::IndexedFaceSet(ifs));
    progress(1.0, "Ready");
    Ok(graph)
}

struct ParsedObj {
    positions: Vec<Vec3>,
    texcoords: Vec<[f32; 2]>,
    normals: Vec<Vec3>,
    faces: Vec<FaceRec>,
    corners_flat: Vec<FaceCorner>,
    mtllib: Option<String>,
    mat_order: Vec<String>,
}

fn parse_obj_document(
    text: &str,
    progress: crate::ImportProgress<'_>,
) -> Result<ParsedObj, ObjError> {
    let chunks = split_obj_chunks(text);
    let parsed_chunks: Vec<ObjChunk> = if chunks.len() == 1 {
        let (line_base, slice) = chunks[0];
        vec![parse_obj_chunk(slice, line_base, 0, 0, 0, 0, 0, 0)?]
    } else {
        let counts: Vec<(usize, usize, usize)> = chunks
            .par_iter()
            .map(|(_, slice)| count_obj_attrs(slice))
            .collect();
        let mut prefixes = Vec::with_capacity(chunks.len());
        let mut v = 0usize;
        let mut vt = 0usize;
        let mut vn = 0usize;
        for &(cv, cvt, cvn) in &counts {
            prefixes.push((v, vt, vn));
            v += cv;
            vt += cvt;
            vn += cvn;
        }
        chunks
            .par_iter()
            .zip(prefixes.par_iter())
            .zip(counts.par_iter())
            .map(|((&(line_base, slice), &(v0, vt0, vn0)), &(cv, cvt, cvn))| {
                parse_obj_chunk(slice, line_base, v0, vt0, vn0, cv, cvt, cvn)
            })
            .collect::<Result<Vec<_>, _>>()?
    };
    progress(0.42, "Parsing OBJ");
    merge_obj_chunks(parsed_chunks)
}

fn split_obj_chunks(text: &str) -> Vec<(usize, &str)> {
    if text.len() < PARALLEL_OBJ_BYTES {
        return vec![(0, text)];
    }
    let threads = rayon::current_num_threads().max(1);
    let target = (text.len() / threads).max(PARALLEL_OBJ_BYTES / 2);
    let bytes = text.as_bytes();
    let mut slices = Vec::new();
    let mut start = 0usize;
    while start < bytes.len() {
        let mut end = (start + target).min(bytes.len());
        if end < bytes.len() {
            while end < bytes.len() && bytes[end] != b'\n' {
                end += 1;
            }
            if end < bytes.len() {
                end += 1;
            }
        }
        slices.push(&text[start..end]);
        start = end;
    }
    if slices.is_empty() {
        return vec![(0, text)];
    }
    let newlines: Vec<usize> = slices
        .par_iter()
        .map(|slice| {
            let mut count = 0usize;
            for &b in slice.as_bytes() {
                if b == b'\n' {
                    count += 1;
                }
            }
            if !slice.is_empty() && !slice.ends_with('\n') {
                count += 1;
            }
            count
        })
        .collect();
    let mut chunks = Vec::with_capacity(slices.len());
    let mut line_base = 0usize;
    for (slice, count) in slices.into_iter().zip(newlines) {
        chunks.push((line_base, slice));
        line_base += count;
    }
    chunks
}

fn count_obj_attrs(text: &str) -> (usize, usize, usize) {
    let mut v = 0usize;
    let mut vt = 0usize;
    let mut vn = 0usize;
    for raw_line in text.lines() {
        let b = raw_line.as_bytes();
        let mut i = 0usize;
        while i < b.len() && (b[i] == b' ' || b[i] == b'\t' || b[i] == b'\r') {
            i += 1;
        }
        if i >= b.len() || b[i] == b'#' {
            continue;
        }
        if b[i] != b'v' || i + 1 >= b.len() {
            continue;
        }
        if b[i + 1] == b' ' {
            v += 1;
        } else if i + 2 < b.len() && b[i + 1] == b't' && b[i + 2] == b' ' {
            vt += 1;
        } else if i + 2 < b.len() && b[i + 1] == b'n' && b[i + 2] == b' ' {
            vn += 1;
        }
    }
    (v, vt, vn)
}

fn parse_obj_chunk(
    text: &str,
    line_base: usize,
    mut vertex_count: usize,
    mut tex_count: usize,
    mut normal_count: usize,
    expect_v: usize,
    expect_vt: usize,
    expect_vn: usize,
) -> Result<ObjChunk, ObjError> {
    let mut chunk = ObjChunk {
        positions: Vec::with_capacity(expect_v),
        texcoords: Vec::with_capacity(expect_vt),
        normals: Vec::with_capacity(expect_vn),
        faces: Vec::new(),
        corners_flat: Vec::new(),
        mtllib: None,
        mat_events: Vec::new(),
    };

    for (local_line, raw_line) in text.lines().enumerate() {
        let line_num = line_base + local_line;
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        if let Some(rest) = line.strip_prefix("v ") {
            chunk.positions.push(parse_vec3(rest, line_num)?);
            vertex_count += 1;
        } else if let Some(rest) = line.strip_prefix("vt ") {
            chunk.texcoords.push(parse_vt(rest, line_num)?);
            tex_count += 1;
        } else if let Some(rest) = line.strip_prefix("vn ") {
            chunk.normals.push(parse_vec3(rest, line_num)?);
            normal_count += 1;
        } else if let Some(rest) = line.strip_prefix("f ") {
            let corner_start = chunk.corners_flat.len() as u32;
            let corner_count = parse_face_with_uv(
                rest,
                line_num,
                vertex_count,
                tex_count,
                normal_count,
                &mut chunk.corners_flat,
            )?;
            chunk.faces.push(FaceRec {
                corner_start,
                corner_count,
                material: 0,
            });
        } else if let Some(rest) = line.strip_prefix("usemtl ") {
            let name = rest.trim();
            if !name.is_empty() {
                chunk
                    .mat_events
                    .push((chunk.faces.len() as u32, name.to_string()));
            }
        } else if let Some(rest) = line.strip_prefix("mtllib ") {
            let name = rest.trim();
            if !name.is_empty() {
                chunk.mtllib = Some(name.to_string());
            }
        }
    }
    Ok(chunk)
}

fn merge_obj_chunks(chunks: Vec<ObjChunk>) -> Result<ParsedObj, ObjError> {
    let mut positions = Vec::with_capacity(chunks.iter().map(|c| c.positions.len()).sum());
    let mut texcoords = Vec::with_capacity(chunks.iter().map(|c| c.texcoords.len()).sum());
    let mut normals = Vec::with_capacity(chunks.iter().map(|c| c.normals.len()).sum());
    let mut faces = Vec::with_capacity(chunks.iter().map(|c| c.faces.len()).sum());
    let mut corners_flat = Vec::with_capacity(chunks.iter().map(|c| c.corners_flat.len()).sum());
    let mut mtllib: Option<String> = None;
    let mut mat_order: Vec<String> = Vec::new();
    let mut mat_lookup: FastHashMap<String, u32> = FastHashMap::default();
    let mut current_mat: Option<u32> = None;

    for mut chunk in chunks {
        if let Some(lib) = chunk.mtllib.take() {
            mtllib = Some(lib);
        }
        positions.append(&mut chunk.positions);
        texcoords.append(&mut chunk.texcoords);
        normals.append(&mut chunk.normals);
        let corner_base = corners_flat.len() as u32;
        let mut event_i = 0usize;
        for (local_fi, face) in chunk.faces.iter_mut().enumerate() {
            while event_i < chunk.mat_events.len()
                && chunk.mat_events[event_i].0 <= local_fi as u32
            {
                current_mat = Some(intern_material(
                    &chunk.mat_events[event_i].1,
                    &mut mat_order,
                    &mut mat_lookup,
                ));
                event_i += 1;
            }
            face.material = match current_mat {
                Some(m) => m,
                None => {
                    let m = intern_material("default", &mut mat_order, &mut mat_lookup);
                    current_mat = Some(m);
                    m
                }
            };
            face.corner_start += corner_base;
        }
        while event_i < chunk.mat_events.len() {
            current_mat = Some(intern_material(
                &chunk.mat_events[event_i].1,
                &mut mat_order,
                &mut mat_lookup,
            ));
            event_i += 1;
        }
        faces.append(&mut chunk.faces);
        corners_flat.append(&mut chunk.corners_flat);
    }

    if positions.is_empty() || faces.is_empty() {
        return Err(ObjError::Parse {
            line: 0,
            message: "no geometry found".into(),
        });
    }
    Ok(ParsedObj {
        positions,
        texcoords,
        normals,
        faces,
        corners_flat,
        mtllib,
        mat_order,
    })
}

fn intern_material(
    name: &str,
    order: &mut Vec<String>,
    lookup: &mut FastHashMap<String, u32>,
) -> u32 {
    if let Some(&idx) = lookup.get(name) {
        return idx;
    }
    let idx = order.len() as u32;
    order.push(name.to_string());
    lookup.insert(name.to_string(), idx);
    idx
}

fn placeholder_color(i: usize) -> Vec3 {
    const PALETTE: [[f32; 3]; 6] = [
        [0.85, 0.22, 0.18],
        [0.20, 0.55, 0.85],
        [0.25, 0.75, 0.35],
        [0.90, 0.70, 0.15],
        [0.65, 0.30, 0.80],
        [0.20, 0.80, 0.75],
    ];
    let c = PALETTE[i % PALETTE.len()];
    Vec3::new(c[0], c[1], c[2])
}

fn placeholder_materials(names: &[String]) -> Vec<MaterialNode> {
    names
        .iter()
        .enumerate()
        .map(|(i, _)| {
            let c = placeholder_color(i);
            MaterialNode {
                diffuse_color: c,
                ambient_color: c * 0.25,
                specular_color: Vec3::new(0.04, 0.04, 0.04),
                shininess: 64.0,
                base_color: c,
                metallic: 0.0,
                roughness: 0.85,
                opacity: 1.0,
                ..Default::default()
            }
        })
        .collect()
}

fn apply_mtl(materials: &mut [MaterialNode], names: &[String], text: &str, base_dir: &Path) {
    let mut by_name: HashMap<&str, usize> = HashMap::new();
    for (i, n) in names.iter().enumerate() {
        by_name.insert(n.as_str(), i);
    }
    let mut current: Option<usize> = None;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("newmtl ") {
            current = by_name.get(rest.trim()).copied();
        } else if let Some(idx) = current {
            let mat = &mut materials[idx];
            if let Some(rest) = line.strip_prefix("Kd ") {
                if let Ok(c) = parse_vec3(rest, 0) {
                    mat.base_color = c;
                    mat.diffuse_color = c;
                    mat.ambient_color = c * 0.25;
                }
            } else if let Some(rest) = line.strip_prefix("map_Kd ") {
                let file = rest.split_whitespace().last().unwrap_or(rest).trim();
                if !file.is_empty() {
                    mat.albedo_texture = Some(base_dir.join(file).to_string_lossy().to_string());
                }
            } else if let Some(rest) = line.strip_prefix("d ") {
                if let Ok(d) = rest.split_whitespace().next().unwrap_or("1").parse::<f32>() {
                    mat.opacity = d.clamp(0.0, 1.0);
                }
            } else if let Some(rest) = line.strip_prefix("Ns ") {
                if let Ok(ns) = rest.split_whitespace().next().unwrap_or("0").parse::<f32>() {
                    mat.shininess = ns.max(1.0);
                    mat.roughness = (1.0 - (ns / 1000.0).clamp(0.0, 1.0)).clamp(0.04, 1.0);
                }
            }
        }
    }
}

type ExpandedMesh = (Vec<Vec3>, Vec<[f32; 2]>, Vec<Vec3>, Vec<i32>, Vec<u32>);

fn expand_faces_with_uv(
    positions: &[Vec3],
    texcoords: &[[f32; 2]],
    normals: &[Vec3],
    faces: &[FaceRec],
    corners_flat: &[FaceCorner],
) -> Result<ExpandedMesh, ObjError> {
    let total_corners = corners_flat.len();
    let tri_counts: Vec<usize> = faces
        .iter()
        .map(|f| {
            if f.corner_count >= 3 {
                f.corner_count as usize - 2
            } else {
                0
            }
        })
        .collect();
    let total_tris: usize = tri_counts.iter().sum();
    let mut tri_offsets = vec![0usize; faces.len() + 1];
    for i in 0..faces.len() {
        tri_offsets[i + 1] = tri_offsets[i] + tri_counts[i];
    }

    let normals_norm: Vec<Option<Vec3>> = normals
        .par_iter()
        .map(|n| {
            if n.length_squared() > 1e-20 {
                Some(n.normalize())
            } else {
                None
            }
        })
        .collect();

    let mut keyed: Vec<u128> = (0..total_corners)
        .into_par_iter()
        .map(|i| {
            let c = corners_flat[i];
            ((c.v as u128) << 96)
                | ((c.vt.unwrap_or(u32::MAX) as u128) << 64)
                | ((c.vn.unwrap_or(u32::MAX) as u128) << 32)
                | (i as u128)
        })
        .collect();
    keyed.par_sort_unstable();
    let starts: Vec<u32> = (0..keyed.len())
        .into_par_iter()
        .filter(|&i| i == 0 || (keyed[i] >> 32) != (keyed[i - 1] >> 32))
        .map(|i| i as u32)
        .collect();
    let unique_src: Vec<usize> = starts
        .par_iter()
        .map(|&start| keyed[start as usize] as u32 as usize)
        .collect();
    let mut remap = vec![0i32; total_corners];
    let remap_addr = remap.as_mut_ptr() as usize;
    starts.par_iter().enumerate().for_each(|(id, &start)| {
        let start = start as usize;
        let end = if id + 1 < starts.len() {
            starts[id + 1] as usize
        } else {
            keyed.len()
        };
        let remap_ptr = remap_addr as *mut i32;
        for packed in &keyed[start..end] {
            unsafe {
                *remap_ptr.add(*packed as u32 as usize) = id as i32;
            }
        }
    });

    let unique_n = unique_src.len();
    let mut exp_pos = vec![Vec3::ZERO; unique_n];
    let mut exp_tex = vec![[0.0f32; 2]; unique_n];
    let mut exp_normals = vec![Vec3::ZERO; unique_n];
    exp_pos
        .par_iter_mut()
        .zip(exp_tex.par_iter_mut())
        .zip(exp_normals.par_iter_mut())
        .zip(unique_src.par_iter())
        .for_each(|(((pos, uv), nrm), &src)| {
            let c = corners_flat[src];
            *pos = positions[c.v as usize];
            *uv = match c.vt {
                Some(ti) => texcoords.get(ti as usize).copied().unwrap_or([0.0, 0.0]),
                None => [0.0, 0.0],
            };
            *nrm = c
                .vn
                .and_then(|ni| normals_norm.get(ni as usize).copied().flatten())
                .unwrap_or(Vec3::ZERO);
        });
    let missing_normal = unique_src.par_iter().any(|&src| {
        corners_flat[src]
            .vn
            .and_then(|ni| normals_norm.get(ni as usize).copied().flatten())
            .is_none()
    });

    let mut coord_index = vec![0i32; total_tris * 4];
    let mut tri_slots = vec![0u32; total_tris];
    let coord_addr = coord_index.as_mut_ptr() as usize;
    let slot_addr = tri_slots.as_mut_ptr() as usize;
    faces.par_iter().enumerate().for_each(|(fi, face)| {
        let count = face.corner_count as usize;
        if count < 3 {
            return;
        }
        let coord_ptr = coord_addr as *mut i32;
        let slot_ptr = slot_addr as *mut u32;
        let base = face.corner_start as usize;
        let i0 = remap[base];
        let mut tri = tri_offsets[fi];
        for j in 1..count - 1 {
            let out = tri * 4;
            unsafe {
                *coord_ptr.add(out) = i0;
                *coord_ptr.add(out + 1) = remap[base + j];
                *coord_ptr.add(out + 2) = remap[base + j + 1];
                *coord_ptr.add(out + 3) = -1;
                *slot_ptr.add(tri) = face.material;
            }
            tri += 1;
        }
    });

    if coord_index.is_empty() {
        return Err(ObjError::Parse {
            line: 0,
            message: "no valid faces after triangulation".into(),
        });
    }

    if missing_normal {
        exp_normals.clear();
    }

    Ok((exp_pos, exp_tex, exp_normals, coord_index, tri_slots))
}

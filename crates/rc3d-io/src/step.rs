//! STEP B-Rep import backed by the dogs (OCCT port) geometry kernel.
//!
//! The kernel reads the STEP document, tessellates every transferred B-Rep
//! shape once, and the result is converted into the canonical `GeometrySpec`
//! contract (per-face parts, topological trim edges and style materials)
//! attached to `IndexedFaceSet` nodes. The renderer never sees dogs types.
//!
//! The conversion entry points are public so an application that also keeps
//! the `TopoShape` for modelling, verification or selection can reuse the same
//! tessellation, edge deduplication and XCAF style decoding without maintaining
//! a second converter.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Instant;

use occt_exchange::brep_exchange::prs3d_get_deflection;
use occt_exchange::step::read_step_file;
use occt_exchange::xcaf_prs::XcafPrsStyle;
use occt_topo::abs::ShapeType;
use occt_topo::mesh::{compute_vertex_normals, ShapeMesh};
use occt_topo::shape_mesh::{mesh_wireframe, tessellate_shape};
use occt_topo::tgeometry::GeometryRegistry;
use serde::{Deserialize, Serialize};

use rc3d_core::fidelity::{EdgeSource, GeometryFidelity};
use rc3d_core::geometry_spec::{
    EdgeSetKind, GeometryPart, GeometrySpec, GeometryVertex, RefinementMode,
};
use rc3d_scene::node_data::{IndexedFaceSetNode, MaterialNode, SeparatorNode};
use rc3d_scene::{NodeData, SceneGraph};

use crate::step_style::{
    intern_style_material, material_from_style, resolve_styles, ShapeStyleSnapshot,
};

pub use occt_exchange::model::{BRepModel, ModelShape};
pub use occt_topo::shape::TopoShape;

const DEFAULT_STYLE_COLOR: [f32; 3] = [0.76, 0.79, 0.84];
const DEFAULT_METALLIC: f32 = 0.05;
const DEFAULT_ROUGHNESS: f32 = 0.55;
const DEFAULT_EDGE_DEDUP_TOLERANCE: f64 = 1e-3;
const PRS3D_MAX_CHORDAL_DEVIATION: f64 = 0.1;
const MIN_DEFLECTION: f64 = 1e-7;

#[derive(Debug, thiserror::Error)]
pub enum StepError {
    #[error("STEP kernel error: {0}")]
    Kernel(String),
    #[error("STEP path is not valid UTF-8: {0}")]
    InvalidPath(String),
    #[error("STEP file contains no renderable geometry")]
    Empty,
    #[error("invalid geometry spec: {0}")]
    InvalidSpec(String),
    #[error("invalid STEP option: {0}")]
    InvalidOption(String),
    #[error("shape tessellation failed: {0}")]
    Tessellation(String),
}

/// Deflection selection for B-Rep tessellation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepDeflection {
    /// OCCT `Prs3d::GetDeflection` heuristic (bounding-box derived).
    Prs3dHeuristic,
    /// Explicit linear deflection in model units.
    Absolute(f64),
    /// Coefficient applied to the largest bounding-box extent.
    BBoxRelative(f64),
}

impl Default for StepDeflection {
    fn default() -> Self {
        Self::Prs3dHeuristic
    }
}

impl StepDeflection {
    /// Validate the deflection parameters before they reach the kernel.
    pub fn validate(&self) -> Result<(), StepError> {
        match self {
            Self::Prs3dHeuristic => Ok(()),
            Self::Absolute(value) => validate_positive("deflection", *value),
            Self::BBoxRelative(coefficient) => validate_positive(
                "bbox_relative deflection coefficient",
                *coefficient,
            ),
        }
    }
}

/// Resolve a deflection mode against `shape` in model units.
///
/// `Prs3dHeuristic` follows OCCT `Prs3d::GetDeflection`; `BBoxRelative`
/// multiplies the largest bounding-box component by the coefficient; a void
/// bounding box falls back to the same maximal chordal deviation OCCT uses.
pub fn resolve_step_deflection(
    mode: StepDeflection,
    shape: &TopoShape,
) -> Result<f64, StepError> {
    mode.validate()?;
    let deflection = match mode {
        StepDeflection::Prs3dHeuristic => {
            prs3d_get_deflection(shape, PRS3D_MAX_CHORDAL_DEVIATION)
        }
        StepDeflection::Absolute(value) => value,
        StepDeflection::BBoxRelative(coefficient) => match shape_bbox_max_extent(shape) {
            Some(extent) => (extent * coefficient).max(MIN_DEFLECTION),
            None => PRS3D_MAX_CHORDAL_DEVIATION,
        },
    };
    if !deflection.is_finite() || deflection <= 0.0 {
        return Err(StepError::InvalidOption(
            "resolved deflection must be finite and positive".to_string(),
        ));
    }
    Ok(deflection)
}

/// Options shared by STEP scene import and direct `TopoShape` conversion.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StepImportOptions {
    /// Linear tessellation deflection mode.
    pub deflection: StepDeflection,
    /// Refinement state recorded on the produced `GeometrySpec`.
    pub refinement_mode: RefinementMode,
    /// Edge weld tolerance relative to the resolved deflection. Values `<= 0`
    /// disable edge deduplication.
    pub edge_dedup_tolerance: f64,
    /// Decode XCAF colors/materials into the per-face material palette.
    pub preserve_styles: bool,
    /// Set on every generated material.
    pub double_sided: bool,
    /// Color used when a face carries no style (or styles are disabled).
    pub fallback_style_color: [f32; 3],
    /// Metallic fallback when no PBR material is present.
    pub fallback_metallic: f32,
    /// Roughness fallback when no PBR material is present.
    pub fallback_roughness: f32,
}

impl Default for StepImportOptions {
    fn default() -> Self {
        Self {
            deflection: StepDeflection::Prs3dHeuristic,
            refinement_mode: RefinementMode::Static,
            edge_dedup_tolerance: DEFAULT_EDGE_DEDUP_TOLERANCE,
            preserve_styles: true,
            double_sided: true,
            fallback_style_color: DEFAULT_STYLE_COLOR,
            fallback_metallic: DEFAULT_METALLIC,
            fallback_roughness: DEFAULT_ROUGHNESS,
        }
    }
}

impl StepImportOptions {
    /// Validate every option range before the kernel is invoked.
    pub fn validate(&self) -> Result<(), StepError> {
        self.deflection.validate()?;
        if !self.edge_dedup_tolerance.is_finite() || self.edge_dedup_tolerance < 0.0 {
            return Err(StepError::InvalidOption(
                "edge_dedup_tolerance must be finite and non-negative".to_string(),
            ));
        }
        for (index, channel) in self.fallback_style_color.iter().enumerate() {
            if !channel.is_finite() || !(0.0..=1.0).contains(channel) {
                return Err(StepError::InvalidOption(format!(
                    "fallback_style_color[{index}] must be finite and within 0..=1"
                )));
            }
        }
        validate_unit("fallback_metallic", self.fallback_metallic)?;
        validate_unit("fallback_roughness", self.fallback_roughness)?;
        Ok(())
    }
}

/// Edge extraction statistics for one converted shape.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EdgeStats {
    /// Number of wireframe segments emitted by the kernel before welding.
    pub wire_segments: usize,
    /// Number of unique segments kept in the geometry spec.
    pub unique_edges: usize,
    /// Number of duplicate segments removed by quantization welding.
    pub duplicate_edges_removed: usize,
}

/// Conversion statistics for one shape.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ShapeConversionStats {
    /// Resolved linear deflection used for tessellation.
    pub deflection: f64,
    /// Number of B-Rep face occurrences visited.
    pub faces: usize,
    /// Face indices reported as missing by the mesher.
    pub missing_faces: Vec<usize>,
    pub vertices: usize,
    pub triangles: usize,
    pub parts: usize,
    pub materials: usize,
    pub edges: EdgeStats,
    pub tessellate_ms: f64,
    pub wireframe_ms: f64,
    pub convert_ms: f64,
}

/// Reusable geometry conversion result: canonical document, material palette
/// and statistics.
#[derive(Clone, Debug)]
pub struct ConvertedShape {
    pub spec: GeometrySpec,
    pub materials: Vec<MaterialNode>,
    pub stats: ShapeConversionStats,
}

impl ConvertedShape {
    /// Attach the converted document and its material palette to a scene node.
    pub fn into_indexed_face_set(self) -> IndexedFaceSetNode {
        let mut ifs = IndexedFaceSetNode::from_geometry_spec(self.spec);
        ifs.materials = self.materials;
        ifs
    }
}

/// Read a STEP file into the dogs model while keeping every `TopoShape` and
/// its XCAF style data available to the caller.
pub fn parse_step_model(path: &Path) -> Result<BRepModel, StepError> {
    let path_text = path
        .to_str()
        .ok_or_else(|| StepError::InvalidPath(path.display().to_string()))?;
    let model = read_step_file(path_text).map_err(StepError::Kernel)?;
    if model.shapes.is_empty() {
        return Err(StepError::Empty);
    }
    Ok(model)
}

/// Parse a STEP file and convert every shape into an `IndexedFaceSet` scene.
pub fn parse_step_file(path: &Path) -> Result<SceneGraph, StepError> {
    parse_step_file_with_options(path, StepImportOptions::default())
}

/// Parse a STEP file and convert every shape using `options`.
pub fn parse_step_file_with_options(
    path: &Path,
    options: StepImportOptions,
) -> Result<SceneGraph, StepError> {
    Ok(parse_step_file_parts(path, &options)?.0)
}

/// Parse a STEP file and return both the initial scene graph and the parsed
/// kernel model so a caller can build a refinement session without re-reading
/// or re-tessellating the file.
pub(crate) fn parse_step_file_parts(
    path: &Path,
    options: &StepImportOptions,
) -> Result<(SceneGraph, BRepModel), StepError> {
    options.validate()?;
    let parse_start = Instant::now();
    let model = parse_step_model(path)?;
    let parse_ms = parse_start.elapsed().as_secs_f64() * 1000.0;

    let deflection_start = Instant::now();
    let deflection = resolve_step_deflection(options.deflection, &model.as_compound())?;
    let deflection_ms = deflection_start.elapsed().as_secs_f64() * 1000.0;

    let mut graph = SceneGraph::new();
    let root = graph.add_root(NodeData::Separator(SeparatorNode));
    if let Some(entry) = graph.get_mut(root) {
        entry.name = Some("StepModel".to_string());
    }

    let mut triangle_count = 0usize;
    let mut vertex_count = 0usize;
    let mut edge_count = 0usize;
    let mut wire_segment_count = 0usize;
    let mut duplicate_edge_count = 0usize;
    let mut missing_face_count = 0usize;
    let mut shape_count = 0usize;
    let mut tess_ms = 0.0f64;
    let mut wire_ms = 0.0f64;
    let mut convert_ms = 0.0f64;

    for (shape_index, model_shape) in model.shapes.iter().enumerate() {
        let converted = convert_model_shape_with_deflection(
            &model,
            model_shape,
            shape_index,
            deflection,
            options,
        );
        match converted {
            Ok(Some(converted)) => {
                let stats = &converted.stats;
                tess_ms += stats.tessellate_ms;
                wire_ms += stats.wireframe_ms;
                convert_ms += stats.convert_ms;
                vertex_count += stats.vertices;
                triangle_count += stats.triangles;
                edge_count += stats.edges.unique_edges;
                wire_segment_count += stats.edges.wire_segments;
                duplicate_edge_count += stats.edges.duplicate_edges_removed;
                missing_face_count += stats.missing_faces.len();
                let name = if model_shape.name.trim().is_empty() {
                    format!("StepShape_{shape_index}")
                } else {
                    model_shape.name.clone()
                };
                let node = graph.add_child(root, NodeData::IndexedFaceSet(
                    converted.into_indexed_face_set(),
                ));
                if let Some(entry) = graph.get_mut(node) {
                    entry.name = Some(name);
                }
                shape_count += 1;
            }
            Ok(None) => {}
            Err(err) => {
                log::warn!("STEP shape '{}' skipped: {err}", model_shape.name);
            }
        }
    }

    if triangle_count == 0 {
        return Err(StepError::Empty);
    }
    log::info!(
        "STEP loaded: shapes={shape_count} vertices={vertex_count} triangles={triangle_count} edges={edge_count} wire_segments={wire_segment_count} duplicate_edges={duplicate_edge_count} missing_faces={missing_face_count} deflection={deflection:.6}"
    );
    log::info!(
        "STEP timing: parse={parse_ms:.1}ms deflection={deflection_ms:.1}ms tessellate={tess_ms:.1}ms wireframe={wire_ms:.1}ms convert={convert_ms:.1}ms total={:.1}ms",
        parse_start.elapsed().as_secs_f64() * 1000.0
    );
    Ok((graph, model))
}

/// Stable spec id derived from a shape identity and occurrence index.
pub fn step_shape_spec_id(shape: &TopoShape, shape_index: usize) -> u64 {
    let raw_id = shape.shape_id();
    let seed = if raw_id == 0 {
        0x5354_4550_5F4D_4F44u64
    } else {
        raw_id
    };
    seed ^ ((shape_index as u64).wrapping_add(1)).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// Convert a bare `TopoShape` into a geometry document, palette and statistics.
///
/// The shape is tessellated with `options.deflection`; since there is no XCAF
/// document, faces without data use `options.fallback_style_color`.
pub fn convert_shape_to_geometry_spec(
    shape: &TopoShape,
    shape_index: usize,
    options: &StepImportOptions,
) -> Result<Option<ConvertedShape>, StepError> {
    options.validate()?;
    let deflection = resolve_step_deflection(options.deflection, shape)?;
    convert_shape_internal(
        shape,
        "Shape",
        shape_index,
        deflection,
        None,
        None,
        options,
    )
}

/// Convert a bare `TopoShape` while replaying a captured XCAF appearance.
///
/// A [`ShapeStyleSnapshot`] taken with
/// [`snapshot_model_styles`](crate::step_style::snapshot_model_styles) keeps
/// the per-face materials of a shape that crossed a process or storage
/// boundary. `None` behaves like [`convert_shape_to_geometry_spec`].
pub fn convert_shape_to_geometry_spec_with_styles(
    shape: &TopoShape,
    shape_index: usize,
    options: &StepImportOptions,
    styles: Option<&ShapeStyleSnapshot>,
) -> Result<Option<ConvertedShape>, StepError> {
    options.validate()?;
    if let Some(snapshot) = styles {
        snapshot.validate()?;
    }
    let deflection = resolve_step_deflection(options.deflection, shape)?;
    convert_shape_internal(
        shape,
        "Shape",
        shape_index,
        deflection,
        None,
        styles,
        options,
    )
}

/// Convert a bare `TopoShape` with a caller-resolved deflection.
///
/// Used by screen-space refinement, where the deflection comes from a
/// [`GeometrySpecRequest`](rc3d_core::geometry_spec::GeometrySpecRequest)
/// instead of [`StepImportOptions::deflection`].
pub fn convert_shape_with_deflection(
    shape: &TopoShape,
    shape_index: usize,
    deflection: f64,
    options: &StepImportOptions,
) -> Result<Option<ConvertedShape>, StepError> {
    convert_shape_with_deflection_and_styles(shape, shape_index, deflection, options, None)
}

/// Convert a bare `TopoShape` with a caller-resolved deflection and an
/// optional captured appearance snapshot.
pub fn convert_shape_with_deflection_and_styles(
    shape: &TopoShape,
    shape_index: usize,
    deflection: f64,
    options: &StepImportOptions,
    styles: Option<&ShapeStyleSnapshot>,
) -> Result<Option<ConvertedShape>, StepError> {
    options.validate()?;
    validate_positive("deflection", deflection)?;
    if let Some(snapshot) = styles {
        snapshot.validate()?;
    }
    convert_shape_internal(
        shape,
        "Shape",
        shape_index,
        deflection,
        None,
        styles,
        options,
    )
}

/// Render-space center of a shape's finite bounding box.
pub(crate) fn shape_render_center(shape: &TopoShape) -> Option<[f32; 3]> {
    let b = occt_topo::brep_bnd_lib::shape_bnd_box(shape);
    if b.is_void() {
        return None;
    }
    let b = if b.is_open() {
        if !b.has_finite_part() {
            return None;
        }
        b.finite_part()
    } else {
        b
    };
    let mn = b.corner_min();
    let mx = b.corner_max();
    let center = (
        (mn.x() + mx.x()) * 0.5,
        (mn.y() + mx.y()) * 0.5,
        (mn.z() + mx.z()) * 0.5,
    );
    let point = to_render_point(center.0, center.1, center.2);
    point.iter().all(|c| c.is_finite()).then_some(point)
}

/// Convert one shape of a `BRepModel`, resolving deflection from that shape.
pub fn convert_model_shape_to_geometry_spec(
    model: &BRepModel,
    shape_index: usize,
    options: &StepImportOptions,
) -> Result<Option<ConvertedShape>, StepError> {
    options.validate()?;
    let model_shape = model.shapes.get(shape_index).ok_or_else(|| {
        StepError::InvalidOption(format!(
            "shape index {shape_index} out of range ({} shapes)",
            model.shapes.len()
        ))
    })?;
    let deflection = resolve_step_deflection(options.deflection, &model_shape.shape)?;
    convert_model_shape_with_deflection(model, model_shape, shape_index, deflection, options)
}

/// Convert one shape of a `BRepModel` with a caller-resolved deflection.
///
/// This preserves XCAF face styles and material labels when
/// `options.preserve_styles` is set; callers that compute one model-wide
/// deflection (as the scene importer does) should use this entry point.
pub fn convert_model_shape_with_deflection(
    model: &BRepModel,
    model_shape: &ModelShape,
    shape_index: usize,
    deflection: f64,
    options: &StepImportOptions,
) -> Result<Option<ConvertedShape>, StepError> {
    options.validate()?;
    validate_positive("deflection", deflection)?;
    convert_shape_internal(
        &model_shape.shape,
        &model_shape.name,
        shape_index,
        deflection,
        Some((model, model_shape)),
        None,
        options,
    )
}

fn convert_shape_internal(
    shape: &TopoShape,
    shape_name: &str,
    shape_index: usize,
    deflection: f64,
    style_source: Option<(&BRepModel, &ModelShape)>,
    style_snapshot: Option<&ShapeStyleSnapshot>,
    options: &StepImportOptions,
) -> Result<Option<ConvertedShape>, StepError> {
    let tess_start = Instant::now();
    let tessellation = tessellate_shape(shape, deflection).map_err(StepError::Tessellation)?;
    let tessellate_ms = tess_start.elapsed().as_secs_f64() * 1000.0;
    let convert_start = Instant::now();
    if !tessellation.missing_faces.is_empty() {
        log::warn!(
            "STEP shape '{}': {} face(s) have no triangulation",
            shape_name,
            tessellation.missing_faces.len()
        );
    }

    let snapshot = style_snapshot.filter(|_| options.preserve_styles);
    let (node_style, face_styles) = if snapshot.is_none() {
        resolve_styles(style_source, options)
    } else {
        (XcafPrsStyle::default(), HashMap::new())
    };
    let (mut palette, mut palette_lookup): (Vec<MaterialNode>, HashMap<PaletteKey, u32>) =
        match snapshot {
            Some(snapshot) => {
                let mut materials = snapshot.materials.clone();
                if let Some(slot) = materials.get_mut(snapshot.default_slot as usize) {
                    *slot = material_from_style(&XcafPrsStyle::default(), options);
                }
                for material in &mut materials {
                    material.double_sided = options.double_sided;
                }
                (materials, HashMap::new())
            }
            None => (Vec::new(), HashMap::new()),
        };

    let mut vertices: Vec<GeometryVertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut parts: Vec<GeometryPart> = Vec::new();

    for face in &tessellation.faces {
        if face.vertices.is_empty() || face.triangles.is_empty() {
            continue;
        }
        if face.vertices.iter().any(|p| {
            let point = to_render_point(p.x(), p.y(), p.z());
            !point.iter().all(|c| c.is_finite())
        }) {
            log::warn!(
                "STEP shape '{}': face {} has non-finite vertices, skipped",
                shape_name,
                face.face_index
            );
            continue;
        }

        let material_slot = match snapshot {
            Some(snapshot) => snapshot.slot_for_face(face.face_index),
            None => {
                let style_key = GeometryRegistry::shape_key(&face.face.0);
                let style = face_styles.get(&style_key).unwrap_or(&node_style);
                intern_style_material(style, options, &mut palette, &mut palette_lookup)
            }
        };

        let raw = ShapeMesh {
            vertices: face.vertices.clone(),
            triangles: face.triangles.clone(),
            source_shape: ShapeType::Face,
        };
        let face_normals = compute_vertex_normals(&raw);

        let vertex_offset = vertices.len() as u32;
        let index_start = indices.len() as u32;

        for (vertex_index, point) in face.vertices.iter().enumerate() {
            let position = to_render_point(point.x(), point.y(), point.z());
            let normal = face_normals
                .get(vertex_index)
                .map(|n| to_render_direction(n.x(), n.y(), n.z()))
                .filter(|n| {
                    n.iter().all(|c| c.is_finite())
                        && n[0] * n[0] + n[1] * n[1] + n[2] * n[2] > 1e-24
                })
                .unwrap_or([0.0, 1.0, 0.0]);
            vertices.push(GeometryVertex {
                position,
                normal,
                ..Default::default()
            });
        }

        for tri in &face.triangles {
            let (n0, n1, n2) = (tri.n0, tri.n1, tri.n2);
            if n0 >= face.vertices.len() || n1 >= face.vertices.len() || n2 >= face.vertices.len() {
                continue;
            }
            indices.push(vertex_offset + n0 as u32);
            indices.push(vertex_offset + n1 as u32);
            indices.push(vertex_offset + n2 as u32);
        }

        let index_count = indices.len() as u32 - index_start;
        if index_count > 0 {
            parts.push(GeometryPart {
                index_start,
                index_count,
                material_slot,
                face_id: face.face_index as u32,
            });
        }
    }

    if vertices.is_empty() || indices.is_empty() {
        return Ok(None);
    }

    let convert_faces_end = Instant::now();
    let (wire_edges, edge_stats, wire_ms) =
        collect_wire_edges(shape, deflection, options);
    let convert_ms = (convert_faces_end - convert_start).as_secs_f64() * 1000.0;

    let spec_id = step_shape_spec_id(shape, shape_index);
    let mut spec = GeometrySpec::new(spec_id, 1, GeometryFidelity::brep());
    spec.refinement = options.refinement_mode;
    spec.vertices = vertices;
    spec.indices = indices;
    spec.parts = parts;
    spec.push_edge_set(
        EdgeSetKind::Feature,
        EdgeSource::TopologicalTrim,
        wire_edges,
    );
    spec.bounds = spec.compute_bounds();
    spec.validate()
        .map_err(|err| StepError::InvalidSpec(err.to_string()))?;

    let stats = ShapeConversionStats {
        deflection,
        faces: tessellation.faces.len(),
        missing_faces: tessellation.missing_faces.clone(),
        vertices: spec.vertices.len(),
        triangles: spec.indices.len() / 3,
        parts: spec.parts.len(),
        materials: palette.len(),
        edges: edge_stats,
        tessellate_ms,
        wireframe_ms: wire_ms,
        convert_ms,
    };
    Ok(Some(ConvertedShape {
        spec,
        materials: palette,
        stats,
    }))
}

type PaletteKey = (u32, u32, u32, u32, u32, u32);

fn collect_wire_edges(
    shape: &TopoShape,
    deflection: f64,
    options: &StepImportOptions,
) -> (Vec<[f32; 3]>, EdgeStats, f64) {
    let wire_start = Instant::now();
    let mut edge_positions: Vec<[f32; 3]> = Vec::new();
    let mut stats = EdgeStats::default();
    let dedup_enabled = options.edge_dedup_tolerance > 0.0;
    let edge_quant = if dedup_enabled {
        (deflection * options.edge_dedup_tolerance).max(1e-9)
    } else {
        0.0
    };
    let mut seen_edges: HashSet<([i64; 3], [i64; 3])> = HashSet::new();
    for polyline in mesh_wireframe(shape, deflection) {
        if polyline.len() < 2 {
            continue;
        }
        for pair in polyline.windows(2) {
            let a = to_render_point(pair[0].x(), pair[0].y(), pair[0].z());
            let b = to_render_point(pair[1].x(), pair[1].y(), pair[1].z());
            if !a.iter().all(|c| c.is_finite()) || !b.iter().all(|c| c.is_finite()) {
                continue;
            }
            stats.wire_segments += 1;
            if dedup_enabled {
                let ka = quantize_point(a, edge_quant);
                let kb = quantize_point(b, edge_quant);
                let key = if ka <= kb { (ka, kb) } else { (kb, ka) };
                if !seen_edges.insert(key) {
                    stats.duplicate_edges_removed += 1;
                    continue;
                }
            }
            stats.unique_edges += 1;
            edge_positions.push(a);
            edge_positions.push(b);
        }
    }
    let wireframe_ms = wire_start.elapsed().as_secs_f64() * 1000.0;
    (edge_positions, stats, wireframe_ms)
}

fn quantize_point(point: [f32; 3], step: f64) -> [i64; 3] {
    let inverse = 1.0 / step;
    [
        (point[0] as f64 * inverse).round() as i64,
        (point[1] as f64 * inverse).round() as i64,
        (point[2] as f64 * inverse).round() as i64,
    ]
}

fn to_render_point(x: f64, y: f64, z: f64) -> [f32; 3] {
    [x as f32, z as f32, -y as f32]
}

fn to_render_direction(x: f64, y: f64, z: f64) -> [f32; 3] {
    [x as f32, z as f32, -y as f32]
}

fn shape_bbox_max_extent(shape: &TopoShape) -> Option<f64> {
    let b = occt_topo::brep_bnd_lib::shape_bnd_box(shape);
    if b.is_void() {
        return None;
    }
    let b = if b.is_open() {
        if !b.has_finite_part() {
            return None;
        }
        b.finite_part()
    } else {
        b
    };
    let mn = b.corner_min();
    let mx = b.corner_max();
    let extent = (mx.x() - mn.x())
        .max(mx.y() - mn.y())
        .max(mx.z() - mn.z());
    if extent.is_finite() && extent > 0.0 {
        Some(extent)
    } else {
        None
    }
}

fn validate_positive(name: &str, value: f64) -> Result<(), StepError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(StepError::InvalidOption(format!(
            "{name} must be finite and positive"
        )))
    }
}

fn validate_unit(name: &str, value: f32) -> Result<(), StepError> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(StepError::InvalidOption(format!(
            "{name} must be finite and within 0..=1"
        )))
    }
}

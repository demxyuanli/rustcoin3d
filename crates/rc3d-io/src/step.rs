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

use occt_core::bnd::BndBox;
use occt_core::gp::{GpTrsf, GpXyz, TrsfForm};
use occt_core::toploc::TopLocLocation;
use occt_exchange::brep_exchange::prs3d_get_deflection;
use occt_exchange::step::read_step_file_with_progress;
use occt_exchange::xcaf_prs::XcafPrsStyle;
use occt_topo::abs::{Orientation, ShapeType};
use occt_topo::mesh::{compute_vertex_normals, ShapeMesh};
use occt_topo::shape::{Edge, Face};
use occt_topo::shape_mesh::tessellate_shape_with_angle;
use occt_topo::tgeometry::GeometryRegistry;
use occt_topo::topexp::Explorer;
use occt_topo::topo_tools::{faces_of, map_shapes_and_ancestors, shape_map_key};
use occt_topo::wireframe::{edge_to_polyline, edge_to_polyline_with_angular};
use rayon::prelude::*;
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

const DEFAULT_STYLE_COLOR: [f32; 3] = [0.78, 0.78, 0.78];
const DEFAULT_METALLIC: f32 = 0.05;
const DEFAULT_ROUGHNESS: f32 = 0.55;
const DEFAULT_EDGE_DEDUP_TOLERANCE: f64 = 1e-3;
const PRS3D_MAX_CHORDAL_DEVIATION: f64 = 0.1;
const MIN_DEFLECTION: f64 = 1e-7;
/// Default angular tessellation deflection in degrees, matching OCCT
/// `Prs3d_Drawer::DeviationAngle` (the value Mayo passes to
/// `BRepMesh_IncrementalMesh` for Normal quality).
pub const DEFAULT_STEP_ANGULAR_DEFLECTION_DEG: f64 = 20.0;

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

/// Bounding box of every shape in `model`, computed in parallel. Equivalent to
/// `BRepBndLib::Add` on `model.as_compound()` since box union is associative
/// and takes the maximum tolerance gap.
fn model_bnd_box(model: &BRepModel) -> BndBox {
    model
        .shapes
        .par_iter()
        .map(|s| occt_topo::brep_bnd_lib::shape_bnd_box(&s.shape))
        .reduce(BndBox::new, |mut acc, b| {
            acc.add_box(&b);
            acc
        })
}

/// Finite max extent of a bounding box, or `None` for a void / unbounded box.
fn bnd_box_max_extent(b: BndBox) -> Option<f64> {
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

/// Resolve a deflection mode against a whole model without materialising the
/// temporary compound (`model.as_compound()`), which would repeat the full
/// bounding-box traversal serially.
///
/// Mayo runs `computeBRepMesh` on the top-level free shape labels returned by
/// `diffTopLevelFreeShapes`; for an assembly with a single root product that
/// resolves the Prs3d heuristic against the whole assembly extent, matching
/// this model-level resolution.
fn resolve_model_step_deflection(
    mode: StepDeflection,
    model: &BRepModel,
) -> Result<f64, StepError> {
    mode.validate()?;
    let box_value = || model_bnd_box(model);
    let deflection = match mode {
        StepDeflection::Absolute(value) => value,
        StepDeflection::Prs3dHeuristic => {
            const DEVIATION_COEFFICIENT: f64 = 0.001;
            const CONFUSION: f64 = 1e-7;
            match bnd_box_max_extent(box_value()) {
                Some(max_comp) => (max_comp * DEVIATION_COEFFICIENT * 4.0).max(CONFUSION),
                None => PRS3D_MAX_CHORDAL_DEVIATION,
            }
        }
        StepDeflection::BBoxRelative(coefficient) => {
            match bnd_box_max_extent(box_value()) {
                Some(extent) => (extent * coefficient).max(MIN_DEFLECTION),
                None => PRS3D_MAX_CHORDAL_DEVIATION,
            }
        }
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
    /// Angular tessellation deflection in degrees (OCCT
    /// `IMeshTools_Parameters::Angle`). Lower values refine curved surfaces
    /// and curved edges; defaults to OCCT's 20 degree `DeviationAngle`.
    pub angular_deflection_deg: f64,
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
            angular_deflection_deg: DEFAULT_STEP_ANGULAR_DEFLECTION_DEG,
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
    /// Angular tessellation deflection in radians.
    pub fn angular_deflection_radians(&self) -> f64 {
        self.angular_deflection_deg.to_radians()
    }

    /// Validate every option range before the kernel is invoked.
    pub fn validate(&self) -> Result<(), StepError> {
        self.deflection.validate()?;
        if !self.angular_deflection_deg.is_finite()
            || self.angular_deflection_deg <= 0.0
            || self.angular_deflection_deg >= 180.0
        {
            return Err(StepError::InvalidOption(
                "angular_deflection_deg must be finite and within (0, 180)".to_string(),
            ));
        }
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
    parse_step_model_with_progress(path, &|_, _| {})
}

fn parse_step_model_with_progress(
    path: &Path,
    progress: crate::ImportProgress<'_>,
) -> Result<BRepModel, StepError> {
    let prof = std::env::var_os("RC3D_PROF").is_some();
    let t0 = Instant::now();
    let path_text = path
        .to_str()
        .ok_or_else(|| StepError::InvalidPath(path.display().to_string()))?;
    let model = read_step_file_with_progress(path_text, &|fraction, stage| {
        progress(0.02 + 0.33 * fraction.clamp(0.0, 1.0), stage);
    })
    .map_err(StepError::Kernel)?;
    if prof {
        eprintln!("[PROF][io] read_step_file_with_progress: {:.1}ms", t0.elapsed().as_secs_f64() * 1000.0);
    }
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
    parse_step_file_with_options_and_progress(path, options, &|_, _| {})
}

pub fn parse_step_file_with_options_and_progress(
    path: &Path,
    options: StepImportOptions,
    progress: crate::ImportProgress<'_>,
) -> Result<SceneGraph, StepError> {
    Ok(parse_step_file_parts(path, &options, progress)?.0)
}

/// Identity of one tessellation group: occurrences sharing an underlying
/// TShape, orientation and resolved appearance produce an identical local mesh.
#[derive(Clone, PartialEq, Eq, Hash)]
struct ShapeInstanceKey {
    shape_id: u64,
    orientation: u8,
    style: Vec<u32>,
}

struct ShapeGroup {
    first_index: usize,
    indices: Vec<usize>,
}

fn orientation_tag(orientation: Orientation) -> u8 {
    match orientation {
        Orientation::Forward => 0,
        Orientation::Reversed => 1,
        Orientation::Internal => 2,
        Orientation::External => 3,
    }
}

fn material_signature(material: &MaterialNode) -> [u32; 6] {
    [
        material.base_color.x.to_bits(),
        material.base_color.y.to_bits(),
        material.base_color.z.to_bits(),
        material.opacity.to_bits(),
        material.metallic.to_bits(),
        material.roughness.to_bits(),
    ]
}

fn occurrence_style_signature(
    model: &BRepModel,
    model_shape: &ModelShape,
    options: &StepImportOptions,
) -> Vec<u32> {
    let (node_style, face_styles) = resolve_styles(Some((model, model_shape)), options);
    let node_material = material_from_style(&node_style, options);
    let mut out = Vec::with_capacity(7 + face_styles.len() * 8);
    out.push(0x5354_594C);
    out.extend_from_slice(&material_signature(&node_material));
    let mut entries: Vec<(usize, [u32; 6])> = face_styles
        .iter()
        .map(|(&key, style)| (key, material_signature(&material_from_style(style, options))))
        .collect();
    entries.sort_unstable_by_key(|entry| entry.0);
    for (key, material) in entries {
        out.push(key as u32);
        out.push((key >> 32) as u32);
        out.extend_from_slice(&material);
    }
    out
}

fn shape_instance_key(
    model: &BRepModel,
    model_shape: &ModelShape,
    options: &StepImportOptions,
) -> Option<ShapeInstanceKey> {
    let shape_id = model_shape.shape.shape_id();
    if shape_id == 0 {
        return None;
    }
    Some(ShapeInstanceKey {
        shape_id,
        orientation: orientation_tag(model_shape.shape.orientation()),
        style: occurrence_style_signature(model, model_shape, options),
    })
}

fn shape_solid_ids(shape: &TopoShape) -> Vec<u64> {
    let mut ids = Vec::new();
    let mut stack = vec![shape.clone()];
    while let Some(s) = stack.pop() {
        if s.is_solid() {
            ids.push(s.shape_id());
        } else if s.is_compound() || s.is_compsolid() {
            stack.extend(occt_topo::cumulated_children(&s));
        }
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// Detect top-level compound shapes that only repeat solid bodies already
/// carried by other model shapes (e.g. a STEP assembly root whose children are
/// also emitted individually). Tessellating the duplicate compound would
/// double-render the whole assembly at a coarser deflection and corrupt section
/// capping, so those compounds are skipped.
fn redundant_step_shapes(model: &BRepModel) -> Vec<bool> {
    let solid_sets: Vec<Vec<u64>> = model
        .shapes
        .iter()
        .map(|ms| shape_solid_ids(&ms.shape))
        .collect();
    let mut redundant = vec![false; model.shapes.len()];
    for i in 0..model.shapes.len() {
        let shape = &model.shapes[i].shape;
        if !(shape.is_compound() || shape.is_compsolid()) || solid_sets[i].is_empty() {
            continue;
        }
        let own_len = solid_sets[i].len();
        let covered = solid_sets[i].iter().all(|sid| {
            (0..solid_sets.len()).any(|j| {
                j != i
                    && solid_sets[j].binary_search(sid).is_ok()
                    && (solid_sets[j].len() < own_len
                        || (solid_sets[j].len() == own_len && j < i))
            })
        });
        if covered {
            redundant[i] = true;
        }
    }
    if std::env::var_os("RC3D_STEPDEDUP").is_some() {
        for (i, ms) in model.shapes.iter().enumerate() {
            eprintln!(
                "[STEPDEDUP] i={} name=<{}> type={:?} solids={} redundant={}",
                i,
                ms.name,
                ms.shape.shape_type(),
                solid_sets[i].len(),
                redundant[i]
            );
        }
    }
    redundant
}

fn build_shape_groups(model: &BRepModel, options: &StepImportOptions) -> Vec<ShapeGroup> {
    let mut groups: Vec<ShapeGroup> = Vec::new();
    let mut lookup: HashMap<ShapeInstanceKey, usize> = HashMap::new();
    for (shape_index, model_shape) in model.shapes.iter().enumerate() {
        let Some(key) = shape_instance_key(model, model_shape, options) else {
            groups.push(ShapeGroup {
                first_index: shape_index,
                indices: vec![shape_index],
            });
            continue;
        };
        if let Some(&group_index) = lookup.get(&key) {
            groups[group_index].indices.push(shape_index);
            continue;
        }
        let group_index = groups.len();
        groups.push(ShapeGroup {
            first_index: shape_index,
            indices: vec![shape_index],
        });
        lookup.insert(key, group_index);
    }
    groups
}

/// Delta transform mapping a cached world-space mesh to an occurrence's world
/// space: `Some(None)` means no transform is needed, `Some(Some(trsf))` is a
/// proper rigid motion, `None` means the placement is scaled or mirrored and
/// the occurrence must be converted independently.
fn proper_rigid_delta(
    cached: &TopLocLocation,
    current: &TopLocLocation,
) -> Option<Option<GpTrsf>> {
    if cached.is_equal(current) {
        return Some(None);
    }
    let inverse = cached.transformation().inverted().ok()?;
    let delta = current.transformation().multiplied(&inverse);
    if delta.form() == TrsfForm::Identity {
        return Some(None);
    }
    if (delta.scale - 1.0).abs() > 1e-9 {
        return None;
    }
    let m = delta.h_vectorial_part().m;
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if det <= 0.0 || (det - 1.0).abs() > 1e-6 {
        return None;
    }
    Some(Some(delta))
}

fn transform_render_point(trsf: &GpTrsf, p: [f32; 3]) -> [f32; 3] {
    let mut xyz = GpXyz::new(p[0] as f64, -p[2] as f64, p[1] as f64);
    trsf.transforms_xyz(&mut xyz);
    [xyz.x as f32, xyz.z as f32, -(xyz.y as f32)]
}

fn transform_render_direction(trsf: &GpTrsf, d: [f32; 3]) -> [f32; 3] {
    let mut xyz = GpXyz::new(d[0] as f64, -d[2] as f64, d[1] as f64);
    trsf.transforms_xyz_dir(&mut xyz);
    let out = [xyz.x, xyz.z, -xyz.y];
    let len = (out[0] * out[0] + out[1] * out[1] + out[2] * out[2]).sqrt();
    if len > 1e-12 {
        [(out[0] / len) as f32, (out[1] / len) as f32, (out[2] / len) as f32]
    } else {
        d
    }
}

fn apply_rigid_delta(converted: &mut ConvertedShape, delta: &GpTrsf) {
    let spec = &mut converted.spec;
    for vertex in &mut spec.vertices {
        vertex.position = transform_render_point(delta, vertex.position);
        vertex.normal = transform_render_direction(delta, vertex.normal);
        let tangent = transform_render_direction(
            delta,
            [vertex.tangent[0], vertex.tangent[1], vertex.tangent[2]],
        );
        vertex.tangent[0] = tangent[0];
        vertex.tangent[1] = tangent[1];
        vertex.tangent[2] = tangent[2];
    }
    for set in &mut spec.edge_sets {
        for position in &mut set.positions {
            *position = transform_render_point(delta, *position);
        }
    }
}

/// Parse a STEP file and return both the initial scene graph and the parsed
/// kernel model so a caller can build a refinement session without re-reading
/// or re-tessellating the file.
pub(crate) fn parse_step_file_parts(
    path: &Path,
    options: &StepImportOptions,
    progress: crate::ImportProgress<'_>,
) -> Result<(SceneGraph, BRepModel), StepError> {
    let prof = std::env::var_os("RC3D_PROF").is_some();
    let t_all = Instant::now();
    options.validate()?;
    progress(0.02, "Parsing STEP");
    let model = parse_step_model_with_progress(path, progress)?;
    let t_parse = Instant::now();
    progress(0.35, "Tessellating STEP");
    let deflection_mode = options.deflection;
    let deflection = resolve_model_step_deflection(deflection_mode, &model)?;
    if prof {
        eprintln!("[PROF][io] resolve_deflection: {:.1}ms", t_parse.elapsed().as_secs_f64() * 1000.0);
    }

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
    let shape_total = model.shapes.len().max(1);
    let report_stride = (shape_total / 100).max(1);
    let finished_shapes = std::sync::atomic::AtomicUsize::new(0);

    // Assembly occurrences of one underlying TShape share a single local mesh:
    // each unique key is tessellated and edge-extracted once on the Rayon pool
    // and the remaining occurrences are rigidly transformed from the cached
    // result instead of re-meshing identical B-Rep geometry.
    let redundant_shapes = redundant_step_shapes(&model);
    let mut shape_groups = build_shape_groups(&model, options);
    shape_groups.retain(|group| !redundant_shapes[group.first_index]);
    // Start the heaviest unique shapes first so their faces can be stolen by
    // idle workers instead of leaving a long tail at the end of the pool.
    let group_weights: Vec<usize> = shape_groups
        .iter()
        .map(|group| {
            let shape = &model.shapes[group.first_index].shape;
            let face_count = faces_of(shape).len();
            let edge_count = map_shapes_and_ancestors(shape, ShapeType::Edge, ShapeType::Face).len();
            face_count * 8 + edge_count
        })
        .collect();
    let mut order: Vec<usize> = (0..shape_groups.len()).collect();
    order.sort_by(|&a, &b| group_weights[b].cmp(&group_weights[a]).then_with(|| a.cmp(&b)));
    let mut sorted_groups: Vec<Option<ShapeGroup>> = shape_groups.drain(..).map(Some).collect();
    shape_groups = order
        .into_iter()
        .map(|i| sorted_groups[i].take().expect("shape group permutation"))
        .collect();
    let t_mesh = Instant::now();
    let prof_cpu_ns = std::sync::atomic::AtomicU64::new(0);
    let unique_shapes: Vec<Result<Option<ConvertedShape>, StepError>> = shape_groups
        .par_iter()
        .map(|group| {
            let shape_index = group.first_index;
            let model_shape = &model.shapes[shape_index];
            let t_conv = Instant::now();
            let result = convert_model_shape_with_deflection(
                &model,
                model_shape,
                shape_index,
                deflection,
                options,
            );
            let conv_ms = t_conv.elapsed().as_secs_f64() * 1000.0;
            if prof {
                prof_cpu_ns.fetch_add(t_conv.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                if conv_ms > 250.0 {
                    eprintln!(
                        "[PROF][io] slow_shape idx={} name=<{}> occurrences={} {:.1}ms",
                        shape_index, model_shape.name, group.indices.len(), conv_ms
                    );
                }
            }
            let done = finished_shapes.fetch_add(group.indices.len(), std::sync::atomic::Ordering::Relaxed)
                + group.indices.len();
            if done >= shape_total || done % report_stride == 0 {
                let fraction = 0.35 + 0.55 * (done.min(shape_total) as f32 / shape_total as f32);
                progress(fraction, "Tessellating STEP");
            }
            result
        })
        .collect();
    let mut converted_slots: Vec<Option<Result<Option<ConvertedShape>, StepError>>> =
        (0..model.shapes.len())
            .map(|i| {
                if redundant_shapes[i] {
                    Some(Ok(None))
                } else {
                    None
                }
            })
            .collect();
    let mut fallback_indices: Vec<usize> = Vec::new();
    let copied_slots: Vec<(Vec<(usize, Result<Option<ConvertedShape>, StepError>)>, Vec<usize>)> =
        shape_groups
            .par_iter()
            .zip(unique_shapes.par_iter())
            .map(|(group, base_result)| {
                let mut slots = Vec::with_capacity(group.indices.len().saturating_sub(1));
                let mut fallback = Vec::new();
                let cached_loc = model.shapes[group.first_index].shape.location();
                for &shape_index in group.indices.iter() {
                    if shape_index == group.first_index {
                        continue;
                    }
                    let model_shape = &model.shapes[shape_index];
                    let current_loc = model_shape.shape.location();
                    match base_result {
                        Ok(Some(base)) => match proper_rigid_delta(cached_loc, current_loc) {
                            Some(delta) => {
                                let mut copy = base.clone();
                                if let Some(delta) = delta {
                                    apply_rigid_delta(&mut copy, &delta);
                                }
                                copy.spec.spec_id =
                                    step_shape_spec_id(&model_shape.shape, shape_index);
                                copy.spec.bounds = copy.spec.compute_bounds();
                                slots.push((shape_index, Ok(Some(copy))));
                            }
                            None => fallback.push(shape_index),
                        },
                        Ok(None) => slots.push((shape_index, Ok(None))),
                        Err(err) => slots
                            .push((shape_index, Err(StepError::Kernel(err.to_string())))),
                    }
                }
                (slots, fallback)
            })
            .collect();
    for ((group, base_result), (slots, fallback)) in shape_groups
        .iter()
        .zip(unique_shapes)
        .zip(copied_slots)
    {
        for (shape_index, slot) in slots {
            converted_slots[shape_index] = Some(slot);
        }
        fallback_indices.extend(fallback);
        converted_slots[group.first_index] = Some(base_result);
    }
    if !fallback_indices.is_empty() {
        let fallback_results: Vec<(usize, Result<Option<ConvertedShape>, StepError>)> =
            fallback_indices
                .par_iter()
                .map(|&shape_index| {
                    let model_shape = &model.shapes[shape_index];
                    let result = convert_model_shape_with_deflection(
                        &model,
                        model_shape,
                        shape_index,
                        deflection,
                        options,
                    );
                    (shape_index, result)
                })
                .collect();
        for (shape_index, result) in fallback_results {
            converted_slots[shape_index] = Some(result);
        }
    }
    let converted_shapes: Vec<Result<Option<ConvertedShape>, StepError>> = converted_slots
        .into_iter()
        .enumerate()
        .map(|(shape_index, slot)| {
            slot.unwrap_or_else(|| {
                Err(StepError::Kernel(format!(
                    "STEP shape {shape_index} conversion result missing"
                )))
            })
        })
        .collect();
    if prof {
        let unique_count = shape_groups.len();
        eprintln!(
            "[PROF][io] tessellate+convert_shapes: {:.1}ms cpu_sum={:.1}ms unique={} total={} fallback={}",
            t_mesh.elapsed().as_secs_f64() * 1000.0,
            prof_cpu_ns.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1_000_000.0,
            unique_count,
            model.shapes.len(),
            fallback_indices.len()
        );
    }
    progress(0.92, "Building scene");
    let t_build = Instant::now();

    for ((shape_index, model_shape), converted) in
        model.shapes.iter().enumerate().zip(converted_shapes)
    {
        match converted {
            Ok(Some(converted)) => {
                let stats = &converted.stats;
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
                if std::env::var_os("RC3D_SHAPEBND").is_some() {
                    let b = &converted.spec.bounds;
                    eprintln!(
                        "[SHAPEBND] name=<{}> tri={} parts={} bbox=({:.2},{:.2},{:.2})..({:.2},{:.2},{:.2})",
                        name,
                        stats.triangles,
                        stats.parts,
                        b.min[0], b.min[1], b.min[2], b.max[0], b.max[1], b.max[2]
                    );
                }
                let node = graph.add_child(root, NodeData::IndexedFaceSet(
                    converted.into_indexed_face_set(),
                ));
                if let Some(entry) = graph.get_mut(node) {
                    entry.name = Some(name);
                }
                shape_count += 1;
            }
            Ok(None) => {
                if std::env::var_os("RC3D_SHAPEBND").is_some() {
                    eprintln!("[SHAPEBND-SKIP] name=<{}>", model_shape.name);
                }
            }
            Err(err) => {
                log::warn!("STEP shape '{}' skipped: {err}", model_shape.name);
            }
        }
    }

    if triangle_count == 0 {
        return Err(StepError::Empty);
    }
    log::debug!(
        "STEP loaded: shapes={shape_count} vertices={vertex_count} triangles={triangle_count} edges={edge_count} wire_segments={wire_segment_count} duplicate_edges={duplicate_edge_count} missing_faces={missing_face_count} deflection={deflection_mode:?}"
    );
    progress(1.0, "Ready");
    if prof {
        eprintln!(
            "[PROF][io] build_scene: {:.1}ms | total parse_step_file_parts: {:.1}ms",
            t_build.elapsed().as_secs_f64() * 1000.0,
            t_all.elapsed().as_secs_f64() * 1000.0
        );
    }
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
    convert_shape_parts_internal(
        shape,
        "Shape",
        shape_index,
        deflection,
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
    convert_shape_parts_internal(
        shape,
        "Shape",
        shape_index,
        deflection,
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
    convert_shape_parts_internal(
        shape,
        "Shape",
        shape_index,
        deflection,
        styles,
        options,
    )
}

/// Convert a bare `TopoShape` with a caller-resolved deflection and optional
/// captured appearance, distributing compound children across the Rayon pool.
///
/// This matches [`parse_step_file_parts`](self) for shapes that cross a worker
/// boundary as a single compound `TopoShape`: each leaf/composite child is
/// tessellated and converted independently, face ids are offset into the
/// compound's [`faces_of`] order and style slots are sliced per child.
pub fn convert_shape_parts_with_styles(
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
    convert_shape_parts_internal(
        shape,
        "Shape",
        shape_index,
        deflection,
        styles,
        options,
    )
}

fn collect_convert_parts(shape: &TopoShape, out: &mut Vec<TopoShape>) {
    if matches!(shape.shape_type(), ShapeType::Compound | ShapeType::CompSolid) {
        let children = occt_topo::cumulated_children(shape);
        if !children.is_empty() {
            for child in children {
                collect_convert_parts(&child, out);
            }
            return;
        }
    }
    out.push(shape.clone());
}

fn convert_shape_parts_internal(
    shape: &TopoShape,
    shape_name: &str,
    shape_index: usize,
    deflection: f64,
    styles: Option<&ShapeStyleSnapshot>,
    options: &StepImportOptions,
) -> Result<Option<ConvertedShape>, StepError> {
    let mut parts: Vec<TopoShape> = Vec::new();
    collect_convert_parts(shape, &mut parts);
    if parts.len() <= 1 {
        return convert_shape_internal(
            shape,
            shape_name,
            shape_index,
            deflection,
            None,
            styles,
            options,
        );
    }
    let total_faces = faces_of(shape).len();
    let mut offsets: Vec<(usize, usize)> = Vec::with_capacity(parts.len());
    let mut accumulated = 0usize;
    for part in &parts {
        let count = faces_of(part).len();
        offsets.push((accumulated, count));
        accumulated += count;
    }
    // Only split when the flattened child faces reproduce the compound face
    // order one-to-one; otherwise keep the canonical whole-shape path.
    if accumulated != total_faces {
        return convert_shape_internal(
            shape,
            shape_name,
            shape_index,
            deflection,
            None,
            styles,
            options,
        );
    }
    let snapshots: Vec<Option<ShapeStyleSnapshot>> = match styles {
        Some(snapshot) => offsets
            .iter()
            .map(|&(offset, count)| {
                Some(ShapeStyleSnapshot {
                    materials: snapshot.materials.clone(),
                    face_slots: snapshot
                        .face_slots
                        .get(offset..offset.saturating_add(count))
                        .unwrap_or(&[])
                        .to_vec(),
                    default_slot: snapshot.default_slot,
                })
            })
            .collect(),
        None => vec![None; parts.len()],
    };
    let results: Vec<Result<Option<ConvertedShape>, StepError>> = parts
        .par_iter()
        .enumerate()
        .map(|(index, part)| {
            let name = format!("{shape_name}[{index}]");
            let snapshot = snapshots.get(index).and_then(|item| item.as_ref());
            convert_shape_internal(
                part,
                &name,
                index,
                deflection,
                None,
                snapshot,
                options,
            )
        })
        .collect();

    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut merged_parts = Vec::new();
    let mut edge_positions = Vec::new();
    let mut materials: Option<Vec<MaterialNode>> = None;
    let mut stats = ShapeConversionStats {
        deflection,
        ..Default::default()
    };
    for (index, result) in results.into_iter().enumerate() {
        let Some(child) = result? else {
            continue;
        };
        let (face_offset, _) = offsets[index];
        if materials.is_none() {
            materials = Some(child.materials);
        }
        let vertex_offset = vertices.len() as u32;
        let index_offset = indices.len() as u32;
        vertices.extend(child.spec.vertices);
        indices.extend(child.spec.indices.into_iter().map(|value| value + vertex_offset));
        merged_parts.extend(child.spec.parts.into_iter().map(|mut part| {
            part.index_start = part.index_start.saturating_add(index_offset);
            part.face_id = part.face_id.saturating_add(face_offset as u32);
            part
        }));
        for edge_set in child.spec.edge_sets {
            edge_positions.extend(edge_set.positions);
        }
        stats.faces += child.stats.faces;
        stats.missing_faces.extend(
            child
                .stats
                .missing_faces
                .into_iter()
                .map(|item| item + face_offset),
        );
        stats.edges.wire_segments += child.stats.edges.wire_segments;
        stats.edges.unique_edges += child.stats.edges.unique_edges;
        stats.edges.duplicate_edges_removed += child.stats.edges.duplicate_edges_removed;
        stats.tessellate_ms += child.stats.tessellate_ms;
        stats.wireframe_ms += child.stats.wireframe_ms;
        stats.convert_ms += child.stats.convert_ms;
    }
    if vertices.is_empty() || indices.is_empty() {
        return Ok(None);
    }
    let mut spec = GeometrySpec::new(
        step_shape_spec_id(shape, shape_index),
        1,
        GeometryFidelity::brep(),
    );
    spec.refinement = options.refinement_mode;
    spec.vertices = vertices;
    spec.indices = indices;
    spec.parts = merged_parts;
    if !edge_positions.is_empty() {
        spec.push_edge_set(
            EdgeSetKind::Feature,
            EdgeSource::TopologicalTrim,
            edge_positions,
        );
    }
    spec.bounds = spec.compute_bounds();
    spec.validate()
        .map_err(|err| StepError::InvalidSpec(err.to_string()))?;
    let materials = materials.unwrap_or_default();
    stats.vertices = spec.vertices.len();
    stats.triangles = spec.indices.len() / 3;
    stats.parts = spec.parts.len();
    stats.materials = materials.len();
    Ok(Some(ConvertedShape {
        spec,
        materials,
        stats,
    }))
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
/// `options.preserve_styles` is set; callers with a pre-resolved model-level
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
    if faces_of(shape).is_empty() {
        // Shape-less product nodes (empty compounds for products whose
        // representation carries only placement axes) have nothing to mesh.
        return Ok(None);
    }
    let tess_start = Instant::now();
    let tessellation =
        tessellate_shape_with_angle(shape, deflection, options.angular_deflection_radians())
            .map_err(StepError::Tessellation)?;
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
    let mut fallback_faces_recovered = 0usize;

    for face in &tessellation.faces {
        let mut fallback_vertices = Vec::new();
        let mut fallback_triangles = Vec::new();
        let (face_vertices, face_triangles) =
            if face.vertices.is_empty() || face.triangles.is_empty() {
                let (vs, ts) = occt_topo::wireframe::face_to_triangles(&face.face, deflection);
                if !vs.is_empty() && !ts.is_empty() {
                    fallback_faces_recovered += 1;
                }
                fallback_vertices = vs;
                fallback_triangles = ts;
                (&fallback_vertices[..], &fallback_triangles[..])
            } else {
                (&face.vertices[..], &face.triangles[..])
            };
        if face_vertices.is_empty() || face_triangles.is_empty() {
            if std::env::var_os("RC3D_STEP_DBG").is_some() {
                let b = occt_topo::brep_bnd_lib::shape_bnd_box(&face.face.0);
                let mut edge_count = 0usize;
                let mut edge_min = [f64::INFINITY; 3];
                let mut edge_max = [f64::NEG_INFINITY; 3];
                let mut edge_explorer = Explorer::new(&face.face.0, ShapeType::Edge);
                while edge_explorer.more() {
                    edge_count += 1;
                    let edge = Edge(edge_explorer.current().clone());
                    for p in edge_to_polyline(&edge, deflection) {
                        let coords = [p.x(), p.y(), p.z()];
                        for k in 0..3 {
                            edge_min[k] = edge_min[k].min(coords[k]);
                            edge_max[k] = edge_max[k].max(coords[k]);
                        }
                    }
                    edge_explorer.next();
                }
                let bbox_text = if b.is_void() || !b.has_finite_part() {
                    "void".to_string()
                } else {
                    let fb = if b.is_open() { b.finite_part() } else { b };
                    let mn = fb.corner_min();
                    let mx = fb.corner_max();
                    format!(
                        "({:.2},{:.2},{:.2})..({:.2},{:.2},{:.2})",
                        mn.x(), mn.y(), mn.z(), mx.x(), mx.y(), mx.z()
                    )
                };
                eprintln!(
                    "[STEPMISS] shape=<{}> face={} bbox={} edges={} edge_bbox=({:.2},{:.2},{:.2})..({:.2},{:.2},{:.2})",
                    shape_name, face.face_index, bbox_text, edge_count,
                    edge_min[0], edge_min[1], edge_min[2],
                    edge_max[0], edge_max[1], edge_max[2]
                );
            }
            continue;
        }
        if face_vertices.iter().any(|p| {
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
        if std::env::var_os("RC3D_STEP_FACEDIAG").is_some() {
            let b = occt_topo::brep_bnd_lib::shape_bnd_box(&face.face.0);
            if !b.is_void() && b.has_finite_part() {
                let fb = if b.is_open() { b.finite_part() } else { b };
                let mn = fb.corner_min();
                let mx = fb.corner_max();
                let lo = [mn.x().min(mx.x()), mn.y().min(mx.y()), mn.z().min(mx.z())];
                let hi = [mn.x().max(mx.x()), mn.y().max(mx.y()), mn.z().max(mx.z())];
                let diag = ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2)).sqrt();
                let tol = (diag * 0.05).max(0.5);
                let mut outliers = 0usize;
                let mut sample = Vec::new();
                for p in face_vertices {
                    let c = [p.x(), p.y(), p.z()];
                    let out = (0..3).any(|k| c[k] < lo[k] - tol || c[k] > hi[k] + tol);
                    if out {
                        outliers += 1;
                        if sample.len() < 3 {
                            sample.push(c);
                        }
                    }
                }
                if outliers > 0 {
                    if std::env::var_os("RC3D_STEP_FACEDIAG2").is_some()
                        && shape_name == "97972A211"
                    {
                        if let Some(tri) = occt_topo::brep_tool::BRepTool::face_triangulation(&face.face) {
                            let trsf2 = face.face.0.location().transformation();
                            let surf = occt_topo::brep_tool::BRepTool::face_surface(&face.face);
                            eprintln!(
                                "[FACEDIAG2] face={} loc_identity={} trsf={:?}",
                                face.face_index,
                                face.face.0.location().is_identity(),
                                trsf2.translation_part()
                            );
                            let show = |vi: usize| {
                                let p = &face_vertices[vi];
                                let raw = tri.nodes.get(vi);
                                let uvn = tri.uv_nodes.as_ref().and_then(|u| u.get(vi).copied());
                                let eval = match (surf.as_deref(), uvn) {
                                    (Some(s), Some((u, v))) => {
                                        let (pt, _, _) = s.d1(u, v);
                                        let w = pt.transformed(&trsf2);
                                        Some((
                                            (pt.x(), pt.y(), pt.z()),
                                            (w.x(), w.y(), w.z()),
                                        ))
                                    }
                                    _ => None,
                                };
                                eprintln!(
                                    "[FACEDIAG2]   vi={} world=({:.4},{:.4},{:.4}) raw={:?} uv={:?} eval={:?}",
                                    vi, p.x(), p.y(), p.z(),
                                    raw.map(|r| (r.x(), r.y(), r.z())),
                                    uvn, eval
                                );
                            };
                            for (vi, p) in face_vertices.iter().enumerate() {
                                let c = [p.x(), p.y(), p.z()];
                                let out = (0..3).any(|k| c[k] < lo[k] - tol || c[k] > hi[k] + tol);
                                if out {
                                    show(vi);
                                    for (ti, t) in face.triangles.iter().enumerate() {
                                        if t.n0 == vi || t.n1 == vi || t.n2 == vi {
                                            let others = [t.n0, t.n1, t.n2].iter().map(|&j| j).collect::<Vec<_>>();
                                            eprintln!("[FACEDIAG2]     tri={} indices={:?}", ti, others);
                                            for &j in &others {
                                                if j != vi {
                                                    show(j);
                                                }
                                            }
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    let st = occt_topo::brep_tool::BRepTool::face_surface(&face.face)
                        .map(|s| {
                            use occt_topo::meshing::range_splitter::{mesh_surface_type, MeshSurfaceType};
                            match mesh_surface_type(s.as_ref()) {
                                MeshSurfaceType::Plane => "Plane",
                                MeshSurfaceType::Cylinder => "Cyl",
                                MeshSurfaceType::Cone => "Cone",
                                MeshSurfaceType::Sphere => "Sphere",
                                MeshSurfaceType::Torus => "Torus",
                                MeshSurfaceType::SurfaceOfRevolution => "Rev",
                                MeshSurfaceType::SurfaceOfExtrusion => "Extr",
                                MeshSurfaceType::BezierSurface => "Bezier",
                                MeshSurfaceType::BSplineSurface => "BSpline",
                                MeshSurfaceType::OffsetSurface => "Offset",
                                MeshSurfaceType::OtherSurface => "Other",
                            }
                        })
                        .unwrap_or("?");
                    let loc = face.face.0.location();
                    let loc_id = loc.is_identity();
                    let tr = loc.transformation();
                    let tp = tr.translation_part();
                    eprintln!(
                        "[FACEDIAG] shape=<{}> face={} surf={} verts={} tris={} outliers={} loc_identity={} tr=({:.2},{:.2},{:.2}) bbox=({:.1},{:.1},{:.1})..({:.1},{:.1},{:.1}) sample={:?}",
                        shape_name, face.face_index, st, face_vertices.len(), face_triangles.len(),
                        outliers, loc_id, tp.x(), tp.y(), tp.z(),
                        lo[0], lo[1], lo[2], hi[0], hi[1], hi[2], sample
                    );
                }
            }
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
            vertices: face_vertices.to_vec(),
            triangles: face_triangles.to_vec(),
            source_shape: ShapeType::Face,
        };
        let face_normals = if face.normals.len() == face_vertices.len() {
            face.normals.clone()
        } else {
            compute_vertex_normals(&raw)
        };
        let vertex_offset = vertices.len() as u32;
        let index_start = indices.len() as u32;

        for (vertex_index, point) in face_vertices.iter().enumerate() {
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

        for tri in face_triangles {
            let (n0, n1, n2) = (tri.n0, tri.n1, tri.n2);
            if n0 >= face_vertices.len() || n1 >= face_vertices.len() || n2 >= face_vertices.len() {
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
        collect_wire_edges(shape, shape_name, deflection, options);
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

    if std::env::var_os("RC3D_STEP_DBG").is_some() {
        let bb = occt_topo::brep_bnd_lib::shape_bnd_box(shape);
        let (bmn, bmx) = if bb.is_void() {
            ([0.0f32; 3], [0.0f32; 3])
        } else {
            let b = bb.finite_part();
            let mn = b.corner_min();
            let mx = b.corner_max();
            (
                to_render_point(mn.x(), mn.y(), mn.z()),
                to_render_point(mx.x(), mx.y(), mx.z()),
            )
        };
        eprintln!(
            "[STEPBND] shape=<{}> brep=({:.2},{:.2},{:.2})..({:.2},{:.2},{:.2}) mesh=({:.2},{:.2},{:.2})..({:.2},{:.2},{:.2})",
            shape_name,
            bmn[0], bmn[1], bmn[2], bmx[0], bmx[1], bmx[2],
            spec.bounds.min[0], spec.bounds.min[1], spec.bounds.min[2],
            spec.bounds.max[0], spec.bounds.max[1], spec.bounds.max[2],
        );
        use std::hash::{Hash, Hasher};
        let mut state_hasher = std::collections::hash_map::DefaultHasher::new();
        for part in &spec.parts {
            part.index_start.hash(&mut state_hasher);
            part.index_count.hash(&mut state_hasher);
            part.material_slot.hash(&mut state_hasher);
        }
        let part_hash = state_hasher.finish();
        let mut palette_hasher = std::collections::hash_map::DefaultHasher::new();
        for material in &palette {
            material.base_color.x.to_bits().hash(&mut palette_hasher);
            material.base_color.y.to_bits().hash(&mut palette_hasher);
            material.base_color.z.to_bits().hash(&mut palette_hasher);
            material.opacity.to_bits().hash(&mut palette_hasher);
            material.metallic.to_bits().hash(&mut palette_hasher);
            material.roughness.to_bits().hash(&mut palette_hasher);
        }
        let palette_hash = palette_hasher.finish();
        let first_color = palette
            .first()
            .map(|m| (m.base_color.x, m.base_color.y, m.base_color.z, m.opacity))
            .unwrap_or((0.0, 0.0, 0.0, 0.0));
        use occt_topo::meshing::range_splitter::{mesh_surface_type, MeshSurfaceType};
        let surf_idx = |kind: MeshSurfaceType| -> usize {
            match kind {
                MeshSurfaceType::Plane => 0,
                MeshSurfaceType::Cylinder => 1,
                MeshSurfaceType::Cone => 2,
                MeshSurfaceType::Sphere => 3,
                MeshSurfaceType::Torus => 4,
                MeshSurfaceType::SurfaceOfRevolution => 5,
                MeshSurfaceType::SurfaceOfExtrusion => 6,
                MeshSurfaceType::BezierSurface => 7,
                MeshSurfaceType::BSplineSurface => 8,
                MeshSurfaceType::OffsetSurface => 9,
                MeshSurfaceType::OtherSurface => 10,
            }
        };
        let surf_names = [
            "Plane", "Cyl", "Cone", "Sphere", "Torus", "Rev", "Extr", "Bezier", "BSpline", "Offset", "Other",
        ];
        let mut sliver_10 = 0usize;
        let mut sliver_20 = 0usize;
        let mut sliver_50 = 0usize;
        let mut degenerate = 0usize;
        let mut worst_aspect = 0.0f64;
        let mut worst_tri = ([0.0f32; 3], [0.0f32; 3], [0.0f32; 3]);
        let mut worst_face = usize::MAX;
        let tri_count = spec.indices.len() / 3;
        let mut tri_face = vec![usize::MAX; tri_count];
        let mut cursor = 0usize;
        for (fi, face) in tessellation.faces.iter().enumerate() {
            let n = face.triangles.len().min(tri_count.saturating_sub(cursor));
            for slot in tri_face.iter_mut().skip(cursor).take(n) {
                *slot = fi;
            }
            cursor += n;
        }
        let face_surface: Vec<usize> = tessellation
            .faces
            .iter()
            .map(|f| {
                occt_topo::brep_tool::BRepTool::face_surface(&f.face)
                    .map(|s| surf_idx(mesh_surface_type(s.as_ref())))
                    .unwrap_or(10)
            })
            .collect();
        let mut surf_tris = [0usize; 11];
        let mut surf_s20 = [0usize; 11];
        let mut surf_s50 = [0usize; 11];
        let mut visible: Vec<(f64, f64, f64, usize, &'static str)> = Vec::new();
        let mut sliver_curved_15 = 0usize;
        let mut sliver_curved_45 = 0usize;
        let mut sliver_flipped = 0usize;
        let mut sliver_total_checked = 0usize;
        let tri_pos = |idx: u32| -> [f64; 3] {
            let v = &spec.vertices[idx as usize];
            [v.position[0] as f64, v.position[1] as f64, v.position[2] as f64]
        };
        for (ti, tri) in spec.indices.chunks_exact(3).enumerate() {
            let a = tri_pos(tri[0]);
            let b = tri_pos(tri[1]);
            let c = tri_pos(tri[2]);
            let e = |p: [f64; 3], q: [f64; 3]| {
                ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
            };
            let ab = e(a, b);
            let bc = e(b, c);
            let ca = e(c, a);
            let lmax = ab.max(bc).max(ca);
            let ux = b[0] - a[0];
            let uy = b[1] - a[1];
            let uz = b[2] - a[2];
            let vx = c[0] - a[0];
            let vy = c[1] - a[1];
            let vz = c[2] - a[2];
            let cx = uy * vz - uz * vy;
            let cy = uz * vx - ux * vz;
            let cz = ux * vy - uy * vx;
            let area = 0.5 * (cx * cx + cy * cy + cz * cz).sqrt();
            let fi = tri_face.get(ti).copied().unwrap_or(usize::MAX);
            let si = if fi < face_surface.len() { face_surface[fi] } else { 10 };
            surf_tris[si] += 1;
            if area <= 1e-12 || lmax <= 1e-12 {
                degenerate += 1;
                continue;
            }
            let aspect = lmax * lmax / (2.0 * area);
            if aspect > 10.0 { sliver_10 += 1; }
            if aspect > 20.0 {
                sliver_20 += 1;
                surf_s20[si] += 1;
                let width = 2.0 * area / lmax;
                if lmax > 4.0 && width > 0.08 {
                    let st = if fi < face_surface.len() { surf_names[face_surface[fi]] } else { "?" };
                    visible.push((lmax, width, aspect, fi, st));
                }
                if lmax > 4.0 && width > 0.08 {
                    sliver_total_checked += 1;
                    let gm = (cx / (2.0 * area), cy / (2.0 * area), cz / (2.0 * area));
                    let mut min_dot = 1.0f64;
                    let mut wind_dot = 0.0f64;
                    let mut wind_n = 0usize;
                    for &vi in tri {
                        let vn = spec.vertices[vi as usize].normal;
                        let vn = [vn[0] as f64, vn[1] as f64, vn[2] as f64];
                        let d = vn[0] * gm.0 + vn[1] * gm.1 + vn[2] * gm.2;
                        if wind_n < 1 { wind_dot = d; }
                        wind_n += 1;
                        min_dot = min_dot.min(d);
                    }
                    if min_dot < 0.0 { sliver_flipped += 1; }
                    let spread = min_dot.clamp(-1.0, 1.0).acos().to_degrees();
                    if spread > 15.0 { sliver_curved_15 += 1; }
                    if spread > 45.0 { sliver_curved_45 += 1; }
                }
            }
            if aspect > 50.0 {
                sliver_50 += 1;
                surf_s50[si] += 1;
            }
            if aspect > worst_aspect {
                worst_aspect = aspect;
                worst_face = fi;
                worst_tri = (
                    [a[0] as f32, a[1] as f32, a[2] as f32],
                    [b[0] as f32, b[1] as f32, b[2] as f32],
                    [c[0] as f32, c[1] as f32, c[2] as f32],
                );
            }
        }
        visible.sort_by(|x, y| (y.0 * y.1).partial_cmp(&(x.0 * x.1)).unwrap_or(std::cmp::Ordering::Equal));
        let surf_summary: String = (0..11)
            .filter(|&i| surf_tris[i] > 0)
            .map(|i| format!("{}:{}/{}/{}", surf_names[i], surf_s20[i], surf_s50[i], surf_tris[i]))
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!(
            "[STEPTRI] shape=<{}> tris={} degenerate={} aspect>10={} >20={} >50={} worst_aspect={:.1} face={} worst=({:.2},{:.2},{:.2}|{:.2},{:.2},{:.2}|{:.2},{:.2},{:.2})",
            shape_name, tri_count, degenerate, sliver_10, sliver_20, sliver_50,
            worst_aspect, worst_face,
            worst_tri.0[0], worst_tri.0[1], worst_tri.0[2],
            worst_tri.1[0], worst_tri.1[1], worst_tri.1[2],
            worst_tri.2[0], worst_tri.2[1], worst_tri.2[2],
        );
        let mut vis_by_surface = [0usize; 11];
        for &(_, _, _, fi, _) in &visible {
            let si = if fi < face_surface.len() { face_surface[fi] } else { 10 };
            vis_by_surface[si] += 1;
        }
        let vis_summary: String = (0..11)
            .filter(|&i| vis_by_surface[i] > 0)
            .map(|i| format!("{}:{}", surf_names[i], vis_by_surface[i]))
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!(
            "[STEPSURF] shape=<{}> (s20/s50/total per surface) {} visible_slivers={} vis_by_surface=[{}] checked={} curved15={} curved45={} flipped={} top={:?}",
            shape_name,
            surf_summary,
            visible.len(),
            vis_summary,
            sliver_total_checked,
            sliver_curved_15,
            sliver_curved_45,
            sliver_flipped,
            visible.iter().take(4).collect::<Vec<_>>(),
        );
        eprintln!(
            "[STEPDBG] shape=<{}> faces={} missing={} fallback={} verts={} tris={} parts={} edges={} bounds=({:.2},{:.2},{:.2})..({:.2},{:.2},{:.2}) pal={} ph={:x} parth={:x} c0=({:.3},{:.3},{:.3},{:.3})",
            shape_name,
            tessellation.faces.len(),
            tessellation.missing_faces.len(),
            fallback_faces_recovered,
            spec.vertices.len(),
            spec.indices.len() / 3,
            spec.parts.len(),
            edge_stats.unique_edges,
            spec.bounds.min[0],
            spec.bounds.min[1],
            spec.bounds.min[2],
            spec.bounds.max[0],
            spec.bounds.max[1],
            spec.bounds.max[2],
            palette.len(),
            palette_hash,
            part_hash,
            first_color.0,
            first_color.1,
            first_color.2,
            first_color.3
        );
    }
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
    shape_name: &str,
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
    // Match StdPrs_ShadedShape::fillFaceBoundaries: emit only edges that bound
    // at least one face; free edges are not part of the face boundary overlay.
    let edge_faces = map_shapes_and_ancestors(shape, ShapeType::Edge, ShapeType::Face);
    let dbg = std::env::var_os("RC3D_STEP_DBG").is_some();
    let mut dbg_edge_index = 0usize;
    let mut dbg_high_segments = 0usize;
    let mut explorer = Explorer::new(shape, ShapeType::Edge);
    while explorer.more() {
        let current = explorer.current().clone();
        let faces = edge_faces.get(&shape_map_key(&current));
        let bounds_face = faces.is_some_and(|faces| !faces.is_empty());
        if !bounds_face {
            explorer.next();
            continue;
        }
        let edge = Edge(current);
        if is_smooth_or_seam_edge(&edge, faces.unwrap()) {
            explorer.next();
            continue;
        }
        // Match `BRepMesh_CurveTessellator::init`, which halves both the linear
        // and angular deflection of the mesh parameters for the 3D edge curve.
        let polyline = edge_to_polyline_with_angular(
            &edge,
            0.5 * deflection,
            0.5 * options.angular_deflection_radians(),
        );
        if polyline.len() < 2 {
            explorer.next();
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
            if dbg {
                let score = |p: [f32; 3]| -p[0] + 2.0 * p[1] - p[2];
                let sa = score(a);
                let sb = score(b);
                if sa.max(sb) > 360.0 {
                    if dbg_high_segments < 12 {
                        eprintln!(
                            "[STEPEDGE] shape=<{}> edge={} face_bound={} a=({:.2},{:.2},{:.2}) b=({:.2},{:.2},{:.2}) score={:.1}",
                            shape_name, dbg_edge_index, bounds_face, a[0], a[1], a[2], b[0], b[1], b[2], sa.max(sb)
                        );
                    }
                    dbg_high_segments += 1;
                }
            }
            edge_positions.push(a);
            edge_positions.push(b);
        }
        dbg_edge_index += 1;
        explorer.next();
    }
    if dbg {
        eprintln!("[STEPEDGE] shape=<{}> edges={} high_segments={}", shape_name, dbg_edge_index, dbg_high_segments);
    }
    let wireframe_ms = wire_start.elapsed().as_secs_f64() * 1000.0;
    (edge_positions, stats, wireframe_ms)
}

/// Hide edges that are invisible in a shaded CAD presentation: periodic seam
/// edges on closed surfaces and edges shared by two faces with G1/C1 or higher
/// continuity. This mirrors what CAD viewers (e.g. OCCT/Mayo with face
/// boundaries off) show: sharp C0 feature edges remain, smooth patch
/// boundaries and seams do not stripe curved surfaces.
fn is_smooth_or_seam_edge(edge: &Edge, faces: &[TopoShape]) -> bool {
    if faces.len() >= 2 && occt_topo::tshape_continuity::max_continuity(edge) > 0 {
        return true;
    }
    faces
        .iter()
        .any(|face| occt_topo::brep_tools::is_really_closed(edge, &Face(face.clone())))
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

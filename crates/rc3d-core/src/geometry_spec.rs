//! Canonical geometry data-specification contract between geometry sources and
//! the render pipeline.
//!
//! The boundary is a versioned, serializable data document ([`GeometrySpec`]),
//! not a trait or function call. Geometry adapters (mesh, NURBS, B-Rep/STEP
//! through an external kernel, procedural) produce `GeometrySpec`; the render
//! side decodes `GeometrySpec` into GPU attributes and draw calls. Refinement
//! is requested through another plain data document ([`GeometrySpecRequest`]).
//!
//! No renderer code holds a reference to a geometry engine or provider object.

use serde::{Deserialize, Serialize};
use std::hash::{Hash, Hasher};
use std::sync::OnceLock;

use crate::fidelity::{EdgeSource, FidelityPolicy, GeometryFidelity};
use crate::math::{Mat4, Vec3};
use crate::utils::hash::FastHasher;
use crate::Aabb;

/// Serialization/schema version of [`GeometrySpec`].
pub const GEOMETRY_SPEC_VERSION: u32 = 1;

/// One vertex in the neutral geometry data specification.
///
/// Named fields are used instead of an interleaved renderer vertex so geometry
/// producers and the render decoder do not share a GPU buffer layout.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeometryVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub texcoord: [f32; 2],
    pub tangent: [f32; 4],
}

impl Default for GeometryVertex {
    fn default() -> Self {
        Self {
            position: [0.0; 3],
            normal: [0.0, 1.0, 0.0],
            texcoord: [0.0; 2],
            tangent: [1.0, 0.0, 0.0, 1.0],
        }
    }
}

/// Semantic class of an edge set carried by a [`GeometrySpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EdgeSetKind {
    /// Feature/crease/trim edges shown in shaded-with-edges modes.
    Feature,
    /// Full wireframe edges.
    Wireframe,
    /// Exact boundary/perimeter edges.
    Boundary,
    /// View-dependent silhouette edges supplied by the geometry side.
    Silhouette,
    /// Parametric isolines (U/V iso-curves) evaluated on exact surfaces.
    Iso,
}

/// One named edge set inside a geometry specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeometryEdgeSet {
    pub kind: EdgeSetKind,
    /// Provenance of these edges (topological trim, mesh crease, explicit...).
    pub source: EdgeSource,
    /// Flat line list in local space: consecutive position pairs.
    pub positions: Vec<[f32; 3]>,
}

/// A material/face partition of the index buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeometryPart {
    pub index_start: u32,
    pub index_count: u32,
    pub material_slot: u32,
    pub face_id: u32,
}

impl GeometryPart {
    pub fn end_index(&self) -> u32 {
        self.index_start.saturating_add(self.index_count)
    }

    pub fn contains_index(&self, index: u32) -> bool {
        index >= self.index_start && index < self.end_index()
    }
}

/// Screen-space refinement state declared by the geometry side.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RefinementMode {
    /// Geometry is final for this revision; no view-dependent refinement.
    #[default]
    Static,
    /// Geometry may be re-evaluated for a new [`GeometrySpecRequest`] and a new
    /// revision of the document delivered to the render side.
    ScreenSpace,
}

/// Serializable local-space bounding box.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeometryBounds {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl GeometryBounds {
    pub const fn empty() -> Self {
        Self {
            min: [f32::MAX; 3],
            max: [f32::MIN; 3],
        }
    }

    pub fn from_aabb(aabb: &Aabb) -> Self {
        Self {
            min: aabb.min.to_array(),
            max: aabb.max.to_array(),
        }
    }

    pub fn to_aabb(&self) -> Aabb {
        if self.is_empty() {
            Aabb::empty()
        } else {
            Aabb {
                min: Vec3::from_array(self.min),
                max: Vec3::from_array(self.max),
            }
        }
    }

    pub fn is_empty(&self) -> bool {
        self.min[0] > self.max[0]
            || self.min[1] > self.max[1]
            || self.min[2] > self.max[2]
    }

    pub fn union(&self, other: &Self) -> Self {
        let mut out = *self;
        for axis in 0..3 {
            out.min[axis] = out.min[axis].min(other.min[axis]);
            out.max[axis] = out.max[axis].max(other.max[axis]);
        }
        out
    }
}

impl Default for GeometryBounds {
    fn default() -> Self {
        Self::empty()
    }
}

/// Canonical, renderer-neutral geometry document.
///
/// This is the single data contract crossing the geometry/render boundary. It
/// is `Serialize + Deserialize` so adapters can exchange it in memory, in a
/// worker thread, over IPC, or through a file without linking the two sides.
#[derive(Debug, Serialize, Deserialize)]
pub struct GeometrySpec {
    /// Version of this document schema.
    #[serde(default = "default_spec_version")]
    pub schema_version: u32,
    /// Stable identity of the geometry source (content/asset identity).
    pub spec_id: u64,
    /// Revision of the source data; changes whenever the document content changes.
    /// For screen-space refinable sources this also encodes the refinement state.
    pub source_revision: u64,
    /// Fidelity provenance consumed as policy metadata by the render side.
    pub fidelity: GeometryFidelity,
    /// Local-space bounds.
    #[serde(default)]
    pub bounds: GeometryBounds,
    /// Named vertex attributes.
    #[serde(default)]
    pub vertices: Vec<GeometryVertex>,
    /// Optional per-vertex RGBA colors aligned with `vertices` (empty = white).
    /// Drives nodal color presentation (`MeshVS_NodalColorPrsBuilder`):
    /// colors interpolate across triangles smoothly via per-vertex attributes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nodal_colors: Vec<[f32; 4]>,
    /// Triangle index buffer (triples).
    #[serde(default)]
    pub indices: Vec<u32>,
    /// Optional material/face partitions; empty means one draw over all indices.
    #[serde(default)]
    pub parts: Vec<GeometryPart>,
    /// Edge sets with per-set provenance.
    #[serde(default)]
    pub edge_sets: Vec<GeometryEdgeSet>,
    /// View-dependent refinement state.
    #[serde(default)]
    pub refinement: RefinementMode,
    /// Memoized cache key derived from the fields above. Not serialized and
    /// excluded from equality; callers that mutate document fields after a key
    /// lookup must reset it with [`GeometrySpec::invalidate_key_cache`].
    #[serde(skip)]
    cached_key: OnceLock<GeometrySpecKey>,
}

impl Clone for GeometrySpec {
    fn clone(&self) -> Self {
        Self {
            schema_version: self.schema_version,
            spec_id: self.spec_id,
            source_revision: self.source_revision,
            fidelity: self.fidelity,
            bounds: self.bounds,
            vertices: self.vertices.clone(),
            nodal_colors: self.nodal_colors.clone(),
            indices: self.indices.clone(),
            parts: self.parts.clone(),
            edge_sets: self.edge_sets.clone(),
            refinement: self.refinement,
            cached_key: OnceLock::new(),
        }
    }
}

impl PartialEq for GeometrySpec {
    fn eq(&self, other: &Self) -> bool {
        self.schema_version == other.schema_version
            && self.spec_id == other.spec_id
            && self.source_revision == other.source_revision
            && self.fidelity == other.fidelity
            && self.bounds == other.bounds
            && self.vertices == other.vertices
            && self.nodal_colors == other.nodal_colors
            && self.indices == other.indices
            && self.parts == other.parts
            && self.edge_sets == other.edge_sets
            && self.refinement == other.refinement
    }
}

fn default_spec_version() -> u32 {
    GEOMETRY_SPEC_VERSION
}

/// Cache identity of one geometry document.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GeometrySpecKey {
    pub schema_version: u32,
    pub spec_id: u64,
    pub source_revision: u64,
    pub content_hash: u64,
}

/// Validation failures for a [`GeometrySpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeometrySpecError {
    UnsupportedSchemaVersion { found: u32, expected: u32 },
    IndexOutOfRange { index: u32, vertex_count: usize },
    NonTriangleIndexCount(usize),
    InvalidPartRange {
        part_index: usize,
        index_start: u32,
        index_count: u32,
        index_buffer_len: usize,
    },
    DegenerateEdgeSet(usize),
    InvalidNodalColorCount { color_count: usize, vertex_count: usize },
    NonFiniteAttribute,
    NonFiniteBounds,
}

impl std::fmt::Display for GeometrySpecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedSchemaVersion { found, expected } => {
                write!(f, "unsupported geometry spec version {found}, expected {expected}")
            }
            Self::IndexOutOfRange { index, vertex_count } => {
                write!(f, "index {index} out of range for {vertex_count} vertices")
            }
            Self::NonTriangleIndexCount(len) => {
                write!(f, "index buffer length {len} is not a multiple of 3")
            }
            Self::InvalidPartRange {
                part_index,
                index_start,
                index_count,
                index_buffer_len,
            } => write!(
                f,
                "part {part_index} range [{index_start}, {index_start} + {index_count}) is invalid for index buffer of length {index_buffer_len}"
            ),
            Self::DegenerateEdgeSet(len) => {
                write!(f, "edge set position count {len} is not an even line list")
            }
            Self::InvalidNodalColorCount {
                color_count,
                vertex_count,
            } => write!(
                f,
                "nodal color count {color_count} does not match vertex count {vertex_count}"
            ),
            Self::NonFiniteAttribute => write!(f, "geometry attribute contains non-finite values"),
            Self::NonFiniteBounds => write!(f, "geometry bounds contain non-finite values"),
        }
    }
}

impl std::error::Error for GeometrySpecError {}

impl Default for GeometrySpec {
    fn default() -> Self {
        Self {
            schema_version: GEOMETRY_SPEC_VERSION,
            spec_id: 0,
            source_revision: 0,
            fidelity: GeometryFidelity::default(),
            bounds: GeometryBounds::empty(),
            vertices: Vec::new(),
            nodal_colors: Vec::new(),
            indices: Vec::new(),
            parts: Vec::new(),
            edge_sets: Vec::new(),
            refinement: RefinementMode::Static,
            cached_key: OnceLock::new(),
        }
    }
}

fn hash_f32s(h: &mut FastHasher, values: &[f32]) {
    let mut i = 0usize;
    while i + 1 < values.len() {
        let lo = values[i].to_bits() as u64;
        let hi = values[i + 1].to_bits() as u64;
        h.write_u64(lo | (hi << 32));
        i += 2;
    }
    if i < values.len() {
        h.write_u32(values[i].to_bits());
    }
}

fn hash_vertex(h: &mut FastHasher, v: &GeometryVertex) {
    hash_f32s(h, &v.position);
    hash_f32s(h, &v.normal);
    hash_f32s(h, &v.texcoord);
    hash_f32s(h, &v.tangent);
}

fn hash_u32s(h: &mut FastHasher, values: &[u32]) {
    let mut i = 0usize;
    while i + 1 < values.len() {
        h.write_u64((values[i] as u64) | ((values[i + 1] as u64) << 32));
        i += 2;
    }
    if i < values.len() {
        h.write_u32(values[i]);
    }
}

impl GeometrySpec {
    /// Build a new document with the current schema version.
    pub fn new(spec_id: u64, source_revision: u64, fidelity: GeometryFidelity) -> Self {
        Self {
            schema_version: GEOMETRY_SPEC_VERSION,
            spec_id,
            source_revision,
            fidelity,
            ..Default::default()
        }
    }

    /// True when the document has no renderable triangle geometry.
    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty() || self.indices.is_empty()
    }

    /// True when the document carries per-vertex nodal colors.
    pub fn has_nodal_colors(&self) -> bool {
        !self.nodal_colors.is_empty()
    }

    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Edge set of the requested semantic kind, if it carries line pairs.
    pub fn edge_set(&self, kind: EdgeSetKind) -> Option<&GeometryEdgeSet> {
        self.edge_sets
            .iter()
            .find(|set| set.kind == kind && !set.positions.is_empty())
    }

    pub fn has_edge_set(&self, kind: EdgeSetKind) -> bool {
        self.edge_set(kind).is_some()
    }

    /// Part containing the given triangle index buffer element.
    pub fn part_for_index(&self, index: u32) -> Option<&GeometryPart> {
        self.parts.iter().find(|part| part.contains_index(index))
    }

    /// Resolve the CAD face id for one triangle from an explicit part list.
    /// Falls back to the triangle index when no part contains the triangle.
    pub fn face_id_for_parts(parts: &[GeometryPart], triangle: u32) -> u32 {
        if parts.is_empty() {
            return triangle;
        }
        let base = triangle.saturating_mul(3);
        parts
            .iter()
            .find(|part| part.contains_index(base))
            .map(|part| part.face_id)
            .unwrap_or(triangle)
    }

    /// Resolve the CAD face id for one triangle. Falls back to the triangle
    /// index when the document declares no parts.
    pub fn face_id_for_triangle(&self, triangle: u32) -> u32 {
        Self::face_id_for_parts(&self.parts, triangle)
    }

    /// Concatenate all feature-class edge sets (feature/boundary/iso).
    pub fn feature_edges(&self) -> Vec<[f32; 3]> {
        let mut out = Vec::new();
        for set in &self.edge_sets {
            if matches!(
                set.kind,
                EdgeSetKind::Feature | EdgeSetKind::Boundary | EdgeSetKind::Iso
            ) {
                out.extend_from_slice(&set.positions);
            }
        }
        out
    }

    /// Concatenate parametric isoline edge sets.
    pub fn iso_edges(&self) -> Vec<[f32; 3]> {
        let mut out = Vec::new();
        for set in &self.edge_sets {
            if matches!(set.kind, EdgeSetKind::Iso) {
                out.extend_from_slice(&set.positions);
            }
        }
        out
    }

    /// Concatenate view-dependent silhouette edge sets supplied by the producer.
    pub fn silhouette_edges(&self) -> Vec<[f32; 3]> {
        let mut out = Vec::new();
        for set in &self.edge_sets {
            if matches!(set.kind, EdgeSetKind::Silhouette) {
                out.extend_from_slice(&set.positions);
            }
        }
        out
    }

    /// Concatenate wireframe edge sets; falls back to feature edges when no
    /// wireframe set was supplied.
    pub fn wire_edges(&self) -> Vec<[f32; 3]> {
        let mut out = Vec::new();
        for set in &self.edge_sets {
            if matches!(set.kind, EdgeSetKind::Wireframe | EdgeSetKind::Iso) {
                out.extend_from_slice(&set.positions);
            }
        }
        if out.is_empty() {
            self.feature_edges()
        } else {
            out
        }
    }

    /// Add an edge set if it carries at least one line pair.
    pub fn push_edge_set(&mut self, kind: EdgeSetKind, source: EdgeSource, positions: Vec<[f32; 3]>) {
        if !positions.is_empty() {
            self.edge_sets.push(GeometryEdgeSet {
                kind,
                source,
                positions,
            });
        }
    }

    pub fn aabb(&self) -> Aabb {
        let bounds = self.bounds.to_aabb();
        let bounds_valid = bounds.min.x.is_finite()
            && bounds.min.y.is_finite()
            && bounds.min.z.is_finite()
            && bounds.max.x.is_finite()
            && bounds.max.y.is_finite()
            && bounds.max.z.is_finite()
            && bounds.min.x <= bounds.max.x
            && bounds.min.y <= bounds.max.y
            && bounds.min.z <= bounds.max.z;
        if !bounds_valid {
            let mut computed = Aabb::empty();
            for v in &self.vertices {
                computed = computed.union(&Aabb::from_point(Vec3::from_array(v.position)));
            }
            for set in &self.edge_sets {
                for p in &set.positions {
                    computed = computed.union(&Aabb::from_point(Vec3::from_array(*p)));
                }
            }
            computed
        } else {
            bounds
        }
    }

    /// Hash of every field that affects rendering; used together with
    /// `spec_id/source_revision` for cache identity and staleness checks.
    pub fn content_hash(&self) -> u64 {
        let mut h = FastHasher::default();
        self.schema_version.hash(&mut h);
        self.fidelity.hash(&mut h);
        self.refinement.hash(&mut h);
        hash_f32s(&mut h, &self.bounds.min);
        hash_f32s(&mut h, &self.bounds.max);
        for v in &self.vertices {
            hash_vertex(&mut h, v);
        }
        for color in &self.nodal_colors {
            hash_f32s(&mut h, color);
        }
        hash_u32s(&mut h, &self.indices);
        for part in &self.parts {
            part.index_start.hash(&mut h);
            part.index_count.hash(&mut h);
            part.material_slot.hash(&mut h);
            part.face_id.hash(&mut h);
        }
        for set in &self.edge_sets {
            set.kind.hash(&mut h);
            set.source.hash(&mut h);
            set.positions.len().hash(&mut h);
            for p in &set.positions {
                hash_f32s(&mut h, p);
            }
        }
        h.finish()
    }

    /// Discard the memoized key after mutating document fields in place.
    pub fn invalidate_key_cache(&mut self) {
        self.cached_key = OnceLock::new();
    }

    /// Cache key for the render-side decoded cache.
    ///
    /// The content hash is computed once per document and memoized so the
    /// per-frame render traversal only compares the cached key.
    pub fn key(&self) -> GeometrySpecKey {
        *self.cached_key.get_or_init(|| GeometrySpecKey {
            schema_version: self.schema_version,
            spec_id: self.spec_id,
            source_revision: self.source_revision,
            content_hash: self.content_hash(),
        })
    }

    /// Validate structural invariants before the render side decodes the spec.
    pub fn validate(&self) -> Result<(), GeometrySpecError> {
        if self.schema_version != GEOMETRY_SPEC_VERSION {
            return Err(GeometrySpecError::UnsupportedSchemaVersion {
                found: self.schema_version,
                expected: GEOMETRY_SPEC_VERSION,
            });
        }
        if self.indices.len() % 3 != 0 {
            return Err(GeometrySpecError::NonTriangleIndexCount(self.indices.len()));
        }
        for &idx in &self.indices {
            if idx as usize >= self.vertices.len() {
                return Err(GeometrySpecError::IndexOutOfRange {
                    index: idx,
                    vertex_count: self.vertices.len(),
                });
            }
        }
        for (part_index, part) in self.parts.iter().enumerate() {
            let end = part.index_start as u64 + part.index_count as u64;
            if part.index_count % 3 != 0
                || part.index_start as usize > self.indices.len()
                || end > self.indices.len() as u64
            {
                return Err(GeometrySpecError::InvalidPartRange {
                    part_index,
                    index_start: part.index_start,
                    index_count: part.index_count,
                    index_buffer_len: self.indices.len(),
                });
            }
        }
        if !self.bounds.is_empty()
            && (self.bounds.min.iter().any(|c| !c.is_finite())
                || self.bounds.max.iter().any(|c| !c.is_finite()))
        {
            return Err(GeometrySpecError::NonFiniteBounds);
        }
        for v in &self.vertices {
            if v.position.iter().any(|c| !c.is_finite())
                || v.normal.iter().any(|c| !c.is_finite())
                || v.texcoord.iter().any(|c| !c.is_finite())
                || v.tangent.iter().any(|c| !c.is_finite())
            {
                return Err(GeometrySpecError::NonFiniteAttribute);
            }
        }
        if !self.nodal_colors.is_empty() && self.nodal_colors.len() != self.vertices.len() {
            return Err(GeometrySpecError::InvalidNodalColorCount {
                color_count: self.nodal_colors.len(),
                vertex_count: self.vertices.len(),
            });
        }
        if self
            .nodal_colors
            .iter()
            .any(|color| color.iter().any(|c| !c.is_finite()))
        {
            return Err(GeometrySpecError::NonFiniteAttribute);
        }
        for set in &self.edge_sets {
            if set.positions.len() % 2 != 0 {
                return Err(GeometrySpecError::DegenerateEdgeSet(set.positions.len()));
            }
            if set
                .positions
                .iter()
                .any(|p| p.iter().any(|c| !c.is_finite()))
            {
                return Err(GeometrySpecError::NonFiniteAttribute);
            }
        }
        Ok(())
    }

    /// Compute bounds from vertices and edge sets.
    pub fn compute_bounds(&self) -> GeometryBounds {
        let mut bounds = GeometryBounds::empty();
        for v in &self.vertices {
            for axis in 0..3 {
                bounds.min[axis] = bounds.min[axis].min(v.position[axis]);
                bounds.max[axis] = bounds.max[axis].max(v.position[axis]);
            }
        }
        for set in &self.edge_sets {
            for p in &set.positions {
                for axis in 0..3 {
                    bounds.min[axis] = bounds.min[axis].min(p[axis]);
                    bounds.max[axis] = bounds.max[axis].max(p[axis]);
                }
            }
        }
        bounds
    }
}

/// Plain-data request asking a geometry adapter for a [`GeometrySpec`]
/// (initial evaluation or screen-space refinement).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeometrySpecRequest {
    /// Combined model-view-projection matrix for the draw.
    pub mvp: Mat4,
    /// Viewport size in pixels.
    pub viewport: (f32, f32),
    pub camera_pos: Vec3,
    pub light_dir: Vec3,
    pub policy: FidelityPolicy,
    /// Multiplier applied to pixel budgets. Values greater than one trade
    /// fidelity for speed while the camera is interactive; one is the settled
    /// default.
    pub quality_scale: f32,
}

impl Default for GeometrySpecRequest {
    fn default() -> Self {
        Self {
            mvp: Mat4::IDENTITY,
            viewport: (1280.0, 720.0),
            camera_pos: Vec3::new(0.0, 0.0, 5.0),
            light_dir: Vec3::new(0.35, 0.8, 0.5).normalize(),
            policy: FidelityPolicy::default(),
            quality_scale: 1.0,
        }
    }
}

impl GeometrySpecRequest {
    /// Sanitized multiplier applied to pixel budgets.
    pub fn sanitized_quality_scale(&self) -> f32 {
        if self.quality_scale.is_finite() && self.quality_scale > 0.0 {
            self.quality_scale
        } else {
            1.0
        }
    }

    /// Pixel budgets after applying `quality_scale`.
    pub fn effective_max_px(&self) -> f32 {
        (self.policy.max_px * self.sanitized_quality_scale()).max(0.25)
    }

    pub fn effective_silhouette_px(&self) -> f32 {
        (self.policy.silhouette_px * self.sanitized_quality_scale()).max(0.25)
    }

    pub fn effective_terminator_px(&self) -> f32 {
        (self.policy.terminator_px * self.sanitized_quality_scale()).max(0.25)
    }

    /// Stable hash of the view-independent policy part.
    pub fn policy_key(&self) -> u64 {
        self.policy.cache_key()
    }

    /// Stable hash of the view-dependent part, quantized so tiny camera jitter
    /// does not invalidate refined geometry.
    pub fn view_key(&self) -> u64 {
        let mut h = FastHasher::default();
        let q = 1.0e-4f32;
        for v in self.mvp.to_cols_array() {
            ((v / q).round() as i64).hash(&mut h);
        }
        ((self.viewport.0 / 16.0).round() as i64).hash(&mut h);
        ((self.viewport.1 / 16.0).round() as i64).hash(&mut h);
        self.sanitized_quality_scale().to_bits().hash(&mut h);
        h.finish()
    }

    /// World-space size covered by one pixel near `world_point`, estimated by
    /// probing a small world-space step with the current view-projection.
    pub fn world_units_per_pixel(&self, world_point: Vec3) -> f32 {
        let project = |p: Vec3| -> Option<Vec3> {
            let clip = self.mvp * p.extend(1.0);
            if clip.w.abs() < 1e-6 {
                return None;
            }
            let ndc = clip.truncate() / clip.w;
            Some(Vec3::new(
                ndc.x * 0.5 * self.viewport.0,
                ndc.y * 0.5 * self.viewport.1,
                0.0,
            ))
        };
        let Some(base) = project(world_point) else {
            return 1.0;
        };
        let mut max_delta = 0.0f32;
        for step in [Vec3::X, Vec3::Y, Vec3::Z] {
            let world_step = 1e-3;
            if let Some(probe) = project(world_point + step * world_step) {
                max_delta = max_delta.max((probe - base).length());
            }
        }
        if max_delta > 1e-9 {
            (1e-3 / max_delta).max(1e-7)
        } else {
            1.0
        }
    }

    /// Pixel error target after applying `quality_scale`, with the policy
    /// lower bound of 0.1 px.
    pub fn effective_pixel_error_target(&self) -> f32 {
        (self.policy.pixel_error_target.max(0.1) * self.sanitized_quality_scale()).max(0.1)
    }

    /// World-space tolerance for one pixel budget at `world_point`.
    pub fn world_tolerance_at(&self, world_point: Vec3) -> f64 {
        let world_units = self.world_units_per_pixel(world_point);
        if world_units.is_finite() && world_units > 0.0 {
            world_units as f64 * self.effective_pixel_error_target() as f64
        } else {
            0.0
        }
    }

    /// Screen-space deflection for a tessellated adapter anchored at
    /// `anchor` (usually the model bounds center).
    ///
    /// Refinement may refine below the authored `base_deflection`, but never
    /// coarsens beyond it and never goes below `base_deflection * min_scale`
    /// (with a 1e-4 floor). `base_deflection` keeps its authored magnitude
    /// (it is not capped), so models authored in large units do not coarsen.
    pub fn screen_space_deflection(
        &self,
        anchor: Vec3,
        base_deflection: f64,
        min_scale: f64,
    ) -> f64 {
        let base = if base_deflection.is_finite() && base_deflection > 0.0 {
            base_deflection.max(1e-4)
        } else {
            1e-4
        };
        let desired = self.world_tolerance_at(anchor);
        let desired = if desired.is_finite() && desired > 0.0 {
            desired
        } else {
            base
        };
        let min_deflection = (base * min_scale.max(0.0)).max(1e-4).min(base);
        desired.clamp(min_deflection, base)
    }
}

/// Transport-ready refinement request document.
///
/// `request_id` correlates a response with the request that produced it so
/// geometry work can run on a worker thread, in a separate process, or through
/// files/pipes/queues without sharing memory.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeometrySpecRequestDocument {
    /// Host-assigned correlation id; echoed by [`GeometrySpecResponseDocument`].
    pub request_id: u64,
    /// Identity of the geometry document being refined.
    pub spec_id: u64,
    /// Plain-data evaluation/refinement request.
    pub request: GeometrySpecRequest,
}

impl GeometrySpecRequestDocument {
    pub fn new(request_id: u64, spec_id: u64, request: GeometrySpecRequest) -> Self {
        Self {
            request_id,
            spec_id,
            request,
        }
    }
}

/// Transport-ready refinement response document.
///
/// The response carries the refined geometry document and the `request_id`
/// from the originating [`GeometrySpecRequestDocument`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeometrySpecResponseDocument {
    pub request_id: u64,
    pub spec: GeometrySpec,
}

impl GeometrySpecResponseDocument {
    pub fn new(request_id: u64, spec: GeometrySpec) -> Self {
        Self { request_id, spec }
    }
}

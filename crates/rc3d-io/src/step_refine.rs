//! Screen-space B-Rep remeshing driven by `GeometrySpecRequest` documents.
//!
//! A `StepRefinementSession` owns the kernel shapes and resolves one request
//! into a refined `GeometrySpecResponseDocument`. The deflection is derived from
//! the request's pixel budgets via
//! [`GeometrySpecRequest::screen_space_deflection`](rc3d_core::geometry_spec::GeometrySpecRequest::screen_space_deflection),
//! bounded by the authored base deflection resolved with
//! [`resolve_step_deflection`](crate::step::resolve_step_deflection).
//!
//! The session is transport agnostic: a worker thread, an IPC process or an
//! in-process runtime only forwards documents and never duplicates deflection,
//! XCAF style, edge welding or tessellation logic.

use std::collections::HashMap;
use std::path::Path;

use rc3d_core::geometry_spec::{
    GeometrySpecRequest, GeometrySpecRequestDocument, GeometrySpecResponseDocument, RefinementMode,
};
use rc3d_core::math::Vec3;
use rc3d_scene::SceneGraph;
use serde::{Deserialize, Serialize};

use crate::step::{
    convert_model_shape_with_deflection, convert_shape_with_deflection_and_styles,
    parse_step_file_parts, resolve_step_deflection, shape_render_center, step_shape_spec_id,
    BRepModel, ConvertedShape, StepError, StepImportOptions, TopoShape,
};
use crate::step_style::ShapeStyleSnapshot;

/// Configuration for a [`StepRefinementSession`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StepRefinementOptions {
    /// Conversion options shared with the initial import: deflection mode,
    /// edge weld tolerance, XCAF style preservation and fallback appearance.
    /// The session always marks produced documents `RefinementMode::ScreenSpace`.
    pub import: StepImportOptions,
    /// Minimum deflection as a fraction of the authored base deflection.
    pub min_deflection_scale: f64,
    /// Optional render-space anchor for the screen-space estimate. When `None`
    /// each shape uses its bounding-box center converted to render space.
    pub anchor_override: Option<[f32; 3]>,
}

impl Default for StepRefinementOptions {
    fn default() -> Self {
        Self {
            import: StepImportOptions::default(),
            min_deflection_scale: 0.1,
            anchor_override: None,
        }
    }
}

impl StepRefinementOptions {
    /// Validate the refinement settings before any request is processed.
    pub fn validate(&self) -> Result<(), StepError> {
        self.import.validate()?;
        if !self.min_deflection_scale.is_finite()
            || !(0.0..=1.0).contains(&self.min_deflection_scale)
        {
            return Err(StepError::InvalidOption(
                "min_deflection_scale must be finite and within 0..=1".to_string(),
            ));
        }
        if let Some(anchor) = self.anchor_override {
            if !anchor.iter().all(|c| c.is_finite()) {
                return Err(StepError::InvalidOption(
                    "anchor_override must contain finite values".to_string(),
                ));
            }
        }
        Ok(())
    }

    fn normalized(&self) -> Self {
        let mut normalized = self.clone();
        normalized.import.refinement_mode = RefinementMode::ScreenSpace;
        normalized
    }
}

/// Resolve the screen-space deflection for one request.
///
/// `anchor_render` and `base_deflection` are in render-space units; the result
/// never exceeds `base_deflection` and never drops below
/// `base_deflection * min_deflection_scale`.
pub fn screen_space_step_deflection(
    request: &GeometrySpecRequest,
    anchor_render: [f32; 3],
    base_deflection: f64,
    min_deflection_scale: f64,
) -> f64 {
    request.screen_space_deflection(
        Vec3::from_array(anchor_render),
        base_deflection,
        min_deflection_scale.max(0.0),
    )
}

/// Stable revision derived from the request keys and resolved deflection so
/// every refined view produces a distinct, deterministic document revision.
pub fn step_refinement_revision(
    spec_id: u64,
    request: &GeometrySpecRequest,
    deflection: f64,
) -> u64 {
    let mut revision = spec_id.wrapping_mul(31) ^ request.view_key();
    revision = revision.wrapping_mul(31) ^ request.policy_key();
    revision = revision.wrapping_mul(31) ^ deflection.to_bits();
    if revision == 0 {
        1
    } else {
        revision
    }
}

/// Parse a STEP file once into an initial scene graph plus a refinement
/// session that owns the parsed kernel model.
///
/// The returned nodes carry `RefinementMode::ScreenSpace` documents so a host
/// can bind them through `GeometryRefinementRuntime::bind_async` and forward
/// requests straight to [`StepRefinementSession::handle_request`].
pub fn parse_step_file_with_session(
    path: &Path,
    options: StepRefinementOptions,
) -> Result<(SceneGraph, StepRefinementSession), StepError> {
    parse_step_file_with_session_progress(path, options, &|_, _| {})
}

pub fn parse_step_file_with_session_progress(
    path: &Path,
    options: StepRefinementOptions,
    progress: crate::ImportProgress<'_>,
) -> Result<(SceneGraph, StepRefinementSession), StepError> {
    options.validate()?;
    let mut import = options.import.clone();
    import.refinement_mode = RefinementMode::ScreenSpace;
    let (graph, model) = parse_step_file_parts(path, &import, progress)?;
    let session = StepRefinementSession::from_model(model, options)?;
    Ok((graph, session))
}

enum StepRefinementGeometry {
    Model(BRepModel),
    Shape {
        shape: TopoShape,
        styles: Option<ShapeStyleSnapshot>,
    },
}

struct StepRefineShape {
    spec_id: u64,
    shape_index: usize,
    base_deflection: f64,
    anchor: [f32; 3],
}

/// Owns B-Rep kernel shapes and turns refinement requests into refined
/// geometry documents.
pub struct StepRefinementSession {
    geometry: StepRefinementGeometry,
    shapes: Vec<StepRefineShape>,
    lookup: HashMap<u64, usize>,
    options: StepRefinementOptions,
}

impl StepRefinementSession {
    /// Build a session over every shape of a parsed STEP model.
    ///
    /// The base deflection is resolved once from the whole model compound, the
    /// same way `parse_step_file_parts` resolves it, so refinement never
    /// coarsens beyond the initially imported geometry. Shape spec ids match
    /// [`step_shape_spec_id`](crate::step::step_shape_spec_id) for each shape
    /// index.
    pub fn from_model(
        model: BRepModel,
        options: StepRefinementOptions,
    ) -> Result<Self, StepError> {
        options.validate()?;
        let options = options.normalized();
        let base_deflection =
            resolve_step_deflection(options.import.deflection, &model.as_compound())?;

        let mut shapes = Vec::with_capacity(model.shapes.len());
        let mut lookup = HashMap::with_capacity(model.shapes.len());
        for (shape_index, model_shape) in model.shapes.iter().enumerate() {
            let spec_id = step_shape_spec_id(&model_shape.shape, shape_index);
            let anchor = shape_render_center(&model_shape.shape).unwrap_or([0.0; 3]);
            lookup.insert(spec_id, shapes.len());
            shapes.push(StepRefineShape {
                spec_id,
                shape_index,
                base_deflection,
                anchor,
            });
        }
        Ok(Self {
            geometry: StepRefinementGeometry::Model(model),
            shapes,
            lookup,
            options,
        })
    }

    /// Build a session over a single bare `TopoShape`.
    ///
    /// `shape_index` must be the index used when the initial document was
    /// created with `convert_shape_to_geometry_spec` so the spec id matches.
    pub fn from_shape(
        shape: TopoShape,
        shape_index: usize,
        options: StepRefinementOptions,
    ) -> Result<Self, StepError> {
        Self::from_shape_with_styles(shape, shape_index, None, options)
    }

    /// Build a session over a single bare `TopoShape` while replaying a
    /// captured XCAF appearance snapshot.
    ///
    /// The snapshot only participates when `options.import.preserve_styles`
    /// is set, matching the initial conversion rules.
    pub fn from_shape_with_styles(
        shape: TopoShape,
        shape_index: usize,
        styles: Option<ShapeStyleSnapshot>,
        options: StepRefinementOptions,
    ) -> Result<Self, StepError> {
        options.validate()?;
        if let Some(snapshot) = &styles {
            snapshot.validate()?;
        }
        let options = options.normalized();
        let base_deflection = resolve_step_deflection(options.import.deflection, &shape)?;
        let anchor = shape_render_center(&shape).unwrap_or([0.0; 3]);
        let spec_id = step_shape_spec_id(&shape, shape_index);
        let mut lookup = HashMap::with_capacity(1);
        lookup.insert(spec_id, 0usize);
        let styles = styles.filter(|_| options.import.preserve_styles);
        Ok(Self {
            geometry: StepRefinementGeometry::Shape { shape, styles },
            shapes: vec![StepRefineShape {
                spec_id,
                shape_index,
                base_deflection,
                anchor,
            }],
            lookup,
            options,
        })
    }

    pub fn options(&self) -> &StepRefinementOptions {
        &self.options
    }

    pub fn shape_count(&self) -> usize {
        self.shapes.len()
    }

    pub fn spec_ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.shapes.iter().map(|shape| shape.spec_id)
    }

    pub fn spec_id_for_shape(&self, shape_index: usize) -> Option<u64> {
        self.shapes
            .iter()
            .find(|shape| shape.shape_index == shape_index)
            .map(|shape| shape.spec_id)
    }

    pub fn base_deflection(&self, spec_id: u64) -> Option<f64> {
        self.entry(spec_id).map(|shape| shape.base_deflection)
    }

    pub fn anchor(&self, spec_id: u64) -> Option<[f32; 3]> {
        self.entry(spec_id).map(|shape| shape.anchor)
    }

    pub fn contains_spec(&self, spec_id: u64) -> bool {
        self.lookup.contains_key(&spec_id)
    }

    fn entry(&self, spec_id: u64) -> Option<&StepRefineShape> {
        self.lookup.get(&spec_id).map(|&index| &self.shapes[index])
    }

    /// Refine one shape document for `request`.
    ///
    /// Returns `Ok(None)` when the resolved deflection produces no triangles.
    pub fn refine_request(
        &self,
        spec_id: u64,
        request: &GeometrySpecRequest,
    ) -> Result<Option<ConvertedShape>, StepError> {
        let Some(entry) = self.entry(spec_id) else {
            return Err(StepError::InvalidOption(format!(
                "no B-Rep shape registered for spec_id {spec_id}"
            )));
        };
        let anchor = self.options.anchor_override.unwrap_or(entry.anchor);
        let deflection = screen_space_step_deflection(
            request,
            anchor,
            entry.base_deflection,
            self.options.min_deflection_scale,
        );
        let mut converted = match &self.geometry {
            StepRefinementGeometry::Model(model) => convert_model_shape_with_deflection(
                model,
                &model.shapes[entry.shape_index],
                entry.shape_index,
                deflection,
                &self.options.import,
            )?,
            StepRefinementGeometry::Shape { shape, styles } => {
                convert_shape_with_deflection_and_styles(
                    shape,
                    entry.shape_index,
                    deflection,
                    &self.options.import,
                    styles.as_ref(),
                )?
            }
        };
        if let Some(converted) = converted.as_mut() {
            converted.spec.spec_id = spec_id;
            converted.spec.refinement = RefinementMode::ScreenSpace;
            converted.spec.source_revision = step_refinement_revision(spec_id, request, deflection);
            converted.spec.invalidate_key_cache();
        }
        Ok(converted)
    }

    /// Process one transport request document into a response document.
    pub fn handle_request(
        &self,
        request: &GeometrySpecRequestDocument,
    ) -> Result<GeometrySpecResponseDocument, StepError> {
        let converted = self
            .refine_request(request.spec_id, &request.request)?
            .ok_or(StepError::Empty)?;
        Ok(GeometrySpecResponseDocument::new(
            request.request_id,
            converted.spec,
        ))
    }
}

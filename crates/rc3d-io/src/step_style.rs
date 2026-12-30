//! XCAF style resolution and serializable per-face appearance snapshots.
//!
//! The conversion pipeline decodes `BRepModel` styles into a `MaterialNode`
//! palette. A [`ShapeStyleSnapshot`] captures that palette together with the
//! material slot of every face occurrence, so a host that carries a bare
//! `TopoShape` across a process boundary (kernel worker to UI process) or
//! persists it in a project file can replay the appearance without the XCAF
//! document tree.

use std::collections::HashMap;

use occt_exchange::xcaf_prs::{dispatch_face_styles, XcafPrsStyle};
use occt_topo::tgeometry::GeometryRegistry;
use occt_topo::topo_tools::faces_of;
use rayon::prelude::*;
use rc3d_core::math::Vec3;
use rc3d_scene::node_data::{AlphaMode, MaterialNode};
use serde::{Deserialize, Serialize};

use crate::step::{BRepModel, ModelShape, StepError, StepImportOptions, TopoShape};

/// Serializable per-face appearance captured from an XCAF styled shape.
///
/// `materials` is the palette and `face_slots` holds the palette slot of each
/// face occurrence in `faces_of(shape)` order. Faces outside `face_slots` use
/// `default_slot`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShapeStyleSnapshot {
    /// Material palette indexed by the slot values in `face_slots`.
    pub materials: Vec<MaterialNode>,
    /// Material slot per face occurrence in `faces_of(shape)` order.
    #[serde(default)]
    pub face_slots: Vec<u32>,
    /// Slot used when a face index is outside `face_slots`.
    #[serde(default)]
    pub default_slot: u32,
}

impl ShapeStyleSnapshot {
    /// Reject snapshots whose slot indices do not address the palette.
    pub fn validate(&self) -> Result<(), StepError> {
        if self.materials.is_empty() {
            return Err(StepError::InvalidOption(
                "style snapshot palette must not be empty".to_string(),
            ));
        }
        if self.default_slot as usize >= self.materials.len() {
            return Err(StepError::InvalidOption(format!(
                "style snapshot default slot {} is outside palette of {} materials",
                self.default_slot,
                self.materials.len()
            )));
        }
        for (face, slot) in self.face_slots.iter().enumerate() {
            if *slot as usize >= self.materials.len() {
                return Err(StepError::InvalidOption(format!(
                    "style snapshot face {face} slot {slot} is outside palette of {} materials",
                    self.materials.len()
                )));
            }
        }
        Ok(())
    }

    /// Palette slot for one face occurrence.
    pub fn slot_for_face(&self, face_index: usize) -> u32 {
        self.face_slots
            .get(face_index)
            .copied()
            .unwrap_or(self.default_slot)
    }
}

type PaletteKey = (u32, u32, u32, u32, u32, u32);

pub(crate) fn resolve_styles(
    style_source: Option<(&BRepModel, &ModelShape)>,
    options: &StepImportOptions,
) -> (XcafPrsStyle, HashMap<usize, XcafPrsStyle>) {
    let Some((model, model_shape)) = style_source else {
        return (XcafPrsStyle::default(), HashMap::new());
    };
    if !options.preserve_styles {
        return (XcafPrsStyle::default(), HashMap::new());
    }
    let mut node_style = XcafPrsStyle::from_color(model_shape.color);
    node_style.set_material(
        model_shape
            .material
            .and_then(|label| model.material(label).cloned()),
    );
    let face_styles = dispatch_face_styles(&model_shape.style_settings, &node_style);
    (node_style, face_styles)
}

pub(crate) fn intern_style_material(
    style: &XcafPrsStyle,
    options: &StepImportOptions,
    palette: &mut Vec<MaterialNode>,
    lookup: &mut HashMap<PaletteKey, u32>,
) -> u32 {
    let material = material_from_style(style, options);
    let key = (
        material.base_color.x.to_bits(),
        material.base_color.y.to_bits(),
        material.base_color.z.to_bits(),
        material.opacity.to_bits(),
        material.metallic.to_bits(),
        material.roughness.to_bits(),
    );
    if let Some(&slot) = lookup.get(&key) {
        return slot;
    }
    let slot = palette.len() as u32;
    palette.push(material);
    lookup.insert(key, slot);
    slot
}

pub(crate) fn material_from_style(style: &XcafPrsStyle, options: &StepImportOptions) -> MaterialNode {
    let (r, g, b, a) = if style.has_color() {
        let color = style.color();
        (color.r, color.g, color.b, color.a)
    } else {
        (
            options.fallback_style_color[0],
            options.fallback_style_color[1],
            options.fallback_style_color[2],
            1.0,
        )
    };
    let r = r.clamp(0.0, 1.0);
    let g = g.clamp(0.0, 1.0);
    let b = b.clamp(0.0, 1.0);
    // `XcafPrsStyle::color` already returns the linear color OCCT uses for
    // lighting; the PBR shader multiplies it by the light term and encodes
    // the result to sRGB on output.
    let linear = Vec3::new(r, g, b);
    let mut opacity = a.clamp(0.0, 1.0);
    let mut metallic = options.fallback_metallic.clamp(0.0, 1.0);
    let mut roughness = options.fallback_roughness.clamp(0.04, 1.0);

    if let Some(material) = style.material() {
        if material.has_pbr_material() {
            let pbr = material.pbr_material();
            metallic = pbr.metallic.clamp(0.0, 1.0);
            roughness = pbr.roughness.clamp(0.04, 1.0);
            opacity = opacity.min(pbr.base_color.a.clamp(0.0, 1.0));
        } else if material.has_common_material() {
            let common = material.common_material();
            opacity = opacity.min((1.0 - common.transparency).clamp(0.0, 1.0));
            roughness =
                (1.0 - (common.shininess.clamp(0.0, 100.0) / 100.0) * 0.75).clamp(0.2, 0.95);
        }
    }

    MaterialNode {
        diffuse_color: linear,
        // OCCT Phong ambient term is material ambient coefficient (0.13 for
        // Graphic3d_NOM_PLASTER) times the shape color, so the shader ambient
        // uniform carries the scalar coefficient rather than color * scalar.
        ambient_color: Vec3::splat(0.13),
        specular_color: Vec3::new(0.05, 0.05, 0.05),
        shininess: 32.0,
        base_color: linear,
        metallic,
        roughness,
        opacity,
        alpha_mode: if opacity < 0.999 {
            AlphaMode::Blend
        } else {
            AlphaMode::Opaque
        },
        double_sided: options.double_sided,
        specular_factor: 0.4,
        ..Default::default()
    }
}

/// Capture the XCAF face styles of `model` as a portable snapshot for `shape`.
///
/// `shape` is normally one `ModelShape` or `model.as_compound()`. Faces are
/// matched through their shared `TShape` identity, so the snapshot follows the
/// final `faces_of(shape)` order. When `options.preserve_styles` is false or
/// the model carries no style data, every face records the fallback material.
pub fn snapshot_model_styles(
    model: &BRepModel,
    shape: &TopoShape,
    options: &StepImportOptions,
) -> Result<ShapeStyleSnapshot, StepError> {
    options.validate()?;
    // Keep the fallback slot isolated from the deduplicated styled palette so
    // replaying the snapshot with new `StepImportOptions` can refresh the
    // fallback color without recoloring explicitly styled faces.
    let mut palette: Vec<MaterialNode> =
        vec![material_from_style(&XcafPrsStyle::default(), options)];
    let mut lookup: HashMap<PaletteKey, u32> = HashMap::new();
    let default_slot = 0u32;
    let mut face_styles: HashMap<usize, XcafPrsStyle> = HashMap::new();
    if options.preserve_styles {
        let resolved: Vec<(XcafPrsStyle, Vec<usize>, HashMap<usize, XcafPrsStyle>)> = model
            .shapes
            .par_iter()
            .map(|model_shape| {
                let (node_style, shape_styles) =
                    resolve_styles(Some((model, model_shape)), options);
                let face_keys = faces_of(&model_shape.shape)
                    .into_iter()
                    .map(|face| GeometryRegistry::shape_key(face.shape()))
                    .collect();
                (node_style, face_keys, shape_styles)
            })
            .collect();
        for (node_style, face_keys, shape_styles) in resolved {
            for key in face_keys {
                face_styles
                    .entry(key)
                    .or_insert_with(|| node_style.clone());
            }
            for (key, style) in shape_styles {
                face_styles.insert(key, style);
            }
        }
    }
    let mut face_slots = Vec::new();
    for face in faces_of(shape) {
        let key = GeometryRegistry::shape_key(face.shape());
        let slot = match face_styles.get(&key) {
            Some(style) => intern_style_material(style, options, &mut palette, &mut lookup),
            None => default_slot,
        };
        face_slots.push(slot);
    }
    let snapshot = ShapeStyleSnapshot {
        materials: palette,
        face_slots,
        default_slot,
    };
    snapshot.validate()?;
    Ok(snapshot)
}

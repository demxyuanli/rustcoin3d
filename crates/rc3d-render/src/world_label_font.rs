//! Font rasterization for world-space labels (annotations, Text3).

use std::collections::HashMap;
use std::sync::Arc;

use glyphon::SwashCache;

use glyphon::FontSystem;

use crate::font_loader::{self, LabelFont};
use crate::world_label::LabelRaster;

#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct LabelRasterKey {
    pub font_name: String,
    pub font_style: u8,
    pub text: String,
    pub raster_px: u32,
}

const MAX_CACHED_LABEL_RASTERS: usize = 512;

pub struct WorldLabelFont {
    pub font_system: FontSystem,
    pub swash_cache: SwashCache,
    label_font: LabelFont,
    pub(crate) raster_cache: HashMap<LabelRasterKey, Arc<LabelRaster>>,
}

impl WorldLabelFont {
    pub fn new() -> Self {
        let (font_system, label_font) = font_loader::new_label_font_system();
        log::info!("World label font: {}", label_font.family_name);
        Self {
            font_system,
            swash_cache: SwashCache::new(),
            label_font,
            raster_cache: HashMap::new(),
        }
    }

    /// Return the SDF raster for a label, rasterizing only on cache miss.
    pub(crate) fn rasterize_cached(
        &mut self,
        font_name: &str,
        font_style: rc3d_scene::node_data::FontStyle,
        text: &str,
        raster_px: f32,
    ) -> Option<Arc<LabelRaster>> {
        let key = LabelRasterKey {
            font_name: font_name.to_string(),
            font_style: font_style as u8,
            text: text.to_string(),
            raster_px: raster_px.to_bits(),
        };
        if let Some(hit) = self.raster_cache.get(&key) {
            return Some(Arc::clone(hit));
        }
        let raster = crate::world_label::rasterize_label_mask(
            &mut self.font_system,
            &mut self.swash_cache,
            font_name,
            font_style,
            text,
            raster_px,
        )?;
        let raster = Arc::new(raster);
        if self.raster_cache.len() >= MAX_CACHED_LABEL_RASTERS {
            self.raster_cache.clear();
        }
        self.raster_cache.insert(key, Arc::clone(&raster));
        Some(raster)
    }

    pub fn label_attrs(&self) -> glyphon::Attrs<'static> {
        self.label_font.attrs()
    }

    #[allow(dead_code)]
    pub fn family_name(&self) -> &str {
        &self.label_font.family_name
    }
}

impl Default for WorldLabelFont {
    fn default() -> Self {
        Self::new()
    }
}

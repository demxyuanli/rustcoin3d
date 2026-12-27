use rc3d_core::DisplayMode;

use super::Engine;
use crate::overlay::{OverlayCorner, OverlayViewport};

impl Engine {
    pub fn add_overlay_viewport(&mut self, viewport: OverlayViewport) {
        self.overlay_viewports
            .retain(|o| o.name != viewport.name);
        self.overlay_viewports.push(viewport);
    }

    pub fn overlay_viewport(&self, name: &str) -> Option<&OverlayViewport> {
        self.overlay_viewports.iter().find(|o| o.name == name)
    }

    pub fn overlay_viewport_mut(&mut self, name: &str) -> Option<&mut OverlayViewport> {
        self.overlay_viewports.iter_mut().find(|o| o.name == name)
    }

    /// Size an overlay in the top-right of the current 3D film (window pixels).
    pub fn layout_overlay_top_right(&mut self, name: &str, size_px: u32, margin_px: u32) {
        self.layout_overlay_corner(name, OverlayCorner::TopRight, size_px, margin_px);
    }

    /// Size and position an overlay at a corner of the current 3D film (window pixels).
    pub fn layout_overlay_corner(
        &mut self,
        name: &str,
        corner: OverlayCorner,
        size_px: u32,
        margin_px: u32,
    ) {
        let region = self.scene_region;
        if let Some(ov) = self.overlay_viewport_mut(name) {
            ov.layout_corner_of(region, corner, size_px, margin_px);
        }
    }

    pub(super) fn render_overlay_viewports(&mut self) {
        let (eye, up) = {
            let cam = self
                .viewport_cameras
                .active()
                .map(|vc| &vc.controller)
                .unwrap_or(&self.controller);
            (
                (cam.eye_position() - cam.target).normalize_or_zero(),
                cam.up,
            )
        };
        let mut overlays = std::mem::take(&mut self.overlay_viewports);
        let Some(renderer) = self.renderer.as_mut() else {
            self.overlay_viewports = overlays;
            return;
        };
        let enabled: Vec<usize> = overlays
            .iter()
            .enumerate()
            .filter(|(_, o)| o.enabled && o.rect.width > 0 && o.rect.height > 0)
            .map(|(i, _)| i)
            .collect();
        if enabled.is_empty() {
            renderer.prepare_overlay_tiles(&[]);
            self.overlay_viewports = overlays;
            return;
        }

        let rects: Vec<rc3d_render::viewport::ViewportRect> =
            enabled.iter().map(|&i| overlays[i].rect).collect();
        renderer.prepare_overlay_tiles(&rects);

        for (tile_i, &ov_i) in enabled.iter().enumerate() {
            let ov = &mut overlays[ov_i];
            if ov.follow_main_camera {
                ov.aim(eye, up);
            }
            ov.world.reset_collector(DisplayMode::Shaded);
            ov.world.traverse_all_roots();
            rc3d_render::render_action::apply_world_camera_ex(
                &mut ov.world.collector.draw_calls,
                ov.view,
                ov.projection,
                ov.camera_pos,
                ov.orthographic,
            );
            renderer.set_materials(ov.world.materials.clone());
            let lights = std::mem::take(&mut ov.world.collector.light_sets);
            renderer.set_light_sets(lights);
            renderer.set_light_probe(
                ov.world.collector.light_probe_sh,
                ov.world.collector.light_probe_intensity,
            );
            renderer.set_clip_planes(Vec::new(), Vec::new());
            renderer.render_overlay_world_tile(
                tile_i,
                &ov.world.collector.draw_calls,
                &ov.world.graph,
                ov.projection,
                ov.clear_color,
            );
            renderer.push_overlay_blit_rect(ov.rect);
        }
        self.overlay_viewports = overlays;
    }

    /// True when the last cursor position lies inside the 3D film rectangle.
    pub fn pointer_in_scene_region(&self) -> bool {
        let (cx, cy) = (self.input.cursor_pos.0 as f32, self.input.cursor_pos.1 as f32);
        self.scene_region.contains(cx, cy)
    }
}

use rc3d_core::aabb::Aabb;
use rc3d_render::viewport::LayoutMode;

use super::Engine;
use crate::camera::{StandardView, ViewPreset};

impl Engine {
    /// Advance frame-rate independent camera smoothing and fly-to animations.
    pub(super) fn advance_camera_motion(&mut self) {
        let now = std::time::Instant::now();
        let dt = self
            .last_camera_advance
            .map_or(0.0, |t| now.saturating_duration_since(t).as_secs_f32());
        self.last_camera_advance = Some(now);
        if dt <= 0.0 {
            return;
        }
        self.controller.advance(dt);
        for vc in &mut self.viewport_cameras.cameras {
            vc.controller.advance(dt);
        }
    }

    /// Set the viewport layout mode (Single, Quad, LeftRight, TopBottom).
    ///
    /// `Quad` installs the HOOPS-style Front/Right/Top/Persp camera pack.
    /// Other modes drop viewport-camera bindings (camera nodes stay in the graph).
    pub fn set_layout_mode(&mut self, mode: LayoutMode) {
        match mode {
            LayoutMode::Quad => self.apply_standard_quad_views(),
            other => {
                self.viewport_cameras.cameras.clear();
                self.rebuild_layout(other);
            }
        }
    }

    fn rebuild_layout(&mut self, mode: LayoutMode) {
        let renderer = self.renderer.as_mut().expect("renderer not initialized");
        let region = self.scene_region;
        {
            let layout = renderer.viewport_layout_mut();
            layout.layout_mode = mode;
            layout.rebuild_in_rect(region);
        }
        renderer.set_scene_region(region);
        let layout = renderer.viewport_layout_mut();
        self.viewport_cameras
            .remap_viewport_ids_from_layout(layout);
        self.viewport_cameras.bind_camera_nodes(layout);
    }

    /// Size the 3D film to `rect` (window pixels). Call each frame after egui layout.
    /// Returns `true` when the region changed — the caller must schedule a Full
    /// redraw, otherwise the retained film keeps the stale size (dock resizes).
    pub fn apply_scene_region(&mut self, rect: rc3d_render::viewport::ViewportRect) -> bool {
        let renderer = match self.renderer.as_mut() {
            Some(r) => r,
            None => return false,
        };
        let rect = rect.clamped_to(renderer.config.width, renderer.config.height);
        let same = self.scene_region == rect;
        self.scene_region = rect;
        renderer.set_scene_region(rect);
        if same {
            return false;
        }
        renderer.viewport_layout_mut().rebuild_in_rect(rect);
        let layout = renderer.viewport_layout_mut();
        self.viewport_cameras
            .remap_viewport_ids_from_layout(layout);
        self.viewport_cameras.bind_camera_nodes(layout);
        true
    }

    pub fn scene_region(&self) -> rc3d_render::viewport::ViewportRect {
        self.scene_region
    }

    /// Default four-view pack: Persp (Iso) + Top/Front/Right orthographic cameras.
    pub fn apply_standard_quad_views(&mut self) {
        self.rebuild_layout(LayoutMode::Quad);
        let aabb = rc3d_scene::GetBoundingBoxAction::compute_scene_aabb(&self.world.graph);
        let renderer = self.renderer.as_mut().expect("renderer not initialized");
        let layout = renderer.viewport_layout_mut();
        self.viewport_cameras
            .install_standard_quad(&mut self.world.graph, layout, aabb);
    }

    pub fn cycle_layout_mode(&mut self) {
        let current = self
            .renderer
            .as_ref()
            .expect("renderer not initialized")
            .viewport_layout()
            .layout_mode;
        let next = match current {
            LayoutMode::Single => LayoutMode::Quad,
            LayoutMode::Quad => LayoutMode::LeftRight,
            LayoutMode::LeftRight => LayoutMode::TopBottom,
            LayoutMode::TopBottom => LayoutMode::Single,
        };
        self.set_layout_mode(next);
    }

    pub fn cycle_active_viewport(&mut self) {
        let renderer = self.renderer.as_mut().expect("renderer not initialized");
        let layout = renderer.viewport_layout_mut();
        layout.cycle_active();
        let id = layout.active_id;
        self.viewport_cameras.set_active(id, layout);
    }

    /// Apply a named view preset to the active viewport camera, or the main orbit camera.
    pub fn set_view_preset(&mut self, preset: ViewPreset) {
        let aabb = rc3d_scene::GetBoundingBoxAction::compute_scene_aabb(&self.world.graph);
        if let Some(vc) = self.viewport_cameras.active_mut() {
            vc.controller.set_view_preset(preset);
            if let Some(ref box_) = aabb {
                vc.controller.fit_bounds(box_, std::f32::consts::FRAC_PI_4);
            }
            return;
        }
        self.controller.set_view_preset(preset);
        if let Some(ref box_) = aabb {
            self.controller.fit_bounds(box_, std::f32::consts::FRAC_PI_4);
        }
    }

    /// Orient the active camera along `from` (target toward eye). Does not fit bounds.
    pub fn set_view_from_direction(&mut self, from: rc3d_core::math::Vec3) {
        if let Some(vc) = self.viewport_cameras.active_mut() {
            vc.controller.set_view_from_direction(from);
            return;
        }
        self.controller.set_view_from_direction(from);
    }

    /// Frame a world-space AABB on the active camera using the CAD fit factor.
    /// Returns the new camera distance.
    pub fn frame_aabb(&mut self, aabb: &Aabb) -> f32 {
        if let Some(vc) = self.viewport_cameras.active_mut() {
            return vc.controller.frame_aabb(aabb);
        }
        self.controller.frame_aabb(aabb)
    }

    /// Frame a world-space AABB with an explicit radius-to-distance multiplier.
    pub fn frame_aabb_with_factor(&mut self, aabb: &Aabb, fit_factor: f32) -> f32 {
        if let Some(vc) = self.viewport_cameras.active_mut() {
            return vc.controller.frame_aabb_with_factor(aabb, fit_factor);
        }
        self.controller.frame_aabb_with_factor(aabb, fit_factor)
    }

    /// Frame the current scene bounds on the active camera.
    /// Returns `false` when the scene has no finite geometry bounds.
    pub fn frame_scene(&mut self) -> bool {
        let Some(aabb) = rc3d_scene::GetBoundingBoxAction::compute_scene_aabb(&self.world.graph)
        else {
            return false;
        };
        self.frame_aabb(&aabb);
        true
    }

    /// Apply a named CAD standard view preset (case-insensitive: `top`,
    /// `bottom`, `front`, `back`, `left`, `right`, `iso`) and frame scene bounds.
    pub fn set_standard_view(&mut self, view: &str) -> Result<(), String> {
        let parsed = StandardView::from_name(view).ok_or_else(|| {
            format!(
                "standard view must be top, bottom, front, back, left, right, or iso, got '{view}'"
            )
        })?;
        self.set_standard_view_preset(parsed);
        Ok(())
    }

    /// Apply a typed CAD standard view preset and frame scene bounds.
    pub fn set_standard_view_preset(&mut self, view: StandardView) {
        let aabb = rc3d_scene::GetBoundingBoxAction::compute_scene_aabb(&self.world.graph);
        if let Some(vc) = self.viewport_cameras.active_mut() {
            vc.controller.set_standard_view(view, aabb.as_ref());
            return;
        }
        self.controller.set_standard_view(view, aabb.as_ref());
    }

    /// Reset the active camera to the CAD iso view framed on the scene bounds.
    pub fn reset_view(&mut self) {
        self.set_standard_view_preset(StandardView::Iso);
    }

    /// Orbit the active camera by yaw/pitch deltas (radians-scale, same as mouse orbit).
    pub fn orbit_view(&mut self, dx: f32, dy: f32) {
        if let Some(vc) = self.viewport_cameras.active_mut() {
            vc.controller.orbit(dx, dy);
            return;
        }
        self.controller.orbit(dx, dy);
    }

    /// Refresh camera clip bounds from the current scene AABB when the graph changes.
    pub(super) fn sync_camera_clip_bounds(&mut self) {
        let graph_ptr = &self.world.graph as *const _ as usize;
        let revision = self.world.graph.state_revision();
        if self.clip_bounds_key == Some((graph_ptr, revision)) {
            return;
        }
        let bounds = rc3d_scene::GetBoundingBoxAction::compute_scene_aabb(&self.world.graph);
        self.controller.set_clip_bounds(bounds.clone());
        for vc in &mut self.viewport_cameras.cameras {
            vc.controller.set_clip_bounds(bounds.clone());
        }
        self.clip_bounds_key = Some((graph_ptr, revision));
    }

    /// Mutable access to the viewport layout (for splitter drag, quad splits, etc.).
    pub fn viewport_layout_mut(&mut self) -> &mut rc3d_render::viewport::ViewportLayout {
        self.renderer
            .as_mut()
            .expect("renderer not initialized")
            .viewport_layout_mut()
    }
}

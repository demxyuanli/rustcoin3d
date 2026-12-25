use rc3d_core::math::Vec3;

use super::Engine;

impl Engine {
    /// Headless ray pick against the scene graph at a window pixel, without
    /// invoking selection callbacks or changing selection state.
    pub fn pick_screen(
        &self,
        screen_x: f32,
        screen_y: f32,
        width: u32,
        height: u32,
    ) -> Option<rc3d_actions::PickHit> {
        let (lx, ly, vw, vh, view, proj) =
            self.pointer_pick_frame(screen_x, screen_y, width, height)?;
        let ray = rc3d_actions::Ray::from_screen_point(lx, ly, vw, vh, view, proj);
        rc3d_actions::pick_ray_nearest(&self.world.graph, ray, self.pick_mode)
    }

    /// Headless world-space ray pick returning all hits sorted front-to-back.
    /// Hits carry the resolved CAD `face_id` alongside `face_index`.
    pub fn ray_pick(&self, origin: Vec3, direction: Vec3) -> Vec<rc3d_actions::PickHit> {
        let ray = rc3d_actions::Ray::new(origin, direction);
        rc3d_actions::pick_ray(&self.world.graph, ray, self.pick_mode)
    }

    /// Headless world-space ray pick returning the nearest hit.
    pub fn ray_pick_nearest(
        &self,
        origin: Vec3,
        direction: Vec3,
    ) -> Option<rc3d_actions::PickHit> {
        let ray = rc3d_actions::Ray::new(origin, direction);
        rc3d_actions::pick_ray_nearest(&self.world.graph, ray, self.pick_mode)
    }

    /// Ray-pick at a window pixel and invoke [`Self::on_pick`] on the nearest hit.
    /// Empty space clears the scene-graph selection.
    pub fn pick_at(&mut self, screen_x: f32, screen_y: f32, width: u32, height: u32) {
        let Some((lx, ly, vw, vh, view, proj)) =
            self.pointer_pick_frame(screen_x, screen_y, width, height)
        else {
            return;
        };
        let ray = rc3d_actions::Ray::from_screen_point(lx, ly, vw, vh, view, proj);
        let mut picker = rc3d_actions::RayPickAction::with_mode(ray, self.pick_mode);
        rc3d_actions::apply_to_all_roots(&mut picker, &self.world.graph);
        if let Some(hit) = picker.hits.first().cloned() {
            if let Some(mut cb) = self.on_pick_hit.take() {
                cb(&mut self.world.graph, &hit);
                self.on_pick_hit = Some(cb);
            }
            if let Some(mut cb) = self.on_pick.take() {
                cb(&mut self.world.graph, hit.node, hit.point);
                self.on_pick = Some(cb);
            }
        } else {
            self.world.graph.clear_selection();
        }
    }
}

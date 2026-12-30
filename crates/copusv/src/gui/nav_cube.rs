//! Interactive hit area over the 3D navigation cube overlay.
//!
//! The cube itself is rendered by the engine as an independent overlay
//! viewport. This module reserves an egui area on top of the same rectangle
//! so pointer clicks and drags reach the cube instead of orbiting the scene
//! camera.

use rc3d_core::math::Vec3;
use rc3d_engine_api::{nav_cube_hit_test, NAV_CUBE_ORBIT_SCALE, NAV_CUBE_SIZE};
use rc3d_render::viewport::ViewportRect;

use crate::gui::GuiShared;
use crate::viewer::ViewerAction;

pub(super) fn interactive_area(
    ctx: &egui::Context,
    shared: &GuiShared,
    workspace: egui::Rect,
    side_reserved: f32,
    edge: f32,
) {
    let mut viewer = shared.viewer.lock().expect("viewer state lock");
    viewer.pixels_per_point = ctx.pixels_per_point();
    if !viewer.nav_cube {
        viewer.nav_cube_rect_px = None;
        viewer.nav_cube_hover_slot = None;
        return;
    }

    let size = NAV_CUBE_SIZE;
    let right = workspace.right() - side_reserved - edge;
    let left = (right - size).max(workspace.left() + edge);
    let top = (workspace.top() + edge).min((workspace.bottom() - edge - size).max(workspace.top() + edge));
    let rect = egui::Rect::from_min_size(egui::pos2(left, top), egui::vec2(size, size));

    let ppp = ctx.pixels_per_point();
    let rect_px = [
        (rect.min.x * ppp).round().max(0.0) as u32,
        (rect.min.y * ppp).round().max(0.0) as u32,
        (rect.width() * ppp).round().max(1.0) as u32,
        (rect.height() * ppp).round().max(1.0) as u32,
    ];
    viewer.nav_cube_rect_px = Some(rect_px);

    let mut response = None;
    egui::Area::new(egui::Id::new("copusv_nav_cube_area"))
        .fixed_pos(rect.min)
        .order(egui::Order::Middle)
        .show(ctx, |ui| {
            let (_, resp) = ui.allocate_exact_size(rect.size(), egui::Sense::click_and_drag());
            response = Some(resp);
        });
    let Some(resp) = response else {
        return;
    };

    let from = viewer
        .cam_frame
        .map(|f| Vec3::ZERO - f.forward)
        .unwrap_or(Vec3::Z);
    let up = viewer.cam_frame.map(|f| f.up).unwrap_or(Vec3::Y);
    let hit = resp.hover_pos().and_then(|pos| {
        let hit_rect = ViewportRect {
            x: rect_px[0],
            y: rect_px[1],
            width: rect_px[2],
            height: rect_px[3],
        };
        nav_cube_hit_test(
            hit_rect,
            (pos.x * ppp, pos.y * ppp),
            from,
            up,
        )
    });
    viewer.nav_cube_hover_slot = hit.map(|h| h.slot);

    if resp.clicked() {
        if let Some(his) = hit {
            viewer
                .pending
                .push(ViewerAction::SetViewFromDirection(his.direction));
        }
    }
    if resp.dragged() {
        let delta = resp.drag_delta();
        if delta.length_sq() > 0.0 {
            viewer.pending.push(ViewerAction::Orbit {
                yaw: delta.x * NAV_CUBE_ORBIT_SCALE,
                pitch: delta.y * NAV_CUBE_ORBIT_SCALE,
            });
        }
    }
    if resp.hovered() || resp.dragged() {
        ctx.set_cursor_icon(if resp.dragged() {
            egui::CursorIcon::Grabbing
        } else {
            egui::CursorIcon::PointingHand
        });
    }
}

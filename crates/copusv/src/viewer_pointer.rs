//! 3D section-plane handle interaction in the viewport.
//!
//! Menu bar, toolbar and side panel clicks are consumed by egui before they
//! reach the engine, so this hook only handles the in-scene clip handle.

use std::sync::{Arc, Mutex};

use rc3d_actions::Ray;
use rc3d_engine_api::OverlayPointerPhase;

use crate::viewer::ViewerState;
use crate::viewer_scene::{drag_section_offset, hit_section_widget};

fn pointer_ray(state: &ViewerState, cx: f32, cy: f32) -> Option<Ray> {
    let frame = state.cam_frame?;
    let (rx, ry, rw, rh) = state.pick_rect;
    if rw <= 1.0 || rh <= 1.0 {
        return None;
    }
    if cx < rx || cy < ry || cx > rx + rw || cy > ry + rh {
        return None;
    }
    let lx = cx - rx;
    let ly = cy - ry;
    let ndc_x = (lx / rw) * 2.0 - 1.0;
    let ndc_y = 1.0 - (ly / rh) * 2.0;
    let aspect = rw / rh;
    if frame.perspective {
        let dir = (frame.forward
            + frame.right * (ndc_x * frame.tan_half_fov * aspect)
            + frame.up * (ndc_y * frame.tan_half_fov))
            .normalize();
        Some(Ray::new(frame.position, dir))
    } else {
        let half_h = frame.ortho_height * 0.5;
        let half_w = half_h * aspect;
        let origin = frame.position
            + frame.right * (ndc_x * half_w)
            + frame.up * (ndc_y * half_h);
        Some(Ray::new(origin, frame.forward))
    }
}

pub(crate) fn apply_viewer_pointer(
    viewer: &Arc<Mutex<ViewerState>>,
    phase: OverlayPointerPhase,
    x: f32,
    y: f32,
) -> bool {
    match phase {
        OverlayPointerPhase::Press => {
            let mut v = viewer.lock().expect("viewer state lock");
            if v.clip_enabled && !v.section_drag {
                if let Some(bounds) = v.scene_bounds.clone() {
                    if let Some(ray) = pointer_ray(&v, x, y) {
                        if hit_section_widget(&ray, &v, &bounds).is_some() {
                            v.section_drag = true;
                            if let Some(offset) = drag_section_offset(&ray, &v, &bounds) {
                                v.clip_offset = offset;
                            }
                            return true;
                        }
                    }
                }
            }
            false
        }
        OverlayPointerPhase::Move => {
            let mut v = viewer.lock().expect("viewer state lock");
            if v.section_drag {
                if let Some(bounds) = v.scene_bounds.clone() {
                    if let Some(ray) = pointer_ray(&v, x, y) {
                        if let Some(offset) = drag_section_offset(&ray, &v, &bounds) {
                            v.clip_offset = offset;
                        }
                    }
                }
                return true;
            }
            let hovered = if v.clip_enabled {
                if let Some(bounds) = v.scene_bounds.clone() {
                    pointer_ray(&v, x, y)
                        .and_then(|ray| hit_section_widget(&ray, &v, &bounds))
                        .is_some()
                } else {
                    false
                }
            } else {
                false
            };
            if v.section_hovered != hovered {
                v.section_hovered = hovered;
                return true;
            }
            false
        }
        OverlayPointerPhase::Release => {
            let mut v = viewer.lock().expect("viewer state lock");
            if v.section_drag {
                v.section_drag = false;
                return true;
            }
            false
        }
    }
}

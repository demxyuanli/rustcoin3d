//! Keyboard accelerators mirroring the menu, toolbar and panel controls.

use std::sync::{Arc, Mutex};

use rc3d_editor::RenderFeaturePanelState;
use rc3d_engine_api::StandardView;
use winit::keyboard::{KeyCode, PhysicalKey};

use crate::viewer::{ensure_channel_weight, MeasureMode, StatusMsg, ViewerAction, ViewerState};
use crate::viewer_scene::measure_prompt;

pub(crate) fn apply_copusv_shortcut(
    panel: &Arc<Mutex<RenderFeaturePanelState>>,
    viewer: &Arc<Mutex<ViewerState>>,
    key: PhysicalKey,
) -> bool {
    let PhysicalKey::Code(code) = key else {
        return false;
    };
    let mut v = viewer.lock().expect("viewer state lock");
    match code {
        KeyCode::KeyO => v.open_file_requested = true,
        KeyCode::KeyR => v.reload_requested = true,
        KeyCode::KeyF => v.pending.push(ViewerAction::FitAll),
        KeyCode::Digit1 => v
            .pending
            .push(ViewerAction::StandardView(StandardView::Front)),
        KeyCode::Digit2 => v
            .pending
            .push(ViewerAction::StandardView(StandardView::Back)),
        KeyCode::Digit3 => v
            .pending
            .push(ViewerAction::StandardView(StandardView::Top)),
        KeyCode::Digit4 => v
            .pending
            .push(ViewerAction::StandardView(StandardView::Bottom)),
        KeyCode::Digit5 => v
            .pending
            .push(ViewerAction::StandardView(StandardView::Left)),
        KeyCode::Digit6 => v
            .pending
            .push(ViewerAction::StandardView(StandardView::Right)),
        KeyCode::Digit7 => v
            .pending
            .push(ViewerAction::StandardView(StandardView::Iso)),
        KeyCode::KeyQ => v.pending.push(ViewerAction::Turn(-std::f32::consts::FRAC_PI_2)),
        KeyCode::KeyE => v.pending.push(ViewerAction::Turn(std::f32::consts::FRAC_PI_2)),
        KeyCode::Equal | KeyCode::NumpadAdd => v.pending.push(ViewerAction::Zoom(1.0)),
        KeyCode::Minus | KeyCode::NumpadSubtract => v.pending.push(ViewerAction::Zoom(-1.0)),
        KeyCode::Backquote => v.panel_open = !v.panel_open,
        KeyCode::KeyD => v.display = v.display.next(),
        KeyCode::KeyP => v.projection = v.projection.toggled(),
        KeyCode::KeyG => v.grid = !v.grid,
        KeyCode::KeyS => v.shadows = !v.shadows,
        KeyCode::KeyK => v.nav_cube = !v.nav_cube,
        KeyCode::KeyL => v.ref_planes = !v.ref_planes,
        KeyCode::KeyT => v.origin_trihedron = !v.origin_trihedron,
        KeyCode::KeyC => v.clip_enabled = !v.clip_enabled,
        KeyCode::KeyX => v.clip_axis = v.clip_axis.next(),
        KeyCode::KeyV => v.clip_flip = !v.clip_flip,
        KeyCode::KeyM => v.toggle_measure(),
        KeyCode::KeyN => v.toggle_measure_mode(),
        KeyCode::KeyB => {
            v.measure = true;
            v.measure_mode = MeasureMode::BoundingBox;
            v.measure_points.clear();
            v.status = measure_prompt(MeasureMode::BoundingBox);
        }
        KeyCode::KeyH => v.pending.push(ViewerAction::HideSelection),
        KeyCode::KeyU => v.pending.push(ViewerAction::ShowAll),
        KeyCode::KeyI => v.pending.push(ViewerAction::IsolateSelection),
        KeyCode::F12 => v.pending.push(ViewerAction::SaveImage),
        KeyCode::Escape => {
            if !v.measure_points.is_empty() {
                v.measure_points.clear();
                v.status = measure_prompt(v.measure_mode);
            } else if v.measure {
                v.measure = false;
                v.status = StatusMsg::MeasureOff;
            } else {
                v.pending.push(ViewerAction::ClearMeasurements);
            }
            v.pending.push(ViewerAction::ClearSelection);
        }
        KeyCode::F5
        | KeyCode::F6
        | KeyCode::F7
        | KeyCode::F8
        | KeyCode::F9
        | KeyCode::F10
        | KeyCode::BracketLeft
        | KeyCode::BracketRight => {
            drop(v);
            let mut p = panel.lock().expect("panel state lock");
            match code {
                KeyCode::F5 => p.show_model = !p.show_model,
                KeyCode::F6 => p.show_debug_overlay = !p.show_debug_overlay,
                KeyCode::F7 => p.show_brep_edges = !p.show_brep_edges,
                KeyCode::F8 => {
                    p.channel_a_active = !p.channel_a_active;
                    ensure_channel_weight(&mut p);
                }
                KeyCode::F9 => {
                    p.channel_b_active = !p.channel_b_active;
                    ensure_channel_weight(&mut p);
                }
                KeyCode::F10 => {
                    p.channel_c_active = !p.channel_c_active;
                    ensure_channel_weight(&mut p);
                }
                KeyCode::BracketLeft => p.time_scale = (p.time_scale - 0.1).max(0.0),
                KeyCode::BracketRight => p.time_scale = (p.time_scale + 0.1).min(3.0),
                _ => {}
            }
        }
        _ => return false,
    }
    true
}

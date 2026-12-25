use std::sync::{Arc, Mutex};

use rc3d_editor::RenderFeaturePanelState;
use winit::keyboard::{KeyCode, PhysicalKey};

pub(crate) fn build_import_viewer_panel_overlay_with_selection(
    state: &Arc<Mutex<RenderFeaturePanelState>>,
    selected: usize,
) -> String {
    let s = state.lock().expect("panel state lock");
    let mark = |idx: usize| if idx == selected { ">" } else { " " };
    let check = |v: bool| if v { "[x]" } else { "[ ]" };
    let slider = make_slider(s.time_scale, 0.0, 3.0, 16);
    format!(
        "+-- Embedded Control Panel ------------------+\n\
{} {} Show Model\n\
{} {} Show Debug Overlay\n\
{} {} Show B-Rep Edges\n\
{} {} Channel A\n\
{} {} Channel B\n\
{} {} Channel C\n\
{} [slider] Global Rate {} {:.2}\n\
Mouse: click checkbox/slider | Keyboard: Up/Down Left/Right Enter\n\
+--------------------------------------------+",
        mark(0),
        check(s.show_model),
        mark(1),
        check(s.show_debug_overlay),
        mark(2),
        check(s.show_brep_edges),
        mark(3),
        check(s.channel_a_active),
        mark(4),
        check(s.channel_b_active),
        mark(5),
        check(s.channel_c_active),
        mark(6),
        slider,
        s.time_scale
    )
}

fn make_slider(value: f32, min: f32, max: f32, width: usize) -> String {
    let t = if max > min {
        rc3d_core::utils::math::remap(value, min, max)
    } else {
        0.0
    };
    let pos = (t * (width.saturating_sub(1)) as f32).round() as usize;
    let mut s = String::with_capacity(width + 2);
    s.push('[');
    for i in 0..width {
        s.push(if i == pos { '|' } else { '-' });
    }
    s.push(']');
    s
}

pub(crate) fn apply_import_viewer_panel_key(
    state: &Arc<Mutex<RenderFeaturePanelState>>,
    selected: &Arc<Mutex<usize>>,
    key: PhysicalKey,
) {
    let mut sel = selected.lock().expect("panel selected lock");
    let item_count = 7usize;
    match key {
        PhysicalKey::Code(KeyCode::ArrowUp) => {
            *sel = (*sel + item_count - 1) % item_count;
            return;
        }
        PhysicalKey::Code(KeyCode::ArrowDown) => {
            *sel = (*sel + 1) % item_count;
            return;
        }
        _ => {}
    }
    let mut s = state.lock().expect("panel state lock");
    match key {
        PhysicalKey::Code(KeyCode::F5) => s.show_model = !s.show_model,
        PhysicalKey::Code(KeyCode::F6) => s.show_debug_overlay = !s.show_debug_overlay,
        PhysicalKey::Code(KeyCode::F7) => s.show_brep_edges = !s.show_brep_edges,
        PhysicalKey::Code(KeyCode::F8) => s.channel_a_active = !s.channel_a_active,
        PhysicalKey::Code(KeyCode::F9) => s.channel_b_active = !s.channel_b_active,
        PhysicalKey::Code(KeyCode::F10) => s.channel_c_active = !s.channel_c_active,
        PhysicalKey::Code(KeyCode::BracketLeft) => {
            s.time_scale = (s.time_scale - 0.1).max(0.0)
        }
        PhysicalKey::Code(KeyCode::BracketRight) => {
            s.time_scale = (s.time_scale + 0.1).min(3.0)
        }
        PhysicalKey::Code(KeyCode::Enter) | PhysicalKey::Code(KeyCode::Space) => match *sel {
            0 => s.show_model = !s.show_model,
            1 => s.show_debug_overlay = !s.show_debug_overlay,
            2 => s.show_brep_edges = !s.show_brep_edges,
            3 => s.channel_a_active = !s.channel_a_active,
            4 => s.channel_b_active = !s.channel_b_active,
            5 => s.channel_c_active = !s.channel_c_active,
            _ => {}
        },
        PhysicalKey::Code(KeyCode::ArrowLeft) => {
            if *sel == 6 {
                s.time_scale = (s.time_scale - 0.1).max(0.0);
            }
        }
        PhysicalKey::Code(KeyCode::ArrowRight) => {
            if *sel == 6 {
                s.time_scale = (s.time_scale + 0.1).min(3.0);
            }
        }
        _ => {}
    }
}

pub(crate) fn apply_import_viewer_panel_mouse(
    state: &Arc<Mutex<RenderFeaturePanelState>>,
    selected: &Arc<Mutex<usize>>,
    x: f32,
    y: f32,
    _w: u32,
    _h: u32,
) -> bool {
    const HUD_LEFT: f32 = 12.0;
    const HUD_TOP: f32 = 12.0;
    const LINE_H: f32 = 22.0;
    const PANEL_START_LINE: i32 = 3;
    const ITEM_LINES: [i32; 7] = [1, 2, 3, 4, 5, 6, 7];
    let line = ((y - HUD_TOP) / LINE_H).floor() as i32;
    let rel = line - PANEL_START_LINE;
    let Some(idx) = ITEM_LINES.iter().position(|v| *v == rel) else {
        return false;
    };
    *selected.lock().expect("panel selected lock") = idx;
    let mut s = state.lock().expect("panel state lock");
    match idx {
        0 => s.show_model = !s.show_model,
        1 => s.show_debug_overlay = !s.show_debug_overlay,
        2 => s.show_brep_edges = !s.show_brep_edges,
        3 => s.channel_a_active = !s.channel_a_active,
        4 => s.channel_b_active = !s.channel_b_active,
        5 => s.channel_c_active = !s.channel_c_active,
        6 => {
            let slider_left = HUD_LEFT + 240.0;
            let slider_right = slider_left + 120.0;
            if x >= slider_left && x <= slider_right {
                let t = rc3d_core::utils::math::remap(x, slider_left, slider_right);
                s.time_scale = t * 3.0;
            } else {
                s.time_scale = (s.time_scale + 0.1).min(3.0);
            }
        }
        _ => {}
    }
    true
}

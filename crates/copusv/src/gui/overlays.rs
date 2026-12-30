//! Modal overlays for loading progress, load errors and the shortcut reference.

use egui::{Align2, Color32, RichText, Vec2};

use crate::gui::{GuiFlags, GuiShared};
use crate::i18n::{stage_label, t, tf};

const SHORTCUTS: [(&str, &str); 26] = [
    ("`", "sc.panel"),
    ("Ctrl+O / O", "sc.open"),
    ("R", "sc.reload"),
    ("F", "sc.fit"),
    ("1 - 7", "sc.views"),
    ("Q / E", "sc.turn"),
    ("+ / -", "sc.zoom"),
    ("D", "sc.display"),
    ("P", "sc.projection"),
    ("G", "sc.grid"),
    ("S", "sc.shadows"),
    ("K", "sc.nav_cube"),
    ("L", "sc.ref_planes"),
    ("T", "sc.trihedron"),
    ("C", "sc.clip"),
    ("X", "sc.clip_axis"),
    ("V", "sc.clip_flip"),
    ("M", "sc.measure"),
    ("N", "sc.measure_mode"),
    ("B", "sc.bbox"),
    ("H / I / U", "sc.visibility"),
    ("Esc", "sc.escape"),
    ("F12", "sc.save"),
    ("F5 / F6 / F7", "sc.overlays"),
    ("F8 / F9 / F10", "sc.channels"),
    ("[ / ]", "sc.rate"),
];

pub(super) fn draw(ctx: &egui::Context, shared: &GuiShared, flags: &mut GuiFlags) {
    let loc = shared
        .viewer
        .lock()
        .map(|v| v.locale)
        .unwrap_or_default();
    let snapshot = shared
        .progress
        .lock()
        .map(|p| p.clone())
        .unwrap_or_else(|_| crate::loader::LoadProgress {
            fraction: 0.0,
            stage: String::new(),
            error: None,
            active: false,
        });
    let file_label = shared
        .file_label
        .lock()
        .map(|l| l.clone())
        .unwrap_or_default();

    if let Some(error) = snapshot.error.clone() {
        let mut dismiss = false;
        egui::Window::new(t(loc, "overlay.load_failed"))
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                ui.set_min_width(360.0);
                ui.label(
                    RichText::new(tf(loc, "overlay.failed_load", &[("name", &file_label)]))
                        .strong(),
                );
                ui.add_space(4.0);
                ui.colored_label(Color32::from_rgb(0xE0, 0x6C, 0x5C), error);
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.button(t(loc, "overlay.ok")).clicked() {
                        dismiss = true;
                    }
                });
            });
        if dismiss {
            if let Ok(mut state) = shared.progress.lock() {
                state.error = None;
                state.active = false;
            }
        }
    } else if snapshot.active {
        egui::Window::new(t(loc, "overlay.loading_title"))
            .collapsible(false)
            .resizable(false)
            .title_bar(false)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                ui.set_min_width(380.0);
                ui.add_space(4.0);
                ui.label(
                    RichText::new(tf(loc, "overlay.loading", &[("name", &file_label)])).strong(),
                );
                ui.add_space(4.0);
                ui.add(
                    egui::ProgressBar::new(snapshot.fraction.clamp(0.0, 1.0))
                        .show_percentage()
                        .desired_width(372.0),
                );
                ui.add_space(2.0);
                ui.label(RichText::new(stage_label(loc, &snapshot.stage)).weak());
                ui.add_space(4.0);
            });
    }

    if flags.show_help {
        egui::Window::new(t(loc, "overlay.controls_title"))
            .open(&mut flags.show_help)
            .collapsible(false)
            .resizable(false)
            .default_width(400.0)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                egui::Grid::new("copusv_shortcut_grid")
                    .num_columns(2)
                    .spacing([16.0, 4.0])
                    .striped(true)
                    .show(ui, |ui| {
                        for (keys, action_key) in SHORTCUTS {
                            ui.label(RichText::new(keys).strong());
                            ui.label(t(loc, action_key));
                            ui.end_row();
                        }
                    });
                ui.add_space(6.0);
                ui.label(RichText::new(t(loc, "overlay.mouse_hint")).weak());
            });
    }
}

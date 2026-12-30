//! Bottom-left floating control dock and bottom status bar for CoPuSV.

use rc3d_editor::ui::theme::UiTheme;
use rc3d_editor::RenderFeaturePanelState;
use rc3d_render::{GridKind, GridPlane};

use crate::gui::icons::{self, Icon};
use crate::gui::GuiShared;
use crate::i18n::{t, tf, Locale};
use crate::viewer::{
    ensure_channel_weight, ClipAxis, DisplayPreset, MeasureMode, ProjectionMode, ViewerAction,
    ViewerState, ViewportBg,
};
use crate::viewer_scene::measure_prompt;

const DISPLAY_MODES: [DisplayPreset; 4] = [
    DisplayPreset::ShadedWithEdges,
    DisplayPreset::Shaded,
    DisplayPreset::HiddenLine,
    DisplayPreset::Wireframe,
];

const MEASURE_MODES: [MeasureMode; 5] = [
    MeasureMode::Distance,
    MeasureMode::Angle,
    MeasureMode::Radius,
    MeasureMode::Diameter,
    MeasureMode::BoundingBox,
];

pub(super) fn status_bar(ui: &mut egui::Ui, viewer: &ViewerState, file_label: &str) {
    let loc = viewer.locale;
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(file_label).strong());
        ui.separator();
        if !viewer.scene_stats.is_empty() {
            ui.label(&viewer.scene_stats);
            ui.separator();
        }
        if !viewer.selection_info.is_empty() {
            ui.label(&viewer.selection_info);
            ui.separator();
        }
        ui.label(viewer.status.text(loc));
    });
}

pub(super) fn side_panel(ui: &mut egui::Ui, shared: &GuiShared) {
    let mut viewer = shared.viewer.lock().expect("viewer state lock");
    let mut panel = shared.panel.lock().expect("panel state lock");
    let loc = viewer.locale;
    section_display(ui, &mut viewer, loc);
    section_reference(ui, &mut viewer, loc);
    section_animation(ui, &mut panel, loc);
    section_clip(ui, &mut viewer, loc);
    section_measure(ui, &mut viewer, loc);
    section_tree(ui, &mut viewer, loc);
    section_properties(ui, &viewer, loc);
}

/// Collapsed strip header with an up/down chevron that toggles the dock.
pub(super) fn dock_header(ui: &mut egui::Ui, shared: &GuiShared, expanded: bool) {
    let palette = UiTheme::Dark.palette();
    let avail_w = ui.available_width();
    let (rect, resp) =
        ui.allocate_exact_size(egui::vec2(avail_w, 24.0), egui::Sense::click());
    let mut viewer = shared.viewer.lock().expect("viewer state lock");
    let loc = viewer.locale;
    let hovered = resp.hovered() || resp.is_pointer_button_down_on();
    if hovered {
        ui.painter()
            .rect_filled(rect, egui::CornerRadius::same(5), palette.hover);
    }
    ui.painter().text(
        egui::pos2(rect.left() + 2.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        t(loc, "panel.title"),
        egui::FontId::proportional(13.0),
        palette.text,
    );
    let icon_rect = egui::Rect::from_center_size(
        egui::pos2(rect.right() - 12.0, rect.center().y),
        egui::vec2(18.0, 18.0),
    );
    let icon = if expanded {
        Icon::ChevronDown
    } else {
        Icon::ChevronUp
    };
    let icon_color = if hovered {
        palette.text
    } else {
        palette.text_secondary
    };
    icons::paint_icon(ui.painter(), icon_rect, icon, icon_color);
    let tip = t(
        loc,
        if expanded {
            "panel.collapse"
        } else {
            "panel.expand"
        },
    );
    let resp = resp.on_hover_text(tip);
    if hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if resp.clicked() {
        viewer.panel_open = !viewer.panel_open;
        ui.ctx().request_repaint();
    }
}

fn section_display(ui: &mut egui::Ui, viewer: &mut ViewerState, loc: Locale) {
    egui::CollapsingHeader::new(t(loc, "panel.display"))
        .id_salt("copusv_sec_display")
        .default_open(true)
        .show(ui, |ui| {
            ui.label(t(loc, "panel.display_mode"));
            for mode in DISPLAY_MODES {
                ui.radio_value(&mut viewer.display, mode, mode.label(loc));
            }
            ui.add_space(4.0);
            ui.label(t(loc, "panel.projection"));
            ui.horizontal(|ui| {
                ui.radio_value(
                    &mut viewer.projection,
                    ProjectionMode::Orthographic,
                    t(loc, "display.ortho"),
                );
                ui.radio_value(
                    &mut viewer.projection,
                    ProjectionMode::Perspective,
                    t(loc, "display.persp"),
                );
            });
            ui.add_space(4.0);
            ui.label(t(loc, "panel.bg"));
            ui.horizontal(|ui| {
                for bg in [ViewportBg::Light, ViewportBg::Dark, ViewportBg::Mayo] {
                    ui.radio_value(&mut viewer.bg, bg, bg.label(loc));
                }
            });
            ui.add_space(4.0);
            ui.checkbox(&mut viewer.shadows, t(loc, "panel.shadows"));
            ui.checkbox(
                &mut viewer.origin_trihedron,
                t(loc, "panel.origin_trihedron"),
            );
        });
    ui.add_space(4.0);
}

fn section_reference(ui: &mut egui::Ui, viewer: &mut ViewerState, loc: Locale) {
    egui::CollapsingHeader::new(t(loc, "panel.reference"))
        .id_salt("copusv_sec_reference")
        .default_open(true)
        .show(ui, |ui| {
            ui.checkbox(&mut viewer.nav_cube, t(loc, "panel.nav_cube"));
            ui.checkbox(&mut viewer.ref_planes, t(loc, "panel.ref_planes"));
            ui.add_enabled_ui(viewer.ref_planes, |ui| {
                ui.horizontal(|ui| {
                    ui.checkbox(&mut viewer.ref_plane_xy, t(loc, "panel.ref_plane_xy"));
                    ui.checkbox(&mut viewer.ref_plane_xz, t(loc, "panel.ref_plane_xz"));
                    ui.checkbox(&mut viewer.ref_plane_yz, t(loc, "panel.ref_plane_yz"));
                });
            });
            ui.add_space(4.0);
            ui.checkbox(&mut viewer.grid, t(loc, "panel.show_grid"));
            ui.add_enabled_ui(viewer.grid, |ui| {
                ui.horizontal(|ui| {
                    ui.label(t(loc, "panel.grid_kind"));
                    ui.radio_value(
                        &mut viewer.grid_kind,
                        GridKind::Rectangular,
                        t(loc, "panel.grid_rect"),
                    );
                    ui.radio_value(
                        &mut viewer.grid_kind,
                        GridKind::Circular,
                        t(loc, "panel.grid_circular"),
                    );
                });
                ui.horizontal(|ui| {
                    ui.label(t(loc, "panel.grid_plane"));
                    ui.radio_value(&mut viewer.grid_plane, GridPlane::Xz, "XZ");
                    ui.radio_value(&mut viewer.grid_plane, GridPlane::Xy, "XY");
                    ui.radio_value(&mut viewer.grid_plane, GridPlane::Yz, "YZ");
                });
            });
        });
    ui.add_space(4.0);
}

fn section_animation(ui: &mut egui::Ui, panel: &mut RenderFeaturePanelState, loc: Locale) {
    egui::CollapsingHeader::new(t(loc, "panel.explode_anim"))
        .id_salt("copusv_sec_animation")
        .default_open(true)
        .show(ui, |ui| {
            ui.add(
                egui::Slider::new(&mut panel.explode_factor, 0.0..=1.5)
                    .text(t(loc, "panel.explode")),
            );
            ui.add(
                egui::Slider::new(&mut panel.time_scale, 0.0..=3.0)
                    .text(t(loc, "panel.anim_rate")),
            );
            ui.horizontal(|ui| {
                ui.checkbox(&mut panel.paused, t(loc, "panel.pause"));
                if ui.button(t(loc, "panel.step")).clicked() {
                    panel.step_once = true;
                }
            });
            ui.add_enabled(
                !panel.paused,
                egui::Slider::new(&mut panel.step_size, 0.001..=0.2)
                    .text(t(loc, "panel.step_size")),
            );
            ui.separator();
            ui.label(t(loc, "panel.scene_visibility"));
            ui.checkbox(&mut panel.show_model, t(loc, "display.show_model"));
            ui.checkbox(&mut panel.show_debug_overlay, t(loc, "display.show_debug"));
            ui.checkbox(&mut panel.show_brep_edges, t(loc, "display.show_brep"));
            ui.separator();
            ui.label(t(loc, "panel.demo_channels"));
            let mut channels_changed = false;
            ui.horizontal(|ui| {
                channels_changed |= ui.checkbox(&mut panel.channel_a_active, "A").changed();
                channels_changed |= ui.checkbox(&mut panel.channel_b_active, "B").changed();
                channels_changed |= ui.checkbox(&mut panel.channel_c_active, "C").changed();
            });
            if channels_changed {
                ensure_channel_weight(panel);
            }
            ui.horizontal(|ui| {
                if ui.button(t(loc, "panel.enable_all")).clicked() {
                    panel.activate_all();
                    ensure_channel_weight(panel);
                }
                if ui.button(t(loc, "panel.disable_all")).clicked() {
                    panel.deactivate_all();
                }
            });
        });
    ui.add_space(4.0);
}

fn section_clip(ui: &mut egui::Ui, viewer: &mut ViewerState, loc: Locale) {
    egui::CollapsingHeader::new(t(loc, "panel.section_clip"))
        .id_salt("copusv_sec_clip")
        .default_open(true)
        .show(ui, |ui| {
            ui.checkbox(&mut viewer.clip_enabled, t(loc, "panel.enable_clip"));
            ui.add_enabled_ui(viewer.clip_enabled, |ui| {
                ui.label(t(loc, "panel.plane"));
                ui.horizontal(|ui| {
                    for axis in [ClipAxis::Xoy, ClipAxis::Yoz, ClipAxis::Zox] {
                        ui.radio_value(&mut viewer.clip_axis, axis, axis.label());
                    }
                });
                ui.add(
                    egui::Slider::new(&mut viewer.clip_offset, 0.0..=1.0)
                        .text(t(loc, "panel.offset")),
                );
                ui.add(
                    egui::Slider::new(&mut viewer.section_plane_opacity, 0.0..=1.0)
                        .text(t(loc, "panel.section_opacity")),
                );
                ui.horizontal(|ui| {
                    ui.checkbox(&mut viewer.clip_flip, t(loc, "panel.flip"));
                    ui.checkbox(&mut viewer.clip_cap, t(loc, "panel.cap"));
                    ui.checkbox(&mut viewer.clip_hatch, t(loc, "panel.hatch"));
                });
                ui.horizontal(|ui| {
                    ui.checkbox(
                        &mut viewer.clip_object_material,
                        t(loc, "panel.cap_object_material"),
                    );
                    ui.checkbox(
                        &mut viewer.clip_contours,
                        t(loc, "panel.section_contours"),
                    );
                });
                ui.add_enabled(
                    viewer.clip_contours,
                    egui::Slider::new(&mut viewer.clip_contour_width, 0.5..=6.0)
                        .text(t(loc, "panel.section_contour_width")),
                );
                let hint = if viewer.section_drag {
                    t(loc, "panel.clip_hint_drag")
                } else if viewer.section_hovered {
                    t(loc, "panel.clip_hint_hover")
                } else {
                    t(loc, "panel.clip_hint_idle")
                };
                ui.label(egui::RichText::new(hint).weak());
            });
        });
    ui.add_space(4.0);
}

fn section_measure(ui: &mut egui::Ui, viewer: &mut ViewerState, loc: Locale) {
    egui::CollapsingHeader::new(t(loc, "panel.measure"))
        .id_salt("copusv_sec_measure")
        .default_open(true)
        .show(ui, |ui| {
            let mut measure_on = viewer.measure;
            if ui
                .checkbox(&mut measure_on, t(loc, "panel.measure_tool"))
                .changed()
            {
                viewer.toggle_measure();
            }
            ui.add_enabled_ui(viewer.measure, |ui| {
                for mode in MEASURE_MODES {
                    if ui
                        .radio(viewer.measure_mode == mode, mode.label(loc))
                        .clicked()
                    {
                        viewer.measure_mode = mode;
                        viewer.measure_points.clear();
                        viewer.status = measure_prompt(mode);
                    }
                }
            });
            if !viewer.measure_points.is_empty() {
                let picked = viewer.measure_points.len().to_string();
                let total = viewer.measure_mode.point_count().to_string();
                ui.label(tf(
                    loc,
                    "measure.picked",
                    &[("n", &picked), ("total", &total)],
                ));
            }
            ui.horizontal(|ui| {
                if ui.button(t(loc, "panel.bbox_measure")).clicked() {
                    viewer.measure = true;
                    viewer.measure_mode = MeasureMode::BoundingBox;
                    viewer.measure_points.clear();
                    viewer.status = measure_prompt(MeasureMode::BoundingBox);
                }
                if ui.button(t(loc, "panel.clear_measurements")).clicked() {
                    viewer.pending.push(ViewerAction::ClearMeasurements);
                }
            });
            if !viewer.measure_points.is_empty()
                && ui.button(t(loc, "panel.cancel_pick")).clicked()
            {
                viewer.measure_points.clear();
                viewer.status = measure_prompt(viewer.measure_mode);
            }
        });
    ui.add_space(4.0);
}

fn section_tree(ui: &mut egui::Ui, viewer: &mut ViewerState, loc: Locale) {
    let count = viewer.tree_entries.len().to_string();
    let title = tf(loc, "panel.model_tree", &[("n", &count)]);
    egui::CollapsingHeader::new(title)
        .id_salt("copusv_sec_tree")
        .default_open(true)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                if ui.button(t(loc, "toolbar.hide")).clicked() {
                    viewer.pending.push(ViewerAction::HideSelection);
                }
                if ui.button(t(loc, "toolbar.isolate")).clicked() {
                    viewer.pending.push(ViewerAction::IsolateSelection);
                }
                if ui.button(t(loc, "toolbar.show_all")).clicked() {
                    viewer.pending.push(ViewerAction::ShowAll);
                }
                if ui.button(t(loc, "panel.clear_sel")).clicked() {
                    viewer.pending.push(ViewerAction::ClearSelection);
                }
            });
            if viewer.tree_entries.is_empty() {
                ui.label(egui::RichText::new(t(loc, "panel.no_parts")).weak());
                return;
            }
            let mut pending = Vec::new();
            egui::ScrollArea::vertical()
                .id_salt("copusv_tree_scroll")
                .max_height(260.0)
                .min_scrolled_height(200.0)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    for entry in &viewer.tree_entries {
                        let selected = viewer.selected == Some(entry.node);
                        ui.horizontal(|ui| {
                            if entry.depth > 0 {
                                ui.add_space(entry.depth.min(6) as f32 * 10.0);
                            }
                            let mut visible = !entry.hidden;
                            if ui
                                .checkbox(&mut visible, "")
                                .on_hover_text(t(loc, "tip.show_hide_part"))
                                .changed()
                            {
                                if visible {
                                    pending.push(ViewerAction::ShowNode(entry.node));
                                } else {
                                    pending.push(ViewerAction::HideNode(entry.node));
                                }
                            }
                            if ui.selectable_label(selected, &entry.label).clicked() {
                                pending.push(ViewerAction::SelectNode(entry.node));
                            }
                        });
                    }
                });
            viewer.pending.append(&mut pending);
        });
    ui.add_space(4.0);
}

fn section_properties(ui: &mut egui::Ui, viewer: &ViewerState, loc: Locale) {
    egui::CollapsingHeader::new(t(loc, "panel.selection_props"))
        .id_salt("copusv_sec_properties")
        .default_open(true)
        .show(ui, |ui| {
            ui.label(&viewer.selection_info);
            if viewer.selection_stats.is_empty() {
                ui.label(egui::RichText::new(t(loc, "panel.select_hint")).weak());
            } else {
                for line in &viewer.selection_stats {
                    ui.label(line);
                }
            }
        });
}

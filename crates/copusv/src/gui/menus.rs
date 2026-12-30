//! Top menu bar and toolbar for the CoPuSV viewer.

use rc3d_editor::ui::theme::ThemePalette;
use rc3d_engine_api::StandardView;
use rc3d_render::{GridKind, GridPlane};

use crate::gui::icons::{self, Icon};
use crate::gui::{GuiFlags, GuiShared};
use crate::i18n::{standard_view_label, t, tf, Locale};
use crate::viewer::{
    ClipAxis, DisplayPreset, MeasureMode, ProjectionMode, ViewerAction,
};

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

const STANDARD_VIEWS: [StandardView; 7] = [
    StandardView::Front,
    StandardView::Back,
    StandardView::Top,
    StandardView::Bottom,
    StandardView::Left,
    StandardView::Right,
    StandardView::Iso,
];

pub(super) fn menu_bar(ui: &mut egui::Ui, shared: &GuiShared, flags: &mut GuiFlags) {
    let mut viewer = shared.viewer.lock().expect("viewer state lock");
    let mut panel = shared.panel.lock().expect("panel state lock");
    let loc = viewer.locale;
    egui::MenuBar::new().ui(ui, |ui| {
        file_menu(ui, &mut viewer, flags, loc);
        view_menu(ui, &mut viewer, flags, loc);
        display_menu(ui, &mut viewer, &mut panel, loc);
        clip_menu(ui, &mut viewer, loc);
        measure_menu(ui, &mut viewer, loc);
        selection_menu(ui, &mut viewer, loc);
        help_menu(ui, flags, loc);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            language_combo(ui, &mut viewer);
        });
    });
}

fn language_combo(ui: &mut egui::Ui, viewer: &mut crate::viewer::ViewerState) {
    let loc = viewer.locale;
    egui::ComboBox::from_id_salt("copusv_menu_language")
        .selected_text(t(loc, "language.native"))
        .width(86.0)
        .show_ui(ui, |ui| {
            for option in Locale::ALL {
                ui.selectable_value(
                    &mut viewer.locale,
                    option,
                    t(option, "language.native"),
                );
            }
        })
        .response
        .on_hover_text(t(loc, "tooltip.language"));
}

fn file_menu(
    ui: &mut egui::Ui,
    viewer: &mut crate::viewer::ViewerState,
    flags: &mut GuiFlags,
    loc: Locale,
) {
    ui.menu_button(t(loc, "menu.file"), |ui| {
        if ui
            .add(egui::Button::new(t(loc, "file.open")).shortcut_text("Ctrl+O"))
            .clicked()
        {
            viewer.open_file_requested = true;
            ui.close();
        }
        if ui
            .add(egui::Button::new(t(loc, "file.reload")).shortcut_text("R"))
            .clicked()
        {
            viewer.reload_requested = true;
            ui.close();
        }
        ui.separator();
        if ui
            .add(egui::Button::new(t(loc, "file.save_view")).shortcut_text("F12"))
            .clicked()
        {
            viewer.pending.push(ViewerAction::SaveImage);
            ui.close();
        }
        ui.separator();
        if ui.button(t(loc, "file.exit")).clicked() {
            flags.exit_requested = true;
            ui.close();
        }
    });
}

fn view_menu(
    ui: &mut egui::Ui,
    viewer: &mut crate::viewer::ViewerState,
    flags: &mut GuiFlags,
    loc: Locale,
) {
    ui.menu_button(t(loc, "menu.view"), |ui| {
        if ui
            .add(egui::Button::new(t(loc, "view.fit_all")).shortcut_text("F"))
            .clicked()
        {
            viewer.pending.push(ViewerAction::FitAll);
            ui.close();
        }
        ui.menu_button(t(loc, "view.standard_views"), |ui| {
            for view in STANDARD_VIEWS {
                if ui.button(standard_view_label(loc, view)).clicked() {
                    viewer.pending.push(ViewerAction::StandardView(view));
                    ui.close();
                }
            }
        });
        ui.separator();
        if ui
            .add(
                egui::Button::new(t(loc, "view.turn_ccw"))
                    .shortcut_text("Q"),
            )
            .clicked()
        {
            viewer
                .pending
                .push(ViewerAction::Turn(-std::f32::consts::FRAC_PI_2));
            ui.close();
        }
        if ui
            .add(egui::Button::new(t(loc, "view.turn_cw")).shortcut_text("E"))
            .clicked()
        {
            viewer
                .pending
                .push(ViewerAction::Turn(std::f32::consts::FRAC_PI_2));
            ui.close();
        }
        if ui
            .add(egui::Button::new(t(loc, "view.zoom_in")).shortcut_text("+"))
            .clicked()
        {
            viewer.pending.push(ViewerAction::Zoom(1.0));
            ui.close();
        }
        if ui
            .add(egui::Button::new(t(loc, "view.zoom_out")).shortcut_text("-"))
            .clicked()
        {
            viewer.pending.push(ViewerAction::Zoom(-1.0));
            ui.close();
        }
        ui.separator();
        if ui
            .add(
                egui::Button::new(t(loc, "view.toggle_panel"))
                    .selected(viewer.panel_open)
                    .shortcut_text("`"),
            )
            .clicked()
        {
            viewer.panel_open = !viewer.panel_open;
            ui.close();
        }
        ui.checkbox(&mut flags.show_help, t(loc, "view.show_help"));
        ui.menu_button(t(loc, "view.language"), |ui| {
            for option in Locale::ALL {
                let label = t(option, "language.native");
                if ui
                    .radio_value(&mut viewer.locale, option, label)
                    .clicked()
                {
                    ui.close();
                }
            }
        });
    });
}

fn display_menu(
    ui: &mut egui::Ui,
    viewer: &mut crate::viewer::ViewerState,
    panel: &mut rc3d_editor::RenderFeaturePanelState,
    loc: Locale,
) {
    ui.menu_button(t(loc, "menu.display"), |ui| {
        ui.menu_button(t(loc, "display.mode"), |ui| {
            for mode in DISPLAY_MODES {
                let selected = viewer.display == mode;
                let row = if mode == DISPLAY_MODES[0] {
                    egui::Button::new(mode.label(loc))
                        .selected(selected)
                        .shortcut_text("D")
                } else {
                    egui::Button::new(mode.label(loc)).selected(selected)
                };
                if ui.add(row).clicked() {
                    viewer.display = mode;
                    ui.close();
                }
            }
        });
        ui.menu_button(t(loc, "display.projection"), |ui| {
            let ortho_selected = viewer.projection == ProjectionMode::Orthographic;
            if ui
                .add(
                    egui::Button::new(t(loc, "display.ortho"))
                        .selected(ortho_selected)
                        .shortcut_text("P"),
                )
                .clicked()
            {
                viewer.projection = ProjectionMode::Orthographic;
                ui.close();
            }
            if ui
                .add(
                    egui::Button::new(t(loc, "display.persp"))
                        .selected(!ortho_selected),
                )
                .clicked()
            {
                viewer.projection = ProjectionMode::Perspective;
                ui.close();
            }
        });
        ui.separator();
        ui.checkbox(&mut viewer.nav_cube, t(loc, "display.nav_cube"));
        ui.checkbox(&mut viewer.ref_planes, t(loc, "display.ref_planes"));
        ui.add_enabled_ui(viewer.ref_planes, |ui| {
            ui.horizontal(|ui| {
                ui.checkbox(&mut viewer.ref_plane_xy, t(loc, "panel.ref_plane_xy"));
                ui.checkbox(&mut viewer.ref_plane_xz, t(loc, "panel.ref_plane_xz"));
                ui.checkbox(&mut viewer.ref_plane_yz, t(loc, "panel.ref_plane_yz"));
            });
        });
        ui.checkbox(&mut viewer.grid, t(loc, "display.show_grid"));
        ui.menu_button(t(loc, "display.grid_kind"), |ui| {
            if ui
                .radio_value(
                    &mut viewer.grid_kind,
                    GridKind::Rectangular,
                    t(loc, "display.grid_rect"),
                )
                .clicked()
            {
                ui.close();
            }
            if ui
                .radio_value(
                    &mut viewer.grid_kind,
                    GridKind::Circular,
                    t(loc, "display.grid_circular"),
                )
                .clicked()
            {
                ui.close();
            }
        });
        ui.menu_button(t(loc, "display.grid_plane"), |ui| {
            for plane in [GridPlane::Xz, GridPlane::Xy, GridPlane::Yz] {
                if ui
                    .radio_value(&mut viewer.grid_plane, plane, plane.label())
                    .clicked()
                {
                    ui.close();
                }
            }
        });
        ui.menu_button(t(loc, "panel.bg"), |ui| {
            for bg in [
                crate::viewer::ViewportBg::Light,
                crate::viewer::ViewportBg::Dark,
                crate::viewer::ViewportBg::Mayo,
            ] {
                if ui
                    .radio_value(&mut viewer.bg, bg, bg.label(loc))
                    .clicked()
                {
                    ui.close();
                }
            }
        });
        ui.checkbox(&mut viewer.shadows, t(loc, "display.shadows"));
        ui.checkbox(
            &mut viewer.origin_trihedron,
            t(loc, "display.origin_trihedron"),
        );
        ui.separator();
        ui.label(t(loc, "display.scene_overlays"));
        ui.checkbox(&mut panel.show_model, t(loc, "display.show_model"));
        ui.checkbox(&mut panel.show_debug_overlay, t(loc, "display.show_debug"));
        ui.checkbox(&mut panel.show_brep_edges, t(loc, "display.show_brep"));
    });
}

fn clip_menu(ui: &mut egui::Ui, viewer: &mut crate::viewer::ViewerState, loc: Locale) {
    ui.menu_button(t(loc, "menu.section"), |ui| {
        ui.checkbox(&mut viewer.clip_enabled, t(loc, "section.clip"));
        ui.separator();
        ui.label(t(loc, "section.plane"));
        for axis in [ClipAxis::Xoy, ClipAxis::Yoz, ClipAxis::Zox] {
            ui.radio_value(&mut viewer.clip_axis, axis, axis.label());
        }
        ui.add(egui::Slider::new(&mut viewer.clip_offset, 0.0..=1.0).text(t(loc, "section.offset")));
        ui.add(
            egui::Slider::new(&mut viewer.section_plane_opacity, 0.0..=1.0)
                .text(t(loc, "section.opacity")),
        );
        ui.horizontal(|ui| {
            ui.checkbox(&mut viewer.clip_flip, t(loc, "section.flip"));
            ui.checkbox(&mut viewer.clip_cap, t(loc, "section.cap"));
            ui.checkbox(&mut viewer.clip_hatch, t(loc, "section.hatch"));
        });
        ui.horizontal(|ui| {
            ui.checkbox(
                &mut viewer.clip_object_material,
                t(loc, "section.cap_object_material"),
            );
            ui.checkbox(
                &mut viewer.clip_contours,
                t(loc, "section.contours"),
            );
        });
        ui.add_enabled(
            viewer.clip_contours,
            egui::Slider::new(&mut viewer.clip_contour_width, 0.5..=6.0)
                .text(t(loc, "section.contour_width")),
        );
        ui.separator();
        if ui.button(t(loc, "view.fit_all")).clicked() {
            viewer.pending.push(ViewerAction::FitAll);
            ui.close();
        }
    });
}

fn measure_menu(ui: &mut egui::Ui, viewer: &mut crate::viewer::ViewerState, loc: Locale) {
    ui.menu_button(t(loc, "menu.measure"), |ui| {
        let mut enabled = viewer.measure;
        if ui
            .checkbox(&mut enabled, t(loc, "measure.tool"))
            .changed()
        {
            viewer.toggle_measure();
        }
        ui.separator();
        for mode in MEASURE_MODES {
            if ui
                .radio(viewer.measure_mode == mode, mode.label(loc))
                .clicked()
            {
                viewer.measure_mode = mode;
                viewer.measure_points.clear();
                viewer.status = crate::viewer_scene::measure_prompt(mode);
            }
        }
        if !viewer.measure_points.is_empty() {
            let picked = viewer.measure_points.len().to_string();
            let total = viewer.measure_mode.point_count().to_string();
            ui.label(tf(
                loc,
                "measure.picked",
                &[("n", &picked), ("total", &total)],
            ));
            if ui.button(t(loc, "measure.cancel_pick")).clicked() {
                viewer.measure_points.clear();
                viewer.status = crate::viewer_scene::measure_prompt(viewer.measure_mode);
                ui.close();
            }
        }
        ui.separator();
        if ui.button(t(loc, "measure.bbox_button")).clicked() {
            viewer.measure = true;
            viewer.measure_mode = MeasureMode::BoundingBox;
            viewer.measure_points.clear();
            viewer.status = crate::viewer_scene::measure_prompt(MeasureMode::BoundingBox);
            ui.close();
        }
        if ui.button(t(loc, "measure.clear")).clicked() {
            viewer.pending.push(ViewerAction::ClearMeasurements);
            ui.close();
        }
    });
}

fn selection_menu(ui: &mut egui::Ui, viewer: &mut crate::viewer::ViewerState, loc: Locale) {
    ui.menu_button(t(loc, "menu.selection"), |ui| {
        if ui
            .add(egui::Button::new(t(loc, "selection.hide")).shortcut_text("H"))
            .clicked()
        {
            viewer.pending.push(ViewerAction::HideSelection);
            ui.close();
        }
        if ui
            .add(egui::Button::new(t(loc, "selection.isolate")).shortcut_text("I"))
            .clicked()
        {
            viewer.pending.push(ViewerAction::IsolateSelection);
            ui.close();
        }
        if ui
            .add(egui::Button::new(t(loc, "selection.show_all")).shortcut_text("U"))
            .clicked()
        {
            viewer.pending.push(ViewerAction::ShowAll);
            ui.close();
        }
        ui.separator();
        if ui
            .add(egui::Button::new(t(loc, "selection.clear")).shortcut_text("Esc"))
            .clicked()
        {
            viewer.pending.push(ViewerAction::ClearSelection);
            ui.close();
        }
    });
}

fn help_menu(ui: &mut egui::Ui, flags: &mut GuiFlags, loc: Locale) {
    ui.menu_button(t(loc, "menu.help"), |ui| {
        ui.checkbox(&mut flags.show_help, t(loc, "view.show_help"));
    });
}

pub(super) fn toolbar(ui: &mut egui::Ui, shared: &GuiShared) {
    let mut viewer = shared.viewer.lock().expect("viewer state lock");
    let loc = viewer.locale;
    let pal = if ui.visuals().dark_mode {
        ThemePalette::dark()
    } else {
        ThemePalette::light()
    };
    ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
    ui.horizontal_wrapped(|ui| {
        if icons::icon_button(ui, Icon::Open, t(loc, "tip.open"), false, &pal).clicked() {
            viewer.open_file_requested = true;
        }
        ui.separator();
        if icons::icon_button(ui, Icon::Fit, t(loc, "tip.fit"), false, &pal).clicked() {
            viewer.pending.push(ViewerAction::FitAll);
        }
        if icons::icon_button(ui, Icon::ZoomOut, t(loc, "tip.zoom_out"), false, &pal).clicked() {
            viewer.pending.push(ViewerAction::Zoom(-1.0));
        }
        if icons::icon_button(ui, Icon::ZoomIn, t(loc, "tip.zoom_in"), false, &pal).clicked() {
            viewer.pending.push(ViewerAction::Zoom(1.0));
        }
        if icons::icon_button(ui, Icon::TurnLeft, t(loc, "tip.turn_l"), false, &pal).clicked() {
            viewer
                .pending
                .push(ViewerAction::Turn(-std::f32::consts::FRAC_PI_2));
        }
        if icons::icon_button(ui, Icon::TurnRight, t(loc, "tip.turn_r"), false, &pal).clicked() {
            viewer
                .pending
                .push(ViewerAction::Turn(std::f32::consts::FRAC_PI_2));
        }
        icons::icon_menu(
            ui,
            "copusv_toolbar_view",
            Icon::View,
            t(loc, "tip.view"),
            &pal,
            |ui| {
                for view in STANDARD_VIEWS {
                    if ui.button(standard_view_label(loc, view)).clicked() {
                        viewer.pending.push(ViewerAction::StandardView(view));
                        ui.close();
                    }
                }
            },
        );
        ui.separator();
        let display_icon = match viewer.display {
            DisplayPreset::ShadedWithEdges => Icon::ShadedWithEdges,
            DisplayPreset::Shaded => Icon::Shaded,
            DisplayPreset::HiddenLine => Icon::HiddenLine,
            DisplayPreset::Wireframe => Icon::Wireframe,
        };
        icons::icon_menu(
            ui,
            "copusv_toolbar_display",
            display_icon,
            t(loc, "tip.display"),
            &pal,
            |ui| {
                for mode in DISPLAY_MODES {
                    if ui
                        .radio(viewer.display == mode, mode.label(loc))
                        .clicked()
                    {
                        viewer.display = mode;
                        ui.close();
                    }
                }
            },
        );
        if icons::icon_button(
            ui,
            Icon::Ortho,
            t(loc, "tip.ortho"),
            viewer.projection == ProjectionMode::Orthographic,
            &pal,
        )
        .clicked()
        {
            viewer.projection = ProjectionMode::Orthographic;
        }
        if icons::icon_button(
            ui,
            Icon::Persp,
            t(loc, "tip.persp"),
            viewer.projection == ProjectionMode::Perspective,
            &pal,
        )
        .clicked()
        {
            viewer.projection = ProjectionMode::Perspective;
        }
        if icons::icon_button(ui, Icon::Grid, t(loc, "tip.grid"), viewer.grid, &pal).clicked() {
            viewer.grid = !viewer.grid;
        }
        if icons::icon_button(
            ui,
            Icon::Clip,
            t(loc, "tip.clip"),
            viewer.clip_enabled,
            &pal,
        )
        .clicked()
        {
            viewer.clip_enabled = !viewer.clip_enabled;
        }
        let measure_tip = tf(
            loc,
            "toolbar.measure",
            &[("mode", viewer.measure_mode.label(loc))],
        );
        if icons::icon_button(ui, Icon::Measure, &measure_tip, viewer.measure, &pal).clicked() {
            viewer.toggle_measure();
        }
    });
}

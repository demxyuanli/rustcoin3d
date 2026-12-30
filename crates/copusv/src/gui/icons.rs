//! Fluent icon glyphs and icon-only toolbar controls for CoPuSV.

use rc3d_editor::ui::theme::{paint_icon_glyph, ThemePalette};

pub(super) const TOOL_BTN: f32 = 28.0;
const TOOL_GLYPH: f32 = 16.0;

#[derive(Clone, Copy, Debug)]
pub(super) enum Icon {
    Open,
    Fit,
    ZoomIn,
    ZoomOut,
    TurnLeft,
    TurnRight,
    View,
    ShadedWithEdges,
    Shaded,
    HiddenLine,
    Wireframe,
    Ortho,
    Persp,
    Grid,
    Clip,
    Measure,
    ChevronUp,
    ChevronDown,
}

impl Icon {
    fn codepoint(self) -> u32 {
        match self {
            Icon::Open => 0xE8E5,
            Icon::Fit => 0xE9A6,
            Icon::ZoomIn => 0xE8A3,
            Icon::ZoomOut => 0xE71F,
            Icon::TurnLeft => 0xE7A7,
            Icon::TurnRight => 0xE7A6,
            Icon::ShadedWithEdges => 0xE80F,
            Icon::Shaded => 0xE793,
            Icon::HiddenLine => 0xE70F,
            Icon::Wireframe => 0xE8B3,
            Icon::Grid => 0xF0E3,
            Icon::Clip => 0xE7A8,
            Icon::Measure => 0xE8EF,
            // Custom-painted below.
            Icon::View
            | Icon::Ortho
            | Icon::Persp
            | Icon::ChevronUp
            | Icon::ChevronDown => 0,
        }
    }
}

pub(super) fn icon_button(
    ui: &mut egui::Ui,
    icon: Icon,
    tip: &str,
    selected: bool,
    pal: &ThemePalette,
) -> egui::Response {
    let (rect, mut resp) =
        ui.allocate_exact_size(egui::vec2(TOOL_BTN, TOOL_BTN), egui::Sense::click());
    let down = resp.is_pointer_button_down_on();
    let focused = resp.has_focus();
    let fill = if selected {
        pal.accent_fill
    } else if down {
        if pal.dark {
            egui::Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 0x1A)
        } else {
            egui::Color32::from_rgba_unmultiplied(0x00, 0x00, 0x00, 0x1A)
        }
    } else if resp.hovered() || focused {
        pal.hover
    } else {
        egui::Color32::TRANSPARENT
    };
    ui.painter()
        .rect_filled(rect, egui::CornerRadius::same(5), fill);
    if focused && !selected {
        ui.painter().rect_stroke(
            rect.shrink(0.5_f32),
            egui::CornerRadius::same(5),
            egui::Stroke::new(1.5_f32, pal.accent),
            egui::StrokeKind::Inside,
        );
    } else if selected {
        ui.painter().rect_stroke(
            rect.shrink(0.5_f32),
            egui::CornerRadius::same(5),
            egui::Stroke::new(1.0_f32, pal.accent),
            egui::StrokeKind::Inside,
        );
    }
    let color = if selected || resp.hovered() || focused {
        pal.text
    } else {
        pal.text_secondary
    };
    paint_icon(ui.painter(), rect, icon, color);
    if !tip.is_empty() {
        resp = resp.on_hover_text(tip);
    }
    resp
}

pub(super) fn icon_menu(
    ui: &mut egui::Ui,
    id_salt: &str,
    icon: Icon,
    tip: &str,
    pal: &ThemePalette,
    add_contents: impl FnOnce(&mut egui::Ui),
) {
    let popup_id = ui.make_persistent_id(id_salt);
    let open = egui::Popup::is_id_open(ui.ctx(), popup_id);
    let resp = icon_button(ui, icon, tip, open, pal);
    egui::Popup::menu(&resp)
        .id(popup_id)
        .close_behavior(egui::PopupCloseBehavior::CloseOnClick)
        .show(add_contents);
}

pub(super) fn paint_icon(
    painter: &egui::Painter,
    rect: egui::Rect,
    icon: Icon,
    color: egui::Color32,
) {
    match icon {
        Icon::View => paint_view_cube(painter, rect, color),
        Icon::Ortho => paint_ortho_cube(painter, rect, color),
        Icon::Persp => paint_persp_frustum(painter, rect, color),
        Icon::ChevronUp => paint_chevron(painter, rect, true, color),
        Icon::ChevronDown => paint_chevron(painter, rect, false, color),
        _ => paint_icon_glyph(painter, rect, icon.codepoint(), TOOL_GLYPH, color),
    }
}

fn paint_chevron(painter: &egui::Painter, rect: egui::Rect, up: bool, color: egui::Color32) {
    let c = rect.center();
    let p = |x: f32, y: f32| egui::pos2(c.x + x, c.y + y);
    let stroke = egui::Stroke::new(1.6_f32, color);
    let pts = if up {
        vec![p(-5.0, 2.5), p(0.0, -2.5), p(5.0, 2.5)]
    } else {
        vec![p(-5.0, -2.5), p(0.0, 2.5), p(5.0, -2.5)]
    };
    painter.add(egui::Shape::line(pts, stroke));
}

fn paint_view_cube(painter: &egui::Painter, rect: egui::Rect, color: egui::Color32) {
    let c = rect.center();
    let p = |x: f32, y: f32| egui::pos2(c.x + x, c.y + y);
    let stroke = egui::Stroke::new(1.4_f32, color);
    let hull = vec![
        p(0.0, -8.0),
        p(7.0, -4.0),
        p(7.0, 4.0),
        p(0.0, 8.0),
        p(-7.0, 4.0),
        p(-7.0, -4.0),
    ];
    painter.add(egui::Shape::closed_line(hull, stroke));
    painter.line_segment([p(0.0, 0.0), p(-7.0, -4.0)], stroke);
    painter.line_segment([p(0.0, 0.0), p(7.0, -4.0)], stroke);
    painter.line_segment([p(0.0, 0.0), p(0.0, 8.0)], stroke);
}

fn paint_ortho_cube(painter: &egui::Painter, rect: egui::Rect, color: egui::Color32) {
    let c = rect.center();
    let p = |x: f32, y: f32| egui::pos2(c.x + x, c.y + y);
    let stroke = egui::Stroke::new(1.3_f32, color);
    let front = [p(-7.5, 0.5), p(1.5, 0.5), p(1.5, 9.0), p(-7.5, 9.0)];
    let back = [p(-3.0, -8.5), p(6.0, -8.5), p(6.0, 0.0), p(-3.0, 0.0)];
    painter.add(egui::Shape::closed_line(front.to_vec(), stroke));
    painter.line_segment([front[0], back[0]], stroke);
    painter.line_segment([front[1], back[1]], stroke);
    painter.line_segment([front[2], back[2]], stroke);
    painter.line_segment([front[3], back[3]], stroke);
    painter.add(egui::Shape::closed_line(back.to_vec(), stroke));
}

fn paint_persp_frustum(painter: &egui::Painter, rect: egui::Rect, color: egui::Color32) {
    let c = rect.center();
    let p = |x: f32, y: f32| egui::pos2(c.x + x, c.y + y);
    let stroke = egui::Stroke::new(1.3_f32, color);
    let quad = vec![p(-8.0, -4.5), p(8.0, -8.5), p(8.0, 8.5), p(-8.0, 4.5)];
    painter.add(egui::Shape::closed_line(quad, stroke));
    painter.line_segment([p(-8.0, 0.0), p(8.0, 0.0)], stroke);
}


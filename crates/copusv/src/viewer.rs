//! Mayo-style viewer controls for `import_viewer`.
//!
//! Holds the shared display / projection / grid / clip-plane / measurement
//! state driven by the embedded panel, pointer and keyboard shortcuts, and
//! applies it to the engine each frame.

use rc3d_core::aabb::Aabb;
use rc3d_core::math::Vec3;
use rc3d_core::DisplayMode;
use rc3d_core::NodeId;
use rc3d_render::{GridKind, GridPlane};

use crate::i18n::{t, tf, Locale};
use crate::viewer_camera::CameraFrame;
use crate::viewer_scene::{measure_prompt, TreeEntry};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DisplayPreset {
    ShadedWithEdges,
    Shaded,
    HiddenLine,
    Wireframe,
}

impl DisplayPreset {
    pub(crate) fn label(self, loc: Locale) -> &'static str {
        match self {
            Self::ShadedWithEdges => t(loc, "display.mode.shaded_edges"),
            Self::Shaded => t(loc, "display.mode.shaded"),
            Self::HiddenLine => t(loc, "display.mode.hidden_line"),
            Self::Wireframe => t(loc, "display.mode.wireframe"),
        }
    }

    pub(crate) fn mode(self) -> DisplayMode {
        match self {
            Self::ShadedWithEdges => DisplayMode::ShadedWithEdges,
            Self::Shaded => DisplayMode::Shaded,
            Self::HiddenLine => DisplayMode::HiddenLine,
            Self::Wireframe => DisplayMode::Wireframe,
        }
    }

    pub(crate) fn next(self) -> Self {
        match self {
            Self::ShadedWithEdges => Self::Shaded,
            Self::Shaded => Self::HiddenLine,
            Self::HiddenLine => Self::Wireframe,
            Self::Wireframe => Self::ShadedWithEdges,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MeasureMode {
    Distance,
    Angle,
    Radius,
    Diameter,
    BoundingBox,
}

impl MeasureMode {
    pub(crate) fn label(self, loc: Locale) -> &'static str {
        match self {
            Self::Distance => t(loc, "measure.distance"),
            Self::Angle => t(loc, "measure.angle"),
            Self::Radius => t(loc, "measure.radius"),
            Self::Diameter => t(loc, "measure.diameter"),
            Self::BoundingBox => t(loc, "measure.bbox"),
        }
    }

    pub(crate) fn next(self) -> Self {
        match self {
            Self::Distance => Self::Angle,
            Self::Angle => Self::Radius,
            Self::Radius => Self::Diameter,
            Self::Diameter => Self::BoundingBox,
            Self::BoundingBox => Self::Distance,
        }
    }

    pub(crate) fn prev(self) -> Self {
        match self {
            Self::Distance => Self::BoundingBox,
            Self::Angle => Self::Distance,
            Self::Radius => Self::Angle,
            Self::Diameter => Self::Radius,
            Self::BoundingBox => Self::Diameter,
        }
    }

    pub(crate) fn point_count(self) -> usize {
        match self {
            Self::Distance | Self::Radius | Self::Diameter => 2,
            Self::Angle => 3,
            Self::BoundingBox => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ViewportBg {
    Light,
    Dark,
    Mayo,
}

impl ViewportBg {
    pub(crate) fn label(self, loc: Locale) -> &'static str {
        match self {
            Self::Light => t(loc, "panel.bg_light"),
            Self::Dark => t(loc, "panel.bg_dark"),
            Self::Mayo => t(loc, "panel.bg_mayo"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProjectionMode {
    Orthographic,
    Perspective,
}

impl ProjectionMode {
    pub(crate) fn toggled(self) -> Self {
        match self {
            Self::Orthographic => Self::Perspective,
            Self::Perspective => Self::Orthographic,
        }
    }
}

/// Mayo clip-plane presets: plane parallel to XOY / YOZ / ZOX.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ClipAxis {
    Xoy,
    Yoz,
    Zox,
}

impl ClipAxis {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Xoy => "XOY",
            Self::Yoz => "YOZ",
            Self::Zox => "ZOX",
        }
    }

    pub(crate) fn normal(self) -> Vec3 {
        match self {
            Self::Xoy => Vec3::Z,
            Self::Yoz => Vec3::X,
            Self::Zox => Vec3::Y,
        }
    }

    pub(crate) fn extent(self, bounds: &Aabb) -> (f32, f32) {
        match self {
            Self::Xoy => (bounds.min.z, bounds.max.z),
            Self::Yoz => (bounds.min.x, bounds.max.x),
            Self::Zox => (bounds.min.y, bounds.max.y),
        }
    }

    pub(crate) fn next(self) -> Self {
        match self {
            Self::Xoy => Self::Yoz,
            Self::Yoz => Self::Zox,
            Self::Zox => Self::Xoy,
        }
    }
}

/// Give the first enabled animation channel a full mix weight when all
/// weights are zero so toggling a channel produces visible motion.
pub(crate) fn ensure_channel_weight(panel: &mut rc3d_editor::RenderFeaturePanelState) {
    let sum = panel.channel_a_weight + panel.channel_b_weight + panel.channel_c_weight;
    if sum > 1.0e-6 {
        return;
    }
    let active_count = [
        panel.channel_a_active,
        panel.channel_b_active,
        panel.channel_c_active,
    ]
    .iter()
    .filter(|active| **active)
    .count()
    .max(1) as f32;
    if panel.channel_a_active {
        panel.channel_a_weight = 1.0 / active_count;
    }
    if panel.channel_b_active {
        panel.channel_b_weight = 1.0 / active_count;
    }
    if panel.channel_c_active {
        panel.channel_c_weight = 1.0 / active_count;
    }
}

pub(crate) enum ViewerAction {
    FitAll,
    StandardView(rc3d_engine_api::StandardView),
    SetViewFromDirection(Vec3),
    Orbit {
        yaw: f32,
        pitch: f32,
    },
    Zoom(f32),
    Turn(f32),
    HideSelection,
    ShowAll,
    IsolateSelection,
    ClearSelection,
    SaveImage,
    HideNode(NodeId),
    ShowNode(NodeId),
    SelectNode(NodeId),
    ClearMeasurements,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) enum StatusMsg {
    #[default]
    Empty,
    FitNoBounds,
    FitAll,
    View(String),
    ZoomIn,
    ZoomOut,
    TurnCcw,
    TurnCw,
    HideNone,
    HiddenSelection,
    ShowAll,
    IsolateNone,
    IsolatedSelection,
    SelectionCleared,
    SavedView(String),
    SaveFailed,
    HiddenNode(String),
    ShownNode(String),
    SelectedNode(String),
    ClearedMeasurements(usize),
    MeasureOff,
    DropOpen(String),
    DropCancelled,
    Loading(String),
    MeasureBboxNoBounds,
    MeasurePick { mode: MeasureMode, point: usize },
    MeasureBboxPrompt,
    MeasureDistance(String),
    MeasureAngle(String),
    MeasureRadius { r: String, d: String },
    MeasureDiameter { d: String, r: String },
    MeasuredBbox(String),
}

impl StatusMsg {
    pub(crate) fn text(&self, loc: Locale) -> String {
        match self {
            Self::Empty => t(loc, "status.ready").to_string(),
            Self::FitNoBounds => t(loc, "status.fit_no_bounds").to_string(),
            Self::FitAll => t(loc, "status.fit_all").to_string(),
            Self::View(view) => tf(loc, "status.view", &[("view", view)]),
            Self::ZoomIn => t(loc, "status.zoom_in").to_string(),
            Self::ZoomOut => t(loc, "status.zoom_out").to_string(),
            Self::TurnCcw => t(loc, "status.turn_ccw").to_string(),
            Self::TurnCw => t(loc, "status.turn_cw").to_string(),
            Self::HideNone => t(loc, "status.hide_none").to_string(),
            Self::HiddenSelection => t(loc, "status.hidden_selection").to_string(),
            Self::ShowAll => t(loc, "status.show_all").to_string(),
            Self::IsolateNone => t(loc, "status.isolate_none").to_string(),
            Self::IsolatedSelection => t(loc, "status.isolated_selection").to_string(),
            Self::SelectionCleared => t(loc, "status.selection_cleared").to_string(),
            Self::SavedView(path) => tf(loc, "status.saved_view", &[("path", path)]),
            Self::SaveFailed => t(loc, "status.save_failed").to_string(),
            Self::HiddenNode(label) => tf(loc, "status.hidden_node", &[("label", label)]),
            Self::ShownNode(label) => tf(loc, "status.shown_node", &[("label", label)]),
            Self::SelectedNode(label) => tf(loc, "status.selected_node", &[("label", label)]),
            Self::ClearedMeasurements(n) => {
                let value = n.to_string();
                tf(loc, "status.cleared_measurements", &[("n", &value)])
            }
            Self::MeasureOff => t(loc, "status.measure_off").to_string(),
            Self::DropOpen(name) => tf(loc, "status.drop_open", &[("name", name)]),
            Self::DropCancelled => t(loc, "status.drop_cancelled").to_string(),
            Self::Loading(name) => tf(loc, "status.loading", &[("name", name)]),
            Self::MeasureBboxNoBounds => t(loc, "status.measure_bbox_no_bounds").to_string(),
            Self::MeasurePick { mode, point } => {
                let value = point.to_string();
                tf(
                    loc,
                    "status.measure_pick",
                    &[("mode", mode.label(loc)), ("n", &value)],
                )
            }
            Self::MeasureBboxPrompt => t(loc, "status.measure_bbox_prompt").to_string(),
            Self::MeasureDistance(value) => {
                tf(loc, "status.measure_distance", &[("value", value)])
            }
            Self::MeasureAngle(value) => tf(loc, "status.measure_angle", &[("value", value)]),
            Self::MeasureRadius { r, d } => {
                tf(loc, "status.measure_radius", &[("r", r), ("d", d)])
            }
            Self::MeasureDiameter { d, r } => {
                tf(loc, "status.measure_diameter", &[("d", d), ("r", r)])
            }
            Self::MeasuredBbox(dims) => {
                if dims.is_empty() {
                    t(loc, "status.measured_bbox").to_string()
                } else {
                    tf(loc, "status.measured_bbox_val", &[("value", dims)])
                }
            }
        }
    }
}

pub(crate) struct ViewerState {
    pub locale: Locale,
    pub display: DisplayPreset,
    pub projection: ProjectionMode,
    pub grid: bool,
    pub grid_plane: GridPlane,
    pub grid_kind: GridKind,
    pub nav_cube: bool,
    pub bg: ViewportBg,
    pub ref_planes: bool,
    pub ref_plane_xy: bool,
    pub ref_plane_xz: bool,
    pub ref_plane_yz: bool,
    pub nav_cube_hover_slot: Option<u32>,
    pub nav_cube_rect_px: Option<[u32; 4]>,
    pub pixels_per_point: f32,
    pub panel_open: bool,
    pub origin_trihedron: bool,
    pub shadows: bool,
    pub clip_enabled: bool,
    pub clip_axis: ClipAxis,
    pub clip_offset: f32,
    pub clip_flip: bool,
    pub clip_cap: bool,
    pub clip_hatch: bool,
    pub clip_object_material: bool,
    pub clip_contours: bool,
    pub clip_contour_width: f32,
    pub section_plane_opacity: f32,
    pub measure: bool,
    pub measure_mode: MeasureMode,
    pub measure_points: Vec<Vec3>,
    pub status: StatusMsg,
    pub scene_stats: String,
    pub selection_info: String,
    pub selection_stats: Vec<String>,
    pub selected: Option<NodeId>,
    pub tree_entries: Vec<TreeEntry>,
    pub section_hovered: bool,
    pub section_drag: bool,
    pub auto_measure_bbox: bool,
    pub open_file_requested: bool,
    pub reload_requested: bool,
    pub cam_frame: Option<CameraFrame>,
    pub scene_bounds: Option<Aabb>,
    pub pick_rect: (f32, f32, f32, f32),
    pub pending: Vec<ViewerAction>,
}

impl Default for ViewerState {
    fn default() -> Self {
        Self {
            locale: Locale::En,
            display: DisplayPreset::ShadedWithEdges,
            projection: ProjectionMode::Orthographic,
            grid: false,
            grid_plane: GridPlane::Xz,
            grid_kind: GridKind::Rectangular,
            nav_cube: true,
            bg: ViewportBg::Light,
            ref_planes: false,
            ref_plane_xy: true,
            ref_plane_xz: true,
            ref_plane_yz: true,
            nav_cube_hover_slot: None,
            nav_cube_rect_px: None,
            pixels_per_point: 1.0,
            panel_open: false,
            origin_trihedron: false,
            shadows: true,
            clip_enabled: false,
            clip_axis: ClipAxis::Xoy,
            clip_offset: 0.5,
            clip_flip: false,
            clip_cap: true,
            clip_hatch: true,
            clip_object_material: true,
            clip_contours: true,
            clip_contour_width: 1.0,
            section_plane_opacity: 0.18,
            measure: false,
            measure_mode: MeasureMode::Distance,
            measure_points: Vec::new(),
            status: StatusMsg::Empty,
            scene_stats: String::new(),
            selection_info: String::new(),
            selection_stats: Vec::new(),
            selected: None,
            tree_entries: Vec::new(),
            section_hovered: false,
            section_drag: false,
            auto_measure_bbox: false,
            open_file_requested: false,
            reload_requested: false,
            cam_frame: None,
            scene_bounds: None,
            pick_rect: (0.0, 0.0, 1.0, 1.0),
            pending: Vec::new(),
        }
    }
}

impl ViewerState {
    pub(crate) fn toggle_measure(&mut self) {
        self.measure = !self.measure;
        self.measure_points.clear();
        self.status = if self.measure {
            measure_prompt(self.measure_mode)
        } else {
            StatusMsg::MeasureOff
        };
    }

    pub(crate) fn cycle_measure_mode(&mut self, forward: bool) {
        self.measure_mode = if forward {
            self.measure_mode.next()
        } else {
            self.measure_mode.prev()
        };
        self.measure_points.clear();
        if self.measure {
            self.status = measure_prompt(self.measure_mode);
        }
    }

    pub(crate) fn toggle_measure_mode(&mut self) {
        self.cycle_measure_mode(true);
    }
}

pub(crate) use crate::viewer_runtime::ViewerRuntime;
pub(crate) use crate::viewer_scene::{build_measure_annotation, measure_result_text};

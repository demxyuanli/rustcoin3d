use rc3d_core::math::Vec3;

/// View orientation presets for industrial visualization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewPreset {
    Top,
    Bottom,
    Front,
    Back,
    Right,
    Left,
    Iso,
}

impl ViewPreset {
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "top" => Some(Self::Top),
            "bottom" => Some(Self::Bottom),
            "front" => Some(Self::Front),
            "back" => Some(Self::Back),
            "right" => Some(Self::Right),
            "left" => Some(Self::Left),
            "iso" | "isometric" => Some(Self::Iso),
            _ => None,
        }
    }

    pub fn yaw_pitch(&self) -> (f32, f32) {
        match self {
            Self::Top => (0.0, std::f32::consts::FRAC_PI_2),
            Self::Bottom => (0.0, -std::f32::consts::FRAC_PI_2),
            Self::Front => (0.0, 0.0),
            Self::Back => (std::f32::consts::PI, 0.0),
            Self::Right => (std::f32::consts::FRAC_PI_2, 0.0),
            Self::Left => (-std::f32::consts::FRAC_PI_2, 0.0),
            Self::Iso => (std::f32::consts::FRAC_PI_4, 0.615),
        }
    }

    /// World up for `look_at` (Top/Bottom cannot use +Y — eye is on the Y axis).
    pub fn up_vector(&self) -> Vec3 {
        match self {
            Self::Top | Self::Bottom => -Vec3::Z,
            _ => Vec3::Y,
        }
    }
}

/// CAD standard view preset names (lowercase, as used by viewport tools and
/// menus). Directions are expressed in render coordinates (Y up): the vector
/// points from the framing target toward the eye and `up` is the camera up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StandardView {
    Top,
    Bottom,
    Front,
    Back,
    Right,
    Left,
    Iso,
}

impl StandardView {
    pub const ALL: [StandardView; 7] = [
        StandardView::Top,
        StandardView::Bottom,
        StandardView::Front,
        StandardView::Back,
        StandardView::Left,
        StandardView::Right,
        StandardView::Iso,
    ];

    /// Parse a view name (case-insensitive, trimmed).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "top" => Some(Self::Top),
            "bottom" => Some(Self::Bottom),
            "front" => Some(Self::Front),
            "back" => Some(Self::Back),
            "right" => Some(Self::Right),
            "left" => Some(Self::Left),
            "iso" | "isometric" => Some(Self::Iso),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Top => "top",
            Self::Bottom => "bottom",
            Self::Front => "front",
            Self::Back => "back",
            Self::Right => "right",
            Self::Left => "left",
            Self::Iso => "iso",
        }
    }

    /// Unit direction from the target toward the eye.
    pub fn direction(self) -> Vec3 {
        match self {
            Self::Top => Vec3::new(0.0, 1.0, 0.0),
            Self::Bottom => Vec3::new(0.0, -1.0, 0.0),
            Self::Front => Vec3::new(0.0, 0.0, 1.0),
            Self::Back => Vec3::new(0.0, 0.0, -1.0),
            Self::Left => Vec3::new(-1.0, 0.0, 0.0),
            Self::Right => Vec3::new(1.0, 0.0, 0.0),
            // OCCT V3d_XposYnegZpos (1, -1, 1) in Z-up coordinates maps to
            // (1, 1, 1) under the STEP Z-up to render Y-up conversion.
            Self::Iso => Vec3::new(1.0, 1.0, 1.0).normalize(),
        }
    }

    /// Camera up vector for this view.
    pub fn up(self) -> Vec3 {
        match self {
            Self::Top => Vec3::new(0.0, 0.0, -1.0),
            Self::Bottom => Vec3::new(0.0, 0.0, 1.0),
            _ => Vec3::Y,
        }
    }
}

/// CAD framing factor: camera distance = bounding-sphere radius * this factor.
pub const CAD_VIEW_FIT_FACTOR: f32 = 2.4;
/// Minimum bounding radius used when framing a degenerate/empty box.
pub const CAD_FRAME_MIN_RADIUS: f32 = 0.25;

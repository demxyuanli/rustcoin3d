use rc3d_render::background::{BgMode, ImageFit};

#[derive(Clone, Debug)]
pub struct BackgroundSettings {
    pub mode: BgMode,
    pub image_fit: ImageFit,
    pub image_path: Option<String>,
    pub clear_color: [f32; 4],
    pub top_color: [f32; 4],
    pub bot_color: [f32; 4],
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn srgb_linear_rgba(r: f32, g: f32, b: f32, a: f32) -> [f32; 4] {
    [
        srgb_to_linear(r / 255.0),
        srgb_to_linear(g / 255.0),
        srgb_to_linear(b / 255.0),
        a / 255.0,
    ]
}

impl BackgroundSettings {
    /// Mayo classic viewport gradient (`#8094FF` top to `#FFFFFF` bottom).
    pub fn mayo_cad_gradient() -> Self {
        let top = [0.502, 0.580, 1.0, 1.0];
        Self {
            mode: BgMode::VerticalGradient,
            image_fit: ImageFit::Stretch,
            image_path: None,
            clear_color: top,
            top_color: top,
            bot_color: [1.0, 1.0, 1.0, 1.0],
        }
    }

    /// Mayo dark viewport gradient (`#646464` top to `#C8C8C8` bottom).
    ///
    /// Background colors are drawn in linear light and encoded to sRGB on
    /// output, so the reference sRGB endpoints are converted to linear here.
    pub fn mayo_dark_gradient() -> Self {
        let top_gray = srgb_to_linear(100.0 / 255.0);
        let bot_gray = srgb_to_linear(200.0 / 255.0);
        let top = [top_gray, top_gray, top_gray, 1.0];
        let bot = [bot_gray, bot_gray, bot_gray, 1.0];
        Self {
            mode: BgMode::VerticalGradient,
            image_fit: ImageFit::Stretch,
            image_path: None,
            clear_color: top,
            top_color: top,
            bot_color: bot,
        }
    }

    /// Light CAD viewport gradient (`#D7DFEB` top to `#F6F8FB` bottom) that keeps
    /// dark reference grid lines and shaded models readable.
    pub fn mayo_light_gradient() -> Self {
        let top = srgb_linear_rgba(215.0, 223.0, 235.0, 255.0);
        let bot = srgb_linear_rgba(246.0, 248.0, 251.0, 255.0);
        Self {
            mode: BgMode::VerticalGradient,
            image_fit: ImageFit::Stretch,
            image_path: None,
            clear_color: top,
            top_color: top,
            bot_color: bot,
        }
    }
}

impl Default for BackgroundSettings {
    fn default() -> Self {
        Self {
            mode: BgMode::Solid,
            image_fit: ImageFit::Stretch,
            image_path: None,
            clear_color: [0.15, 0.15, 0.15, 1.0],
            top_color: [0.15, 0.15, 0.15, 1.0],
            bot_color: [0.15, 0.15, 0.15, 1.0],
        }
    }
}

impl From<BackgroundSettings> for rc3d_render::background::BgSettings {
    fn from(bg: BackgroundSettings) -> Self {
        let default_top = [0.15, 0.15, 0.15, 1.0];
        // When top/bot are defaults, fall back to clear_color for backward compat
        let top = if bg.top_color == default_top { bg.clear_color } else { bg.top_color };
        let bot = if bg.bot_color == default_top { bg.clear_color } else { bg.bot_color };
        rc3d_render::background::BgSettings {
            mode: bg.mode,
            image_fit: bg.image_fit,
            top_color: top,
            bot_color: bot,
            image_path: bg.image_path,
            cube_faces: [None, None, None, None, None, None],
        }
    }
}

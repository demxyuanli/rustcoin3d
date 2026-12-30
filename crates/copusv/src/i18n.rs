//! UI locale catalogs for CoPuSV. English is the fallback; translated
//! catalogs live in `crates/copusv/i18n/*.json`.

use std::collections::HashMap;
use std::sync::OnceLock;

use rc3d_engine_api::StandardView;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum Locale {
    #[default]
    En,
    ZhHans,
    Ja,
}

impl Locale {
    pub(crate) const ALL: [Locale; 3] = [Locale::En, Locale::ZhHans, Locale::Ja];

    pub(crate) fn from_id(id: &str) -> Self {
        let lower = id.trim().to_ascii_lowercase();
        match lower.as_str() {
            "zh" | "zh-cn" | "zh-hans" | "zh_hans" | "chinese" => Self::ZhHans,
            "ja" | "ja-jp" | "jp" | "japanese" => Self::Ja,
            _ => Self::En,
        }
    }
}

fn parse_catalog(json: &str) -> HashMap<String, String> {
    serde_json::from_str(json).unwrap_or_default()
}

fn catalog(locale: Locale) -> &'static HashMap<String, String> {
    match locale {
        Locale::En => {
            static EN: OnceLock<HashMap<String, String>> = OnceLock::new();
            EN.get_or_init(|| parse_catalog(include_str!("../i18n/en.json")))
        }
        Locale::ZhHans => {
            static ZH: OnceLock<HashMap<String, String>> = OnceLock::new();
            ZH.get_or_init(|| parse_catalog(include_str!("../i18n/zh_hans.json")))
        }
        Locale::Ja => {
            static JA: OnceLock<HashMap<String, String>> = OnceLock::new();
            JA.get_or_init(|| parse_catalog(include_str!("../i18n/ja.json")))
        }
    }
}

pub(crate) fn t(locale: Locale, key: &'static str) -> &'static str {
    if let Some(value) = catalog(locale).get(key) {
        return value.as_str();
    }
    if locale != Locale::En {
        if let Some(value) = catalog(Locale::En).get(key) {
            return value.as_str();
        }
    }
    key
}

pub(crate) fn tf(locale: Locale, key: &'static str, args: &[(&str, &str)]) -> String {
    let mut text = t(locale, key).to_string();
    for (name, value) in args {
        text = text.replace(&format!("{{{name}}}"), value);
    }
    text
}

pub(crate) fn standard_view_label(locale: Locale, view: StandardView) -> &'static str {
    match view {
        StandardView::Front => t(locale, "view.front"),
        StandardView::Back => t(locale, "view.back"),
        StandardView::Top => t(locale, "view.top"),
        StandardView::Bottom => t(locale, "view.bottom"),
        StandardView::Left => t(locale, "view.left"),
        StandardView::Right => t(locale, "view.right"),
        StandardView::Iso => t(locale, "view.iso"),
    }
}

pub(crate) fn stage_label(locale: Locale, stage: &str) -> String {
    let key = match stage {
        "Starting" => "stage.starting",
        "Preparing presentation" => "stage.presentation",
        "Preparing scene" => "stage.scene",
        "Fitting camera" => "stage.camera",
        "Decoding geometry" => "stage.decoding",
        "Ready" => "stage.ready",
        "Failed" => "stage.failed",
        "Uploading to GPU" => "stage.uploading",
        "No model" => "stage.no_model",
        "Reading STL" => "stage.reading_stl",
        "Parsing STL" => "stage.parsing_stl",
        "Parsing STL text" => "stage.parsing_stl_text",
        "Welding STL" => "stage.welding_stl",
        "Merging STL" => "stage.merging_stl",
        "Building mesh" => "stage.building_mesh",
        "Parsing STEP" => "stage.parsing_step",
        "Tessellating STEP" => "stage.tessellating_step",
        "Building scene" => "stage.building_scene",
        "Loading glTF" => "stage.loading_gltf",
        "Building glTF scene" => "stage.building_gltf",
        "Parsing FBX" => "stage.parsing_fbx",
        "Building FBX scene" => "stage.building_fbx",
        "Reading OBJ" => "stage.reading_obj",
        "Parsing OBJ" => "stage.parsing_obj",
        "Expanding OBJ faces" => "stage.expanding_obj",
        "Building geometry spec" => "stage.building_spec",
        _ => return stage.to_string(),
    };
    t(locale, key).to_string()
}

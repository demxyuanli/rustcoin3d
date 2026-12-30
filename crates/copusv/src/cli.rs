use std::path::Path;

use rc3d_core::NodeId;
use rc3d_render::AdaptiveControl;
use rc3d_scene::node_data::*;
use rc3d_scene::SceneGraph;

use crate::i18n::{tf, Locale};
use crate::viewer::{ClipAxis, DisplayPreset, ProjectionMode, ViewerState};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StepRefineMode {
    Off,
    Sync,
    Async,
}

pub(crate) fn print_copusv_help() {
    println!("CoPuSV - desktop 3D geometry model viewer");
    println!("Usage: copusv [<file.stl|file.obj|file.gltf|file.glb|file.fbx|file.step|file.stp>] [--lang=en|zh-Hans|ja] [--step-deflection=<value>] [--step-angle=<deg>] [--step-refine=off|sync|async] [--step-min-scale=<scale>] [--high-contrast=on|off] [--no-panel] [--adaptive-quality=off|on|auto-idle-lock] [--aa=fxaa|smaa|msaa|off] [--record=<dir>] [--record-fps=30] [--record-seconds=10]");
    println!("Controls:");
    println!("  Menu bar: File / View / Display / Section / Measure / Selection / Help");
    println!("  Toolbar (floating, semi-transparent): Open, Fit, zoom, standard views, display, clip, measure");
    println!("  Bottom-left panel (collapsed strip, click chevron to expand): Display, Explode & Animation, Section Clip, Measure, Model Tree, Properties");
    println!("  Language: View > Language, menu-bar selector, or --lang=en|zh-Hans|ja");
    println!("  Mouse drag: orbit camera | F11: toggle fullscreen");
    println!("  Open model: drag & drop onto window, Ctrl+O dialog, or O key");
    println!("  Shortcut keys remain available (Help > Controls & Shortcuts)");
    println!("  Escape: clear selection | Close window to quit");
    println!("Feature switches:");
    println!("  --step-deflection=<value>  STEP tessellation deflection (default: bbox-derived)");
    println!("  --step-angle=<deg>  STEP angular deflection in degrees within (0, 180) (default: 20)");
    println!("  --step-refine=off|sync|async  STEP screen-space B-Rep refinement (default: off)");
    println!("  --step-min-scale=<scale>  Minimum refinement deflection fraction (default: 0.1)");
    println!("  --high-contrast=on|off");
    println!("  --no-panel");
    println!("  --explode=<factor>  radial exploded view factor (default: 0)");
    println!("  --display=shaded-edges|shaded|hidden-line|wireframe  initial display mode");
    println!("  --projection=ortho|persp  initial camera projection");
    println!("  --grid  show scene-fitted reference grid plane");
    println!("  --ref-planes  show reference coordinate planes (XY/XZ/YZ)");
    println!("  --no-nav-cube  hide the navigation cube");
    println!("  --trihedron  show origin trihedron");
    println!("  --clip=xoy|yoz|zox|off  enable section clip plane on an axis plane");
    println!("  --clip-offset=<0..1>  clip plane offset across scene bounds (default: 0.5)");
    println!("  --clip-flip  flip clipped half-space");
    println!("  --clip-hatch  enable 45-degree hatch lines on section caps (default: on)");
    println!("  --clip-no-hatch  disable hatch lines on section caps");
    println!("  --clip-no-cap  disable filled section caps");
    println!("  --measure-bbox  attach a bounding-box dimension annotation");
    println!("Keys: ` toggle control panel | O open | R reload | F fit | 1-7 front/back/top/bottom/left/right/iso | Q/E turn | +/- zoom");
    println!("      D display mode | P projection | G grid | K nav cube | L ref planes");
    println!("      T trihedron | C/X/V clip");
    println!("      M measure | N measurement mode | B bbox measure");
    println!("      H hide | U show all | I isolate | F12 save view | Esc cancel/clear");
    println!("3D clip plane: drag the translucent cut plane in the viewport");
    println!("  --record-explode  include explode/collapse phase in --record animation");
    println!("  --record-showcase  record a feature tour (overlays, display modes, projection, section clip, explode, measure)");
    println!("  --adaptive-quality=off|on|auto-idle-lock");
    println!("  --record=<dir>  record a scripted camera demo (zoom in/out + orbit) to PNG frames");
    println!("  --record-fps=<fps>  recording frame rate (default: 30)");
    println!("  --record-seconds=<sec>  recording length (default: 10)");
    println!("  Auto camera-fit, auto light/material completion");
    println!("  Side panel: display, explode/animation channels, section clip, measure, model tree, selection properties");
}

pub(crate) fn parse_step_deflection(args: &[String]) -> Option<f64> {
    for arg in args.iter().skip(1) {
        if let Some(value) = arg.strip_prefix("--step-deflection=") {
            if let Ok(parsed) = value.parse::<f64>() {
                if parsed.is_finite() && parsed > 0.0 {
                    return Some(parsed);
                }
            }
            eprintln!("Ignoring invalid --step-deflection value: {value}");
        }
    }
    None
}

pub(crate) fn parse_step_angular_deflection(args: &[String]) -> Option<f64> {
    for arg in args.iter().skip(1) {
        if let Some(value) = arg.strip_prefix("--step-angle=") {
            if let Ok(parsed) = value.parse::<f64>() {
                if parsed.is_finite() && parsed > 0.0 && parsed < 180.0 {
                    return Some(parsed);
                }
            }
            eprintln!("Ignoring invalid --step-angle value: {value}");
        }
    }
    None
}

pub(crate) fn parse_step_refine_mode(args: &[String]) -> StepRefineMode {
    for arg in args.iter().skip(1) {
        if let Some(value) = arg.strip_prefix("--step-refine=") {
            return match value {
                "sync" => StepRefineMode::Sync,
                "async" => StepRefineMode::Async,
                "off" => StepRefineMode::Off,
                _ => {
                    eprintln!("Ignoring invalid --step-refine value: {value}");
                    StepRefineMode::Off
                }
            };
        }
    }
    StepRefineMode::Off
}

pub(crate) fn parse_explode_factor(args: &[String]) -> Option<f32> {
    for arg in args.iter().skip(1) {
        if let Some(value) = arg.strip_prefix("--explode=") {
            if let Ok(parsed) = value.parse::<f32>() {
                if parsed.is_finite() && parsed >= 0.0 {
                    return Some(parsed);
                }
            }
            eprintln!("Ignoring invalid --explode value: {value}");
        }
    }
    None
}

pub(crate) fn parse_step_min_scale(args: &[String]) -> Option<f64> {
    for arg in args.iter().skip(1) {
        if let Some(value) = arg.strip_prefix("--step-min-scale=") {
            if let Ok(parsed) = value.parse::<f64>() {
                if parsed.is_finite() && (0.0..=1.0).contains(&parsed) {
                    return Some(parsed);
                }
            }
            eprintln!("Ignoring invalid --step-min-scale value: {value}");
        }
    }
    None
}

pub(crate) fn scene_stats_counts(graph: &SceneGraph) -> (usize, usize, usize, usize) {
    fn walk(graph: &SceneGraph, node: NodeId, stats: &mut (usize, usize, usize, usize)) {
        let Some(entry) = graph.get(node) else {
            return;
        };
        if let NodeData::IndexedFaceSet(ifs) = &entry.data {
            stats.0 += 1;
            if let Some(spec) = &ifs.geometry_spec {
                stats.1 += spec.vertices.len();
                stats.2 += spec.indices.len() / 3;
                stats.3 += spec.edge_sets.iter().map(|set| set.positions.len() / 2).sum::<usize>();
            } else {
                stats.2 += ifs.coord_index.iter().filter(|i| **i < 0).count();
            }
        }
        for &child in &entry.children {
            walk(graph, child, stats);
        }
    }
    let mut stats = (0usize, 0usize, 0usize, 0usize);
    for &root in graph.roots() {
        walk(graph, root, &mut stats);
    }
    stats
}

pub(crate) fn scene_stats_line(graph: &SceneGraph, locale: Locale) -> String {
    let stats = scene_stats_counts(graph);
    let meshes = stats.0.to_string();
    let verts = stats.1.to_string();
    let tris = stats.2.to_string();
    let edges = stats.3.to_string();
    tf(
        locale,
        "stats.scene",
        &[
            ("meshes", &meshes),
            ("verts", &verts),
            ("tris", &tris),
            ("edges", &edges),
        ],
    )
}

pub(crate) fn print_scene_stats(graph: &SceneGraph) {
    let stats = scene_stats_counts(graph);
    println!(
        "Scene: meshes={} vertices={} triangles={} edges={}",
        stats.0, stats.1, stats.2, stats.3
    );
}

pub(crate) fn parse_high_contrast(args: &[String], path: &Path) -> bool {
    for arg in args.iter().skip(2) {
        if let Some(value) = arg.strip_prefix("--high-contrast=") {
            return matches!(value, "on" | "true" | "1");
        }
    }
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("stl"))
        .unwrap_or(false)
}

pub(crate) fn parse_aa_mode(args: &[String]) -> Option<&'static str> {
    for arg in args.iter().skip(1) {
        if let Some(v) = arg.strip_prefix("--aa=") {
            return match v {
                "fxaa" => Some("fxaa"),
                "smaa" => Some("smaa"),
                "msaa" => Some("msaa"),
                "off" => Some("off"),
                _ => None,
            };
        }
    }
    None
}

pub(crate) fn parse_viewer_state(args: &[String]) -> ViewerState {
    let mut state = ViewerState::default();
    if let Ok(env_lang) = std::env::var("COPUSV_LANG") {
        state.locale = Locale::from_id(&env_lang);
    }
    for arg in args.iter().skip(1) {
        if let Some(value) = arg.strip_prefix("--lang=") {
            state.locale = Locale::from_id(value);
        } else if let Some(value) = arg.strip_prefix("--display=") {
            state.display = match value {
                "shaded-edges" | "shadedwithfaces" | "shaded-with-edges" => {
                    DisplayPreset::ShadedWithEdges
                }
                "shaded" => DisplayPreset::Shaded,
                "hidden-line" | "hiddenline" | "hlr" => DisplayPreset::HiddenLine,
                "wireframe" => DisplayPreset::Wireframe,
                _ => {
                    eprintln!("Ignoring invalid --display value: {value}");
                    state.display
                }
            };
        } else if let Some(value) = arg.strip_prefix("--projection=") {
            state.projection = match value {
                "ortho" | "orthographic" => ProjectionMode::Orthographic,
                "persp" | "perspective" => ProjectionMode::Perspective,
                _ => {
                    eprintln!("Ignoring invalid --projection value: {value}");
                    state.projection
                }
            };
        } else if arg == "--grid" {
            state.grid = true;
        } else if arg == "--nav-cube" {
            state.nav_cube = true;
        } else if arg == "--no-nav-cube" {
            state.nav_cube = false;
        } else if arg == "--ref-planes" || arg == "--reference-planes" {
            state.ref_planes = true;
        } else if arg == "--no-ref-planes" {
            state.ref_planes = false;
        } else if arg == "--trihedron" || arg == "--origin-trihedron" {
            state.origin_trihedron = true;
        } else if let Some(value) = arg.strip_prefix("--clip=") {
            match value {
                "xoy" => {
                    state.clip_enabled = true;
                    state.clip_axis = ClipAxis::Xoy;
                }
                "yoz" => {
                    state.clip_enabled = true;
                    state.clip_axis = ClipAxis::Yoz;
                }
                "zox" => {
                    state.clip_enabled = true;
                    state.clip_axis = ClipAxis::Zox;
                }
                "off" | "none" => state.clip_enabled = false,
                _ => eprintln!("Ignoring invalid --clip value: {value}"),
            }
        } else if let Some(value) = arg.strip_prefix("--clip-offset=") {
            if let Ok(parsed) = value.parse::<f32>() {
                if parsed.is_finite() && (0.0..=1.0).contains(&parsed) {
                    state.clip_offset = parsed;
                } else {
                    eprintln!("Ignoring invalid --clip-offset value: {value}");
                }
            }
        } else if arg == "--clip-flip" {
            state.clip_flip = true;
        } else if arg == "--clip-hatch" {
            state.clip_hatch = true;
        } else if arg == "--clip-no-hatch" {
            state.clip_hatch = false;
        } else if arg == "--clip-no-cap" {
            state.clip_cap = false;
        } else if arg == "--measure-bbox" {
            state.auto_measure_bbox = true;
        }
    }
    state
}

pub(crate) fn parse_adaptive_quality_mode(args: &[String]) -> AdaptiveControl {
    for arg in args.iter().skip(1) {
        if let Some(v) = arg.strip_prefix("--adaptive-quality=") {
            return match v {
                "off" => AdaptiveControl::Disabled,
                "on" => AdaptiveControl::Dynamic {
                    allow_downgrade: true,
                },
                "auto-idle-lock" => AdaptiveControl::Dynamic {
                    allow_downgrade: false,
                },
                _ => AdaptiveControl::Dynamic {
                    allow_downgrade: false,
                },
            };
        }
    }
    AdaptiveControl::Dynamic {
        allow_downgrade: false,
    }
}

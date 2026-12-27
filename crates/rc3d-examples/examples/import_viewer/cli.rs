use std::path::Path;

use rc3d_core::NodeId;
use rc3d_render::AdaptiveControl;
use rc3d_scene::node_data::*;
use rc3d_scene::SceneGraph;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StepRefineMode {
    Off,
    Sync,
    Async,
}

pub(crate) fn print_import_viewer_help() {
    println!("Import viewer example");
    println!("Usage: cargo run -p rc3d-examples --example import_viewer -- <file.stl|file.obj|file.gltf|file.glb|file.fbx|file.step|file.stp> [--step-deflection=<value>] [--step-angle=<deg>] [--step-refine=off|sync|async] [--step-min-scale=<scale>] [--high-contrast=on|off] [--no-panel] [--adaptive-quality=off|on|auto-idle-lock] [--aa=fxaa|smaa|msaa|off]");
    println!("Controls:");
    println!("  Mouse drag: orbit camera");
    println!("  Embedded panel HUD: clickable checkbox/slider + F5-F10 and [ / ]");
    println!("  Escape: clear selection | Close window to quit");
    println!("Feature switches:");
    println!("  --step-deflection=<value>  STEP tessellation deflection (default: bbox-derived)");
    println!("  --step-angle=<deg>  STEP angular deflection in degrees within (0, 180) (default: 20)");
    println!("  --step-refine=off|sync|async  STEP screen-space B-Rep refinement (default: off)");
    println!("  --step-min-scale=<scale>  Minimum refinement deflection fraction (default: 0.1)");
    println!("  --high-contrast=on|off");
    println!("  --no-panel");
    println!("  --adaptive-quality=off|on|auto-idle-lock");
    println!("  Auto camera-fit, auto light/material completion");
    println!("  Panel: visibility (model/debug overlay), channel enable, update control, channel transition/mix, global rate");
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

pub(crate) fn print_scene_stats(graph: &SceneGraph) {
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

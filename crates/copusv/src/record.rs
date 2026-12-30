//! Offscreen camera-demo recording for `import_viewer`.
//!
//! `--record=<dir>` renders a fixed-length smooth camera animation (hold,
//! zoom in, zoom out, orbit) after the model has loaded and written PNG frames
//! to `<dir>/frame_XXXXX.png`, then exits. Encode the frames with ffmpeg.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use rc3d_editor::RenderFeaturePanelState;
use rc3d_engine_api::Engine;

use crate::viewer::{ClipAxis, DisplayPreset, ProjectionMode, ViewerState};
use crate::viewer_runtime::ViewerRuntime;

const MAX_EXPLODE_FACTOR: f32 = 0.75;
const SHOWCASE_SECONDS: f32 = 33.0;

pub(crate) struct RecordRequest {
    pub out_dir: PathBuf,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub seconds: f32,
    pub explode: bool,
    pub showcase: bool,
}

fn cli_f32(args: &[String], flag: &str, default: f32) -> f32 {
    for arg in args.iter().skip(1) {
        let value = arg
            .strip_prefix(flag)
            .and_then(|rest| rest.strip_prefix('='))
            .or_else(|| {
                let mut iter = args.iter();
                while let Some(a) = iter.next() {
                    if a == flag {
                        return iter.next().map(|s| s.as_str());
                    }
                }
                None
            });
        if let Some(v) = value.and_then(|v| v.parse::<f32>().ok()) {
            if v.is_finite() && v > 0.0 {
                return v;
            }
        }
    }
    default
}

fn cli_u32(args: &[String], flag: &str, default: u32) -> u32 {
    for arg in args.iter().skip(1) {
        if let Some(v) = arg
            .strip_prefix(flag)
            .and_then(|rest| rest.strip_prefix('='))
            .and_then(|v| v.parse::<u32>().ok())
        {
            return v.max(1);
        }
    }
    default
}

pub(crate) fn parse_record_request(
    args: &[String],
    width: u32,
    height: u32,
) -> Option<RecordRequest> {
    let out_dir = args
        .iter()
        .skip(1)
        .find_map(|arg| arg.strip_prefix("--record="))
        .filter(|dir| !dir.is_empty())
        .map(PathBuf::from)?;
    let showcase = args
        .iter()
        .skip(1)
        .any(|arg| arg == "--record-showcase" || arg == "--record-showcase=on");
    let default_seconds = if showcase { SHOWCASE_SECONDS } else { 10.0 };
    Some(RecordRequest {
        out_dir,
        width,
        height,
        fps: cli_u32(args, "--record-fps", 30),
        seconds: cli_f32(args, "--record-seconds", default_seconds),
        explode: args
            .iter()
            .skip(1)
            .any(|arg| arg == "--record-explode" || arg == "--record-explode=on"),
        showcase,
    })
}

fn smoothstep(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn segment(t: f32, start: f32, end: f32) -> f32 {
    if end <= start {
        return if t >= end { 1.0 } else { 0.0 };
    }
    smoothstep((t - start) / (end - start))
}

fn camera_pose(
    base: (f32, f32, f32),
    seconds: f32,
    t: f32,
    explode: bool,
) -> (f32, f32, f32, f32) {
    // Normalize the authored 10s timeline so the recording always covers the
    // whole sequence in `seconds`.
    let u = (t / seconds) * 10.0;
    let (base_yaw, base_pitch, base_dist) = base;

    if explode {
        // 0.0-0.6 hold assembled view.
        // 0.6-2.6 explode radially while the camera pulls back to keep the
        // expanded assembly in frame.
        let factor = if u < 0.6 {
            0.0
        } else if u < 2.6 {
            MAX_EXPLODE_FACTOR * segment(u, 0.6, 2.6)
        } else if u < 5.4 {
            MAX_EXPLODE_FACTOR
        } else if u < 7.2 {
            MAX_EXPLODE_FACTOR * (1.0 - segment(u, 5.4, 7.2))
        } else {
            0.0
        };
        let mut dist_scale =
            1.0 + (1.60 - 1.0) * (factor / MAX_EXPLODE_FACTOR);
        // 2.6-5.4 rotate one full turn while exploded; pull back a little
        // extra mid-turn so long assemblies stay inside the frame.
        let turn = segment(u, 2.6, 5.4);
        let sweep = (turn * std::f32::consts::PI).sin();
        let pitch = base_pitch + 0.12 * sweep;
        dist_scale += 0.12 * sweep;
        let mut yaw = base_yaw + std::f32::consts::TAU * turn;
        // 7.2-9.2 zoom in to inspect the re-assembled model.
        let inspect = segment(u, 7.2, 9.2);
        if u >= 7.2 {
            dist_scale = 1.0 + (0.95 - 1.0) * inspect;
        }
        yaw += 0.30 * inspect;
        let dist = (base_dist * dist_scale).max(base_dist * 0.05);
        return (yaw, pitch, dist, factor);
    }

    // 0.0-0.8 hold initial view.
    let mut dist_scale = 1.0f32;
    // 0.8-2.6 zoom in.
    if u >= 0.8 {
        dist_scale = 1.0 + (0.62 - 1.0) * segment(u, 0.8, 2.6);
    }
    // 2.8-4.8 zoom out past the initial framing.
    if u >= 2.8 {
        dist_scale = 0.62 + (1.25 - 0.62) * segment(u, 2.8, 4.8);
    }
    // 5.0-8.0 rotate one full turn with slight pitch sweep.
    let turn = segment(u, 5.0, 8.0);
    let pitch = base_pitch + 0.10 * (turn * std::f32::consts::PI).sin();
    let mut yaw = base_yaw + std::f32::consts::TAU * turn;
    // 8.2-9.5 final zoom in with a small extra yaw.
    let final_zoom = segment(u, 8.2, 9.5);
    if u >= 8.2 {
        dist_scale = 1.25 + (0.68 - 1.25) * final_zoom;
    }
    yaw += 0.35 * final_zoom;
    let dist = (base_dist * dist_scale).max(base_dist * 0.05);
    (yaw, pitch, dist, 0.0)
}

#[derive(Clone, Debug)]
struct ShowcaseState {
    yaw_delta: f32,
    pitch_delta: f32,
    dist_scale: f32,
    explode: f32,
    display: DisplayPreset,
    projection: ProjectionMode,
    grid: bool,
    ref_planes: bool,
    trihedron: bool,
    clip_enabled: bool,
    clip_axis: ClipAxis,
    clip_offset: f32,
    auto_bbox: bool,
}

/// Feature tour timeline: overview, navigation, reference overlays, display
/// modes, projection, section clipping, exploded view and bbox measurement.
fn showcase_pose(base: (f32, f32, f32), seconds: f32, t: f32) -> ShowcaseState {
    let u = if seconds > 1.0e-4 {
        (t / seconds) * SHOWCASE_SECONDS
    } else {
        0.0
    };
    let (base_yaw, base_pitch, base_dist) = base;

    let mut yaw_delta = 0.35 * segment(u, 0.0, 3.0);
    yaw_delta += 0.45 * segment(u, 3.0, 6.2);
    yaw_delta += 0.70 * segment(u, 6.2, 10.2);
    yaw_delta += 0.35 * segment(u, 10.2, 14.2);
    yaw_delta += 0.25 * segment(u, 14.2, 16.6);
    yaw_delta += 0.90 * segment(u, 16.6, 23.6);
    yaw_delta += std::f32::consts::TAU * segment(u, 23.8, 27.9);
    yaw_delta += 0.90 * segment(u, 28.8, 33.0);
    let pitch_delta = 0.05 * (u * 0.38).sin();

    // Camera distance schedule (relative to the initial fit).
    let mut dist_scale = 1.0 - 0.07 * segment(u, 0.0, 3.0); // overview
    if u >= 3.2 {
        dist_scale = 0.93 + (0.60 - 0.93) * segment(u, 3.2, 4.6); // zoom in
    }
    if u >= 4.7 {
        dist_scale = 0.60 + (1.08 - 0.60) * segment(u, 4.7, 6.2); // zoom out
    }
    if u >= 6.2 {
        dist_scale = 1.08 + (1.14 - 1.08) * segment(u, 6.2, 10.2); // overlays
    }
    if u >= 10.2 {
        dist_scale = 1.14 + (1.02 - 1.14) * segment(u, 10.2, 14.2); // display modes
    }
    if u >= 14.2 {
        dist_scale = 1.02 + (0.82 - 1.02) * segment(u, 14.2, 15.2); // perspective
    }
    if u >= 15.4 {
        dist_scale = 0.82 + (0.95 - 0.82) * segment(u, 15.4, 16.6);
    }
    if u >= 16.6 {
        dist_scale = 0.95 + (1.22 - 0.95) * segment(u, 16.6, 18.0); // section clip
    }

    // Exploded view: expand, hold with a full turn, collapse.
    let explode = if u < 24.0 {
        0.0
    } else if u < 25.6 {
        MAX_EXPLODE_FACTOR * segment(u, 24.0, 25.6)
    } else if u < 27.0 {
        MAX_EXPLODE_FACTOR
    } else if u < 28.4 {
        MAX_EXPLODE_FACTOR * (1.0 - segment(u, 27.0, 28.4))
    } else {
        0.0
    };
    if u >= 23.6 {
        let expand = explode / MAX_EXPLODE_FACTOR;
        dist_scale = 1.22 + 0.55 * expand;
    }
    if u >= 28.8 {
        dist_scale = 1.22 + (1.05 - 1.22) * segment(u, 28.8, 30.0);
    }
    if u >= 30.2 {
        dist_scale = 1.05 + (1.15 - 1.05) * segment(u, 30.2, 32.5);
    }

    // Display mode cycle.
    let display = if (10.2..14.2).contains(&u) {
        let index = ((u - 10.2) / 1.0).floor() as i32;
        match index {
            0 => DisplayPreset::Shaded,
            1 => DisplayPreset::HiddenLine,
            2 => DisplayPreset::Wireframe,
            _ => DisplayPreset::ShadedWithEdges,
        }
    } else {
        DisplayPreset::ShadedWithEdges
    };

    // Reference overlays.
    let overlays_on = (6.2..10.2).contains(&u);
    // Perspective projection preview.
    let projection = if (14.4..16.2).contains(&u) {
        ProjectionMode::Perspective
    } else {
        ProjectionMode::Orthographic
    };
    // Section clipping sweep across the model.
    let clip_on = (16.6..23.4).contains(&u);
    let mut clip_offset = 0.66;
    if u >= 17.0 {
        clip_offset = 0.66 + (0.46 - 0.66) * segment(u, 17.0, 18.5);
    }
    if u >= 19.0 {
        clip_offset = 0.46 + (0.32 - 0.46) * segment(u, 19.0, 21.0);
    }
    if u >= 21.4 {
        clip_offset = 0.32 + (0.56 - 0.32) * segment(u, 21.4, 23.0);
    }

    let _ = (base_yaw, base_pitch, base_dist);
    ShowcaseState {
        yaw_delta,
        pitch_delta,
        dist_scale,
        explode,
        display,
        projection,
        grid: overlays_on,
        ref_planes: overlays_on,
        trihedron: overlays_on,
        clip_enabled: clip_on,
        clip_axis: ClipAxis::Xoy,
        clip_offset,
        auto_bbox: u >= 29.0,
    }
}

/// Render the scripted camera/explode animation to PNG frames and exit the process.
pub(crate) fn run_record(
    engine: &mut Engine,
    request: &RecordRequest,
    panel_state: &Arc<Mutex<RenderFeaturePanelState>>,
    viewer_runtime: &mut ViewerRuntime,
    viewer_state: &Arc<Mutex<ViewerState>>,
) {
    if let Err(err) = std::fs::create_dir_all(&request.out_dir) {
        eprintln!("record: failed to create {}: {err}", request.out_dir.display());
        std::process::exit(1);
    }
    let total_frames = ((request.fps as f32) * request.seconds).round().max(1.0) as usize;
    let base = (
        engine.controller.yaw,
        engine.controller.pitch,
        engine.controller.distance.max(1.0e-4),
    );
    println!(
        "Recording {} frames at {}x{} ({} fps, {:.1}s, explode={}, showcase={}) -> {}",
        total_frames,
        request.width,
        request.height,
        request.fps,
        request.seconds,
        request.explode,
        request.showcase,
        request.out_dir.display()
    );

    for frame in 0..total_frames {
        let t = frame as f32 / (total_frames.max(2) - 1) as f32 * request.seconds;
        if request.showcase {
            let sc = showcase_pose(base, request.seconds, t);
            let (base_yaw, base_pitch, base_dist) = base;
            if let Ok(mut state) = viewer_state.lock() {
                state.display = sc.display;
                state.projection = sc.projection;
                state.grid = sc.grid;
                state.ref_planes = sc.ref_planes;
                state.origin_trihedron = sc.trihedron;
                state.clip_enabled = sc.clip_enabled;
                state.clip_axis = sc.clip_axis;
                state.clip_offset = sc.clip_offset;
                state.clip_cap = true;
                state.clip_hatch = true;
                state.clip_object_material = true;
                state.clip_contours = true;
                state.auto_measure_bbox = sc.auto_bbox;
            }
            viewer_runtime.sync(engine, viewer_state);
            engine.controller.yaw = base_yaw + sc.yaw_delta;
            engine.controller.pitch = base_pitch + sc.pitch_delta;
            engine.controller.distance =
                (base_dist * sc.dist_scale).max(base_dist * 0.05);
            engine.controller.position_changed.set(true);
            if let Ok(mut state) = panel_state.lock() {
                state.explode_factor = sc.explode;
            }
        } else {
            let (yaw, pitch, dist, factor) =
                camera_pose(base, request.seconds, t, request.explode);
            engine.controller.yaw = yaw;
            engine.controller.pitch = pitch;
            engine.controller.distance = dist;
            engine.controller.position_changed.set(true);
            if let Ok(mut state) = panel_state.lock() {
                state.explode_factor = factor;
            }
        }

        engine.render();
        let dcs = engine.world.cached_draw_calls.clone();
        let Some(renderer) = engine.renderer.as_mut() else {
            eprintln!("record: renderer missing");
            std::process::exit(1);
        };
        let (w, h, pixels) =
            renderer.render_to_image(&dcs, &engine.world.graph, request.width, request.height);
        let path = request.out_dir.join(format!("frame_{frame:05}.png"));
        if let Err(err) =
            image::save_buffer(&path, &pixels, w, h, image::ExtendedColorType::Rgba8)
        {
            eprintln!("record: failed to write {}: {err}", path.display());
            std::process::exit(1);
        }
        if frame % 30 == 0 || frame + 1 == total_frames {
            println!("  frame {}/{}", frame + 1, total_frames);
        }
    }
    println!("Recording complete: {}", request.out_dir.display());
    std::process::exit(0);
}

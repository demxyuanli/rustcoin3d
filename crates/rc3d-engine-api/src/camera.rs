use rc3d_core::aabb::Aabb;
use rc3d_core::math::{Mat4, Vec3};
use rc3d_core::NodeId;
use rc3d_scene::{NodeData, SceneGraph};
use std::cell::Cell;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};

/// Saved camera state for a bookmark slot.
#[derive(Clone, Copy, Debug)]
pub struct CameraBookmark {
    pub target: Vec3,
    pub distance: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub name: &'static str,
}

/// State for smooth fly-to animation.
#[derive(Clone, Debug)]
struct FlyToState {
    start_target: Vec3,
    start_distance: f32,
    start_yaw: f32,
    start_pitch: f32,
    end_target: Vec3,
    end_distance: f32,
    end_yaw: f32,
    end_pitch: f32,
    elapsed: f32,
    duration: f32,
}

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

/// Pitch clamp (radians) to keep the camera off the exact poles.
const PITCH_LIMIT: f32 = 1.5;
/// Exponential smoothing time constants: short for direct manipulation so
/// input stays responsive, longer for wheel zoom so discrete notches glide.
const ORBIT_TAU_SEC: f32 = 0.035;
const PAN_TAU_SEC: f32 = 0.035;
const ZOOM_TAU_SEC: f32 = 0.07;
const MOTION_EPS: f32 = 1.0e-5;
/// Cap the smoothing step so a long frame or returning from idle cannot
/// resolve a large pending input batch in a single visible jump.
const MAX_SMOOTH_DT: f32 = 0.033;

/// Orbit camera controller decoupled from windowing events.
/// Core math: orbit around target via yaw/pitch, pan, zoom.
///
/// Mouse input is accumulated into pending motion instead of being applied in
/// a single step; [`CameraController::advance`] eases the pending motion into
/// the camera each frame so multi-event input bursts and wheel notches do not
/// produce visible jumps.
pub struct CameraController {
    pub target: Vec3,
    pub distance: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub up: Vec3,
    /// Orthographic view height per unit camera distance (zoom keeps height
    /// proportional to distance). Perspective cameras ignore this value.
    pub ortho_height_scale: f32,
    /// Middle mouse held: apply orbit deltas on drag.
    pub middle_orbit_held: bool,
    /// Left mouse held: orbit (click-without-drag can still pick in the viewer).
    pub left_orbit_held: bool,
    /// Whether the controller is currently panning (for drag state tracking).
    pub panning: bool,
    /// When true, use first-person walk navigation instead of orbit.
    pub walk_mode: bool,
    /// Saved camera bookmarks (slots 0-8, keys 1-9).
    pub bookmarks: [Option<CameraBookmark>; 9],
    /// Active fly-to animation state.
    fly_to: Option<FlyToState>,
    /// Pending orbit input (dx, dy in radians-scale) awaiting smoothing.
    pending_orbit: (f32, f32),
    /// Pending pan translation (world-space target delta) awaiting smoothing.
    pending_pan: Vec3,
    /// Pending zoom in log-distance space awaiting smoothing.
    pending_zoom: f32,
    /// Set when camera position actually changed (user input or animation).
    pub position_changed: Cell<bool>,
}

impl CameraController {
    pub fn new(target: Vec3, distance: f32) -> Self {
        Self {
            target,
            distance,
            yaw: 0.0,
            pitch: 0.4,
            up: Vec3::Y,
            ortho_height_scale: 1.2,
            middle_orbit_held: false,
            left_orbit_held: false,
            panning: false,
            walk_mode: false,
            bookmarks: [None; 9],
            fly_to: None,
            pending_orbit: (0.0, 0.0),
            pending_pan: Vec3::ZERO,
            pending_zoom: 0.0,
            position_changed: Cell::new(true), // first frame needs traversal
        }
    }

    /// Orbit by mouse delta (dx, dy in radians-scale). Input is smoothed over
    /// the next frames by [`Self::advance`].
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.pending_orbit.0 += dx;
        self.pending_orbit.1 += dy;
        self.position_changed.set(true);
    }

    /// Pan the target perpendicular to the view direction. Input is smoothed
    /// over the next frames by [`Self::advance`].
    pub fn pan(&mut self, dx: f32, dy: f32) {
        let right = self.right_vector();
        let up = self.up_vector();
        let speed = self.distance * 0.002;
        self.pending_pan -= right * dx * speed;
        self.pending_pan += up * dy * speed;
        self.position_changed.set(true);
    }

    /// Zoom by a multiplicative factor (scroll delta). Input is accumulated in
    /// log-distance space and smoothed by [`Self::advance`].
    pub fn zoom(&mut self, delta: f32) {
        let factor = (1.0 - delta * 0.1).clamp(0.05, 20.0);
        self.pending_zoom += factor.ln();
        self.position_changed.set(true);
    }

    /// True while pending orbit/pan/zoom motion has not settled yet.
    pub fn is_smoothing(&self) -> bool {
        self.pending_orbit.0.abs() > MOTION_EPS
            || self.pending_orbit.1.abs() > MOTION_EPS
            || self.pending_pan.length_squared() > MOTION_EPS * MOTION_EPS
            || self.pending_zoom.abs() > MOTION_EPS
    }

    /// Drop pending input motion and any running fly-to animation.
    pub fn clear_motion(&mut self) {
        self.pending_orbit = (0.0, 0.0);
        self.pending_pan = Vec3::ZERO;
        self.pending_zoom = 0.0;
        self.fly_to = None;
    }

    /// Advance camera motion by `dt` seconds (frame-rate independent smoothing).
    /// Returns `true` while more motion remains (drive continuous redraws).
    pub fn advance(&mut self, dt: f32) -> bool {
        let raw_dt = dt.clamp(0.0, 0.1);
        let smooth_dt = dt.clamp(0.0, MAX_SMOOTH_DT);
        if raw_dt <= 0.0 {
            return self.is_smoothing() || self.fly_to.is_some();
        }
        if self.fly_to.is_some() {
            self.tick_fly(raw_dt);
        }
        if self.is_smoothing() && smooth_dt > 0.0 {
            let orbit_a = 1.0 - (-smooth_dt / ORBIT_TAU_SEC).exp();
            let pan_a = 1.0 - (-smooth_dt / PAN_TAU_SEC).exp();
            let zoom_a = 1.0 - (-smooth_dt / ZOOM_TAU_SEC).exp();

            if self.pending_orbit.0 != 0.0 || self.pending_orbit.1 != 0.0 {
                let step_x = self.pending_orbit.0 * orbit_a;
                self.yaw -= step_x;
                self.pending_orbit.0 -= step_x;

                let step_y = self.pending_orbit.1 * orbit_a;
                let old_pitch = self.pitch;
                self.pitch = (old_pitch - step_y).clamp(-PITCH_LIMIT, PITCH_LIMIT);
                self.pending_orbit.1 -= old_pitch - self.pitch;
                // Drop overflow that keeps pushing past the pitch clamp.
                if (self.pitch <= -PITCH_LIMIT && self.pending_orbit.1 > 0.0)
                    || (self.pitch >= PITCH_LIMIT && self.pending_orbit.1 < 0.0)
                {
                    self.pending_orbit.1 = 0.0;
                }
                if self.pending_orbit.0.abs() <= MOTION_EPS {
                    self.pending_orbit.0 = 0.0;
                }
                if self.pending_orbit.1.abs() <= MOTION_EPS {
                    self.pending_orbit.1 = 0.0;
                }
            }

            if self.pending_pan.length_squared() > MOTION_EPS * MOTION_EPS {
                let step = self.pending_pan * pan_a;
                self.target += step;
                self.pending_pan -= step;
                if self.pending_pan.length_squared() <= MOTION_EPS * MOTION_EPS {
                    self.target += self.pending_pan;
                    self.pending_pan = Vec3::ZERO;
                }
            }

            if self.pending_zoom.abs() > MOTION_EPS {
                let step = self.pending_zoom * zoom_a;
                self.distance = (self.distance * step.exp()).max(0.01);
                self.pending_zoom -= step;
                if self.pending_zoom.abs() <= MOTION_EPS {
                    self.distance = (self.distance * self.pending_zoom.exp()).max(0.01);
                    self.pending_zoom = 0.0;
                }
                if self.distance <= 0.01 && self.pending_zoom < 0.0 {
                    self.pending_zoom = 0.0;
                }
            }
            self.position_changed.set(true);
        }
        if !self.is_smoothing() {
            self.pending_orbit = (0.0, 0.0);
            self.pending_pan = Vec3::ZERO;
            self.pending_zoom = 0.0;
        }
        self.is_smoothing() || self.fly_to.is_some()
    }

    /// Walk forward/right relative to the current view direction.
    /// `forward` and `right` are normalized directional inputs.
    pub fn walk(&mut self, forward: f32, right: f32, up_down: f32, speed: f32) {
        let fwd = self.forward_vector();
        let rgt = self.right_vector();
        let delta = fwd * forward + rgt * right + self.up * up_down;
        self.target += delta * speed;
        self.position_changed.set(true);
    }

    /// Turn the view via mouse delta (first-person look).
    pub fn turn(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.005;
        self.pitch -= dy * 0.005;
        self.pitch = self.pitch.clamp(-PITCH_LIMIT, PITCH_LIMIT);
        self.position_changed.set(true);
    }

    /// Toggle walk mode on/off.
    pub fn toggle_walk_mode(&mut self) {
        self.walk_mode = !self.walk_mode;
        self.clear_motion();
    }

    pub fn eye_position(&self) -> Vec3 {
        let cp = self.pitch.cos();
        let sp = self.pitch.sin();
        let cy = self.yaw.cos();
        let sy = self.yaw.sin();
        let offset = Vec3::new(cp * sy, sp, cp * cy) * self.distance;
        self.target + offset
    }

    /// Look-at view matrix.
    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(self.eye_position(), self.target, self.up)
    }

    /// Fit the camera to view a bounding box.
    pub fn fit_bounds(&mut self, aabb: &Aabb, fov_y: f32) {
        self.clear_motion();
        self.target = aabb.center();
        let size = aabb.size().length();
        self.distance = size / (fov_y * 0.5).sin();
        self.distance = self.distance.max(0.1);
        self.position_changed.set(true);
    }

    /// Position the camera at `eye` looking at `target` with the given `up`.
    pub fn look_from(&mut self, target: Vec3, eye: Vec3, up: Vec3) {
        let offset = eye - target;
        let distance = offset.length();
        if !distance.is_finite() || distance <= 1e-6 {
            return;
        }
        self.clear_motion();
        self.target = target;
        self.distance = distance;
        self.yaw = offset.x.atan2(offset.z);
        self.pitch = (offset.y / distance).clamp(-1.0, 1.0).asin();
        self.up = up;
        self.position_changed.set(true);
    }

    /// Frame an AABB using the CAD fit factor (`2.4 * bounding-sphere radius`)
    /// while preserving the current view orientation. Returns the new distance.
    pub fn frame_aabb(&mut self, aabb: &Aabb) -> f32 {
        self.frame_aabb_with_factor(aabb, CAD_VIEW_FIT_FACTOR)
    }

    /// Frame an AABB with an explicit radius-to-distance multiplier.
    pub fn frame_aabb_with_factor(&mut self, aabb: &Aabb, fit_factor: f32) -> f32 {
        self.clear_motion();
        self.target = aabb.center();
        let radius = (aabb.size().length() * 0.5).max(CAD_FRAME_MIN_RADIUS);
        let factor = if fit_factor.is_finite() && fit_factor > 0.0 {
            fit_factor
        } else {
            CAD_VIEW_FIT_FACTOR
        };
        self.distance = (radius * factor).max(0.5);
        self.position_changed.set(true);
        self.distance
    }

    /// Orient the camera to a CAD standard view and, when `aabb` is provided,
    /// frame it with [`CAD_VIEW_FIT_FACTOR`]. Returns the camera distance.
    pub fn set_standard_view(&mut self, view: StandardView, aabb: Option<&Aabb>) -> f32 {
        self.set_standard_view_with_factor(view, aabb, CAD_VIEW_FIT_FACTOR)
    }

    /// Orient the camera to a CAD standard view and frame `aabb` with an
    /// explicit radius-to-distance multiplier. Returns the camera distance.
    pub fn set_standard_view_with_factor(
        &mut self,
        view: StandardView,
        aabb: Option<&Aabb>,
        fit_factor: f32,
    ) -> f32 {
        self.clear_motion();
        let center = aabb.map(|b| b.center()).unwrap_or(self.target);
        let distance = match aabb {
            Some(b) => {
                let radius = (b.size().length() * 0.5).max(CAD_FRAME_MIN_RADIUS);
                let factor = if fit_factor.is_finite() && fit_factor > 0.0 {
                    fit_factor
                } else {
                    CAD_VIEW_FIT_FACTOR
                };
                (radius * factor).max(0.5)
            }
            None => self.distance.max(0.1),
        };
        let eye = center + view.direction() * distance;
        self.look_from(center, eye, view.up());
        self.distance
    }

    /// Orient the camera to a CAD standard view with an orthographic fit that
    /// mirrors OCCT's `Graphic3d_Camera::FitMinMax` plus `V3d_View::FitAll`:
    /// fit the projected AABB to the viewport (centered on the AABB center)
    /// and enlarge by `margin` (0.01 in OCCT). Returns the orthographic view
    /// height that was requested.
    pub fn fit_standard_view_orthographic(
        &mut self,
        view: StandardView,
        aabb: &Aabb,
        aspect: f32,
        margin: f32,
    ) -> f32 {
        let aspect = if aspect.is_finite() && aspect > 1.0e-4 {
            aspect
        } else {
            1.0
        };
        let margin = if margin.is_finite() { margin.clamp(0.0, 0.5) } else { 0.01 };
        let dir = view.direction();
        let forward = -dir;
        let up_hint = view.up();
        let mut right = forward.cross(up_hint);
        if right.length_squared() < 1.0e-8 {
            right = Vec3::X;
        }
        let right = right.normalize();
        let cam_up = right.cross(forward).normalize();
        let center = aabb.center();
        let mut min_x = f32::MAX;
        let mut max_x = f32::MIN;
        let mut min_y = f32::MAX;
        let mut max_y = f32::MIN;
        let mut min_depth = f32::MAX;
        let mut max_depth = f32::MIN;
        for ix in 0..2 {
            let x = if ix == 0 { aabb.min.x } else { aabb.max.x };
            for iy in 0..2 {
                let y = if iy == 0 { aabb.min.y } else { aabb.max.y };
                for iz in 0..2 {
                    let z = if iz == 0 { aabb.min.z } else { aabb.max.z };
                    let rel = Vec3::new(x, y, z) - center;
                    let px = rel.dot(right);
                    let py = rel.dot(cam_up);
                    let pd = rel.dot(dir);
                    min_x = min_x.min(px);
                    max_x = max_x.max(px);
                    min_y = min_y.min(py);
                    max_y = max_y.max(py);
                    min_depth = min_depth.min(pd);
                    max_depth = max_depth.max(pd);
                }
            }
        }
        let width = (max_x - min_x).max(0.0);
        let height = (max_y - min_y).max(0.0);
        let depth = (max_depth - min_depth).max(0.0);
        let fit_scale = (width / aspect).max(height).max(CAD_FRAME_MIN_RADIUS);
        let ortho_height = fit_scale * (1.0 + margin);
        let distance = depth
            .max(ortho_height)
            .max(CAD_FRAME_MIN_RADIUS)
            .max(0.5);
        self.look_from(center, center + dir * distance, up_hint);
        self.ortho_height_scale = ortho_height / distance;
        ortho_height
    }

    /// Point the camera at a view preset.
    pub fn set_view_preset(&mut self, preset: ViewPreset) {
        self.clear_motion();
        let (yaw, pitch) = preset.yaw_pitch();
        self.yaw = yaw;
        self.pitch = pitch;
        self.up = preset.up_vector();
        self.position_changed.set(true);
    }

    /// Point the camera along `from` (vector from target toward the eye).
    pub fn set_view_from_direction(&mut self, from: Vec3) {
        let d = from.normalize_or_zero();
        if d.length_squared() < 1.0e-8 {
            return;
        }
        self.clear_motion();
        self.pitch = d.y.clamp(-1.0, 1.0).asin();
        self.yaw = d.x.atan2(d.z);
        self.up = if d.y.abs() > 0.999 {
            if d.y > 0.0 {
                -Vec3::Z
            } else {
                Vec3::Z
            }
        } else {
            Vec3::Y
        };
        self.position_changed.set(true);
    }

    /// Update a camera node in the scene graph from current state.
    /// Avoids touching the graph when the camera is already in sync, so the
    /// engine's static-frame fast path can skip redundant traversal.
    pub fn update_camera_node(&self, graph: &mut SceneGraph, camera_node: NodeId, aspect: f32) {
        let eye = self.eye_position();
        let orientation = Mat4::look_at_rh(eye, self.target, self.up);
        let near = (self.distance * 0.001).max(0.01);
        let far = (self.distance * 20.0).max(100.0);
        let ortho_height = self.distance * self.ortho_height_scale;

        let mut changed = false;
        let mut write = false;
        if let Some(entry) = graph.get(camera_node) {
            match &entry.data {
                NodeData::PerspectiveCamera(cam) => {
                    changed = cam.aspect != aspect;
                    write = cam.position != eye
                        || cam.orientation != orientation
                        || cam.aspect != aspect
                        || cam.near != near
                        || cam.far != far;
                }
                NodeData::OrthographicCamera(cam) => {
                    changed = cam.aspect != aspect;
                    write = cam.position != eye
                        || cam.orientation != orientation
                        || cam.height != ortho_height
                        || cam.aspect != aspect
                        || cam.near != near
                        || cam.far != far;
                }
                _ => {}
            }
        }
        if write {
            if let Some(entry) = graph.get_mut(camera_node) {
                match &mut entry.data {
                    NodeData::PerspectiveCamera(cam) => {
                        cam.position = eye;
                        cam.orientation = orientation;
                        cam.aspect = aspect;
                        cam.near = near;
                        cam.far = far;
                    }
                    NodeData::OrthographicCamera(cam) => {
                        cam.position = eye;
                        cam.orientation = orientation;
                        cam.height = ortho_height;
                        cam.aspect = aspect;
                        cam.near = near;
                        cam.far = far;
                    }
                    _ => {}
                }
            }
        }
        if self.position_changed.get() || changed {
            if write || changed {
                rc3d_render::dirty_flags::mark_node_dirty(
                    graph,
                    camera_node,
                    rc3d_scene::node_entry::dirty_flags::TRANSFORM,
                );
            }
            self.position_changed.set(false);
        }
    }

    /// Recursively update all PerspectiveCamera/OrthographicCamera nodes
    /// in the subtree rooted at `node` with this controller's current state.
    pub fn update_camera_recursive(
        &self,
        graph: &mut SceneGraph,
        node: NodeId,
        aspect: f32,
    ) {
        let mut stack = vec![node];
        while let Some(cur) = stack.pop() {
            let Some(entry) = graph.get(cur) else { continue };
            if matches!(
                entry.data,
                NodeData::PerspectiveCamera(_) | NodeData::OrthographicCamera(_)
            ) {
                self.update_camera_node(graph, cur, aspect);
                continue;
            }
            for &child in entry.children.iter().rev() {
                stack.push(child);
            }
        }
    }

    /// Dispatch a winit window event to the camera controller.
    ///
    /// Handles mouse orbit (middle/left drag), pan (right drag), and zoom
    /// (scroll wheel). Returns `true` if the camera state changed.
    ///
    /// `cursor_pos` should be the cursor position BEFORE this event
    /// (used to compute deltas for `CursorMoved`).
    /// `left_orbit_enabled` enables left-button orbit on press. Left release
    /// always clears orbit so a later HUD click cannot leave the button stuck.
    pub fn dispatch_window_event(
        &mut self,
        event: &WindowEvent,
        cursor_pos: (f64, f64),
        left_orbit_enabled: bool,
    ) -> bool {
        match event {
            WindowEvent::MouseInput { state, button, .. } => {
                match (button, state) {
                    (MouseButton::Middle, ElementState::Pressed) => {
                        self.middle_orbit_held = true;
                    }
                    (MouseButton::Middle, ElementState::Released) => {
                        self.middle_orbit_held = false;
                    }
                    (MouseButton::Left, ElementState::Pressed) if left_orbit_enabled => {
                        self.left_orbit_held = true;
                    }
                    (MouseButton::Left, ElementState::Released) => {
                        self.left_orbit_held = false;
                    }
                    (MouseButton::Right, ElementState::Pressed) => {
                        self.panning = true;
                    }
                    (MouseButton::Right, ElementState::Released) => {
                        self.panning = false;
                    }
                    _ => return false,
                }
                self.position_changed.set(true);
                true
            }
            WindowEvent::CursorMoved { position, .. } => {
                let dx = (position.x - cursor_pos.0) as f32 * 0.005;
                let dy = (position.y - cursor_pos.1) as f32 * 0.005;
                if self.middle_orbit_held || self.left_orbit_held {
                    self.orbit(dx, dy);
                    return true;
                }
                if self.panning {
                    let dx = (position.x - cursor_pos.0) as f32;
                    let dy = (position.y - cursor_pos.1) as f32;
                    self.pan(dx, dy);
                    return true;
                }
                false
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => *y,
                    MouseScrollDelta::PixelDelta(pos) => pos.y as f32 / 50.0,
                };
                self.zoom(scroll);
                true
            }
            _ => false,
        }
    }

    /// Save current camera state to bookmark slot 0-8.
    pub fn save_bookmark(&mut self, slot: usize, name: &'static str) {
        if slot < 9 {
            self.bookmarks[slot] = Some(CameraBookmark {
                target: self.target,
                distance: self.distance,
                yaw: self.yaw,
                pitch: self.pitch,
                name,
            });
        }
    }

    /// Start fly-to animation to bookmark slot.
    pub fn recall_bookmark(&mut self, slot: usize) {
        if slot >= 9 {
            return;
        }
        let Some(bm) = self.bookmarks[slot] else {
            return;
        };
        self.clear_motion();
        self.fly_to = Some(FlyToState {
            start_target: self.target,
            start_distance: self.distance,
            start_yaw: self.yaw,
            start_pitch: self.pitch,
            end_target: bm.target,
            end_distance: bm.distance,
            end_yaw: bm.yaw,
            end_pitch: bm.pitch,
            elapsed: 0.0,
            duration: 0.5,
        });
    }

    pub fn is_flying(&self) -> bool {
        self.fly_to.is_some()
    }

    /// Advance fly-to animation by `dt` seconds. Returns true while animation is active.
    pub fn tick_fly(&mut self, dt: f32) -> bool {
        let Some(ref fly) = self.fly_to else {
            return false;
        };
        self.position_changed.set(true);
        let t = (fly.elapsed / fly.duration).clamp(0.0, 1.0);
        // Smooth ease-in-out
        let t_eased = t * t * (3.0 - 2.0 * t);
        self.target = fly.start_target + (fly.end_target - fly.start_target) * t_eased;
        self.distance = fly.start_distance + (fly.end_distance - fly.start_distance) * t_eased;
        self.yaw = fly.start_yaw + (fly.end_yaw - fly.start_yaw) * t_eased;
        self.pitch = fly.start_pitch + (fly.end_pitch - fly.start_pitch) * t_eased;
        if fly.elapsed >= fly.duration {
            self.fly_to = None;
            return false;
        }
        // Update elapsed in the struct (needs mutable access)
        if let Some(ref mut f) = self.fly_to {
            f.elapsed += dt;
        }
        true
    }

    fn forward_vector(&self) -> Vec3 {
        (self.target - self.eye_position()).normalize()
    }

    fn right_vector(&self) -> Vec3 {
        let forward = self.forward_vector();
        forward.cross(self.up).normalize()
    }

    fn up_vector(&self) -> Vec3 {
        let right = self.right_vector();
        self.up.cross(right).normalize()
    }
}

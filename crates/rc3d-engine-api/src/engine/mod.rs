use std::collections::HashSet;
use std::path::Path;

use rc3d_core::geometry_spec::{GeometrySpecRequestDocument, GeometrySpecResponseDocument};
use rc3d_core::math::Vec3;
use rc3d_core::{DisplayMode, EngineResult, NodeId, VisualStyle, VisualStyleLibrary};
use rc3d_gizmo::Gizmo;
use rc3d_render::{AdaptiveControl, Renderer};
use rc3d_scene::SceneGraph;

type PreRenderHook = Box<dyn FnMut(&mut Renderer)>;
type PickCallback = Box<dyn FnMut(&mut SceneGraph, NodeId, Vec3)>;
type PickHitCallback = Box<dyn FnMut(&mut SceneGraph, &rc3d_actions::PickHit)>;
type PanelMouseHook = Box<dyn Fn(f32, f32, u32, u32) -> bool>;
type PanelPointerHook = Box<dyn Fn(OverlayPointerPhase, f32, f32, u32, u32) -> bool>;

/// Pointer phase passed to [`Engine::panel_overlay_pointer_hook`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverlayPointerPhase {
    Press,
    Move,
    Release,
}

use crate::background::BackgroundSettings;
use crate::camera::CameraController;
use crate::fps_tracker::FpsTracker;
use crate::overlay::OverlayViewport;
use crate::refinement::{GeometryRefinementRuntime, RefinementApplyOutcome, RefinementBridge};
use crate::viewport::ViewportCameraSet;
use crate::world::World;

mod camera;
mod overlay;
mod pick;
mod render;
#[cfg(test)]
mod tests;

fn reclaim_retired_spec_revisions(
    runtime: &mut GeometryRefinementRuntime,
    collector: &mut rc3d_render::RenderCollector,
) {
    for (spec_id, keep_revision) in runtime.take_retired_revisions() {
        collector.retain_geometry_spec_revision(spec_id, keep_revision);
    }
}

/// Pump the host transport bridge on disjoint `Engine` fields so it can run
/// while `renderer` holds a mutable borrow of `self.renderer`.
fn pump_refinement_bridge_fields(
    runtime: &mut GeometryRefinementRuntime,
    graph: &mut SceneGraph,
    bridge: &mut Option<RefinementBridge>,
) {
    let Some(bridge) = bridge.as_mut() else {
        return;
    };
    let requests = runtime.take_requests();
    if !requests.is_empty() {
        (bridge.send)(requests);
    }
    let responses = (bridge.poll)();
    for response in responses {
        let _ = runtime.submit_response(graph, response);
    }
}

/// The main runtime facade: creates and manages all engine subsystems.
///
/// Users create an `Engine` with a window, load scenes, adjust settings,
/// and call `render()` each frame. The engine owns a [`World`], an optional
/// [`Renderer`], a [`CameraController`], and per-frame state trackers.
pub struct Engine {
    pub world: World,
    pub renderer: Option<Renderer>,
    pub controller: CameraController,
    pub viewport_cameras: ViewportCameraSet,
    /// Runtime screen-space refinement loop for GeometrySpec-backed nodes.
    pub geometry_refinement: GeometryRefinementRuntime,
    /// Optional host transport bridge for asynchronous refinement requests.
    pub refinement_bridge: Option<RefinementBridge>,
    pub fps: FpsTracker,

    /// When true, requests a redraw on every `AboutToWait` event, even when
    /// the scene is idle (no user interaction). Set to `true` for animated
    /// scenes or when polling external data. Default: `false`.
    pub continuous_redraw: bool,

    /// Adaptive quality control mode (Disabled, Locked, Dynamic).
    pub adaptive_control: AdaptiveControl,

    /// Optional callback that returns a string to display as an on-screen HUD
    /// overlay. The string is rendered at the top-left of each viewport.
    pub hud_text_hook: Option<Box<dyn Fn() -> String>>,

    /// Optional callback invoked by [`render`] just before the draw calls are
    /// submitted to the GPU. Use this to modify renderer state each frame
    /// (e.g. to inject custom uniforms or toggle debug overlays).
    pub pre_render_hook: Option<PreRenderHook>,

    /// Optional callback invoked when the user clicks on geometry in the
    /// scene. Receives the scene graph, the picked NodeId, and the
    /// world-space intersection point.
    pub on_pick: Option<PickCallback>,
    /// Called with the full pick hit (face / edge indices) after [`Self::pick_at`].
    pub on_pick_hit: Option<PickHitCallback>,
    /// Ray pick granularity. Default [`rc3d_actions::PickMode::Node`].
    pub pick_mode: rc3d_actions::PickMode,

    /// Optional keyboard event hook. Receives the physical key. Return `true`
    /// to request a redraw after handling the keypress.
    pub panel_overlay_key_hook: Option<Box<dyn Fn(winit::keyboard::PhysicalKey) -> bool>>,

    /// Optional mouse click hook for HUD overlay interaction.
    /// Receives (x, y, window_width, window_height). Return `true` to request
    /// a redraw after handling the click.
    pub panel_overlay_mouse_hook: Option<PanelMouseHook>,

    /// Optional pointer hook for HUD overlay and interactive viewport-handle
    /// drags (sliders, section-plane widget). Called on left-button press,
    /// cursor move, and left-button release. Return `true` to consume the
    /// pointer event (suppressing camera orbit and scene picking).
    pub panel_overlay_pointer_hook: Option<PanelPointerHook>,

    /// Nodes hidden from rendering (e.g. via editor Hide command).
    pub hidden_nodes: HashSet<NodeId>,

    /// Directional light nodes kept aligned with the active camera view
    /// (CAD camera headlight).
    pub camera_relative_lights: Vec<NodeId>,

    /// Named visual styles (HOOPS-style catalog) applied to subtrees.
    pub visual_styles: VisualStyleLibrary,

    /// Transform manipulator overlay (drawn from selection each frame).
    pub gizmo: Gizmo,

    /// Extra overlay line batches (section-plane widget, etc.) drawn with the gizmo.
    pub overlay_line_batches: Vec<(Vec<rc3d_render::LineVertex>, [f32; 4])>,
    /// Extra translucent overlay triangle batches (section-plane fill) drawn under overlay lines.
    pub overlay_triangle_batches: Vec<(Vec<rc3d_render::LineVertex>, [f32; 4])>,

    /// Shared pointer / modifier / click-vs-drag state for [`Self::handle_window_event`].
    pub input: crate::input_state::InputState,
    /// Last 3D film rect applied from the host (egui central hole).
    scene_region: rc3d_render::viewport::ViewportRect,
    /// Independent overlay worlds composited after the main film (nav cube, etc.).
    pub overlay_viewports: Vec<OverlayViewport>,
    pub compositor: rc3d_render::CompositorGraph,
    /// Timestamp of the previous camera smoothing step (frame pacing).
    last_camera_advance: Option<std::time::Instant>,
    /// Static-frame cache: whether the cached traversal output is reusable.
    traversal_cache_valid: bool,
    last_traversal_state_rev: u64,
    last_traversal_hidden: HashSet<NodeId>,
    last_traversal_materials_rev: u64,
    last_traversal_display_mode: DisplayMode,
    last_traversal_ghost: (bool, u32),
    last_traversal_xray: bool,
    last_traversal_collector_cache_rev: u64,
    /// Cache key for stereo eye matrices: (graph ptr, graph state revision, width, height).
    stereo_eyes_key: (usize, u64, u32, u32),
    /// Cache for whether the current scene graph contains a camera node:
    /// (graph ptr, graph state revision, has_camera).
    camera_node_cache: Option<(usize, u64, bool)>,
    /// Cache key for scene AABB used as camera clip bounds.
    clip_bounds_key: Option<(usize, u64)>,
    stereo_eyes_cache: Option<(
        rc3d_scene::node_data::StereoMode,
        Vec<rc3d_render::viewport::QuadViewEye>,
    )>,
    last_lod_camera_pos: Vec3,
    /// Cache key for gizmo/selection sync: (graph ptr, graph state revision).
    last_gizmo_sync_key: (usize, u64),
    /// Cached MarkupElement text lines for the HUD, keyed by (graph ptr, state rev).
    markup_text_key: (usize, u64),
    markup_text_cache: Vec<String>,
}

impl Engine {
    /// Create a new engine for the given window.
    ///
    /// Initializes the wgpu renderer (async via `pollster::block_on`),
    /// creates an empty scene graph, and sets up default camera and
    /// viewport state.
    pub fn new(window: &winit::window::Window) -> Self {
        let renderer = pollster::block_on(Renderer::new(window));
        let graph = SceneGraph::new();
        let world = World::new(graph);
        let controller = CameraController::new(Vec3::new(0.0, 0.0, 0.0), 5.0);
        Self {
            world,
            renderer: Some(renderer),
            controller,
            viewport_cameras: ViewportCameraSet::default(),
            geometry_refinement: GeometryRefinementRuntime::new(),
            refinement_bridge: None,
            fps: FpsTracker::new(120),
            continuous_redraw: false,
            adaptive_control: AdaptiveControl::Disabled,
            hud_text_hook: None,
            pre_render_hook: None,
            on_pick: None,
            on_pick_hit: None,
            pick_mode: rc3d_actions::PickMode::Node,
            panel_overlay_key_hook: None,
            panel_overlay_mouse_hook: None,
            panel_overlay_pointer_hook: None,
            hidden_nodes: HashSet::new(),
            camera_relative_lights: Vec::new(),
            visual_styles: VisualStyleLibrary::builtin(),
            gizmo: Gizmo::new(),
            overlay_line_batches: Vec::new(),
            overlay_triangle_batches: Vec::new(),
            input: {
                let s = window.inner_size();
                crate::input_state::InputState {
                    window_size: (s.width, s.height),
                    ..Default::default()
                }
            },
            scene_region: rc3d_render::viewport::ViewportRect {
                x: 0,
                y: 0,
                width: window.inner_size().width.max(1),
                height: window.inner_size().height.max(1),
            },
            overlay_viewports: Vec::new(),
            compositor: rc3d_render::CompositorGraph::identity(),
            last_camera_advance: Some(std::time::Instant::now()),
            traversal_cache_valid: false,
            last_traversal_state_rev: u64::MAX,
            last_traversal_hidden: HashSet::new(),
            last_traversal_materials_rev: u64::MAX,
            last_traversal_display_mode: DisplayMode::ShadedWithEdges,
            last_traversal_ghost: (false, 0),
            last_traversal_xray: false,
            last_traversal_collector_cache_rev: u64::MAX,
            stereo_eyes_key: (0, u64::MAX, 0, 0),
            camera_node_cache: None,
            clip_bounds_key: None,
            stereo_eyes_cache: None,
            last_lod_camera_pos: Vec3::new(f32::NAN, f32::NAN, f32::NAN),
            last_gizmo_sync_key: (0, u64::MAX),
            markup_text_key: (0, u64::MAX),
            markup_text_cache: Vec::new(),
        }
    }

    pub fn visual_styles(&self) -> &VisualStyleLibrary {
        &self.visual_styles
    }

    pub fn visual_styles_mut(&mut self) -> &mut VisualStyleLibrary {
        &mut self.visual_styles
    }

    /// Align a directional light node with the active camera view each frame.
    /// The node's `direction` is refreshed to the camera travel direction.
    pub fn attach_camera_headlight(&mut self, node: NodeId) {
        if !self.camera_relative_lights.contains(&node) {
            self.camera_relative_lights.push(node);
        }
    }

    /// Apply a catalog style to a Separator (or any node). Returns false if unknown.
    pub fn apply_visual_style(&mut self, id: NodeId, name: &str) -> bool {
        let Some(style) = self.visual_styles.get(name).cloned() else {
            return false;
        };
        self.world.graph.apply_visual_style(id, &style);
        true
    }

    pub fn register_visual_style(&mut self, style: VisualStyle) {
        self.visual_styles.register(style);
    }

    /// Resolve PMI names on every `AnnotationSet` and stamp unbound points.
    pub fn bind_scene_pmi(&mut self) -> usize {
        self.world.graph.bind_pmi()
    }

    /// Append a JSON PMI sidecar to `set_id` and apply bindings.
    pub fn apply_pmi_json(&mut self, set_id: NodeId, json: &str) -> Result<usize, String> {
        let doc = rc3d_scene::PmiDocument::from_json(json).map_err(|e| e.to_string())?;
        Ok(rc3d_scene::apply_pmi_document(&mut self.world.graph, set_id, &doc))
    }

    /// Apply `name` to the current selection, or to scene roots if nothing is selected.
    pub fn apply_visual_style_to_selected(&mut self, name: &str) -> usize {
        let selected: Vec<NodeId> = self.world.graph.selected_nodes().iter().copied().collect();
        let targets = if selected.is_empty() {
            self.world.graph.roots().to_vec()
        } else {
            selected
        };
        let mut n = 0;
        for id in targets {
            if self.apply_visual_style(id, name) {
                n += 1;
            }
        }
        n
    }

    /// Set the global display mode (Shaded, Flat, Wireframe, etc.).
    pub fn set_display_mode(&mut self, mode: DisplayMode) {
        if let Some(ref mut r) = self.renderer {
            r.set_display_mode(mode);
        }
    }

    /// HOOPS Isolate/Ghost: selected stays shaded; unselected filled draws
    /// become translucent. No-op when the selection is empty.
    pub fn set_ghost_unselected(&mut self, enabled: bool) {
        if let Some(ref mut r) = self.renderer {
            r.set_ghost_unselected(enabled);
        }
    }

    pub fn set_ghost_opacity(&mut self, opacity: f32) {
        if let Some(ref mut r) = self.renderer {
            r.set_ghost_opacity(opacity);
        }
    }

    /// Weighted blended OIT for overlapping transparent / ghost / transmission draws.
    /// Default is on; disable to fall back to painter's algorithm.
    pub fn set_wboit(&mut self, enabled: bool) {
        if let Some(ref mut r) = self.renderer {
            r.set_wboit(enabled);
        }
    }

    /// HOOPS X-ray: all filled geometry translucent with crease edges kept.
    pub fn set_xray_mode(&mut self, enabled: bool) {
        if let Some(ref mut r) = self.renderer {
            r.set_xray_mode(enabled);
        }
    }

    /// Configure the background (solid color, gradient, or HDR image).
    pub fn set_background(&mut self, bg: BackgroundSettings) {
        if let Some(ref mut r) = self.renderer {
            r.set_background(bg.into());
        }
    }

    /// Update post-processing effect parameters (vignette, chromatic aberration,
    /// bloom strength, film grain).
    pub fn set_post_effects(&mut self, vignette: f32, chromatic: f32, bloom: f32, grain: f32) {
        if let Some(ref mut r) = self.renderer {
            r.set_post_effect_params(vignette, chromatic, bloom, grain);
        }
    }

    /// Halftone / glitch stylize (three.js HalftonePass / GlitchPass analog).
    pub fn set_post_stylize(&mut self, halftone: f32, glitch: f32) {
        if let Some(ref mut r) = self.renderer {
            r.set_post_stylize(halftone, glitch);
        }
    }

    /// Set the adaptive quality control mode.
    ///
    /// `AdaptiveControl::Disabled` locks quality at High.
    /// `AdaptiveControl::Dynamic { allow_downgrade: true }` enables automatic
    /// quality downgrades based on frame time.
    pub fn set_adaptive_quality(&mut self, mode: AdaptiveControl) {
        self.adaptive_control = mode;
    }

    /// Replace the current scene graph.
    ///
    /// This replaces the entire scene. To merge an imported scene into the
    /// existing graph, use [`import`](Self::import) instead.
    pub fn load_scene(&mut self, graph: SceneGraph) {
        self.world.graph = graph;
        self.camera_node_cache = None;
        self.clip_bounds_key = None;
        self.geometry_refinement.clear();
        self.refinement_bridge = None;
        crate::import::resolve_file_nodes(&mut self.world.graph);
        self.world.collector.invalidate_mesh_cache();
        self.world.invalidate_caches(self.renderer.as_mut().unwrap());
        self.traversal_cache_valid = false;
    }

    /// Mutable access to the scene graph.
    pub fn scene_mut(&mut self) -> &mut SceneGraph {
        &mut self.world.graph
    }

    /// Immutable access to the scene graph.
    pub fn scene(&self) -> &SceneGraph {
        &self.world.graph
    }

    /// Import a 3D file (STL, OBJ, glTF/GLB, FBX, IV) into the scene graph.
    ///
    /// The imported geometry is wrapped in a new `Separator` node at the root.
    /// Returns the [`NodeId`] of that separator.
    pub fn import(&mut self, path: impl AsRef<Path>) -> EngineResult<NodeId> {
        crate::import::import_file(&mut self.world.graph, path)
    }

    /// Mutable access to the camera controller (orbit/pan/zoom).
    pub fn camera_mut(&mut self) -> &mut CameraController {
        &mut self.controller
    }

    /// Immutable access to the camera controller.
    pub fn camera(&self) -> &CameraController {
        &self.controller
    }

    /// Access the runtime GeometrySpec refinement loop bindings and settings.
    pub fn geometry_refinement(&self) -> &GeometryRefinementRuntime {
        &self.geometry_refinement
    }

    /// Mutable access to the runtime GeometrySpec refinement loop.
    pub fn geometry_refinement_mut(&mut self) -> &mut GeometryRefinementRuntime {
        &mut self.geometry_refinement
    }

    /// Take asynchronous refinement requests for dispatch to a worker thread,
    /// IPC endpoint, or geometry kernel process.
    pub fn take_refinement_requests(&mut self) -> Vec<GeometrySpecRequestDocument> {
        self.geometry_refinement.take_requests()
    }

    /// Feed one refinement response back into the scene graph and reclaim the
    /// superseded decoded revision from the render cache.
    pub fn submit_refinement_response(
        &mut self,
        response: GeometrySpecResponseDocument,
    ) -> RefinementApplyOutcome {
        let outcome = self
            .geometry_refinement
            .submit_response(&mut self.world.graph, response);
        self.reclaim_retired_spec_revisions();
        outcome
    }

    fn reclaim_retired_spec_revisions(&mut self) {
        reclaim_retired_spec_revisions(&mut self.geometry_refinement, &mut self.world.collector);
    }

    /// Install a host transport bridge for asynchronous refinement.
    pub fn set_refinement_bridge(&mut self, bridge: RefinementBridge) {
        self.refinement_bridge = Some(bridge);
    }
}

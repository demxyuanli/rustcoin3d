mod types;
mod helpers;
mod internals;
mod skinning;
mod resource_lifecycle;
mod frame_scheduler;
mod pass_orchestration;
mod presentation;
mod section_caps;
mod overlay_viewport;
mod tier;
mod init;
mod fx_init;
mod config;
mod targets;
mod accessors;

pub use types::*;
pub use internals::CadDisplayTier;

use std::path::PathBuf;

use crate::ibl::IblPreset;
use crate::settings::RenderSettings;
use self::internals::{FrameState, GpuInternals};
use self::tier::CadLookSnapshot;
use rc3d_core::DisplayMode;

const PERFORMANCE_MODE_TRIANGLE_THRESHOLD: u64 = 5_000_000;
const CLUSTER_PIPELINE_GENERATION: u32 = 5;

pub struct Renderer {
    // ── One-time config ──
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub surface: wgpu::Surface<'static>,
    pub config: wgpu::SurfaceConfiguration,
    wireframe_supported: bool,

    // ── Settings tier ──
    pub(crate) settings: RenderSettings,

    // Feature toggles (kept pub for transition)
    pub enable_taa: bool,
    pub enable_motion_blur: bool,
    pub enable_ssr: bool,
    pub enable_color_grading: bool,
    pub enable_dof: bool,
    pub enable_volumetric_fog: bool,
    pub volumetric_fog_settings: VolumetricFogSettings,
    pub enable_cluster_lights: bool,
    pub enable_omni_shadows: bool,
    pub enable_ldr_fxaa: bool,
    /// Enable SMAA (Subpixel Morphological Anti-Aliasing) instead of FXAA.
    /// Mutually exclusive with enable_ldr_fxaa for LDR path.
    pub enable_ldr_smaa: bool,
    /// Enable 4x hardware MSAA on the live LDR scene target (mutually exclusive with FXAA/SMAA).
    pub enable_ldr_msaa: bool,
    /// Whether the adapter/swapchain format supports 4x MSAA with resolve.
    pub(crate) msaa_supported: bool,
    pub enable_ssao: bool,
    pub enable_bloom: bool,
    pub hdr_post_processing: bool,
    /// Enable WBOIT (Weighted Blended Order-Independent Transparency) for
    /// transparent objects instead of traditional back-to-front alpha blend.
    /// Works on both LDR (CAD) and HDR shade targets.
    pub enable_wboit: bool,
    pub global_display_mode: DisplayMode,
    /// Display mode explicitly chosen by the user (may differ from global_display_mode
    /// when a tier forces flat shading). Used to restore the user's choice when leaving
    /// a flat-shading tier.
    user_display_mode: DisplayMode,
    /// Effective CAD tier: allow CSM shadow pass when geometry/display mode allow it.
    pub(crate) tier_wants_shadow: bool,
    /// User override for shadow rendering. When `Some`, re-applying the CAD tier or
    /// compositor look keeps the explicit user choice instead of resetting it.
    pub(crate) shadow_override: Option<bool>,
    /// Effective CAD tier: allow outline/edge overlay passes when display mode allows it.
    pub(crate) tier_wants_edges: bool,
    /// When true, edge overlay uses all triangle edges (wireframe) instead of feature edges.
    pub wireframe_overlay: bool,
    pub grid_enabled: bool,
    /// Work-plane grid configuration (plane, kind, draw mode, colors).
    pub grid_settings: crate::grid::GridSettings,
    /// Draw the world-origin XYZ trihedron in the scene overlay.
    pub show_origin_trihedron: bool,
    /// World-space length of each origin trihedron axis.
    pub origin_trihedron_size: f32,
    /// Scale the origin trihedron up with the loaded scene bounds.
    pub origin_trihedron_auto_fit: bool,
    /// Render-space axis directions for X (red), Y (green) and Z (blue).
    pub origin_trihedron_axes: [[f32; 3]; 3],
    /// Datum reference plane overlays (XY / XZ / YZ).
    pub reference_planes: crate::reference_planes::ReferencePlanesSettings,
    /// Scene bounds used to auto-fit reference overlays (grid/datum planes).
    pub reference_scene_bounds: Option<rc3d_core::aabb::Aabb>,
    /// Draw marker crosses at mesh vertex nodes (`MeshVS_DA_DisplayNodes`).
    pub show_mesh_nodes: bool,
    /// Force OCCT `Graphic3d_NOM_PLASTER`-style matte shading in PBR/Phong
    /// (metallic 0, roughness 0.95, near-zero specular glossiness).
    pub cad_plaster_shading: bool,
    /// Per-frame marker geometry derived from mesh draw calls.
    pub(crate) node_marker_lines: Vec<crate::vertex::LineVertex>,
    pub hud_enabled: bool,
    /// Pixel region used as the 3D film (egui central hole). Full surface when unset.
    pub scene_region: crate::viewport::ViewportRect,
    /// Isolated overlay worlds (nav cube, etc.) rendered to offscreen tiles then composited.
    pub(crate) overlay_pass: bool,
    /// Screen-space blit destinations aligned with `gpu.overlay_tiles`.
    pub(crate) overlay_blit_rects: Vec<crate::viewport::ViewportRect>,
    /// Size of the color target for the pass currently being encoded.
    pub(crate) pass_target_size: (u32, u32),
    /// True when the caller (Engine static-frame fast path) guarantees the
    /// draw-call slice and camera are unchanged from the previous frame. Consumed
    /// by the next render pass so culling/sorting caches are only reused on proof
    /// of unchanged inputs.
    pub scene_input_static: bool,
    /// Cached CubeCamera probe descriptors keyed by (scene ptr, scene revision).
    pub(crate) cube_camera_probe_key: (usize, u64),
    pub(crate) cube_camera_probes: Vec<crate::cube_camera::ProbeDesc>,
    /// Cached section cut-contour geometry buffers (keyed by plane + draw identities).
    pub(crate) section_contour_cache: section_caps::SectionContourCache,
    pub outline_width: f32,
    /// Selection/bbox outline color. Default: orange.
    pub outline_color: [f32; 4],
    /// Additive fill tint strength on selected pixels (0 disables). Default 0.22.
    pub selection_fill_opacity: f32,
    /// Additive fill tint color for selected faces. Default: Mayo/OCCT sky blue (#80C8FF).
    pub selection_fill_color: [f32; 4],
    /// Feature edge color (ShadedWithEdges / FlatWithEdge). Default: dark charcoal.
    pub feature_edge_color: [f32; 4],
    /// Feature / wireframe edge core width in pixels (0.5..=6.0). Default: 1.0.
    pub feature_edge_width: f32,
    /// RGBA for section cut-contour lines on clipped solids. Default: near-black charcoal.
    pub section_contour_color: [f32; 4],
    /// Core width in pixels for section cut-contour lines (0.5..=6.0). Default: 1.0.
    pub section_contour_width: f32,
    /// Draw cut-contour lines around section caps. Default: true.
    pub section_contours_enabled: bool,
    /// Tint section caps with each cut part's own material color (OCCT/Mayo
    /// `SetUseObjectMaterial(true)`) instead of the single cap style color.
    pub section_cap_use_object_material: bool,
    /// Full wireframe overlay edge color. Default: dark blue.
    pub wireframe_edge_color: [f32; 4],
    /// Occluded HiddenLine dashes (Fast HLR). Default: mid gray.
    pub hidden_edge_color: [f32; 4],
    /// Unlit HiddenLine face fill (paper). Default: dark gray.
    pub hidden_line_fill_color: [f32; 4],
    /// Face fill color for flat-shading mode. When `Some`, overrides material color.
    pub flat_face_color: Option<[f32; 4]>,
    /// Resolution scale factor during interaction (0.25..1.0). Default 0.5 = 50% per axis.
    pub interaction_render_scale: f32,
    /// When true, use screen-space edge detection instead of geometry edges during interaction.
    pub screen_space_edges: bool,
    /// When true, skip depth prepass during interaction.
    pub skip_prepass_interaction: bool,
    /// Sobel gradient threshold for screen-space edge detection (depth units). Default 0.015.
    pub ss_edge_threshold: f32,
    pub xray_mode: bool,
    /// HOOPS Isolate/Ghost: unselected filled geometry is drawn translucent.
    pub ghost_unselected: bool,
    pub ghost_opacity: f32,
    /// World-space gizmo line batches (Engine / editor overlay).
    pub gizmo_line_batches: Vec<(Vec<crate::vertex::LineVertex>, [f32; 4])>,
    /// World-space translucent triangles drawn under gizmo lines (section widget fill).
    pub gizmo_triangle_batches: Vec<(Vec<crate::vertex::LineVertex>, [f32; 4])>,
    /// Depth of field: world-space focus distance (default 5.0).
    pub dof_focus_distance: f32,
    /// Depth of field: lens aperture size (default 2.0).
    pub dof_aperture: f32,
    pub screen_space_selection_outline: bool,
    pub ibl_preset: IblPreset,
    /// Optional equirectangular HDR/image used as the IBL environment map.
    ibl_env_path: Option<PathBuf>,
    pub post_fx_params: crate::post_processor::PostEffectParams,

    /// When true, the renderer skips expensive passes (shadows, edges, SSAO)
    /// even below the triangle threshold. Set by the app during camera orbit/pan/zoom.
    pub interaction_active: bool,

    /// Set when `set_display_tier` runs: tier-driven toggles are enforced each frame via
    /// `reapply_cad_tier_constraints` so display mode / HDR / post paths cannot bypass CAD tier.
    pub(crate) cad_tier_authoritative: bool,

    // ── Frame state tier ──
    pub(crate) frame: FrameState,

    // ── Profiler tier ──
    pub gpu_timer: crate::profiler::GpuTimer,
    pub cpu_span: crate::profiler::CpuSpanCollector,

    // ── Render cache tier ──
    pub draw_cache: crate::flat_draw_cache::FlatDrawCache,
    pub texture_table: crate::global_tables::TexturePathTable,
    pub texture_streamer: crate::texture_streaming::TextureStreamer,

    // ── Material bind group cache ──
    /// Cached PBR material bind group, keyed by hash of (albedo, normal, mr, emissive, occlusion) texture IDs.
    pub(crate) last_material_bg_key: u64,
    pub(crate) last_material_bg: Option<wgpu::BindGroup>,

    // ── Light-set table (populated by traversal, consumed by passes) ──
    pub(crate) light_sets: crate::light_set::LightSetTable,

    pub(crate) compositor_enabled: bool,
    pub(crate) compositor_graph: crate::compositor::CompositorGraph,
    cad_look_snapshot: Option<CadLookSnapshot>,

    // ── GPU internals tier ──
    pub(crate) gpu: GpuInternals,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AdaptiveControl {
    Disabled,
    Locked,
    Dynamic { allow_downgrade: bool },
}

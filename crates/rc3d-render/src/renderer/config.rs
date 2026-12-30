use std::path::PathBuf;

use rc3d_core::DisplayMode;

use super::init::resolve_studio_hdr_path;
use super::internals::CadDisplayTier;
use super::{AdaptiveControl, Renderer};
use crate::adaptive_quality::AdaptiveQuality;
use crate::ibl::IblPreset;
use crate::material_library::MaterialLibrary;
use crate::settings::RenderSettings;
use crate::viewport::ViewportLayout;

impl Renderer {
    /// Replace the light-set table (populated during scene traversal).
    pub fn set_light_sets(&mut self, table: crate::light_set::LightSetTable) {
        self.light_sets = table;
    }

    /// Upload L2 SH irradiance probe (last probe wins; intensity 0 disables).
    pub fn set_light_probe(&mut self, sh_l2: [[f32; 4]; 9], intensity: f32) {
        self.gpu.sh_l2 = sh_l2;
        self.gpu.sh_intensity = [intensity.max(0.0), 0.0, 0.0, 0.0];
    }

    /// Call after LOD scan to update auto-detection state.
    pub fn note_lod_scan(&mut self, lod_count: usize) {
        if lod_count > 0 {
            self.frame.has_lod_nodes = true;
            self.frame.lod_scan_frames_since_seen = 0;
        } else if self.frame.lod_scan_frames_since_seen >= 2 {
            self.frame.has_lod_nodes = false;
        } else {
            self.frame.lod_scan_frames_since_seen += 1;
        }
    }

    /// Whether the scene contains LOD nodes (fast-path skip when false).
    pub fn has_lod_nodes(&self) -> bool {
        self.frame.has_lod_nodes
    }

    /// Enable parallel scene traversal using rayon thread pool.
    /// Best for scenes with 10K+ objects and multiple dirty subtrees.
    pub fn set_parallel_traversal(&mut self, enabled: bool) {
        self.frame.parallel_traversal_enabled = enabled;
    }

    pub fn parallel_traversal_enabled(&self) -> bool {
        self.frame.parallel_traversal_enabled
    }

    pub fn gpu_culling_enabled(&self) -> bool {
        self.gpu.gpu_cull_enabled
    }

    /// Toggle GPU frustum culling. First enable allocates cull buffers.
    pub fn set_gpu_culling(&mut self, enabled: bool) {
        if enabled {
            if self.gpu.gpu_cull_pass.is_none() {
                let max = self.gpu.max_gpu_cull_objects.max(4096);
                self.enable_gpu_culling(max);
            } else {
                self.gpu.gpu_cull_enabled = true;
            }
        } else {
            self.gpu.gpu_cull_enabled = false;
        }
    }

    pub fn csm_shadow_params(&self) -> (u32, u32) {
        self.gpu
            .csm_shadow
            .as_ref()
            .map(|c| (c.resolution, c.cascade_count))
            .unwrap_or((2048, 4))
    }

    /// Enable GPU compute culling with buffers sized for max_objects.
    pub fn enable_gpu_culling(&mut self, max_objects: u64) {
        let stride = std::mem::size_of::<crate::vertex::GpuObjectTransform>() as u64;
        self.gpu.transform_buffer = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("GPU Cull Transforms"),
            size: stride * max_objects,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        self.gpu.indirect_args_buffer = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("GPU Cull Indirect"),
            size: std::mem::size_of::<wgpu::util::DrawIndirectArgs>() as u64 * 4096,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        }));
        self.gpu.instance_indices_buffer = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("GPU Cull Indices"),
            size: 4 * max_objects,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        }));
        self.gpu.frustum_uniform = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Frustum Uniform"),
            size: crate::gpu_culling::FRUSTUM_UNIFORM_SIZE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        let cull_pass = crate::gpu_culling::GpuCullPass::new(&self.device);
        let bg = cull_pass.create_bind_group(
            &self.device,
            self.gpu.transform_buffer.as_ref().unwrap(),
            self.gpu.indirect_args_buffer.as_ref().unwrap(),
            self.gpu.frustum_uniform.as_ref().unwrap(),
            self.gpu.instance_indices_buffer.as_ref().unwrap(),
        );
        self.gpu.gpu_cull_staging = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("GPU Cull Readback"),
            size: 4 + 4 * max_objects, // count (u32) + indices (u32 each)
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        }));
        self.gpu.gpu_cull_pass = Some(cull_pass);
        self.gpu.gpu_cull_bg = Some(bg);
        self.gpu.gpu_cull_enabled = true;
        self.gpu.max_gpu_cull_objects = max_objects;
    }

    pub fn set_screen_space_selection_outline(&mut self, enabled: bool) {
        self.screen_space_selection_outline = enabled;
    }

    /// Mark the draw-call list and camera as identical to the previous frame.
    /// Consumed by the next frame scheduler to reuse culling/sort results.
    pub fn set_scene_input_static(&mut self, value: bool) {
        self.scene_input_static = value;
    }

    pub fn set_ldr_fxaa(&mut self, enabled: bool) {
        self.enable_ldr_fxaa = enabled;
        if enabled {
            self.enable_ldr_smaa = false;
            self.enable_ldr_msaa = false;
            self.drop_msaa_targets();
        }
        self.gpu.ldr_shade_tex = None;
        self.gpu.ldr_shade_view = None;
    }

    /// Enable SMAA (two-pass edge detection + morphological blend) for the
    /// LDR film path; mutually exclusive with FXAA/MSAA.
    pub fn set_ldr_smaa(&mut self, enabled: bool) {
        self.enable_ldr_smaa = enabled;
        if enabled {
            self.enable_ldr_fxaa = false;
            self.enable_ldr_msaa = false;
            self.drop_msaa_targets();
        }
        self.gpu.ldr_shade_tex = None;
        self.gpu.ldr_shade_view = None;
        self.gpu.smaa_edge_tex = None;
        self.gpu.smaa_edge_view = None;
    }

    /// Enable 4x hardware MSAA on the live LDR scene target; mutually exclusive
    /// with the post-process LDR FXAA/SMAA paths. Ignored when the adapter lacks
    /// 4x multisample color/depth support.
    pub fn set_ldr_msaa(&mut self, enabled: bool) {
        let enabled = enabled && self.msaa_supported();
        self.enable_ldr_msaa = enabled;
        if enabled {
            self.enable_ldr_fxaa = false;
            self.enable_ldr_smaa = false;
        } else {
            self.drop_msaa_targets();
        }
    }

    /// Batch-apply render settings (HOOPS HPS::RenderingMode style).
    pub fn apply_settings(&mut self, settings: RenderSettings) {
        self.hdr_post_processing = settings.post_effect.hdr;
        self.enable_taa = settings.post_effect.taa;
        self.enable_motion_blur = settings.post_effect.motion_blur;
        self.enable_ssr = settings.post_effect.ssr;
        self.enable_color_grading = settings.post_effect.color_grading;
        self.enable_dof = settings.post_effect.dof;
        self.enable_volumetric_fog = settings.post_effect.volumetric_fog;
        self.enable_ldr_smaa = settings.post_effect.ldr_smaa;
        self.enable_ldr_msaa = settings.post_effect.ldr_msaa && self.msaa_supported();
        self.enable_ldr_fxaa = settings.post_effect.ldr_fxaa
            && !self.enable_ldr_smaa
            && !self.enable_ldr_msaa;
        self.enable_cluster_lights = settings.lighting.cluster_lights;
        self.enable_omni_shadows = settings.lighting.omni_shadows;
        self.set_ibl_preset(settings.lighting.ibl_preset);
        self.global_display_mode = settings.display.display_mode;
        self.user_display_mode = settings.display.display_mode;
        self.clamp_global_display_mode_for_flat_shading_tier();
        self.grid_enabled = settings.display.grid_enabled;
        self.hud_enabled = settings.display.hud_enabled;
        self.outline_width = settings.display.outline_width;
        self.outline_color = settings.display.outline_color;
        self.selection_fill_opacity = settings.display.selection_fill_opacity.clamp(0.0, 1.0);
        self.selection_fill_color = settings.display.selection_fill_color;
        self.feature_edge_color = settings.display.feature_edge_color;
        self.feature_edge_width = settings.display.feature_edge_width.clamp(0.5, 6.0);
        self.xray_mode = settings.display.xray_mode;
        self.ghost_unselected = settings.display.ghost_unselected;
        self.ghost_opacity = settings.display.ghost_opacity;
        self.screen_space_selection_outline = settings.display.screen_space_selection_outline;
        if settings.display.vsync_enabled != self.is_vsync_enabled() {
            self.set_vsync(settings.display.vsync_enabled);
        }
        if !self.hdr_post_processing {
            self.gpu.post_fx = None;
        } else {
            self.ensure_post_fx_targets();
        }
        if !self.enable_ldr_fxaa && !self.enable_ldr_smaa && !self.enable_ldr_msaa {
            self.gpu.ldr_shade_tex = None;
            self.gpu.ldr_shade_view = None;
            self.gpu.smaa_edge_tex = None;
            self.gpu.smaa_edge_view = None;
        }
        if !self.enable_ldr_msaa {
            self.drop_msaa_targets();
        }
        // Performance settings
        self.set_parallel_traversal(settings.performance.parallel_traversal);
        if settings.performance.mesh_pool_capacity > 0 {
            self.gpu.assets.enable_mesh_pool(settings.performance.mesh_pool_capacity);
            if let Some(ref mut pool) = self.gpu.assets.mesh_pool {
                pool.set_max_bytes(settings.performance.mesh_pool_max_mb * 1024 * 1024);
            }
        }
        self.settings = settings;
    }

    /// Read-only snapshot of current settings.
    pub fn settings(&self) -> &RenderSettings {
        &self.settings
    }

    pub fn vsync_enabled(&self) -> bool {
        matches!(self.config.present_mode, wgpu::PresentMode::AutoVsync)
    }

    fn is_vsync_enabled(&self) -> bool {
        self.vsync_enabled()
    }

    pub fn set_display_mode(&mut self, mode: DisplayMode) {
        self.user_display_mode = mode;
        self.global_display_mode = mode;
        self.clamp_global_display_mode_for_flat_shading_tier();
    }

    pub fn display_tier(&self) -> CadDisplayTier {
        self.gpu.effective_tier
    }

    /// User-requested CAD tier (before interaction-time degradation).
    pub fn requested_display_tier(&self) -> CadDisplayTier {
        self.gpu.requested_tier
    }

    /// RGBA for mesh outline pass and selection edge/bbox lines. Default: orange [1.0, 0.5, 0.0, 1.0].
    pub fn set_outline_color(&mut self, rgba: [f32; 4]) {
        self.outline_color = rgba;
    }

    /// Additive selection fill tint strength (matches OCCT selected-face fill highlight).
    pub fn set_selection_fill_opacity(&mut self, opacity: f32) {
        self.selection_fill_opacity = opacity.clamp(0.0, 1.0);
    }

    /// Additive fill tint color for selected faces (occluded pixels excluded).
    pub fn set_selection_fill_color(&mut self, rgba: [f32; 4]) {
        self.selection_fill_color = rgba;
    }

    /// RGBA for feature (crease) edges in ShadedWithEdges / FlatWithEdge modes. Default: dark charcoal.
    pub fn set_feature_edge_color(&mut self, rgba: [f32; 4]) {
        self.feature_edge_color = rgba;
    }

    /// Core width in pixels for AA feature and wireframe edges (0.5..=6.0). Default: 1.0.
    pub fn set_feature_edge_width(&mut self, width: f32) {
        self.feature_edge_width = width.clamp(0.5, 6.0);
    }

    /// RGBA for section cut-contour lines. Default: near-black charcoal.
    pub fn set_section_contour_color(&mut self, rgba: [f32; 4]) {
        self.section_contour_color = rgba;
    }

    /// Core width in pixels for section cut-contour lines (0.5..=6.0). Default: 1.0.
    pub fn set_section_contour_width(&mut self, width: f32) {
        self.section_contour_width = width.clamp(0.5, 6.0);
    }

    /// Toggle section cut-contour lines around section caps. Default: true.
    pub fn set_section_contours_enabled(&mut self, enabled: bool) {
        self.section_contours_enabled = enabled;
    }

    /// Use each cut part's own material color for section caps (Mayo-style
    /// `SetUseObjectMaterial(true)`). When false, the section cap style color
    /// tints every part uniformly.
    pub fn set_section_cap_object_material(&mut self, enabled: bool) {
        self.section_cap_use_object_material = enabled;
    }

    /// RGBA for full wireframe overlay edges (F5). Default: dark blue.
    pub fn set_wireframe_edge_color(&mut self, rgba: [f32; 4]) {
        self.wireframe_edge_color = rgba;
    }

    /// RGBA for Fast Hidden Line dashed occluded edges. Default: mid gray.
    pub fn set_hidden_edge_color(&mut self, rgba: [f32; 4]) {
        self.hidden_edge_color = rgba;
    }

    /// Override face fill color in flat-shading mode. `None` uses material color. Default: `None`.
    pub fn set_flat_face_color(&mut self, rgba: Option<[f32; 4]>) {
        self.flat_face_color = rgba;
    }

    /// Set feature edge crease angle in degrees. Default: 12°.
    /// Lower values include more edges (smoother surfaces show more structure).
    /// Takes effect on next scene traversal (mesh cache rebuild).
    pub fn set_feature_edge_crease_angle(&mut self, deg: f32) {
        crate::render_action::set_feature_crease_angle(deg);
    }

    /// Set interaction render scale (0.25..1.0). Default: 0.5.
    /// Lower = faster interaction but softer image. 1.0 = no scaling.
    pub fn set_interaction_render_scale(&mut self, scale: f32) {
        self.interaction_render_scale = scale.clamp(0.25, 1.0);
    }

    /// Enable screen-space edge detection during interaction (replaces geometry edges).
    pub fn set_screen_space_edges(&mut self, enabled: bool) {
        self.screen_space_edges = enabled;
    }

    /// Set Sobel gradient threshold for screen-space edge detection. Default: 0.015.
    /// Higher = fewer detected edges.
    pub fn set_ss_edge_threshold(&mut self, threshold: f32) {
        self.ss_edge_threshold = threshold;
    }

    pub fn set_taa(&mut self, enabled: bool) {
        self.enable_taa = enabled;
    }

    pub fn set_motion_blur(&mut self, enabled: bool) {
        self.enable_motion_blur = enabled;
    }

    pub fn set_ssr(&mut self, enabled: bool) {
        self.enable_ssr = enabled;
    }

    pub fn set_color_grading(&mut self, enabled: bool) {
        self.enable_color_grading = enabled;
    }

    pub fn set_dof(&mut self, enabled: bool) {
        self.enable_dof = enabled;
    }

    pub fn set_volumetric_fog(&mut self, enabled: bool) {
        self.enable_volumetric_fog = enabled;
    }

    pub fn set_cluster_lights(&mut self, enabled: bool) {
        self.enable_cluster_lights = enabled;
    }

    pub fn set_omni_shadows(&mut self, enabled: bool) {
        self.enable_omni_shadows = enabled;
    }

    pub fn set_grid_enabled(&mut self, enabled: bool) {
        self.grid_enabled = enabled;
    }

    pub fn set_grid_settings(&mut self, settings: crate::grid::GridSettings) {
        self.grid_settings = settings;
    }

    pub fn set_show_origin_trihedron(&mut self, enabled: bool) {
        self.show_origin_trihedron = enabled;
    }

    pub fn set_origin_trihedron_size(&mut self, size: f32) {
        self.origin_trihedron_size = size.max(1e-3);
    }

    pub fn set_origin_trihedron_auto_fit(&mut self, enabled: bool) {
        self.origin_trihedron_auto_fit = enabled;
    }

    pub fn set_origin_trihedron_axes(&mut self, axes: [[f32; 3]; 3]) {
        self.origin_trihedron_axes = axes;
    }

    pub fn set_reference_planes(&mut self, settings: crate::reference_planes::ReferencePlanesSettings) {
        self.reference_planes = settings;
    }

    /// Scene bounds (render space) used to auto-fit reference overlays.
    pub fn set_reference_scene_bounds(&mut self, bounds: Option<rc3d_core::aabb::Aabb>) {
        self.reference_scene_bounds = bounds;
    }

    pub fn reference_planes(&self) -> &crate::reference_planes::ReferencePlanesSettings {
        &self.reference_planes
    }

    pub fn set_show_mesh_nodes(&mut self, enabled: bool) {
        self.show_mesh_nodes = enabled;
        if !enabled {
            self.node_marker_lines.clear();
        }
    }

    pub fn set_cad_plaster_shading(&mut self, enabled: bool) {
        self.cad_plaster_shading = enabled;
    }

    /// Enable or disable the CSM shadow pass. OCCT CAD viewers shade with a
    /// camera headlight and no shadow maps; turn this off to match that look.
    /// The explicit toggle persists across per-frame CAD tier re-application.
    pub fn set_shadows_enabled(&mut self, enabled: bool) {
        self.shadow_override = Some(enabled);
        self.tier_wants_shadow = enabled;
    }

    pub fn set_hud_enabled(&mut self, enabled: bool) {
        self.hud_enabled = enabled;
    }

    pub fn set_materials(&mut self, materials: MaterialLibrary) {
        self.gpu.materials = materials;
    }

    pub fn set_xray_mode(&mut self, enabled: bool) {
        self.xray_mode = enabled;
    }

    pub fn set_ghost_unselected(&mut self, enabled: bool) {
        self.ghost_unselected = enabled;
    }

    pub fn set_ghost_opacity(&mut self, opacity: f32) {
        self.ghost_opacity = opacity.clamp(0.02, 0.95);
    }

    pub fn set_outline_width(&mut self, width: f32) {
        self.outline_width = width;
    }

    // ── Internal accessors for render_passes (pub(crate)) ──
    pub fn viewport_layout(&self) -> &ViewportLayout {
        &self.frame.viewport_layout
    }
    pub fn viewport_layout_mut(&mut self) -> &mut ViewportLayout {
        &mut self.frame.viewport_layout
    }

    /// Update post-processing effect parameters at runtime.
    /// Exposure is managed separately by auto_exposure and written per-frame.
    pub fn set_post_effect_params(&mut self, vignette: f32, chromatic: f32, bloom_str: f32, grain: f32) {
        self.post_fx_params.vignette = vignette;
        self.post_fx_params.chromatic = chromatic;
        self.post_fx_params.bloom_str = bloom_str;
        self.post_fx_params.grain = grain;
        self.upload_post_fx_params();
    }

    pub fn set_post_stylize(&mut self, halftone: f32, glitch: f32) {
        self.post_fx_params.halftone = halftone;
        self.post_fx_params.glitch = glitch;
        self.upload_post_fx_params();
    }

    pub(crate) fn upload_post_fx_params(&self) {
        self.queue.write_buffer(
            &self.gpu.post_fx_pipelines.post_params_buf,
            0,
            bytemuck::bytes_of(&self.post_fx_params),
        );
    }

    pub fn ibl_preset_name(&self) -> &'static str {
        self.ibl_preset.name()
    }

    pub fn cycle_ibl_preset(&mut self) {
        let next = self.ibl_preset.next();
        self.set_ibl_preset(next);
    }

    pub fn set_ibl_preset(&mut self, preset: IblPreset) {
        self.ibl_preset = preset;
        self.rebuild_ibl();
        log::info!("IBL preset switched to {}", preset.name());
    }

    /// Load an equirectangular HDR/image as the IBL environment map.
    pub fn set_ibl_from_path(&mut self, path: PathBuf) {
        self.ibl_env_path = Some(path);
        self.rebuild_ibl();
        log::info!("IBL environment loaded from custom path");
    }

    fn rebuild_ibl(&mut self) {
        let preset = self.ibl_preset;
        let ibl_path = self
            .ibl_env_path
            .clone()
            .filter(|p| p.is_file())
            .unwrap_or_else(resolve_studio_hdr_path);
        let ibl_sampler = self.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("IBL sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let ibl_res = crate::ibl::IblResources::new(
            &self.device,
            &self.queue,
            &crate::ibl::create_ibl_bind_group_layout(&self.device),
            &ibl_sampler,
            ibl_path.as_path(),
            preset,
        );
        self.gpu.ibl_diffuse = ibl_res.ibl_diffuse;
        self.gpu.ibl_specular = ibl_res.ibl_specular;
        self.gpu.ibl_instance_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("IBL + Instance BG"),
            layout: &self.gpu.pipelines.ibl_instance_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&ibl_res.env_map_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&ibl_res.brdf_lut_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&ibl_sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: self.gpu.instance_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.gpu.morph_dummy.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.gpu.morph_dummy.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: self.gpu.morph_params_dummy.as_entire_binding() },
            ],
        });
        self.gpu.ibl_sampler = ibl_sampler;
        self.gpu.ibl = Some(ibl_res);
        if let Some(cc) = self.gpu.cube_camera.as_mut() {
            cc.mark_dirty();
        }
    }

    pub fn display_mode(&self) -> DisplayMode {
        self.global_display_mode
    }

    /// Current scene view-projection matrix (set during last render).
    pub fn frame_vp(&self) -> glam::Mat4 {
        self.frame.scene_vp
    }

    pub fn performance_mode_active(&self) -> bool {
        self.frame.performance_mode_active
    }

    pub fn adaptive_quality_name(&self) -> &'static str {
        self.gpu.adaptive_quality.name()
    }

    pub fn adaptive_is_low(&self) -> bool {
        self.gpu.adaptive_quality.is_low()
    }

    pub fn force_adaptive_low(&mut self) {
        let prev = self.gpu.adaptive_quality;
        self.gpu.adaptive_quality = AdaptiveQuality::Low;
        if prev != AdaptiveQuality::Low {
            log::warn!(
                "Adaptive quality forced: {:?} -> Low (large scene)",
                prev
            );
        }
    }

    pub fn report_frame_time_ms(&mut self, frame_time_ms: f32, control: AdaptiveControl) {
        if matches!(control, AdaptiveControl::Disabled) {
            self.gpu.adaptive_quality = AdaptiveQuality::High;
            self.gpu.adaptive_switch_cooldown_frames = 0;
            self.gpu.adaptive_frame_time_ema_ms = frame_time_ms.max(0.0);
            return;
        }
        if matches!(control, AdaptiveControl::Locked) {
            return;
        }
        // Smooth short spikes and enforce a brief cooldown after each switch
        // to prevent quality oscillation on borderline frame times.
        let alpha = 0.12_f32;
        self.gpu.adaptive_frame_time_ema_ms =
            self.gpu.adaptive_frame_time_ema_ms + (frame_time_ms - self.gpu.adaptive_frame_time_ema_ms) * alpha;

        if self.gpu.adaptive_switch_cooldown_frames > 0 {
            self.gpu.adaptive_switch_cooldown_frames -= 1;
            return;
        }

        let previous = self.gpu.adaptive_quality;
        let mut next = self.gpu.adaptive_quality.update(self.gpu.adaptive_frame_time_ema_ms);
        if let AdaptiveControl::Dynamic { allow_downgrade: false } = control {
            if next as u8 > previous as u8 {
                next = previous;
            }
        }
        self.gpu.adaptive_quality = next;
        if previous != self.gpu.adaptive_quality {
            self.gpu.adaptive_switch_cooldown_frames = 30;
            log::warn!(
                "Adaptive quality changed: {:?} -> {:?} (frame_ms={:.2}, ema_ms={:.2})",
                previous, self.gpu.adaptive_quality, frame_time_ms, self.gpu.adaptive_frame_time_ema_ms
            );
        }
    }

    pub fn set_clip_planes(
        &mut self,
        planes: Vec<[f32; 4]>,
        mut cap_tints: Vec<Option<rc3d_scene::SectionCapStyle>>,
    ) {
        if cap_tints.len() < planes.len() {
            cap_tints.resize(planes.len(), None);
        } else if cap_tints.len() > planes.len() {
            cap_tints.truncate(planes.len());
        }
        self.frame.clip_planes = planes;
        self.frame.section_cap_tints = cap_tints;
    }

    pub fn collect_markup_vertices(&mut self, graph: &rc3d_scene::SceneGraph, root: rc3d_core::NodeId) {
        self.frame.markup_vertices = crate::render_passes::pass_markup::collect_markup_lines(
            graph,
            root,
            self.config.width,
            self.config.height,
        );
    }

    /// Collect text strings from MarkupElement::Text nodes for HUD overlay rendering.
    pub fn collect_markup_text(&self, graph: &rc3d_scene::SceneGraph) -> Vec<String> {
        crate::render_passes::pass_markup::collect_markup_text_lines(graph)
    }

    /// Prepare HUD overlay: scene Text2/Text3 (annotation labels use world quads in pass_markup).
    pub fn prepare_hud_overlay_for_render(&mut self) {
        let film = self.current_pass_viewport();
        if let Some(ref mut hud) = self.gpu.hud {
            hud.positioned_texts.clone_from(&hud.scene_positioned_texts);
            hud.prepare_gpu_atlas_for_render(
                &self.device,
                &self.queue,
                self.frame.scene_depth_reversed_z,
                [film.x as f32, film.y as f32],
                [
                    film.x as i32,
                    film.y as i32,
                    (film.x + film.width) as i32,
                    (film.y + film.height) as i32,
                ],
            );
        }
    }

    pub fn has_overlay_elements(&self) -> bool {
        !self.frame.markup_vertices.is_empty() || self.hud_enabled
    }

    pub fn set_vsync(&mut self, enabled: bool) {
        self.config.present_mode = if enabled {
            wgpu::PresentMode::AutoVsync
        } else {
            wgpu::PresentMode::AutoNoVsync
        };
        self.surface.configure(&self.device, &self.config);
    }

    pub fn clip_planes(&self) -> &[[f32; 4]] {
        &self.frame.clip_planes
    }

    /// Shared-device RGBA8 offscreen target for screenshots or readback (same `Device` / `Queue` as the main surface).
    pub fn offscreen_target_rgba8(&self, width: u32, height: u32) -> crate::offscreen::OffscreenTarget {
        crate::offscreen::OffscreenTarget::new_with_device(&self.device, &self.queue, width, height)
    }

    pub fn toggle_clip_plane(&mut self, axis: usize) {
        let normal = match axis {
            0 => [1.0, 0.0, 0.0, 0.0],
            1 => [0.0, 1.0, 0.0, 0.0],
            2 => [0.0, 0.0, 1.0, 0.0],
            _ => return,
        };
        if let Some(pos) = self.frame.clip_planes.iter().position(|p| p[0] == normal[0] && p[1] == normal[1] && p[2] == normal[2]) {
            self.frame.clip_planes.remove(pos);
            if pos < self.frame.section_cap_tints.len() {
                self.frame.section_cap_tints.remove(pos);
            }
        } else {
            self.frame.clip_planes.push(normal);
            self.frame.section_cap_tints.push(None);
        }
    }

    pub fn invalidate_mesh_cache(&mut self) {
        self.gpu.assets.invalidate_all();
    }
}

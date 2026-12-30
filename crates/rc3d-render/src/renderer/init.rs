use std::path::{Path, PathBuf};

use super::fx_init::create_fx_pipelines;
use super::internals;
use super::internals::{DrawBatchBufs, FrameState, GpuInternals};
use super::{FrameStats, Renderer, VolumetricFogSettings};
use crate::adaptive_quality::AdaptiveQuality;
use crate::asset_manager::GpuAssetManager;
use crate::auto_exposure::AutoExposure;
use crate::cluster_lighting::{ClusterLightCuller, ClusterLightResources};
use crate::color_grading::ColorGradingPass;
use crate::dof_pass::DofPass;
use crate::gpu_resource::{GpuResourceManager, GpuUniformPool};
use crate::hud::HudRenderer;
use crate::hzb::{HzbBaker, HzbPyramids};
use crate::ibl::IblPreset;
use crate::material_library::MaterialLibrary;
use crate::motion_blur::MotionBlurPass;
use crate::pipeline_cache::PipelineCacheManager;
use crate::pipelines::PipelineSet;
use crate::post_processor;
use crate::settings::RenderSettings;
use crate::shadow_pass;
use crate::shader_permutation::ShaderVariantCache;
use crate::shader_reload::ShaderHotReload;
use crate::ssr_pass::SsrPass;
use crate::taa::{TaaJitter, TaaPass};
use crate::texture_cache::TextureCache;
use crate::vertex::{InstanceData, MAX_INSTANCES};
use crate::viewport::ViewportLayout;
use crate::volumetric_fog::VolumetricFogPass;
use glam::{Mat4, Vec3};
use rc3d_core::DisplayMode;

pub(super) fn resolve_studio_hdr_path() -> PathBuf {
    if let Ok(custom) = std::env::var("RC3D_STUDIO_HDR") {
        let custom_path = PathBuf::from(custom);
        if custom_path.is_file() {
            return custom_path;
        }
    }

    let cwd_candidate = PathBuf::from("test_data").join("studio.hdr");
    if cwd_candidate.is_file() {
        return cwd_candidate;
    }

    let repo_candidate = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("test_data")
        .join("studio.hdr");
    if repo_candidate.is_file() {
        return repo_candidate;
    }

    PathBuf::new()
}

impl Renderer {
    pub async fn new(window: &winit::window::Window) -> Self {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());

        let surface = unsafe {
            instance
                .create_surface_unsafe(
                    wgpu::SurfaceTargetUnsafe::from_display_and_window(window, window)
                        .expect("failed to create surface target"),
                )
                .expect("failed to create surface")
        };

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::default(),
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .expect("failed to find adapter");
        Self::log_mesh_shader_assessment(&adapter);

        let requested_features = wgpu::Features::POLYGON_MODE_LINE
            | wgpu::Features::DEPTH32FLOAT_STENCIL8
            | wgpu::Features::TIMESTAMP_QUERY
            | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
            | wgpu::Features::PIPELINE_CACHE
            | wgpu::Features::IMMEDIATES
            | wgpu::Features::INDIRECT_FIRST_INSTANCE;
        let features = adapter.features() & requested_features;
        let wireframe_supported = true; // wireframe pass uses line-list edges, not PolygonMode::Line
        let timing_supported = features.contains(wgpu::Features::TIMESTAMP_QUERY)
            && features.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
        // multi_draw_indexed_indirect is core in wgpu 30, but our batches put a
        // non-zero first_instance into the args so the PBR shader can index the
        // instance SSBO. That requires INDIRECT_FIRST_INSTANCE on the device.
        let multi_draw_indirect_supported =
            features.contains(wgpu::Features::INDIRECT_FIRST_INSTANCE);

        let adapter_info = adapter.get_info();
        let is_integrated = matches!(
            adapter_info.device_type,
            wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::Cpu
        );
        // Basic tier only for CPU/software rasterizers. All real GPUs get
        // at least Standard. Integrated GPUs (e.g. Intel Arc) are capable
        // enough to run SSAO, TAA, HDR, etc.
        let tier = if matches!(adapter_info.device_type, wgpu::DeviceType::Cpu) {
            internals::GpuTier::Basic
        } else {
            internals::GpuTier::Standard
        };
        let meshlet_gpu_cull_enabled = !is_integrated;
        let gpu_capability = internals::GpuCapability {
            tier,
            is_integrated,
            max_draw_indirect_count: 0, // feature gated — use multi_draw_indirect_supported
            meshlet_gpu_cull_enabled,
        };
        log::info!("GPU tier: {:?} (integrated={})", tier, is_integrated);

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: features,
                ..Default::default()
            })
            .await
            .expect("failed to create device");

        let surface_caps = surface.get_capabilities(&adapter);
        let surface_format = surface_caps
            .formats
            .iter()
            .find(|f| f.is_srgb())
            .copied()
            .unwrap_or(surface_caps.formats[0]);

        let color_features = adapter.get_texture_format_features(surface_format);
        let depth_features =
            adapter.get_texture_format_features(wgpu::TextureFormat::Depth32FloatStencil8);
        let msaa_supported = color_features
            .flags
            .contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4)
            && color_features
                .flags
                .contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE)
            && depth_features
                .flags
                .contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4);
        log::info!("MSAA 4x supported: {msaa_supported}");

        let size = window.inner_size();
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            format: surface_format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);
        let mut shader_cache = ShaderVariantCache::new();
        let pipelines =
            PipelineSet::create(&device, config.format, &mut shader_cache, msaa_supported);

        // Global frame uniform buffer — uploaded once per frame, bound in group 2.
        let global_frame_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Global Frame Uniforms"),
            size: std::mem::size_of::<crate::vertex::GlobalFrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Velocity buffer for motion blur + TAA (144 bytes: mat4x4 + mat4x4 + vec2 + vec2).
        let velocity_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Velocity Params"),
            size: 144,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let selection_outline_pipelines =
            crate::selection_outline::SelectionOutlinePipelines::new(&device, &pipelines.flat_bgl);
        let phong_pool = GpuUniformPool::new_phong(&device, 65536);
        let shadow_pool = GpuUniformPool::new_shadow_pool(&device, &pipelines.shadow_draw_bgl, 32768);
        let flat_pool = GpuUniformPool::new_flat(&device, 32768);
        let section_cap_pool = GpuUniformPool::new_section_cap(&device, &pipelines.flat_bgl, 16384);
        let section_line_pool = GpuUniformPool::new_line(&device, &pipelines.flat_bgl, 4096);
        let line_pool = GpuUniformPool::new_line(&device, &pipelines.flat_bgl, 65536);
        let texture_cache = TextureCache::new(&device, &queue);
        let shadow_compare_sampler = shadow_pass::create_shadow_compare_sampler(&device);
        let omni_renderer = crate::shadow_omni::OmniShadowRenderer::new(&device);
        let default_omni_shadow = crate::shadow_omni::OmniShadowMap::new(
            &device,
            omni_renderer.resource_bgl(),
            crate::shadow_omni::OMNISHADOW_RESOLUTION,
        );
        let csm_shadow = Some(shadow_pass::create_csm_shadow_resources(
            &device,
            &pipelines,
            &shadow_compare_sampler,
            &global_frame_buffer,
            &default_omni_shadow,
            1,
            1,
        ));
        let post_fx_pipelines = post_processor::create_post_fx_pipelines(&device, config.format, wgpu::TextureFormat::Rgba16Float);
        let fx = create_fx_pipelines(&device, config.format);
        let upscale_pipeline = fx.upscale_pipeline;
        let upscale_bgl = fx.upscale_bgl;
        let upscale_sampler = fx.upscale_sampler;
        let overlay_blit_pipeline = fx.overlay_blit_pipeline;
        let overlay_blit_bgl = fx.overlay_blit_bgl;
        let overlay_blit_sampler = fx.overlay_blit_sampler;
        let overlay_depth_sampler = fx.overlay_depth_sampler;
        let ss_edge_pipeline = fx.ss_edge_pipeline;
        let ss_edge_bgl = fx.ss_edge_bgl;
        let ss_edge_uniform = fx.ss_edge_uniform;
        let ss_edge_sampler = fx.ss_edge_sampler;

        let (ssao_noise_tex, ssao_noise_view) = post_processor::create_ssao_noise(&device, &queue);
        let instance_stride = std::mem::size_of::<InstanceData>() as u64;
        let instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Instance data SSBO"),
            size: instance_stride * MAX_INSTANCES as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let standard_indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Standard Indirect Args"),
            size: 16384u64 * std::mem::size_of::<wgpu::util::DrawIndexedIndirectArgs>() as u64,
            usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // IBL: load envmap + BRDF LUT, compute diffuse/specular constants
        let ibl_path = resolve_studio_hdr_path();
        let ibl_preset = IblPreset::Studio;
        // Create IBL resources (envmap + BRDF LUT textures)
        let ibl_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("IBL sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let ibl_res = crate::ibl::IblResources::new(
            &device, &queue,
            &crate::ibl::create_ibl_bind_group_layout(&device),
            &ibl_sampler, ibl_path.as_path(), ibl_preset,
        );
        let ibl_diffuse = ibl_res.ibl_diffuse;
        let ibl_specular = ibl_res.ibl_specular;

        // Combined IBL + instance bind group (group 3, 7 bindings)
        let morph_dummy = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Morph dummy buffer"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let morph_params_dummy = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Morph params dummy"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&morph_params_dummy, 0, &[0u8; 16]);

        let ibl_instance_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("IBL + Instance BG"),
            layout: &pipelines.ibl_instance_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&ibl_res.env_map_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&ibl_res.brdf_lut_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&ibl_sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: instance_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: morph_dummy.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: morph_dummy.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: morph_params_dummy.as_entire_binding() },
            ],
        });

        // Clone before move into struct (wgpu objects are Arc-internally cheap to clone)
        let auto_exposure = AutoExposure::new(&device, config.width, config.height);
        let gpu_timer = crate::profiler::GpuTimer::new(&device, 32, queue.get_timestamp_period());
        // Default LDR anti-aliasing: hardware 4x MSAA when the adapter supports
        // it, otherwise directional FXAA. Keep `settings` consistent with the
        // resolved initial toggles.
        let mut render_settings = RenderSettings::default();
        render_settings.post_effect.ldr_msaa = msaa_supported;
        render_settings.post_effect.ldr_fxaa = !msaa_supported;
        let mut renderer = Self {
            device,
            queue,
            surface,
            config,
            wireframe_supported,
            settings: render_settings,
            // Feature toggles
            enable_taa: false,
            enable_motion_blur: false,
            enable_ssr: false,
            enable_color_grading: false,
            enable_dof: false,
            enable_volumetric_fog: false,
            volumetric_fog_settings: VolumetricFogSettings::default(),
            enable_cluster_lights: true,
            enable_omni_shadows: true,
            enable_ldr_fxaa: !msaa_supported,
            enable_ldr_smaa: false,
            enable_ldr_msaa: msaa_supported,
            msaa_supported,
            enable_ssao: true,
            enable_bloom: true,
            hdr_post_processing: false,
            enable_wboit: true,
            global_display_mode: DisplayMode::ShadedWithEdges,
            user_display_mode: DisplayMode::ShadedWithEdges,
            tier_wants_shadow: true,
            shadow_override: None,
            tier_wants_edges: true,
            wireframe_overlay: false,
            grid_enabled: false,
            grid_settings: crate::grid::GridSettings::default(),
            show_origin_trihedron: false,
            origin_trihedron_size: 1.0,
            origin_trihedron_auto_fit: false,
            origin_trihedron_axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            reference_planes: crate::reference_planes::ReferencePlanesSettings::default(),
            reference_scene_bounds: None,
            show_mesh_nodes: false,
            cad_plaster_shading: false,
            node_marker_lines: Vec::new(),
            hud_enabled: true,
            scene_region: crate::viewport::ViewportRect::default(),
            overlay_pass: false,
            overlay_blit_rects: Vec::new(),
            pass_target_size: (1, 1),
            scene_input_static: false,
            cube_camera_probe_key: (0, u64::MAX),
            cube_camera_probes: Vec::new(),
            section_contour_cache: crate::renderer::section_caps::SectionContourCache::default(),
            outline_width: 1.0,
            outline_color: [1.0, 0.5, 0.0, 1.0], // orange
            selection_fill_opacity: 0.22,
            selection_fill_color: [0.502, 0.784, 1.0, 1.0],
            feature_edge_color: [0.06, 0.07, 0.09, 1.0], // CAD near-black boundary edges
            feature_edge_width: 1.0,
            section_contour_color: [0.06, 0.07, 0.09, 1.0],
            section_contour_width: 1.0,
            section_contours_enabled: true,
            section_cap_use_object_material: false,
            wireframe_edge_color: [0.15, 0.25, 0.7, 1.0], // dark blue
            hidden_edge_color: [0.62, 0.64, 0.68, 1.0],
            hidden_line_fill_color: [0.14, 0.14, 0.15, 1.0],
            flat_face_color: Some([0.68, 0.72, 0.78, 1.0]), // light blue-gray, CAD default
            interaction_render_scale: 1.0, // default off — explicit opt-in via set_interaction_render_scale
            screen_space_edges: true,
            skip_prepass_interaction: true,
            ss_edge_threshold: 0.015,
            xray_mode: false,
            ghost_unselected: false,
            ghost_opacity: crate::render_action::GHOST_UNSELECTED_OPACITY,
            gizmo_line_batches: Vec::new(),
            gizmo_triangle_batches: Vec::new(),
            dof_focus_distance: 5.0,
            dof_aperture: 2.0,
            screen_space_selection_outline: true,
            ibl_preset,
            ibl_env_path: None,
            post_fx_params: crate::post_processor::PostEffectParams::default(),
            interaction_active: false,
            cad_tier_authoritative: false,
            // Profiler
            gpu_timer,
            cpu_span: crate::profiler::CpuSpanCollector::default(),
            // Render cache
            draw_cache: crate::flat_draw_cache::FlatDrawCache::new(),
            texture_table: crate::global_tables::TexturePathTable::new(),
            texture_streamer: crate::texture_streaming::TextureStreamer::new(),
            light_sets: crate::light_set::LightSetTable::new(),
            last_material_bg_key: 0,
            last_material_bg: None,
            compositor_enabled: false,
            compositor_graph: crate::compositor::CompositorGraph::identity(),
            cad_look_snapshot: None,
            // Frame state
            frame: FrameState {
                markup_vertices: Vec::new(),
                annotation_world_labels: Vec::new(),
                cached_projected_markup: Vec::new(),
                cached_projected_labels: Vec::new(),
                clip_planes: Vec::new(),
                section_cap_tints: Vec::new(),
                scene_vp: Mat4::IDENTITY,
                scene_vp_inv: Mat4::IDENTITY,
                scene_depth_reversed_z: false,
                scene_camera_pos: Vec3::ZERO,
                animation_time_sec: 0.0,
                frame_counter: 0,
                performance_mode_active: false,
                perf_mode_cooldown: 0,
                last_diagnostics: None,
                last_hud_update_frame: 0,
                last_cad_hud: String::new(),
                viewport_layout: ViewportLayout::new(),
                frame_stats: FrameStats::default(),
                effect_commands: crate::render_passes::pass_effects::EffectCommands::default(),
                cached_bvh: None,
                has_text_nodes: true,    // optimistic; auto-disabled after 2 empty frames
                has_effect_nodes: true,  // optimistic; auto-disabled after 2 empty frames
                has_lod_nodes: true,     // optimistic; auto-disabled after 2 frames with no LODs
                lod_scan_frames_since_seen: 0,
                gpu_cull_ready: false,
                gpu_cull_object_count: 0,
                parallel_traversal_enabled: false,
                bvh_fully_static: false,
                static_visible_indices: Vec::with_capacity(1024),
                static_frame_count: 0,
                last_vp: glam::Mat4::IDENTITY,
                bvh_out: Vec::with_capacity(1024),
                visible_indices: Vec::with_capacity(1024),
                solid_order_buf: Vec::with_capacity(1024),
                edge_order_buf: Vec::with_capacity(256),
                selected_order_buf: Vec::with_capacity(64),
                transparent_order_buf: Vec::with_capacity(128),
                light_hashes_buf: Vec::with_capacity(1024),
                meshlet_indices_buf: Vec::with_capacity(256),
                occlusion_capture_buf: None,
                occlusion_map_pending: None,
                occlusion_data: None,
                occlusion_dims: (0, 0, 0),
            },
            // GPU internals
            gpu: GpuInternals {
                pipelines,
                pbr_variant_cache: crate::pipelines::PbrVariantCache::new(),
                phong_pool,
                shadow_pool,
                flat_pool,
                section_cap_pool,
                section_line_pool,
                line_pool,
                gpu_meshes: GpuResourceManager::new(),
                gpu_skinning_pass: None,
                skinned_mesh_resources: std::collections::HashMap::new(),
                depth_texture: None,
                assets: GpuAssetManager::new(),
                materials: MaterialLibrary::new(),
                hud: None,
                world_label_font: crate::world_label_font::WorldLabelFont::new(),
                adaptive_quality: AdaptiveQuality::High,
                adaptive_frame_time_ema_ms: 16.7,
                adaptive_switch_cooldown_frames: 0,
                cluster_renderer: None,
                hzb: None,
                hzb_baker: None,
                cluster_pipeline_generation: 0,
                depth_reversed_z_mismatch_warned: false,
                texture_cache,
                ibl_diffuse,
                ibl_specular,
                sh_l2: [[0.0; 4]; 9],
                sh_intensity: [0.0; 4],
                ibl: Some(ibl_res),
                ibl_sampler,
                morph_dummy,
                morph_params_dummy,
                cube_camera: None,
                shadow_compare_sampler,
                csm_shadow,
                post_fx_pipelines,
                post_fx: None,
                ssao_noise_tex,
                ssao_noise_view,
                instance_buffer,
                ibl_instance_bind_group,
                timing_supported,
                pipeline_cache: None,
                shader_cache,
                shader_reload: ShaderHotReload::new(),
                auto_exposure,
                taa_pass: None,
                taa_jitter: TaaJitter::new(),
                motion_blur: None,
                ssr_pass: None,
                color_grading: None,
                dof_pass: None,
                volumetric_fog: None,
                cluster_lights: None,
                cluster_light_culler: None,
                omni_shadow: None,
                omni_shadow_map: None,
                bg_pass: None,
                bg_settings: crate::background::BgSettings::default(),
                decal_pass: None,
                volume_pass: None,
                point_cloud_pass: None,
                custom_shader_pass: None,
                selection_outline_pipelines: Some(selection_outline_pipelines),
                selection_outline_targets: None,
                ldr_shade_tex: None,
                ldr_shade_view: None,
                smaa_edge_tex: None,
                smaa_edge_view: None,
                msaa_color_tex: None,
                msaa_color_view: None,
                msaa_depth_tex: None,
                msaa_depth_view: None,
                ui_retain_tex: None,
                ui_retain_view: None,
                ui_retain_blit_bg: None,
                interaction_downscale_tex: None,
                interaction_downscale_view: None,
                interaction_downscale_depth: None,
                interaction_downscale_depth_view: None,
                interaction_downscale_depth_read_view: None,
                occlusion_downsample_pipeline: None,
                occlusion_downsample_bgl: None,
                occlusion_downsample_tex: None,
                upscale_pipeline: Some(upscale_pipeline),
                upscale_bgl: Some(upscale_bgl),
                upscale_sampler: Some(upscale_sampler),
                overlay_blit_pipeline: Some(overlay_blit_pipeline),
                overlay_blit_bgl: Some(overlay_blit_bgl),
                overlay_blit_sampler: Some(overlay_blit_sampler),
                overlay_depth_sampler: Some(overlay_depth_sampler),
                anaglyph_pipeline: None,
                anaglyph_bgl: None,
                ss_edge_pipeline: Some(ss_edge_pipeline),
                ss_edge_bgl: Some(ss_edge_bgl),
                ss_edge_uniform: Some(ss_edge_uniform),
                ss_edge_sampler: Some(ss_edge_sampler),
                transform_buffer: None,
                indirect_args_buffer: None,
                instance_indices_buffer: None,
                gpu_cull_pass: None,
                gpu_cull_bg: None,
                frustum_uniform: None,
                gpu_cull_staging: None,
                gpu_cull_enabled: false,
                max_gpu_cull_objects: 65536,
                multi_draw_indirect_supported,
                gpu_capability,
                requested_tier: internals::CadDisplayTier::Visualization,
                effective_tier: internals::CadDisplayTier::Visualization,
                interaction_active: false,
                tier_cooldown_frames: 0,
                global_frame_buffer: Some(global_frame_buffer),
                velocity_buffer: Some(velocity_buffer),
                quad_tiles: Vec::new(),
                overlay_tiles: Vec::new(),
                wboit_targets: None,
                compositor: None,
                draw_bufs: DrawBatchBufs {
                    meshlet_bitmask: Vec::with_capacity(4096),
                    meshlet_draws: Vec::with_capacity(4096),
                    standard_draws: Vec::with_capacity(4096),
                    instances: Vec::with_capacity(4096),
                    mat_keys: Vec::with_capacity(4096),
                    standard_indirect_args: Vec::with_capacity(4096),
                    standard_indirect_buf: Some(standard_indirect_buf),
                },
            },
        };
        renderer.gpu.hud = Some(HudRenderer::new(
            &renderer.device,
            &renderer.queue,
            renderer.config.format,
            renderer.config.width,
            renderer.config.height,
        ));
        renderer.create_depth_texture();
        renderer.gpu.hzb_baker = Some(HzbBaker::new(&renderer.device));
        let ds_bgl = &renderer.gpu.hzb_baker.as_ref().unwrap().downsample_bgl;
        renderer.gpu.hzb = Some(HzbPyramids::new(
            &renderer.device,
            ds_bgl,
            renderer.config.width,
            renderer.config.height,
        ));

        // ── Phase 2: post-processing passes ──
        renderer.gpu.taa_pass = Some(TaaPass::new(&renderer.device));
        renderer.gpu.motion_blur = Some(MotionBlurPass::new(&renderer.device));
        renderer.gpu.ssr_pass = Some(SsrPass::new(&renderer.device));
        renderer.gpu.color_grading = Some(ColorGradingPass::new(&renderer.device, &renderer.queue));
        renderer.gpu.dof_pass = Some(DofPass::new(&renderer.device));
        renderer.gpu.volumetric_fog = Some(VolumetricFogPass::new(&renderer.device));

        // ── Phase 2: lighting ──
        renderer.gpu.cluster_light_culler = Some(ClusterLightCuller::new(&renderer.device));
        renderer.gpu.cluster_lights = Some(ClusterLightResources::new(&renderer.device));
        renderer.gpu.omni_shadow = Some(omni_renderer);
        renderer.gpu.omni_shadow_map = Some(default_omni_shadow);

        // ── Pipeline cache ──
        let cache_dir = std::path::Path::new("cache");
        renderer.gpu.pipeline_cache = Some(PipelineCacheManager::new(&renderer.device, cache_dir));

        // ── Shader hot-reload: watch shaders directory ──
        let shaders_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shaders");
        renderer.gpu.shader_reload.watch_directory(&shaders_dir);

        // ── Material library: set BGL for bind group building ──
        renderer.gpu.materials.set_bind_group_layout(&renderer.gpu.pipelines.pbr_material_bgl);

        // ── Multi-viewport layout ──
        renderer.frame.viewport_layout.rebuild(renderer.config.width, renderer.config.height);
        renderer.scene_region = crate::viewport::ViewportRect {
            x: 0,
            y: 0,
            width: renderer.config.width.max(1),
            height: renderer.config.height.max(1),
        };
        renderer.pass_target_size = (renderer.config.width.max(1), renderer.config.height.max(1));

        renderer.apply_tier_config(false);
        renderer
    }

    fn log_mesh_shader_assessment(adapter: &wgpu::Adapter) {
        let info = adapter.get_info();
        let backend = format!("{:?}", info.backend);
        let driver = info.driver.clone();
        let device = info.name.clone();
        let features = adapter.features();
        let has_indirect = features.contains(wgpu::Features::INDIRECT_FIRST_INSTANCE);
        log::warn!(
            "Mesh shader assessment: backend={}, device={}, driver={}, indirect_first_instance={}, recommendation=keep compute-culling+indirect-draw for portability; evaluate mesh shaders only on vendor-locked high-end targets",
            backend,
            device,
            driver,
            has_indirect
        );
    }
}

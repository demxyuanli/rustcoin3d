use super::Renderer;
use crate::hzb::{HzbBaker, HzbPyramids};
use crate::post_processor;
use crate::shadow_pass;

impl Renderer {
    pub fn ensure_bg_pass(&mut self) {
        if self.gpu.bg_pass.is_none() {
            let msaa_supported = self.msaa_supported();
            self.gpu.bg_pass = Some(crate::background::BgPass::new(
                &self.device,
                &self.queue,
                self.config.format,
                msaa_supported,
            ));
        }
    }

    pub fn set_background(&mut self, settings: crate::background::BgSettings) {
        self.ensure_bg_pass();
        if let Some(ref mut bg) = self.gpu.bg_pass {
            if let Some(ref img_path) = settings.image_path {
                bg.set_image(&self.device, &self.queue, img_path);
            }
            if settings.cube_faces.iter().any(|f| f.is_some()) {
                bg.set_cube_faces(&self.device, &self.queue, &settings.cube_faces);
            }
        }
        self.gpu.bg_settings = settings;
    }

    pub fn ensure_decal_pass(&mut self) {
        let samples = self.msaa_samples();
        let needs = self
            .gpu
            .decal_pass
            .as_ref()
            .map_or(true, |p| p.sample_count != samples);
        if needs {
            self.gpu.decal_pass = Some(crate::render_passes::pass_effects::DecalPass::new(
                &self.device, self.config.format, samples,
            ));
        }
    }
    pub fn ensure_volume_pass(&mut self) {
        let samples = self.msaa_samples();
        let needs = self
            .gpu
            .volume_pass
            .as_ref()
            .map_or(true, |p| p.sample_count != samples);
        if needs {
            self.gpu.volume_pass = Some(crate::render_passes::pass_effects::VolumePass::new(
                &self.device, self.config.format, samples,
            ));
        }
    }
    pub fn ensure_point_cloud_pass(&mut self) {
        let samples = self.msaa_samples();
        let needs = self
            .gpu
            .point_cloud_pass
            .as_ref()
            .map_or(true, |p| p.sample_count != samples);
        if needs {
            self.gpu.point_cloud_pass = Some(crate::render_passes::pass_effects::PointCloudPass::new(
                &self.device, self.config.format, samples,
            ));
        }
    }

    pub fn ensure_custom_shader_pass(&mut self) {
        if self.gpu.custom_shader_pass.is_none() {
            self.gpu.custom_shader_pass = Some(crate::custom_shader::CustomShaderPass::new(
                &self.device, self.config.format,
            ));
        }
    }

    /// Reconfigure cascaded shadow map resolution and cascade count.
    ///
    /// Recreates shadow resources if the requested parameters differ from current.
    pub fn set_csm_shadow(&mut self, resolution: u32, cascade_count: u32) {
        let resolution = resolution.max(1);
        let cascade_count = cascade_count.max(1);
        if let Some(ref csm) = self.gpu.csm_shadow {
            if csm.resolution == resolution && csm.cascade_count == cascade_count {
                return;
            }
        }
        self.gpu.csm_shadow = Some(shadow_pass::create_csm_shadow_resources(
            &self.device,
            &self.gpu.pipelines,
            &self.gpu.shadow_compare_sampler,
            self.gpu.global_frame_buffer.as_ref().unwrap(),
            self.gpu.omni_shadow_map.as_ref().expect("omni shadow map not initialized"),
            resolution,
            cascade_count,
        ));
    }

    pub fn set_wboit(&mut self, enabled: bool) {
        self.enable_wboit = enabled;
        if !enabled {
            self.gpu.wboit_targets = None;
        }
    }

    pub(crate) fn ensure_wboit_targets(&mut self, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if let Some(t) = &self.gpu.wboit_targets {
            if t.width == w && t.height == h {
                return;
            }
        }
        let accum_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("WBOIT Accum"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let revealage_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("WBOIT Revealage"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        self.gpu.wboit_targets = Some(crate::renderer::internals::WboitTargets {
            width: w,
            height: h,
            accum_view: accum_tex.create_view(&wgpu::TextureViewDescriptor::default()),
            revealage_view: revealage_tex.create_view(&wgpu::TextureViewDescriptor::default()),
            accum_tex,
            revealage_tex,
        });
    }

    pub fn set_hdr_post_processing(&mut self, enabled: bool) {
        self.hdr_post_processing = enabled;
        if !enabled {
            self.gpu.post_fx = None;
        } else {
            self.ensure_post_fx_targets();
        }
    }

    pub(crate) fn ensure_post_fx_targets(&mut self) {
        if !self.hdr_post_processing {
            return;
        }
        let w = self.config.width.max(1);
        let h = self.config.height.max(1);
        if let Some(ref fx) = self.gpu.post_fx {
            if fx.hdr_tex.size().width == w && fx.hdr_tex.size().height == h {
                return;
            }
        }
        // Create a 1x1 black texture for dummy slots
        let (black_tex, black_view) = self.gpu.texture_cache.black_placeholder(&self.device);
        self.gpu.post_fx = Some(post_processor::ensure_post_fx_textures(
            &self.device, &self.gpu.post_fx_pipelines, w, h, &black_tex, &black_view,
        ));
    }

    pub(crate) fn create_depth_texture_at(&mut self, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let desc = wgpu::TextureDescriptor {
            label: Some("Depth Texture"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32FloatStencil8,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        };
        let texture = self.device.create_texture(&desc);
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_only = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("Depth Only"),
            format: Some(wgpu::TextureFormat::Depth32Float),
            dimension: Some(wgpu::TextureViewDimension::D2),
            aspect: wgpu::TextureAspect::DepthOnly,
            base_mip_level: 0,
            mip_level_count: Some(1),
            base_array_layer: 0,
            array_layer_count: Some(1),
            usage: Some(wgpu::TextureUsages::TEXTURE_BINDING),
        });
        self.gpu.depth_texture = Some((texture, view, depth_only));
    }

    /// Create or resize intermediate HDR+Depth textures for dynamic resolution scaling.
    pub(crate) fn ensure_interaction_downscale_targets(&mut self, full_w: u32, full_h: u32) {
        let scale = self.interaction_render_scale;
        let w = ((full_w as f32) * scale).max(64.0) as u32;
        let h = ((full_h as f32) * scale).max(64.0) as u32;
        let size = wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 };

        // Check if resize needed
        let need_resize = self.gpu.interaction_downscale_tex.as_ref().map_or(true, |t| {
            t.width() != w || t.height() != h
        });

        if need_resize {
            // Color texture (HDR-compatible when hdr_post_processing is on)
            let color_fmt = if self.hdr_post_processing {
                wgpu::TextureFormat::Rgba16Float
            } else {
                self.config.format
            };
            let color_tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Interaction Downscale Color"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: color_fmt,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

            // Depth texture
            let depth_tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Interaction Downscale Depth"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32FloatStencil8,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let depth_read_view = depth_tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some("Interaction Downscale Depth readonly"),
                format: Some(wgpu::TextureFormat::Depth32Float),
                dimension: Some(wgpu::TextureViewDimension::D2),
                aspect: wgpu::TextureAspect::DepthOnly,
                base_mip_level: 0, mip_level_count: Some(1),
                base_array_layer: 0, array_layer_count: Some(1),
                usage: Some(wgpu::TextureUsages::TEXTURE_BINDING),
            });

            self.gpu.interaction_downscale_tex = Some(color_tex);
            self.gpu.interaction_downscale_view = Some(color_view);
            self.gpu.interaction_downscale_depth = Some(depth_tex);
            self.gpu.interaction_downscale_depth_view = Some(depth_view);
            self.gpu.interaction_downscale_depth_read_view = Some(depth_read_view);
        }
    }

    pub(crate) fn create_depth_texture(&mut self) {
        self.create_depth_texture_at(self.config.width, self.config.height);
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.config.width = width;
            self.config.height = height;
            self.surface.configure(&self.device, &self.config);
            self.frame.viewport_layout.rebuild(width, height);
            self.scene_region = crate::viewport::ViewportRect {
                x: 0,
                y: 0,
                width,
                height,
            };
            self.pass_target_size = (width, height);
            self.create_depth_texture();
            self.gpu.selection_outline_targets = None;
            self.gpu.ldr_shade_tex = None;
            self.gpu.ldr_shade_view = None;
            self.gpu.smaa_edge_tex = None;
            self.gpu.smaa_edge_view = None;
            self.gpu.ui_retain_tex = None;
            self.gpu.ui_retain_view = None;
            self.gpu.ui_retain_blit_bg = None;
            self.drop_msaa_targets();
            self.gpu.wboit_targets = None;
            self.gpu.hzb_baker = Some(HzbBaker::new(&self.device));
            let ds_bgl = &self.gpu.hzb_baker.as_ref().unwrap().downsample_bgl;
            self.gpu.hzb = Some(HzbPyramids::new(&self.device, ds_bgl, width, height));
            if let Some(hud) = &mut self.gpu.hud {
                hud.resize(&self.queue, width, height);
            }
            if self.hdr_post_processing {
                self.ensure_post_fx_targets();
            }
        }
    }

    pub fn set_scene_region(&mut self, rect: crate::viewport::ViewportRect) {
        self.scene_region = rect.clamped_to(self.config.width, self.config.height);
    }

    /// GPU viewport for the current pass target.
    ///
    /// Swapchain / full-window intermediates keep the egui hole (`scene_region`).
    /// Offscreen tiles (quad views, screenshots) fill the whole target — applying
    /// window-space `scene_region` there clips geometry into a rectangle.
    pub(crate) fn current_pass_viewport(&self) -> crate::viewport::ViewportRect {
        let (tw, th) = (self.pass_target_size.0.max(1), self.pass_target_size.1.max(1));
        let (sw, sh) = (self.config.width.max(1), self.config.height.max(1));
        if tw == sw && th == sh {
            self.scene_region.clamped_to(tw, th)
        } else {
            crate::viewport::ViewportRect {
                x: 0,
                y: 0,
                width: tw,
                height: th,
            }
        }
    }

    pub fn apply_scene_viewport(&self, pass: &mut wgpu::RenderPass<'_>) {
        let (tw, th) = self.pass_target_size;
        self.current_pass_viewport().apply_to_pass_in(pass, tw.max(1), th.max(1));
    }
}

use wgpu::util::DeviceExt;
use glam::Mat4;
use super::types::FrameDiagnostics;
use super::Renderer;

impl Renderer {
    /// Set effect commands for this frame (called by app layer after traversal).
    pub fn set_effect_commands(&mut self, cmds: crate::render_passes::pass_effects::EffectCommands) {
        self.frame.effect_commands = cmds;
    }

    /// Scene camera view-projection (`projection * view`) from the last graph traversal.
    pub fn set_scene_view_projection(&mut self, view: Mat4, projection: Mat4) {
        let vp = projection * view;
        self.frame.scene_vp = vp;
        self.frame.scene_vp_inv = vp.inverse();
        self.frame.scene_depth_reversed_z =
            rc3d_core::depth_reversed_z_from_projection(projection);
    }

    pub fn create_vertex_buffer<T: bytemuck::Pod>(&self, data: &[T], label: &str) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::VERTEX,
        })
    }

    pub fn device_limits(&self) -> wgpu::Limits {
        self.device.limits()
    }

    pub fn surface_format(&self) -> wgpu::TextureFormat {
        self.config.format
    }

    pub fn device_clone(&self) -> wgpu::Device {
        self.device.clone()
    }

    pub fn queue_clone(&self) -> wgpu::Queue {
        self.queue.clone()
    }

    pub fn surface_size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    pub fn acquire_surface_texture(&self) -> Option<wgpu::SurfaceTexture> {
        let acquired = self.surface.get_current_texture();
        let stale = matches!(
            &acquired,
            wgpu::CurrentSurfaceTexture::Success(tex)
                | wgpu::CurrentSurfaceTexture::Suboptimal(tex)
                    if tex.texture.width() != self.config.width
                        || tex.texture.height() != self.config.height
        );
        if stale {
            // A window resize can hand out a swapchain texture of the previous
            // size before the surface catches up with `config`. Every scissor
            // and viewport this frame is computed in `config` pixels; using a
            // mismatched target trips a fatal wgpu validation error, so
            // reconfigure and retry once instead of rendering into it.
            drop(acquired);
            self.surface.configure(&self.device, &self.config);
            return match self.surface.get_current_texture() {
                wgpu::CurrentSurfaceTexture::Success(tex)
                | wgpu::CurrentSurfaceTexture::Suboptimal(tex)
                    if tex.texture.width() == self.config.width
                        && tex.texture.height() == self.config.height =>
                {
                    Some(tex)
                }
                // Retry still mismatched or failed: skip this frame (the
                // surface is already reconfigured for the next acquire).
                _ => None,
            };
        }
        match acquired {
            wgpu::CurrentSurfaceTexture::Success(tex)
            | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => Some(tex),
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                self.surface.configure(&self.device, &self.config);
                None
            }
            wgpu::CurrentSurfaceTexture::Timeout
            | wgpu::CurrentSurfaceTexture::Occluded
            | wgpu::CurrentSurfaceTexture::Validation => None,
        }
    }

    pub fn last_diagnostics(&self) -> Option<&FrameDiagnostics> {
        self.frame.last_diagnostics.as_ref()
    }

    pub fn frame_counter(&self) -> u64 {
        self.frame.frame_counter
    }
}

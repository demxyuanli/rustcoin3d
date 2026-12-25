use super::util::*;
use super::{
    BlurParams, EDGE_FORMAT, EdgeParams, MASK_FORMAT, MaskParams, OverlayParams,
    PREPASS_COLOR_FORMAT, SelectionOutlinePipelines,
};

#[allow(dead_code)]
pub struct SelectionOutlineTargets {
    pub width: u32,
    pub height: u32,
    pub(super) half_width: u32,
    pub(super) half_height: u32,
    pub shade_format: wgpu::TextureFormat,
    pub reversed_z: bool,
    pub prepass_color_view: wgpu::TextureView,
    prepass_color: wgpu::Texture,
    prepass_depth: wgpu::Texture,
    pub prepass_depth_view: wgpu::TextureView,
    pub mask_view: wgpu::TextureView,
    mask_tex: wgpu::Texture,
    mask_depth: wgpu::Texture,
    pub mask_depth_view: wgpu::TextureView,
    pub(super) downsample_view: wgpu::TextureView,
    downsample_tex: wgpu::Texture,
    pub(super) edge_view: wgpu::TextureView,
    edge_tex: wgpu::Texture,
    pub(super) blur_view: wgpu::TextureView,
    blur_tex: wgpu::Texture,
    pub(super) blurred_view: wgpu::TextureView,
    blurred_tex: wgpu::Texture,
    pub mask_params_buf: wgpu::Buffer,
    pub(super) edge_params_buf: wgpu::Buffer,
    pub(super) blur_h_params_buf: wgpu::Buffer,
    pub(super) blur_v_params_buf: wgpu::Buffer,
    pub(super) overlay_params_buf: wgpu::Buffer,
    pub mask_aux_bg: wgpu::BindGroup,
    pub(super) downsample_bg: wgpu::BindGroup,
    pub(super) edge_bg: wgpu::BindGroup,
    pub(super) blur_h_bg: wgpu::BindGroup,
    pub(super) blur_v_bg: wgpu::BindGroup,
    pub(super) overlay_bg: wgpu::BindGroup,
    pub(super) overlay_pl: wgpu::RenderPipeline,
}

impl SelectionOutlineTargets {
    pub fn ensure(
        device: &wgpu::Device,
        pl: &SelectionOutlinePipelines,
        width: u32,
        height: u32,
        shade_format: wgpu::TextureFormat,
        reversed_z: bool,
        existing: Option<Self>,
    ) -> Self {
        if let Some(e) = existing {
            if e.width == width
                && e.height == height
                && e.shade_format == shade_format
                && e.reversed_z == reversed_z
            {
                return e;
            }
        }

        let w = width.max(1);
        let h = height.max(1);
        let hw = (w / 2).max(1);
        let hh = (h / 2).max(1);
        let full = extent(w, h);
        let half = extent(hw, hh);

        let (prepass_color, prepass_color_view) =
            color_target(device, "sel_outline_prepass_color", full, PREPASS_COLOR_FORMAT);
        let (prepass_depth, prepass_depth_view) =
            depth_target(device, "sel_outline_prepass_depth", full);
        let (mask_tex, mask_view) = color_target(device, "sel_outline_mask", full, MASK_FORMAT);
        let (mask_depth, mask_depth_view) = depth_target(device, "sel_outline_mask_depth", full);
        let (downsample_tex, downsample_view) =
            color_target(device, "sel_outline_mask_half", half, EDGE_FORMAT);
        let (edge_tex, edge_view) = color_target(device, "sel_outline_edge", half, EDGE_FORMAT);
        let (blur_tex, blur_view) = color_target(device, "sel_outline_blur", half, EDGE_FORMAT);
        let (blurred_tex, blurred_view) =
            color_target(device, "sel_outline_blurred", half, EDGE_FORMAT);

        let mask_params_buf =
            uniform_buf(device, "sel_outline_mask_params", std::mem::size_of::<MaskParams>());
        let edge_params_buf =
            uniform_buf(device, "sel_outline_edge_params", std::mem::size_of::<EdgeParams>());
        let blur_h_params_buf =
            uniform_buf(device, "sel_outline_blur_h", std::mem::size_of::<BlurParams>());
        let blur_v_params_buf =
            uniform_buf(device, "sel_outline_blur_v", std::mem::size_of::<BlurParams>());
        let overlay_params_buf =
            uniform_buf(device, "sel_outline_overlay", std::mem::size_of::<OverlayParams>());

        let mask_aux_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sel_outline_mask_aux_bg"),
            layout: &pl.mask_aux_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&prepass_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: mask_params_buf.as_entire_binding(),
                },
            ],
        });
        let downsample_bg = tex_sampler_bg(
            device,
            "sel_outline_downsample_bg",
            &pl.blit_bgl,
            &mask_view,
            &pl.nearest_sampler,
        );
        let edge_bg = tex_sampler_uniform_bg(
            device,
            "sel_outline_edge_bg",
            &pl.fs_bgl,
            &downsample_view,
            &pl.nearest_sampler,
            &edge_params_buf,
        );
        let blur_h_bg = tex_sampler_uniform_bg(
            device,
            "sel_outline_blur_h_bg",
            &pl.fs_bgl,
            &edge_view,
            &pl.linear_sampler,
            &blur_h_params_buf,
        );
        let blur_v_bg = tex_sampler_uniform_bg(
            device,
            "sel_outline_blur_v_bg",
            &pl.fs_bgl,
            &blur_view,
            &pl.linear_sampler,
            &blur_v_params_buf,
        );
        let overlay_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sel_outline_overlay_bg"),
            layout: &pl.overlay_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&mask_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&blurred_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&pl.linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: overlay_params_buf.as_entire_binding(),
                },
            ],
        });

        Self {
            width: w,
            height: h,
            half_width: hw,
            half_height: hh,
            shade_format,
            reversed_z,
            prepass_color_view,
            prepass_color,
            prepass_depth,
            prepass_depth_view,
            mask_view,
            mask_tex,
            mask_depth,
            mask_depth_view,
            downsample_view,
            downsample_tex,
            edge_view,
            edge_tex,
            blur_view,
            blur_tex,
            blurred_view,
            blurred_tex,
            mask_params_buf,
            edge_params_buf,
            blur_h_params_buf,
            blur_v_params_buf,
            overlay_params_buf,
            mask_aux_bg,
            downsample_bg,
            edge_bg,
            blur_h_bg,
            blur_v_bg,
            overlay_bg,
            overlay_pl: pl.create_overlay_pipeline(device, shade_format),
        }
    }
}

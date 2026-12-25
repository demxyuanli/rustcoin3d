use super::util::*;
use super::{
    BlurParams, EDGE_FORMAT, EdgeParams, MASK_FORMAT, MaskParams, OverlayParams, PREPASS_COLOR_FORMAT,
};

pub struct SelectionOutlinePipelines {
    pub mask_aux_bgl: wgpu::BindGroupLayout,
    pub(super) blit_bgl: wgpu::BindGroupLayout,
    pub(super) fs_bgl: wgpu::BindGroupLayout,
    pub(super) overlay_bgl: wgpu::BindGroupLayout,
    pub(super) overlay_pll: wgpu::PipelineLayout,
    pub depth_prepass_fwd: wgpu::RenderPipeline,
    pub depth_prepass_rev: wgpu::RenderPipeline,
    pub mask_fwd: wgpu::RenderPipeline,
    pub mask_rev: wgpu::RenderPipeline,
    pub(super) downsample_pipeline: wgpu::RenderPipeline,
    pub(super) edge_pipeline: wgpu::RenderPipeline,
    pub(super) blur_pipeline: wgpu::RenderPipeline,
    pub(super) linear_sampler: wgpu::Sampler,
    pub(super) nearest_sampler: wgpu::Sampler,
    pub(super) overlay_shader: wgpu::ShaderModule,
}

impl SelectionOutlinePipelines {
    pub fn new(device: &wgpu::Device, flat_bgl: &wgpu::BindGroupLayout) -> Self {
        let depth_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("selection_outline_depth"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/selection_outline_depth.wgsl").into(),
            ),
        });
        let mask_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("selection_outline_mask"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/selection_outline_mask.wgsl").into(),
            ),
        });
        let blit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("selection_outline_blit"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/blit_tex.wgsl").into()),
        });
        let edge_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("selection_outline_edge"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/selection_outline_edge.wgsl").into(),
            ),
        });
        let blur_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("selection_outline_blur"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/selection_outline_blur.wgsl").into(),
            ),
        });
        let overlay_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("selection_outline_overlay"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/selection_outline_composite.wgsl").into(),
            ),
        });

        let mask_aux_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("selection_outline_mask_aux"),
            entries: &[
                tex_entry(0, false),
                uniform_entry(1, std::mem::size_of::<MaskParams>() as u64),
            ],
        });
        let blit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("selection_outline_blit_bgl"),
            entries: &[tex_entry(0, true), sampler_entry(1)],
        });
        debug_assert_eq!(
            std::mem::size_of::<EdgeParams>(),
            std::mem::size_of::<BlurParams>()
        );
        let fs_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("selection_outline_fs_bgl"),
            entries: &[
                tex_entry(0, true),
                sampler_entry(1),
                uniform_entry(2, std::mem::size_of::<EdgeParams>() as u64),
            ],
        });
        debug_assert_eq!(std::mem::size_of::<OverlayParams>(), 32);
        let overlay_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("selection_outline_overlay_bgl"),
            entries: &[
                tex_entry(0, true),
                tex_entry(1, true),
                sampler_entry(2),
                uniform_entry(3, std::mem::size_of::<OverlayParams>() as u64),
            ],
        });

        let depth_prepass_pll = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("selection_depth_prepass_pll"),
            bind_group_layouts: &[Some(flat_bgl)],
            immediate_size: 0,
        });
        let mask_pll = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("selection_mask_pll"),
            bind_group_layouts: &[Some(flat_bgl), Some(&mask_aux_bgl)],
            immediate_size: 0,
        });
        let blit_pll = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("selection_blit_pll"),
            bind_group_layouts: &[Some(&blit_bgl)],
            immediate_size: 0,
        });
        let fs_pll = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("selection_fs_pll"),
            bind_group_layouts: &[Some(&fs_bgl)],
            immediate_size: 0,
        });
        let overlay_pll = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("selection_overlay_pll"),
            bind_group_layouts: &[Some(&overlay_bgl)],
            immediate_size: 0,
        });

        let ms = wgpu::MultisampleState::default();
        let depth_prepass_fwd = mesh_depth_pipeline(
            device,
            "selection_depth_prepass_fwd",
            &depth_prepass_pll,
            &depth_shader,
            PREPASS_COLOR_FORMAT,
            wgpu::CompareFunction::Less,
            ms,
        );
        let depth_prepass_rev = mesh_depth_pipeline(
            device,
            "selection_depth_prepass_rev",
            &depth_prepass_pll,
            &depth_shader,
            PREPASS_COLOR_FORMAT,
            wgpu::CompareFunction::Greater,
            ms,
        );
        let mask_fwd = mesh_depth_pipeline(
            device,
            "selection_mask_fwd",
            &mask_pll,
            &mask_shader,
            MASK_FORMAT,
            wgpu::CompareFunction::Less,
            ms,
        );
        let mask_rev = mesh_depth_pipeline(
            device,
            "selection_mask_rev",
            &mask_pll,
            &mask_shader,
            MASK_FORMAT,
            wgpu::CompareFunction::Greater,
            ms,
        );

        let downsample_pipeline = fullscreen_pipeline(
            device,
            "selection_outline_downsample",
            &blit_pll,
            &blit_shader,
            "vs_main",
            "fs_main",
            EDGE_FORMAT,
            wgpu::BlendState::REPLACE,
            ms,
        );
        let edge_pipeline = fullscreen_pipeline(
            device,
            "selection_outline_edge",
            &fs_pll,
            &edge_shader,
            "vs_fullscreen",
            "fs_edge",
            EDGE_FORMAT,
            wgpu::BlendState::REPLACE,
            ms,
        );
        let blur_pipeline = fullscreen_pipeline(
            device,
            "selection_outline_blur",
            &fs_pll,
            &blur_shader,
            "vs_fullscreen",
            "fs_blur",
            EDGE_FORMAT,
            wgpu::BlendState::REPLACE,
            ms,
        );

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("selection_outline_linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("selection_outline_nearest"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        Self {
            mask_aux_bgl,
            blit_bgl,
            fs_bgl,
            overlay_bgl,
            overlay_pll,
            depth_prepass_fwd,
            depth_prepass_rev,
            mask_fwd,
            mask_rev,
            downsample_pipeline,
            edge_pipeline,
            blur_pipeline,
            linear_sampler,
            nearest_sampler,
            overlay_shader,
        }
    }

    pub(super) fn create_overlay_pipeline(
        &self,
        device: &wgpu::Device,
        out_format: wgpu::TextureFormat,
    ) -> wgpu::RenderPipeline {
        fullscreen_pipeline(
            device,
            "selection_outline_overlay",
            &self.overlay_pll,
            &self.overlay_shader,
            "vs_fullscreen",
            "fs_overlay",
            out_format,
            wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
            },
            wgpu::MultisampleState::default(),
        )
    }
}

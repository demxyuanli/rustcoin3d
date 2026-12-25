//! Screen-space selection outline aligned with three.js `OutlinePass`:
//! non-selected depth, selected mask, half-res Sobel, separable blur, additive overlay.

mod encode;
mod pipelines;
mod targets;
mod util;

use bytemuck::{Pod, Zeroable};

pub use pipelines::SelectionOutlinePipelines;
pub use targets::SelectionOutlineTargets;
pub(crate) use encode::encode_selection_outline_pass;

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const PREPASS_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const MASK_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const EDGE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const EDGE_STRENGTH: f32 = 3.0;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaskParams {
    reversed_z: f32,
    depth_bias: f32,
    far_ndc_z: f32,
    _pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EdgeParams {
    texel_size: [f32; 2],
    _pad0: [f32; 2],
    visible_color: [f32; 3],
    _pad1: f32,
    hidden_color: [f32; 3],
    _pad2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BlurParams {
    texel_size: [f32; 2],
    direction: [f32; 2],
    kernel_radius: f32,
    _pad0: f32,
    _pad1: [f32; 2],
    // Match EdgeParams (48B) so edge/blur can share fs_bgl min_binding_size.
    _pad2: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OverlayParams {
    edge_strength: f32,
    fill_strength: f32,
    _pad0: [f32; 2],
    fill_color: [f32; 3],
    _pad1: f32,
}

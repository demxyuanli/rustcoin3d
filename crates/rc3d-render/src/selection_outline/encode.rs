use crate::render_passes::PassContext;
use crate::vertex::FlatUniforms;

use super::util::{color_att, depth_att};
use super::{
    BlurParams, EDGE_STRENGTH, EdgeParams, MaskParams, OverlayParams, SelectionOutlineTargets,
};

pub(crate) fn encode_selection_outline_pass(
    renderer: &mut crate::renderer::Renderer,
    encoder: &mut wgpu::CommandEncoder,
    ctx: &PassContext<'_>,
    shade_view: &wgpu::TextureView,
    shade_format: wgpu::TextureFormat,
    target_width_px: u32,
    target_height_px: u32,
) {
    let Some(ref pl) = renderer.gpu.selection_outline_pipelines else {
        return;
    };
    let w = target_width_px.max(1);
    let h = target_height_px.max(1);

    let tg = SelectionOutlineTargets::ensure(
        &renderer.device,
        pl,
        w,
        h,
        shade_format,
        ctx.depth_reversed_z,
        renderer.gpu.selection_outline_targets.take(),
    );

    let far_ndc = if ctx.depth_reversed_z { 0.0 } else { 1.0 };
    let depth_clear = far_ndc;
    let depth_prepass_pl = if ctx.depth_reversed_z {
        &pl.depth_prepass_rev
    } else {
        &pl.depth_prepass_fwd
    };
    let mask_pl = if ctx.depth_reversed_z {
        &pl.mask_rev
    } else {
        &pl.mask_fwd
    };

    let mask_params = MaskParams {
        reversed_z: if ctx.depth_reversed_z { 1.0 } else { 0.0 },
        depth_bias: 1e-3,
        far_ndc_z: far_ndc,
        _pad: 0.0,
    };
    renderer
        .queue
        .write_buffer(&tg.mask_params_buf, 0, bytemuck::bytes_of(&mask_params));

    let oc = ctx.outline_color;
    let visible_rgb = [oc[0], oc[1], oc[2]];
    let hidden_rgb = [oc[0] * 0.15, oc[1] * 0.15, oc[2] * 0.15];
    let half_texel = [1.0 / tg.half_width as f32, 1.0 / tg.half_height as f32];
    let thickness = pixel_thickness(ctx.outline_width);
    renderer.queue.write_buffer(
        &tg.edge_params_buf,
        0,
        bytemuck::bytes_of(&EdgeParams {
            texel_size: half_texel,
            _pad0: [0.0; 2],
            visible_color: visible_rgb,
            _pad1: 0.0,
            hidden_color: hidden_rgb,
            _pad2: 0.0,
        }),
    );
    renderer.queue.write_buffer(
        &tg.blur_h_params_buf,
        0,
        bytemuck::bytes_of(&BlurParams {
            texel_size: half_texel,
            direction: [1.0, 0.0],
            kernel_radius: thickness,
            _pad0: 0.0,
            _pad1: [0.0; 2],
            _pad2: [0.0; 4],
        }),
    );
    renderer.queue.write_buffer(
        &tg.blur_v_params_buf,
        0,
        bytemuck::bytes_of(&BlurParams {
            texel_size: half_texel,
            direction: [0.0, 1.0],
            kernel_radius: thickness,
            _pad0: 0.0,
            _pad1: [0.0; 2],
            _pad2: [0.0; 4],
        }),
    );
    renderer.queue.write_buffer(
        &tg.overlay_params_buf,
        0,
        bytemuck::bytes_of(&OverlayParams {
            edge_strength: EDGE_STRENGTH,
            fill_strength: ctx.selection_fill_opacity.max(0.0),
            _pad0: [0.0; 2],
            fill_color: [
                ctx.selection_fill_color[0],
                ctx.selection_fill_color[1],
                ctx.selection_fill_color[2],
            ],
            _pad1: 0.0,
        }),
    );

    {
        let clear_c = wgpu::Color {
            r: far_ndc as f64,
            g: 0.0,
            b: 0.0,
            a: 1.0,
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("selection outline depth prepass"),
            color_attachments: &[Some(color_att(&tg.prepass_color_view, wgpu::LoadOp::Clear(clear_c)))],
            depth_stencil_attachment: Some(depth_att(&tg.prepass_depth_view, depth_clear)),
            timestamp_writes: None,
            occlusion_query_set: None, multiview_mask: None,
        });
        renderer.apply_scene_viewport(&mut pass);
        pass.set_pipeline(depth_prepass_pl);
        let mut last_mesh = None;
        for &i in ctx.solid_order {
            if ctx.visible[i].selected {
                continue;
            }
            let dc = ctx.visible[i];
            if dc.vertices.is_empty() && dc.meshlet_data.is_none() {
                continue;
            }
            let dum = dummy_flat(dc);
            let Some(off) = renderer.gpu.flat_pool.push_flat(&dum) else {
                break;
            };
            pass.set_bind_group(0, renderer.gpu.flat_pool.bind_group(), &[off]);
            if let Some(mid) = ctx.mesh_handles[i] {
                renderer.draw_mesh_batched(&mut pass, mid, dc.index_draw_range(), &mut last_mesh);
            }
        }
    }

    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("selection outline mask"),
            color_attachments: &[Some(color_att(&tg.mask_view, wgpu::LoadOp::Clear(wgpu::Color::WHITE)))],
            depth_stencil_attachment: Some(depth_att(&tg.mask_depth_view, depth_clear)),
            timestamp_writes: None,
            occlusion_query_set: None, multiview_mask: None,
        });
        renderer.apply_scene_viewport(&mut pass);
        pass.set_pipeline(mask_pl);
        let mut last_mesh = None;
        for &i in ctx.selected_order {
            let dc = ctx.visible[i];
            let dum = dummy_flat(dc);
            let Some(off) = renderer.gpu.flat_pool.push_flat(&dum) else {
                break;
            };
            pass.set_bind_group(0, renderer.gpu.flat_pool.bind_group(), &[off]);
            pass.set_bind_group(1, &tg.mask_aux_bg, &[]);
            if let Some(mid) = ctx.mesh_handles[i] {
                renderer.draw_mesh_batched(&mut pass, mid, dc.index_draw_range(), &mut last_mesh);
            }
        }
    }

    fullscreen(
        encoder,
        "selection outline downsample",
        &tg.downsample_view,
        &pl.downsample_pipeline,
        &tg.downsample_bg,
        wgpu::LoadOp::Clear(wgpu::Color::WHITE),
    );
    fullscreen(
        encoder,
        "selection outline edge",
        &tg.edge_view,
        &pl.edge_pipeline,
        &tg.edge_bg,
        wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
    );
    fullscreen(
        encoder,
        "selection outline blur h",
        &tg.blur_view,
        &pl.blur_pipeline,
        &tg.blur_h_bg,
        wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
    );
    fullscreen(
        encoder,
        "selection outline blur v",
        &tg.blurred_view,
        &pl.blur_pipeline,
        &tg.blur_v_bg,
        wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
    );
    fullscreen(
        encoder,
        "selection outline overlay",
        shade_view,
        &tg.overlay_pl,
        &tg.overlay_bg,
        wgpu::LoadOp::Load,
    );

    renderer.gpu.selection_outline_targets = Some(tg);
}

fn pixel_thickness(outline_width: f32) -> f32 {
    let t = if outline_width < 0.5 {
        1.0
    } else {
        outline_width
    };
    t.clamp(1.0, 4.0)
}

fn dummy_flat(dc: &crate::render_action::DrawCall) -> FlatUniforms {
    FlatUniforms {
        mvp: dc.mvp.to_cols_array_2d(),
        color: [0.0; 4],
        model: dc.model_matrix.to_cols_array_2d(),
        clip_planes: [[0.0; 4]; 6],
        clip_count: [0.0, 0.0, 0.0, 0.0],
        ..Default::default()
    }
}

fn fullscreen(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    view: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bg: &wgpu::BindGroup,
    load: wgpu::LoadOp<wgpu::Color>,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(color_att(view, load))],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None, multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bg, &[]);
    pass.draw(0..3, 0..1);
}

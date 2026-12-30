use super::pass_edge::{
    EDGE_AA_FEATHER_PX, EDGE_HALF_WIDTH_MIN_PX, EDGE_HALF_WIDTH_SCALE, clip_planes_for_uniforms,
};
use super::PassContext;
use crate::gpu_resource::EdgeLineKind;
use crate::vertex::LineUniforms;

pub(super) fn pass_wireframe(
    renderer: &mut crate::renderer::Renderer,
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
    ctx: &PassContext<'_>,
    scene_pl: &crate::pipelines::DepthModePipelines,
) {
    let pl = scene_pl;
    let depth_clear = if ctx.depth_reversed_z { 0.0 } else { 1.0 };
    // When any sibling is filled (subtree SoDrawStyle), keep the solid pass.
    // Full-scene wireframe still clears because the solid pass did not run.
    let preserve_solid = ctx.visible.iter().any(|dc| dc.appearance().wants_filled());
    let color_load = if preserve_solid {
        wgpu::LoadOp::Load
    } else {
        wgpu::LoadOp::Clear(ctx.bg_color)
    };
    let depth_load = if preserve_solid {
        wgpu::LoadOp::Load
    } else {
        wgpu::LoadOp::Clear(depth_clear)
    };
    let stencil_load = if preserve_solid {
        wgpu::LoadOp::Load
    } else {
        wgpu::LoadOp::Clear(0u32)
    };

    renderer.gpu.line_pool.reset();
    let viewport_w = renderer.current_pass_viewport().width.max(1) as f32;
    let viewport_h = renderer.current_pass_viewport().height.max(1) as f32;
    let half_width_px =
        (renderer.feature_edge_width * EDGE_HALF_WIDTH_SCALE).max(EDGE_HALF_WIDTH_MIN_PX);
    let aa_px = EDGE_AA_FEATHER_PX;
    let clip_planes = clip_planes_for_uniforms(&renderer.frame.clip_planes);
    let clip_count = [renderer.frame.clip_planes.len().min(6) as f32, 0.0, 0.0, 0.0];

    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("Wireframe Pass (AA)"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations { load: color_load, store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth_view,
            depth_ops: Some(wgpu::Operations {
                load: depth_load,
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: Some(wgpu::Operations {
                load: stencil_load,
                store: wgpu::StoreOp::Store,
            }),
        }),
        timestamp_writes: None,
        occlusion_query_set: None, multiview_mask: None,
    });
    renderer.apply_scene_viewport(&mut pass);

    pass.set_stencil_reference(0);
    // AA expanded-quad line pipeline (same as feature edge overlay) instead of
    // single-pixel LineList, so full wireframe stays legible at any DPI.
    pass.set_pipeline(&pl.edge_overlay_aa);
    let mut last_bound_edge_mesh = None;
    for &i in ctx.solid_order {
        let dc = ctx.visible[i];
        if !dc.appearance().wants_full_edges() {
            continue;
        }
        let line_uniforms = LineUniforms {
            mvp: dc.mvp.to_cols_array_2d(),
            color: renderer.wireframe_edge_color,
            line_params: [half_width_px, aa_px, viewport_w, viewport_h],
            model: dc.model_matrix.to_cols_array_2d(),
            clip_planes,
            clip_count,
        };
        if let Some(offset) = renderer.gpu.line_pool.push_line(&line_uniforms) {
            pass.set_bind_group(0, renderer.gpu.line_pool.bind_group(), &[offset]);
            let drawn = if let Some(mesh_id) = ctx.mesh_handles[i] {
                renderer.draw_expanded_edges_batched(
                    &mut pass,
                    mesh_id,
                    &mut last_bound_edge_mesh,
                    EdgeLineKind::WireframeFull,
                )
            } else {
                false
            };
            if !drawn {
                let drew = renderer.bind_and_draw_expanded_edges(
                    &mut pass,
                    dc,
                    ctx.mesh_handles[i],
                    EdgeLineKind::WireframeFull,
                );
                if !drew {
                    pass.set_pipeline(&pl.edge_overlay);
                    renderer.bind_and_draw_edges(
                        &mut pass,
                        dc,
                        ctx.mesh_handles[i],
                        EdgeLineKind::WireframeFull,
                    );
                    pass.set_pipeline(&pl.edge_overlay_aa);
                }
                last_bound_edge_mesh = None;
            }
        }
    }
}

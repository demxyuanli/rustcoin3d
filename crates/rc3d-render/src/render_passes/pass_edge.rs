use super::PassContext;
use crate::gpu_resource::EdgeLineKind;
use crate::vertex::{FlatUniforms, LineUniforms};

pub(super) fn pass_edge_overlay(
    renderer: &mut crate::renderer::Renderer,
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
    ctx: &PassContext<'_>,
    _edge_worthy: bool,
    scene_pl: &crate::pipelines::DepthModePipelines,
) {
    let pl = scene_pl;

    // Reset line pool cursor for this pass
    renderer.gpu.line_pool.reset();

    let viewport_w = renderer.current_pass_viewport().width.max(1) as f32;
    let viewport_h = renderer.current_pass_viewport().height.max(1) as f32;

    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("Edge Overlay Pass (AA)"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            }),
        }),
        timestamp_writes: None,
        occlusion_query_set: None, multiview_mask: None,
    });
    renderer.apply_scene_viewport(&mut pass);

    pass.set_stencil_reference(0);
    pass.set_pipeline(&pl.edge_overlay_aa);

    let edge_kind = if renderer.wireframe_overlay {
        EdgeLineKind::WireframeFull
    } else {
        EdgeLineKind::Feature
    };
    let default_edge_color = match edge_kind {
        EdgeLineKind::WireframeFull => renderer.wireframe_edge_color,
        EdgeLineKind::Feature => renderer.feature_edge_color,
    };

    // Core width from Renderer config (full width in px) with a 0.8px AA feather.
    let half_width_px = (renderer.feature_edge_width * 0.5).max(0.25);
    let aa_px = 0.8;

    let mut last_bound_edge_mesh = None;
    for &i in ctx.edge_order {
        let dc = ctx.visible[i];
        if dc.overlay_color.is_none() && !dc.appearance().wants_edge_overlay() {
            continue;
        }
        let edge_color = dc.overlay_color.unwrap_or(default_edge_color);

        // Classified overlays (silhouette / perimeter / hard / adjacent) live on
        // DrawCall.edge_positions, not the shared GPU edge buffers.
        if !renderer.wireframe_overlay && dc.appearance().wants_cpu_edge_overlay() {
            pass.set_pipeline(&pl.edge_overlay);
            let uniforms = FlatUniforms {
                mvp: dc.mvp.to_cols_array_2d(),
                color: edge_color,
                model: dc.model_matrix.to_cols_array_2d(),
                clip_planes: [[0.0; 4]; 6],
                clip_count: [0.0, 0.0, 0.0, 0.0],
                ..Default::default()
            };
            if let Some(offset) = renderer.gpu.flat_pool.push_flat(&uniforms) {
                pass.set_bind_group(0, renderer.gpu.flat_pool.bind_group(), &[offset]);
                renderer.bind_and_draw_edges(&mut pass, dc, None, EdgeLineKind::Feature);
            }
            pass.set_pipeline(&pl.edge_overlay_aa);
            last_bound_edge_mesh = None;
            continue;
        }

        let line_uniforms = LineUniforms {
            mvp: dc.mvp.to_cols_array_2d(),
            color: edge_color,
            line_params: [half_width_px, aa_px, viewport_w, viewport_h],
        };
        if let Some(offset) = renderer.gpu.line_pool.push_line(&line_uniforms) {
            pass.set_bind_group(0, renderer.gpu.line_pool.bind_group(), &[offset]);
            let drawn = if let Some(mesh_id) = ctx.mesh_handles[i] {
                renderer.draw_expanded_edges_batched(
                    &mut pass,
                    mesh_id,
                    &mut last_bound_edge_mesh,
                    edge_kind,
                )
            } else {
                false
            };
            if !drawn {
                renderer.bind_and_draw_expanded_edges(
                    &mut pass,
                    dc,
                    ctx.mesh_handles[i],
                    edge_kind,
                );
                last_bound_edge_mesh = None;
            }
        }
    }
}

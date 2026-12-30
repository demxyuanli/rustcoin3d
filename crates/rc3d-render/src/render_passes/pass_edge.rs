use super::PassContext;
use crate::gpu_resource::EdgeLineKind;
use crate::vertex::{FlatUniforms, LineUniforms};

/// SDF core half-width as a fraction of `Renderer::feature_edge_width`; the AA
/// feather in `line_aa.wgsl` carries the remaining sub-pixel footprint.
pub(super) const EDGE_HALF_WIDTH_SCALE: f32 = 0.4;
/// Lower bound for the SDF core half-width so hairline edges stay visible.
pub(super) const EDGE_HALF_WIDTH_MIN_PX: f32 = 0.15;
/// Anti-aliasing feather radius in pixels.
pub(super) const EDGE_AA_FEATHER_PX: f32 = 0.6;

/// Pack up to six world-space clip planes for flat/line uniform blocks.
pub(super) fn clip_planes_for_uniforms(planes: &[[f32; 4]]) -> [[f32; 4]; 6] {
    let mut out = [[0.0f32; 4]; 6];
    for (i, plane) in planes.iter().take(6).enumerate() {
        out[i] = *plane;
    }
    out
}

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

    // Thin SDF core (scaled from Renderer config) plus a narrow AA feather:
    // a 0.5px edge setting yields a 0.2px core inside a 0.6px feather, i.e. a
    // ~1.6px footprint whose integrated coverage matches a 1px solid line.
    let half_width_px =
        (renderer.feature_edge_width * EDGE_HALF_WIDTH_SCALE).max(EDGE_HALF_WIDTH_MIN_PX);
    let aa_px = EDGE_AA_FEATHER_PX;

    let clip_planes = clip_planes_for_uniforms(&renderer.frame.clip_planes);
    let clip_count = [renderer.frame.clip_planes.len().min(6) as f32, 0.0, 0.0, 0.0];

    let mut last_bound_edge_mesh = None;
    let mut last_batched_edge: Option<([u32; 16], [u32; 4], crate::gpu_resource::MeshId)> = None;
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
                clip_planes,
                clip_count,
                ..Default::default()
            };
            if let Some(offset) = renderer.gpu.flat_pool.push_flat(&uniforms) {
                pass.set_bind_group(0, renderer.gpu.flat_pool.bind_group(), &[offset]);
                renderer.bind_and_draw_edges(&mut pass, dc, None, EdgeLineKind::Feature);
            }
            pass.set_pipeline(&pl.edge_overlay_aa);
            last_bound_edge_mesh = None;
            last_batched_edge = None;
            continue;
        }

        let line_uniforms = LineUniforms {
            mvp: dc.mvp.to_cols_array_2d(),
            color: edge_color,
            line_params: [half_width_px, aa_px, viewport_w, viewport_h],
            model: dc.model_matrix.to_cols_array_2d(),
            clip_planes,
            clip_count,
        };
        if let Some(mesh_id) = ctx.mesh_handles[i] {
            let key = (
                dc.mvp.to_cols_array().map(f32::to_bits),
                edge_color.map(f32::to_bits),
                mesh_id,
            );
            if last_batched_edge.as_ref() == Some(&key) {
                continue;
            }
            if let Some(offset) = renderer.gpu.line_pool.push_line(&line_uniforms) {
                pass.set_bind_group(0, renderer.gpu.line_pool.bind_group(), &[offset]);
                if renderer.draw_expanded_edges_batched(
                    &mut pass,
                    mesh_id,
                    &mut last_bound_edge_mesh,
                    edge_kind,
                ) {
                    last_batched_edge = Some(key);
                    continue;
                }
            }
            if !renderer.bind_and_draw_expanded_edges(
                &mut pass,
                dc,
                Some(mesh_id),
                edge_kind,
            ) {
                pass.set_pipeline(&pl.edge_overlay);
                renderer.bind_and_draw_edges(&mut pass, dc, Some(mesh_id), edge_kind);
                pass.set_pipeline(&pl.edge_overlay_aa);
            }
            last_bound_edge_mesh = None;
            last_batched_edge = None;
            continue;
        }
        if let Some(offset) = renderer.gpu.line_pool.push_line(&line_uniforms) {
            pass.set_bind_group(0, renderer.gpu.line_pool.bind_group(), &[offset]);
            let drew = renderer.bind_and_draw_expanded_edges(&mut pass, dc, None, edge_kind);
            if !drew {
                pass.set_pipeline(&pl.edge_overlay);
                renderer.bind_and_draw_edges(&mut pass, dc, None, edge_kind);
                pass.set_pipeline(&pl.edge_overlay_aa);
            }
            last_bound_edge_mesh = None;
            last_batched_edge = None;
        }
    }
}

//! Reference grid, origin trihedron, mesh-node markers and gizmo line overlays.
//!
//! Grid geometry lives in `crate::grid` and supports XY/XZ/YZ privileged
//! planes, rectangular/circular layouts, line/point modes and base/tenth colors.

use crate::vertex::{FlatUniforms, LineVertex};
use glam::Mat4;
use wgpu::util::DeviceExt;

fn draw_lines(
    device: &wgpu::Device,
    pass: &mut wgpu::RenderPass<'_>,
    lines: &[LineVertex],
) {
    if lines.len() < 2 {
        return;
    }
    let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("line overlay vb"),
        contents: bytemuck::cast_slice(lines),
        usage: wgpu::BufferUsages::VERTEX,
    });
    pass.set_vertex_buffer(0, vb.slice(..));
    pass.draw(0..lines.len() as u32, 0..1);
}

fn push_flat_draw(
    renderer: &mut crate::renderer::Renderer,
    pass: &mut wgpu::RenderPass<'_>,
    mvp: [[f32; 4]; 4],
    color: [f32; 4],
    lines: &[LineVertex],
) {
    if lines.len() < 2 {
        return;
    }
    let uniforms = FlatUniforms {
        mvp,
        color,
        model: Mat4::IDENTITY.to_cols_array_2d(),
        clip_planes: [[0.0; 4]; 6],
        clip_count: [0.0, 0.0, 0.0, 0.0],
        ..Default::default()
    };
    if let Some(offset) = renderer.gpu.flat_pool.push_flat(&uniforms) {
        pass.set_bind_group(0, renderer.gpu.flat_pool.bind_group(), &[offset]);
        draw_lines(&renderer.device, pass, lines);
    }
}

fn begin_overlay_pass<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    label: &'a str,
    view: &'a wgpu::TextureView,
    depth_view: &'a wgpu::TextureView,
) -> wgpu::RenderPass<'a> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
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
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

/// Draw the configurable work-plane grid.
pub fn pass_grid(
    renderer: &mut crate::renderer::Renderer,
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
    vp: Mat4,
    depth_reversed_z: bool,
) {
    let settings = crate::grid::effective_grid_settings_for_view(
        &renderer.grid_settings,
        renderer.reference_scene_bounds.as_ref(),
        vp,
        depth_reversed_z,
    );
    let geom = crate::grid::build_grid_lines(&settings);
    let mvp = vp.to_cols_array_2d();

    let mut pass = begin_overlay_pass(encoder, "Grid Pass", view, depth_view);
    renderer.apply_scene_viewport(&mut pass);
    let grid_pl = if depth_reversed_z {
        &renderer.gpu.pipelines.grid_lines_reverse
    } else {
        &renderer.gpu.pipelines.grid_lines_forward
    };
    pass.set_pipeline(grid_pl);

    push_flat_draw(renderer, &mut pass, mvp, settings.color_tenth, &geom.tenth);
    push_flat_draw(renderer, &mut pass, mvp, settings.color_base, &geom.base);
    push_flat_draw(renderer, &mut pass, mvp, geom.axis_u_color, &geom.axis_u);
    push_flat_draw(renderer, &mut pass, mvp, geom.axis_v_color, &geom.axis_v);
}

/// Draw translucent datum reference planes (XY / XZ / YZ) with borders.
pub fn pass_reference_planes(
    renderer: &mut crate::renderer::Renderer,
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
    vp: Mat4,
    depth_reversed_z: bool,
) {
    let settings = crate::reference_planes::effective_reference_planes(
        &renderer.reference_planes,
        renderer.reference_scene_bounds.as_ref(),
    );
    let meshes = crate::reference_planes::build_reference_planes(&settings);
    if meshes.is_empty() {
        return;
    }
    let mvp = vp.to_cols_array_2d();
    let mut pass = begin_overlay_pass(encoder, "Reference Planes", view, depth_view);
    renderer.apply_scene_viewport(&mut pass);

    let fill_pl = if depth_reversed_z {
        &renderer.gpu.pipelines.reference_fill_reverse
    } else {
        &renderer.gpu.pipelines.reference_fill_forward
    };
    pass.set_pipeline(fill_pl);
    for mesh in &meshes {
        push_flat_draw(renderer, &mut pass, mvp, mesh.fill_color, &mesh.fill);
    }

    let line_pl = if depth_reversed_z {
        &renderer.gpu.pipelines.grid_lines_reverse
    } else {
        &renderer.gpu.pipelines.grid_lines_forward
    };
    pass.set_pipeline(line_pl);
    for mesh in &meshes {
        push_flat_draw(renderer, &mut pass, mvp, mesh.border_color, &mesh.border);
    }
}

/// Draw the corner origin trihedron (X red / Y green / Z blue).
pub fn pass_origin_trihedron(
    renderer: &mut crate::renderer::Renderer,
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
    vp: Mat4,
    depth_reversed_z: bool,
) {
    let size = crate::grid::effective_origin_trihedron_size(
        renderer.origin_trihedron_size,
        renderer.origin_trihedron_auto_fit,
        renderer.reference_scene_bounds.as_ref(),
    );
    let axes = crate::grid::origin_trihedron_lines_with(size, &renderer.origin_trihedron_axes);
    let mvp = vp.to_cols_array_2d();

    let mut pass = begin_overlay_pass(encoder, "Origin Trihedron", view, depth_view);
    renderer.apply_scene_viewport(&mut pass);
    let grid_pl = if depth_reversed_z {
        &renderer.gpu.pipelines.grid_lines_reverse
    } else {
        &renderer.gpu.pipelines.grid_lines_forward
    };
    pass.set_pipeline(grid_pl);
    for (lines, color) in axes {
        push_flat_draw(renderer, &mut pass, mvp, color, &lines);
    }
}

/// Draw marker crosses at the unique vertices of mesh draw calls
/// (equivalent to OCCT/Mayo `MeshVS_DA_DisplayNodes`).
pub fn pass_mesh_node_markers(
    renderer: &mut crate::renderer::Renderer,
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
    vp: Mat4,
    depth_reversed_z: bool,
) {
    if renderer.node_marker_lines.len() < 2 {
        return;
    }
    let lines = renderer.node_marker_lines.clone();
    let mvp = vp.to_cols_array_2d();

    let mut pass = begin_overlay_pass(encoder, "Mesh Node Markers", view, depth_view);
    renderer.apply_scene_viewport(&mut pass);
    let grid_pl = if depth_reversed_z {
        &renderer.gpu.pipelines.grid_lines_reverse
    } else {
        &renderer.gpu.pipelines.grid_lines_forward
    };
    pass.set_pipeline(grid_pl);
    push_flat_draw(renderer, &mut pass, mvp, [0.95, 0.62, 0.12, 0.95], &lines);
}

/// World-space transform gizmo overlay (always on top of the shade target).
pub fn pass_gizmo_lines(
    renderer: &mut crate::renderer::Renderer,
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    vp: Mat4,
    _depth_reversed_z: bool,
) {
    if renderer.gizmo_line_batches.is_empty() && renderer.gizmo_triangle_batches.is_empty() {
        return;
    }
    let batches = renderer.gizmo_line_batches.clone();
    let triangle_batches = renderer.gizmo_triangle_batches.clone();
    let mvp = vp.to_cols_array_2d();

    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("Gizmo Overlay"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    renderer.apply_scene_viewport(&mut pass);
    if !triangle_batches.is_empty() {
        pass.set_pipeline(&renderer.gpu.pipelines.overlay_triangles);
        for (tris, color) in triangle_batches {
            push_flat_draw(renderer, &mut pass, mvp, color, &tris);
        }
    }
    pass.set_pipeline(&renderer.gpu.pipelines.overlay_lines);

    for (lines, color) in batches {
        push_flat_draw(renderer, &mut pass, mvp, color, &lines);
    }
}

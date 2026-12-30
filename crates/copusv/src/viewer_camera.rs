//! Camera projection / standard-view / fit helpers for `import_viewer`.

use rc3d_core::aabb::Aabb;
use rc3d_core::math::Vec3;
use rc3d_core::NodeId;
use rc3d_engine_api::{CameraController, Engine, StandardView};
use rc3d_scene::node_data::*;
use rc3d_scene::SceneGraph;

use crate::viewer::ProjectionMode;

pub(crate) const PERSP_FOV: f32 = std::f32::consts::FRAC_PI_4;

pub(crate) fn viewport_aspect(engine: &Engine) -> f32 {
    engine
        .renderer
        .as_ref()
        .map(|r| r.config.width.max(1) as f32 / r.config.height.max(1) as f32)
        .unwrap_or(4.0 / 3.0)
}

pub(crate) fn projection_ortho_scale() -> f32 {
    2.0 * (PERSP_FOV * 0.5).tan()
}

fn find_first_camera_in(graph: &SceneGraph, root: NodeId) -> Option<NodeId> {
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        let entry = graph.get(node)?;
        if matches!(
            entry.data,
            NodeData::PerspectiveCamera(_) | NodeData::OrthographicCamera(_)
        ) {
            return Some(node);
        }
        stack.extend(entry.children.iter().copied());
    }
    None
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CameraFrame {
    pub position: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub forward: Vec3,
    pub perspective: bool,
    pub tan_half_fov: f32,
    pub ortho_height: f32,
}

/// Basis and projection parameters for the first camera found in the scene.
pub(crate) fn camera_frame(engine: &Engine) -> Option<CameraFrame> {
    let graph = &engine.world.graph;
    let roots: Vec<NodeId> = graph.roots().to_vec();
    for root in roots {
        let Some(node) = find_first_camera_in(graph, root) else {
            continue;
        };
        let Some(entry) = graph.get(node) else {
            continue;
        };
        match &entry.data {
            NodeData::PerspectiveCamera(cam) => {
                let inv = cam.orientation.inverse();
                return Some(CameraFrame {
                    position: cam.position,
                    right: inv.transform_vector3(Vec3::X).normalize(),
                    up: inv.transform_vector3(Vec3::Y).normalize(),
                    forward: inv.transform_vector3(Vec3::NEG_Z).normalize(),
                    perspective: true,
                    tan_half_fov: (cam.fov * 0.5).tan(),
                    ortho_height: 0.0,
                });
            }
            NodeData::OrthographicCamera(cam) => {
                let inv = cam.orientation.inverse();
                return Some(CameraFrame {
                    position: cam.position,
                    right: inv.transform_vector3(Vec3::X).normalize(),
                    up: inv.transform_vector3(Vec3::Y).normalize(),
                    forward: inv.transform_vector3(Vec3::NEG_Z).normalize(),
                    perspective: false,
                    tan_half_fov: 0.0,
                    ortho_height: cam.height,
                });
            }
            _ => {}
        }
    }
    None
}

pub(crate) fn set_projection(engine: &mut Engine, mode: ProjectionMode) {
    let scale = projection_ortho_scale();
    {
        let ctrl = &mut engine.controller;
        ctrl.clear_motion();
        match mode {
            ProjectionMode::Perspective => {
                let ortho_height = ctrl.distance * ctrl.ortho_height_scale;
                ctrl.ortho_height_scale = scale;
                if ortho_height > 1.0e-4 {
                    ctrl.distance = (ortho_height / scale).max(0.01);
                }
            }
            ProjectionMode::Orthographic => {
                ctrl.ortho_height_scale = scale;
            }
        }
        ctrl.position_changed.set(true);
    }

    let graph = &mut engine.world.graph;
    let roots: Vec<NodeId> = graph.roots().to_vec();
    for root in roots {
        let Some(node) = find_first_camera_in(graph, root) else {
            continue;
        };
        let new_data = match graph.get(node).map(|entry| &entry.data) {
            Some(NodeData::OrthographicCamera(cam)) if mode == ProjectionMode::Perspective => {
                Some(NodeData::PerspectiveCamera(PerspectiveCameraNode {
                    position: cam.position,
                    orientation: cam.orientation,
                    fov: PERSP_FOV,
                    near: cam.near,
                    far: cam.far,
                    aspect: cam.aspect,
                    reverse_depth: cam.reverse_depth,
                }))
            }
            Some(NodeData::PerspectiveCamera(cam)) if mode == ProjectionMode::Orthographic => {
                let height = engine.controller.distance * scale;
                Some(NodeData::OrthographicCamera(OrthographicCameraNode {
                    position: cam.position,
                    orientation: cam.orientation,
                    height,
                    near: cam.near,
                    far: cam.far,
                    aspect: cam.aspect,
                    reverse_depth: cam.reverse_depth,
                }))
            }
            _ => None,
        };
        if let Some(data) = new_data {
            if let Some(entry) = graph.get_mut(node) {
                entry.data = data;
            }
            rc3d_render::dirty_flags::mark_node_dirty(
                graph,
                node,
                rc3d_scene::node_entry::dirty_flags::TRANSFORM,
            );
        }
        break;
    }
}

pub(crate) fn apply_standard_view(
    ctrl: &mut CameraController,
    view: StandardView,
    bounds: &Aabb,
    aspect: f32,
    projection: ProjectionMode,
) {
    let height = ctrl.fit_standard_view_orthographic(view, bounds, aspect, 0.01);
    if projection == ProjectionMode::Perspective {
        let scale = projection_ortho_scale();
        ctrl.ortho_height_scale = scale;
        ctrl.distance = (height / scale).max(0.01);
        ctrl.set_clip_bounds(Some(bounds.clone()));
    }
    ctrl.position_changed.set(true);
}

pub(crate) fn fit_all(
    ctrl: &mut CameraController,
    bounds: &Aabb,
    aspect: f32,
    projection: ProjectionMode,
) {
    ctrl.clear_motion();
    let center = bounds.center();
    let offset = ctrl.eye_position() - ctrl.target;
    let dir = if offset.length_squared() > 1.0e-8 {
        offset.normalize()
    } else {
        StandardView::Iso.direction()
    };
    let forward = -dir;
    let mut right = forward.cross(ctrl.up);
    if right.length_squared() < 1.0e-6 {
        right = forward.cross(Vec3::Z);
    }
    if right.length_squared() < 1.0e-6 {
        right = Vec3::X;
    }
    let right = right.normalize();
    let up = right.cross(forward).normalize();
    let mut half_w = 0.0f32;
    let mut half_h = 0.0f32;
    let (min, max) = (bounds.min, bounds.max);
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let corner = Vec3::new(
                    if ix == 0 { min.x } else { max.x },
                    if iy == 0 { min.y } else { max.y },
                    if iz == 0 { min.z } else { max.z },
                ) - center;
                half_w = half_w.max(corner.dot(right).abs());
                half_h = half_h.max(corner.dot(up).abs());
            }
        }
    }
    let aspect = aspect.max(0.01);
    let height = (2.0 * half_h).max(2.0 * half_w / aspect).max(0.01) * 1.02;
    let radius = (bounds.size().length() * 0.5).max(0.25);
    ctrl.target = center;
    match projection {
        ProjectionMode::Orthographic => {
            ctrl.distance = radius * 2.4;
            ctrl.ortho_height_scale = height / ctrl.distance.max(0.01);
        }
        ProjectionMode::Perspective => {
            let scale = projection_ortho_scale();
            ctrl.ortho_height_scale = scale;
            ctrl.distance = (height / scale).max(radius * 0.75).max(0.01);
        }
    }
    ctrl.set_clip_bounds(Some(bounds.clone()));
    ctrl.position_changed.set(true);
}

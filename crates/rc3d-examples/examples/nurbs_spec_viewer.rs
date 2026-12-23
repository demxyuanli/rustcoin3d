//! NURBS exact-surface viewer through the GeometrySpec data contract.
//!
//! The surface is evaluated into a GeometrySpec with analytic normals and
//! exact boundary edges, then attached to an IndexedFaceSet node so the render
//! pipeline consumes only the neutral data document. The engine's runtime
//! refinement loop re-issues GeometrySpecRequest documents when the camera
//! settles and writes the new GeometrySpec back into the node.
//!
//! Usage: cargo run -p rc3d-examples --example nurbs_spec_viewer

use rc3d_core::geometry_spec::GeometrySpecRequest;
use rc3d_core::math::Vec3;
use rc3d_examples::common::run_example;
use rc3d_nurbs::{NurbsGeometrySpecBuilder, NurbsRenderSurface};
use rc3d_scene::node_data::*;

fn build_surface() -> NurbsRenderSurface {
    let u_count = 7;
    let v_count = 7;
    let mut points = Vec::with_capacity(u_count);
    for i in 0..u_count {
        let u = i as f32 / (u_count - 1) as f32;
        let mut row = Vec::with_capacity(v_count);
        for j in 0..v_count {
            let v = j as f32 / (v_count - 1) as f32;
            let x = (u - 0.5) * 4.0;
            let z = (v - 0.5) * 4.0;
            let y = ((x * 1.2).sin() * (z * 1.2).cos() + 1.0) * 0.8;
            row.push(Vec3::new(x, y, z));
        }
        points.push(row);
    }
    NurbsRenderSurface::from_points_grid(&points, 3, 3)
}

fn main() {
    run_example("NURBS GeometrySpec Viewer", |engine| {
        let eye = Vec3::new(4.5, 4.0, 6.0);
        let target = Vec3::new(0.0, 0.8, 0.0);
        {
            let ctrl = engine.camera_mut();
            let offset = eye - target;
            ctrl.target = target;
            ctrl.distance = offset.length();
            ctrl.pitch = (offset.y / ctrl.distance).asin();
            ctrl.yaw = offset.x.atan2(offset.z);
            ctrl.up = Vec3::Y;
        }

        let graph = engine.scene_mut();
        let root = graph.add_root(NodeData::Separator(SeparatorNode));

        let aspect = 4.0 / 3.0;
        let camera = PerspectiveCameraNode::look_at(
            eye,
            target,
            Vec3::Y,
            std::f32::consts::FRAC_PI_4,
            aspect,
        );
        let mvp = camera.projection_matrix() * camera.view_matrix();
        graph.add_child(root, NodeData::PerspectiveCamera(camera));

        graph.add_child(root, NodeData::DirectionalLight(DirectionalLightNode {
            direction: Vec3::new(-1.0, -1.0, -0.6).normalize(),
            color: Vec3::ONE,
            intensity: 1.0,
            light_group: None,
        }));
        graph.add_child(root, NodeData::DirectionalLight(DirectionalLightNode {
            direction: Vec3::new(0.6, -0.2, 0.8).normalize(),
            color: Vec3::new(0.55, 0.7, 1.0),
            intensity: 0.4,
            light_group: None,
        }));

        let builder = NurbsGeometrySpecBuilder::new(build_surface());
        let request = GeometrySpecRequest {
            mvp,
            viewport: (1024.0, 768.0),
            camera_pos: eye,
            light_dir: Vec3::new(-1.0, -1.0, -0.6).normalize(),
            quality_scale: 1.0,
            ..Default::default()
        };
        let spec = builder.build_spec(&request);

        let sep = graph.add_child(root, NodeData::Separator(SeparatorNode));
        graph.add_child(sep, NodeData::Material(MaterialNode {
            base_color: Vec3::new(0.32, 0.58, 0.86),
            diffuse_color: Vec3::new(0.32, 0.58, 0.86),
            roughness: 0.35,
            metallic: 0.15,
            ..Default::default()
        }));
        let ifs_id = graph.add_child(
            sep,
            NodeData::IndexedFaceSet(IndexedFaceSetNode::from_geometry_spec(spec)),
        );
        engine
            .geometry_refinement_mut()
            .bind_nurbs_builder(ifs_id, builder);
    });
}

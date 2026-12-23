//! Reusable example scenes shared by example binaries and downstream viewers.
//!
//! Each scene is built as plain engine data (a `SceneGraph` plus optional
//! `EngineRegistry`) so applications can reuse the showcase scenes without
//! copying the scene construction code.

use std::f32::consts::FRAC_PI_4;

use rc3d_core::math::Vec3;
use rc3d_engine::{
    CalculatorEngine, ComposeVec3fEngine, ConcatenateEngine, DecomposeVec3fEngine,
    ElapsedTimeEngine, EngineRegistry, GateEngine, SineOscillatorEngine,
};
use rc3d_engine_api::Engine;
use rc3d_scene::node_data::{
    CubeNode, DirectionalLightNode, MaterialNode, NodeData, PerspectiveCameraNode, SeparatorNode,
    SphereNode, TransformNode,
};
use rc3d_scene::{FieldRef, SceneGraph};
use rc3d_scene_api::{
    Cube, DirectionalLight, Material, PerspectiveCamera, PointLight, Scene, Sphere,
};

/// Built-in example scenes that downstream viewers can reuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExampleScene {
    PbrShowcase,
    RotatingCube,
    HelloScene,
}

impl ExampleScene {
    pub const ALL: [ExampleScene; 3] = [
        ExampleScene::PbrShowcase,
        ExampleScene::RotatingCube,
        ExampleScene::HelloScene,
    ];

    /// Stable identifier used by CLI / tool arguments.
    pub fn id(self) -> &'static str {
        match self {
            ExampleScene::PbrShowcase => "pbr_showcase",
            ExampleScene::RotatingCube => "rotating_cube",
            ExampleScene::HelloScene => "hello_scene",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        let key = value.trim().to_ascii_lowercase();
        Self::ALL
            .iter()
            .copied()
            .find(|scene| scene.id() == key)
    }

    pub fn title(self) -> &'static str {
        match self {
            ExampleScene::PbrShowcase => "PBR Sphere Grid",
            ExampleScene::RotatingCube => "Rotating Cube",
            ExampleScene::HelloScene => "Hello Scene",
        }
    }

    pub fn source(self) -> &'static str {
        match self {
            ExampleScene::PbrShowcase => "rc3d-examples/examples/pbr_scene.rs",
            ExampleScene::RotatingCube => "rc3d-examples/examples/rotating_cube.rs",
            ExampleScene::HelloScene => "rc3d-examples/examples/hello_scene.rs",
        }
    }

    pub fn animated(self) -> bool {
        matches!(self, ExampleScene::RotatingCube)
    }

    /// Build the scene graph (and optional engine registry) for this scene.
    pub fn build(self) -> (SceneGraph, Option<EngineRegistry>) {
        match self {
            ExampleScene::PbrShowcase => (build_pbr_showcase(), None),
            ExampleScene::RotatingCube => {
                let (graph, engines) = build_rotating_cube();
                (graph, Some(engines))
            }
            ExampleScene::HelloScene => (build_hello_scene(), None),
        }
    }

    /// Default camera pose as `(target, eye, up)`.
    pub fn camera_pose(self) -> (Vec3, Vec3, Vec3) {
        match self {
            ExampleScene::PbrShowcase => (
                Vec3::new(8.75, 0.8, 8.75),
                Vec3::new(21.86, 13.72, 27.11),
                Vec3::Y,
            ),
            ExampleScene::RotatingCube => (
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(5.0, 4.0, 8.0),
                Vec3::Y,
            ),
            ExampleScene::HelloScene => (Vec3::ZERO, Vec3::new(2.0, 2.0, 4.0), Vec3::Y),
        }
    }

    /// Replace the engine scene with this example scene and reset its camera.
    pub fn apply(self, engine: &mut Engine) {
        engine.world_mut().engines = None;
        let (graph, engines) = self.build();
        engine.load_scene(graph);
        engine.world_mut().engines = engines;
        self.reset_camera(engine);
        engine.continuous_redraw = self.animated();
    }

    /// Reset the active camera to this scene's default pose.
    pub fn reset_camera(self, engine: &mut Engine) {
        let (target, eye, up) = self.camera_pose();
        set_camera_look_at(engine, target, eye, up);
    }
}

/// Point the active engine camera at `target` from `eye`.
pub fn set_camera_look_at(engine: &mut Engine, target: Vec3, eye: Vec3, up: Vec3) {
    if let Some(vc) = engine.viewport_cameras.active_mut() {
        vc.controller.look_from(target, eye, up);
        vc.controller.middle_orbit_held = false;
        vc.controller.left_orbit_held = false;
        vc.controller.panning = false;
        return;
    }
    engine.controller.look_from(target, eye, up);
    engine.controller.middle_orbit_held = false;
    engine.controller.left_orbit_held = false;
    engine.controller.panning = false;
}

/// Replace the engine scene with an example scene (convenience wrapper).
pub fn apply_example_scene(engine: &mut Engine, scene: ExampleScene) {
    scene.apply(engine);
}

/// Build the PBR sphere grid showcase scene.
pub fn build_pbr_showcase() -> SceneGraph {
    const GRID_SIZE: usize = 7;
    const SPACING: f32 = 2.5;

    let mut scene = Scene::new();
    let half = GRID_SIZE as f32 * SPACING * 0.5;

    scene.set_camera(PerspectiveCamera::look_at(
        Vec3::new(-2.0, 8.0, 14.0),
        Vec3::new(half, 0.5, half),
        Vec3::Y,
        FRAC_PI_4,
        800.0 / 600.0,
    ));

    scene.add_light(DirectionalLight::sun(Vec3::new(-0.5, -0.8, -0.3), 1.5));
    scene.add_light(
        DirectionalLight::sun(Vec3::new(0.7, -0.3, 0.5), 0.6).color(0.6, 0.7, 1.0),
    );
    scene.add_point_light(PointLight::new(
        Vec3::new(half * 0.6, 3.0, half * 0.6),
        Vec3::new(1.0, 0.9, 0.8),
        20.0,
    ));

    let floor_size = GRID_SIZE as f32 * SPACING * 1.5;
    scene.add(
        Cube::default()
            .width(floor_size)
            .height(0.2)
            .depth(floor_size)
            .at(floor_size * 0.5, -0.5, floor_size * 0.5)
            .material(Material::pbr().base_color(0.5, 0.5, 0.5).roughness(0.9)),
    );

    for row in 0..GRID_SIZE {
        let roughness = row as f32 / (GRID_SIZE - 1) as f32;
        for col in 0..GRID_SIZE {
            let metallic = col as f32 / (GRID_SIZE - 1) as f32;
            let hue = 0.12 + metallic * 0.05;
            let saturation = 0.3 + roughness * 0.4;
            let base = hsl_to_rgb(hue, saturation, 0.7);
            scene.add(
                Sphere::default()
                    .at(col as f32 * SPACING, 1.2, row as f32 * SPACING)
                    .material(
                        Material::pbr()
                            .base_color(base.x, base.y, base.z)
                            .metallic(metallic)
                            .roughness(roughness),
                    ),
            );
        }
    }

    scene.build()
}

/// Convert HSL (all components in 0..1) to linear RGB.
pub fn hsl_to_rgb(h: f32, s: f32, l: f32) -> Vec3 {
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let x = c * (1.0 - ((h * 6.0) % 2.0 - 1.0).abs());
    let m = l - c * 0.5;
    let (r, g, b) = match (h * 6.0) as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    Vec3::new(r + m, g + m, b + m)
}

/// Build the rotating cube scene with its cross-node field/engine graph.
pub fn build_rotating_cube() -> (SceneGraph, EngineRegistry) {
    let mut graph = SceneGraph::new();
    let root = graph.add_root(NodeData::Separator(SeparatorNode));

    graph.add_child(
        root,
        NodeData::PerspectiveCamera(PerspectiveCameraNode::look_at(
            Vec3::new(5.0, 4.0, 8.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::Y,
            FRAC_PI_4,
            800.0 / 600.0,
        )),
    );

    graph.add_child(
        root,
        NodeData::DirectionalLight(DirectionalLightNode {
            direction: Vec3::new(-1.0, -1.0, -1.0).normalize(),
            color: Vec3::ONE,
            intensity: 1.0,
            light_group: None,
        }),
    );

    let sep = graph.add_child(root, NodeData::Separator(SeparatorNode));
    let transform_id = graph.add_child(sep, NodeData::Transform(TransformNode::default()));
    graph.add_child(
        sep,
        NodeData::Material(MaterialNode::from_diffuse(Vec3::new(0.2, 0.5, 0.8))),
    );
    graph.add_child(sep, NodeData::Cube(CubeNode::default()));

    let follow_sep = graph.add_child(root, NodeData::Separator(SeparatorNode));
    let follow_tf = graph.add_child(
        follow_sep,
        NodeData::Transform(TransformNode::from_translation(Vec3::new(-2.0, 0.0, 0.0))),
    );
    graph.add_child(
        follow_sep,
        NodeData::Material(MaterialNode::from_diffuse(Vec3::new(0.3, 0.7, 0.4))),
    );
    graph.add_child(follow_sep, NodeData::Cube(CubeNode::default()));
    graph.connect_fields(
        FieldRef::new(transform_id, 1),
        FieldRef::new(follow_tf, 1),
    );

    let bounce_sep = graph.add_child(root, NodeData::Separator(SeparatorNode));
    let bounce_tf = graph.add_child(
        bounce_sep,
        NodeData::Transform(TransformNode::from_translation(Vec3::new(2.0, 0.0, 0.0))),
    );
    graph.add_child(
        bounce_sep,
        NodeData::Material(MaterialNode::from_diffuse(Vec3::new(0.8, 0.4, 0.2))),
    );
    graph.add_child(bounce_sep, NodeData::Cube(CubeNode::default()));

    let pulse_sep = graph.add_child(root, NodeData::Separator(SeparatorNode));
    let pulse_tf = graph.add_child(
        pulse_sep,
        NodeData::Transform(TransformNode::from_translation(Vec3::new(4.0, 0.0, 0.0))),
    );
    graph.add_child(
        pulse_sep,
        NodeData::Material(MaterialNode::from_diffuse(Vec3::new(0.7, 0.7, 0.2))),
    );
    graph.add_child(pulse_sep, NodeData::Sphere(SphereNode::default()));

    let mut engines = EngineRegistry::new();
    engines.add(ElapsedTimeEngine::new(transform_id, 1.0, Vec3::Y));

    let sine = engines.add(SineOscillatorEngine::unbound(1.2, 1.0));
    let gate = engines.add(GateEngine::new());
    let calc = engines.add(CalculatorEngine::from_expr("oA = iA * 0.5"));
    let compose = engines.add(ComposeVec3fEngine::unbound_xyz(2.0, 0.0, 0.0));
    let decomp = engines.add(DecomposeVec3fEngine::new());
    let concat = engines.add(ConcatenateEngine::new());
    let pulse = engines.add(ComposeVec3fEngine::unbound_xyz(4.0, 0.0, 0.0));

    engines.connect_engines(sine, "value", gate, "input");
    engines.connect_engines(gate, "output", calc, "iA");
    engines.connect_engines(calc, "oA", compose, "y");
    engines.connect_to_node(compose, "vector", bounce_tf, 0);
    engines.connect_engines(compose, "vector", decomp, "vector");
    engines.connect_engines(decomp, "x", concat, "input0");
    engines.connect_engines(decomp, "y", concat, "input1");
    engines.connect_engines(decomp, "y", pulse, "y");
    engines.connect_to_node(pulse, "vector", pulse_tf, 0);

    (graph, engines)
}

/// Build the minimal hello-world cube scene.
pub fn build_hello_scene() -> SceneGraph {
    let mut scene = Scene::new();

    scene.set_camera(PerspectiveCamera::look_at(
        Vec3::new(2.0, 2.0, 4.0),
        Vec3::ZERO,
        Vec3::Y,
        FRAC_PI_4,
        800.0 / 600.0,
    ));

    scene.add_light(DirectionalLight::sun(Vec3::new(-1.0, -1.0, -1.0), 1.0));

    scene.add(
        Cube::default()
            .material(Material::pbr().base_color(0.2, 0.5, 0.8).roughness(0.3)),
    );

    scene.build()
}

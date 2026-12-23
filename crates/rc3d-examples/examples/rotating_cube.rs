//! Rotating cube — engine family + cross-node field graph.
//!
//! Usage: cargo run -p rc3d-examples --example rotating_cube

use rc3d_examples::common::run_example;
use rc3d_examples::scenes::build_rotating_cube;

fn main() {
    run_example("Rotating Cube", |engine| {
        let (graph, engines) = build_rotating_cube();
        engine.load_scene(graph);
        engine.world_mut().engines = Some(engines);
    });
}

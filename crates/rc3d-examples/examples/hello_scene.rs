//! Minimal scene using the scene-api DSL, driven by the Engine facade.
//!
//! Usage: cargo run -p rc3d-examples --example hello_scene

use rc3d_examples::common::run_example;
use rc3d_examples::scenes::build_hello_scene;

fn main() {
    run_example("Hello Scene", |engine| {
        engine.load_scene(build_hello_scene());
    });
}

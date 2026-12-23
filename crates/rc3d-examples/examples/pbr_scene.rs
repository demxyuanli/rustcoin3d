//! PBR material showcase — 7x7 sphere grid with roughness vs metallic.
//!
//! Usage: cargo run -p rc3d-examples --example pbr_scene

use rc3d_examples::common::run_example;
use rc3d_examples::scenes::build_pbr_showcase;

fn main() {
    run_example("PBR Scene", |engine| {
        engine.load_scene(build_pbr_showcase());
    });
}

//! Frame-cost probe: draw-list build for a few hundred objects.
//! Run: cargo run --release -p forge-core --example perf_probe
use std::time::Instant;

use forge_core::{PrimitiveKind, Scene};

fn main() {
    let mut scene = Scene::starter();
    let mut parent = None;
    for i in 0..500 {
        let id = scene.add_primitive(PrimitiveKind::ALL[i % 6]);
        if i % 10 == 0 {
            parent = Some(id);
        } else if let Some(p) = parent {
            scene.set_parent(id, Some(p));
        }
    }
    let frames = 2000;
    let start = Instant::now();
    let mut total = 0usize;
    for _ in 0..frames {
        total += scene.visible_mesh_world_matrices().len();
    }
    let per_frame_us = start.elapsed().as_secs_f64() * 1e6 / frames as f64;
    println!("501 objects: draw list {per_frame_us:.1} us/frame ({total} drawn total)");

    let start = Instant::now();
    for _ in 0..frames {
        std::hint::black_box(scene.clone());
    }
    let clone_us = start.elapsed().as_secs_f64() * 1e6 / frames as f64;
    println!("scene clone (old Props per-frame cost): {clone_us:.1} us");
}

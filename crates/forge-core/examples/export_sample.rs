//! Dev tool: write sample exports of the starter scene so external
//! validators and tools can check them. Usage:
//! `cargo run -p forge-core --example export_sample -- <out-dir>`

use forge_core::{export_glb, export_obj, export_rbxmx, PrimitiveKind, Scene};
use glam::Vec3;

fn main() {
    let out = std::env::args().nth(1).unwrap_or_else(|| ".".to_string());
    let mut scene = Scene::starter();
    let sphere = scene.add_primitive(PrimitiveKind::Sphere);
    scene.get_mut(sphere).unwrap().transform.location = Vec3::new(3.0, 0.0, 1.0);
    let cone = scene.add_primitive(PrimitiveKind::Cone);
    scene.get_mut(cone).unwrap().transform.location = Vec3::new(-3.0, 0.0, 1.0);
    std::fs::write(format!("{out}/sample.obj"), export_obj(&scene)).unwrap();
    std::fs::write(format!("{out}/sample.glb"), export_glb(&scene)).unwrap();
    std::fs::write(
        format!("{out}/sample.rbxmx"),
        export_rbxmx(&scene, "Sample"),
    )
    .unwrap();
    println!("wrote sample.obj/.glb/.rbxmx to {out}");
}

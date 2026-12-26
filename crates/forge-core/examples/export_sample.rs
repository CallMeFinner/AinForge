//! Dev tool: write sample exports of the starter scene so external
//! validators and tools can check them. Usage:
//! `cargo run -p forge-core --example export_sample -- <out-dir>`
//!
//! The starter cube is edited (top face extruded, then inset)
//! and carries a Mirror modifier, so the sample also covers the
//! evaluated-mesh OBJ/GLB path and the RBXMX Part placeholder
//! for edited objects. A second file, `animated.glb`, keys a
//! bounce on the cube and a move on the camera so the Khronos
//! validator checks the sampled animation channels and camera
//! node too. `phase6.glb` carries a curve, a text object,
//! and a checker node material (baked on export).

use forge_core::paint::VertexColors;
use forge_core::{
    export_glb, export_obj, export_rbxmx, import_glb, Axis, Channel, CurvePreset, Interpolation,
    MaterialId, Modifier, NodeGraph, PrimitiveKind, Scene,
};
use glam::Vec3;

fn main() {
    let out = std::env::args().nth(1).unwrap_or_else(|| ".".to_string());
    let mut scene = Scene::starter();
    let cube = scene.selected.expect("starter cube selected");
    let mesh = scene.ensure_editable(cube).expect("cube is a mesh");
    mesh.extrude_faces(&[0], 0.5).expect("extrude top face");
    mesh.inset_faces(&[0], 0.2).expect("inset extruded cap");
    scene
        .get_mut(cube)
        .unwrap()
        .modifiers
        .push(Modifier::mirror(Axis::X));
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
    // Animated sample: cube bounce with easing, camera dolly.
    let mut animated = Scene::starter();
    animated.animation.frame_end = 25;
    let cube = animated.selected.expect("starter cube");
    let base = animated.get(cube).unwrap().transform;
    animated
        .animation
        .insert_keys(cube, 1, &base, &Channel::ALL, Interpolation::EaseOut);
    let mut lifted = base;
    lifted.location.z = 5.0;
    lifted.rotation_deg.z = 90.0;
    animated
        .animation
        .insert_keys(cube, 13, &lifted, &Channel::ALL, Interpolation::EaseIn);
    animated
        .animation
        .insert_keys(cube, 25, &base, &Channel::ALL, Interpolation::Linear);
    let camera = animated.cameras().next().expect("starter camera").id;
    let cam_base = animated.get(camera).unwrap().transform;
    animated.animation.insert_keys(
        camera,
        1,
        &cam_base,
        &[Channel::Location],
        Interpolation::EaseInOut,
    );
    let mut cam_moved = cam_base;
    cam_moved.location = Vec3::new(9.0, -9.0, 6.0);
    animated.animation.insert_keys(
        camera,
        25,
        &cam_moved,
        &[Channel::Location],
        Interpolation::Linear,
    );
    std::fs::write(format!("{out}/animated.glb"), export_glb(&animated)).unwrap();
    // Rigged sample: bound cube, two bones, shape key, bone +
    // shape animation, so the validator checks skins, morph
    // targets, inverse bind matrices, and weight channels.
    let mut rigged = Scene::starter();
    rigged.animation.frame_end = 25;
    let cube = rigged.selected.expect("starter cube");
    let armature = rigged.add_armature();
    let root_bone = rigged
        .get(armature)
        .unwrap()
        .armature
        .as_ref()
        .unwrap()
        .bones[0]
        .id;
    rigged
        .get_mut(armature)
        .unwrap()
        .armature
        .as_mut()
        .unwrap()
        .add_bone(
            "Tip",
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, 0.0, 2.0),
            Some(root_bone),
        );
    assert!(rigged.bind_mesh_to_armature(cube, armature));
    let count = rigged
        .get(cube)
        .unwrap()
        .base_mesh()
        .unwrap()
        .vertices
        .len();
    let all: Vec<u32> = (0..count as u32).collect();
    rigged.assign_vertex_weights(cube, root_bone, "Bone", &all, 1.0);
    rigged.get_mut(cube).unwrap().vertex_colors =
        Some(VertexColors::new(count, [0.0, 1.0, 0.0, 1.0]));
    let key = rigged.add_shape_key(cube, "Stretch").unwrap();
    rigged.get_mut(cube).unwrap().shape_keys[key].deltas = vec![Vec3::new(0.0, 0.0, 0.5); count];
    rigged
        .animation
        .insert_bone_key(armature, root_bone, 1, Vec3::ZERO, Interpolation::EaseInOut);
    rigged.animation.insert_bone_key(
        armature,
        root_bone,
        13,
        Vec3::new(45.0, 0.0, 0.0),
        Interpolation::EaseInOut,
    );
    rigged
        .animation
        .insert_bone_key(armature, root_bone, 25, Vec3::ZERO, Interpolation::Linear);
    rigged
        .animation
        .insert_shape_key(cube, "Stretch", 1, 0.0, Interpolation::Linear);
    rigged
        .animation
        .insert_shape_key(cube, "Stretch", 13, 1.0, Interpolation::Linear);
    rigged
        .animation
        .insert_shape_key(cube, "Stretch", 25, 0.0, Interpolation::Linear);
    let rigged_glb = export_glb(&rigged);
    std::fs::write(format!("{out}/rigged.glb"), &rigged_glb).unwrap();
    // Phase 7 round-trip sample: import the painted rigged GLB,
    // append it into a fresh scene, and export again so the
    // validator checks COLOR_0, skin, morph, and sampled
    // animation after import/append.
    let imported = import_glb(&rigged_glb).expect("import rigged sample");
    let mut roundtrip = Scene::starter();
    let report = roundtrip
        .append_imported(imported)
        .expect("append rigged sample");
    println!("phase7 append: {}", report.summary("rigged.glb"));
    std::fs::write(
        format!("{out}/phase7_roundtrip.glb"),
        export_glb(&roundtrip),
    )
    .unwrap();
    println!("wrote sample.obj/.glb/.rbxmx, animated.glb and rigged.glb to {out}");
    // Phase 6 sample: curve + text evaluated geometry and a
    // node material baked to flat PBR values.
    let mut phase6 = Scene::starter();
    phase6.add_curve(CurvePreset::Circle);
    let text = phase6.add_text();
    phase6.get_mut(text).unwrap().transform.location = Vec3::new(-1.4, -2.0, 1.0);
    phase6.material_mut(MaterialId(0)).unwrap().node_graph =
        Some(NodeGraph::preset_checker_floor());
    std::fs::write(format!("{out}/phase6.glb"), export_glb(&phase6)).unwrap();
    std::fs::write(format!("{out}/phase6.obj"), export_obj(&phase6)).unwrap();
    std::fs::write(
        format!("{out}/phase6.rbxmx"),
        export_rbxmx(&phase6, "Phase6"),
    )
    .unwrap();
}

// Depth-only shadow pass. Reuses the per-draw uniform layout
// (group 0, dynamic offset) with view_proj set to the shadow
// light's view-projection and model set to the object's model,
// so the same vertex buffers draw without a second format.

struct Uniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    tint: vec4<f32>,
    light: vec4<f32>,
    camera: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    material: vec4<f32>,
    material_params: vec4<f32>,
    emissive: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

@vertex
fn vs_shadow(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    return u.view_proj * u.model * vec4<f32>(position, 1.0);
}

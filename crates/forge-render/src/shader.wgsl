// One uniform block per draw, selected by dynamic offset:
// view-projection, model transform, tint, and light settings:
// light.x is sun strength (0 = sun hidden, flat dim shading),
// light.y is the unlit flag (1 = full color, for grid/outline).

struct Uniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    tint: vec4<f32>,
    light: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
};

struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    var out: VertexOut;
    let world = u.model * vec4<f32>(in.position, 1.0);
    out.clip = u.view_proj * world;
    // Fixed sun direction; the sun object is a scene entry, its
    // direction becomes editable when lights land in Phase 3.
    let sun_dir = normalize(vec3<f32>(0.45, -0.35, 0.82));
    let n = normalize((u.model * vec4<f32>(in.normal, 0.0)).xyz);
    let diffuse = max(dot(n, sun_dir), 0.0);
    let lit_shade = mix(0.32, 0.38 + 0.72 * diffuse, u.light.x);
    let shade = mix(lit_shade, 1.0, u.light.y);
    out.color = in.color * u.tint.rgb * shade;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}

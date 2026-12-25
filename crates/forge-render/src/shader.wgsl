// One uniform block per draw, selected by dynamic offset:
// view-projection, model transform, tint (rgb + alpha), light
// settings, and camera position for grid distance fade:
// light.x is sun strength (0 = sun hidden, flat dim shading),
// light.y is the unlit flag (1 = full color, grid/outline),
// light.z is the grid-fade flag (1 = grid fades to horizon),
// light.w is the draw mode: 0 normal, 1 blob shadow (radial
// alpha falloff), 2 selection outline (pulled toward camera).

struct Uniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    tint: vec4<f32>,
    light: vec4<f32>,
    camera: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    // x: grid line kind (1 minor, 2 major, 3 axis, 0 not grid).
    @location(3) data: vec2<f32>,
};

struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) world: vec3<f32>,
    @location(2) local: vec2<f32>,
    @location(3) grid_kind: f32,
};

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    var out: VertexOut;
    let world = u.model * vec4<f32>(in.position, 1.0);
    var clip = u.view_proj * world;
    if (u.light.w > 1.5) {
        // Selection outline: pull the line a hair toward the
        // camera in depth so it wins against the solid face it
        // sits on instead of z-fighting into dashes. Hidden
        // edges are far behind the face, so they stay occluded.
        clip.z = max(clip.z - 0.002 * clip.w, 0.0);
    }
    out.clip = clip;
    out.world = world.xyz;
    out.local = in.position.xy;
    out.grid_kind = in.data.x;
    // Fixed sun direction; the sun object is a scene entry, its
    // direction becomes editable when lights land in Phase 3.
    let sun_dir = normalize(vec3<f32>(0.45, -0.35, 0.82));
    let n = normalize((u.model * vec4<f32>(in.normal, 0.0)).xyz);
    let diffuse = max(dot(n, sun_dir), 0.0);
    // Peak shade is capped well under the old 0.81: the surface
    // is sRGB, so linear values display brighter than written
    // and the cube top read near-white on the phone panel.
    let lit_shade = mix(0.30, 0.34 + 0.36 * diffuse, u.light.x);
    let shade = mix(lit_shade, 1.0, u.light.y);
    out.color = vec4<f32>(in.color * u.tint.rgb * shade, u.tint.a);
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    var color = in.color;
    if (u.light.w > 0.5 && u.light.w < 1.5) {
        // Blob shadow: soft radial falloff over the unit quad,
        // so the stain has no hard rectangular edge. The quad is
        // scaled to the footprint, so the falloff is elliptical
        // for a plank, matching its shape.
        let radius = length(in.local);
        color.a *= 1.0 - smoothstep(0.30, 1.0, radius);
    }
    if (u.light.z > 0.5) {
        // Grid fade in the fragment shader, per pixel: minor
        // lines fade by distance and by screen density (world
        // units per pixel from derivatives), so dense lines near
        // the horizon dissolve instead of aliasing into shimmer.
        // Major lines and axes survive longer; the horizon stays
        // soft because every kind reaches zero by the grid edge.
        let dist = distance(in.world.xy, u.camera.xy);
        let density = max(fwidth(in.world.x), fwidth(in.world.y));
        var fade = 1.0;
        if (in.grid_kind < 1.5) {
            fade = (1.0 - smoothstep(5.0, 13.0, dist))
                * clamp((0.65 - density) / 0.45, 0.0, 1.0);
        } else if (in.grid_kind < 2.5) {
            fade = (1.0 - smoothstep(9.0, 18.0, dist))
                * clamp((1.6 - density) / 1.1, 0.0, 1.0);
        } else {
            fade = 1.0 - smoothstep(12.0, 20.0, dist);
        }
        color.a *= fade;
    }
    return color;
}

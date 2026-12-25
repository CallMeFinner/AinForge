// Viewport shader: PBR-ish solid shading with up to 8 lights
// and 2 shadow maps, plus the unlit paths (grid, outlines,
// blob shadows, edit overlay) the editor has always drawn.
//
// One uniform block per draw, selected by dynamic offset:
// view-projection, model transform, tint, light/mode settings,
// camera position, camera right/up for edit-mode vertex points,
// and the draw's material (base color, metallic/roughness,
// emissive). Lights and shadow maps live in group 1, the
// material texture in group 2.
//
// light.x is unused legacy (kept for layout), light.y is the
// unlit flag (1 = full vertex color: grid/outline/wireframe),
// light.z is the grid-fade flag, light.w is the draw mode:
// 0 solid PBR, 1 blob shadow (radial alpha falloff),
// 2 selection outline / edit overlay (pulled toward camera),
// 3 vertex points (billboard quads expanded along right/up by
// right.w world units; corner signs ride in the vertex data),
// 4 edit cage (PBR with backface tint).

struct Uniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    tint: vec4<f32>,
    light: vec4<f32>,
    camera: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    // Material: base color (linear RGBA, texture multiplies),
    // params (metallic, roughness, emissive strength, unused),
    // emissive color (linear RGB, w unused).
    material: vec4<f32>,
    material_params: vec4<f32>,
    emissive: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct Light {
    // xyz position (sun: unused), w type: 0 sun, 1 point, 2 spot.
    position_type: vec4<f32>,
    // xyz shine direction, w falloff radius (point/spot).
    direction_range: vec4<f32>,
    // rgb linear color, w strength.
    color_strength: vec4<f32>,
    // x cos(inner cone), y cos(outer cone),
    // z shadow map index (-1 = none), w shadow texel world size.
    spot_shadow: vec4<f32>,
};

struct Lights {
    lights: array<Light, 8>,
    shadow_view_proj: array<mat4x4<f32>, 2>,
    // x light count, y shadow count, z ambient strength,
    // w shadow map size in texels.
    params: vec4<f32>,
};

@group(1) @binding(0) var<uniform> scene_lights: Lights;
@group(1) @binding(1) var shadow_map_0: texture_depth_2d;
@group(1) @binding(2) var shadow_map_1: texture_depth_2d;
@group(1) @binding(3) var shadow_sampler: sampler_comparison;

@group(2) @binding(0) var material_texture: texture_2d<f32>;
@group(2) @binding(1) var material_sampler: sampler;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    // x: grid line kind (1 minor, 2 major, 3 axis, 0 not grid).
    // Mode 3 reuses both components as billboard corner signs.
    @location(3) data: vec2<f32>,
    @location(4) uv: vec2<f32>,
};

struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) world: vec3<f32>,
    @location(2) local: vec2<f32>,
    @location(3) grid_kind: f32,
    @location(4) normal: vec3<f32>,
    @location(5) uv: vec2<f32>,
};

// Inverse-transpose direction without a full inverse: the
// cofactor matrix of the model 3x3, whose columns are cross
// products of the other two columns. Direction only, so the
// missing determinant divisor does not matter after normalize.
// This keeps normals correct under non-uniform scale.
fn normal_matrix(model: mat4x4<f32>) -> mat3x3<f32> {
    let a = model[0].xyz;
    let b = model[1].xyz;
    let c = model[2].xyz;
    return mat3x3<f32>(cross(b, c), cross(c, a), cross(a, b));
}

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    var out: VertexOut;
    var world = (u.model * vec4<f32>(in.position, 1.0)).xyz;
    if (u.light.w > 2.5 && u.light.w < 3.5) {
        // Vertex point: expand the quad corner in world space
        // along the camera axes, so the point keeps its screen
        // size at any zoom. Point size in wgpu is one pixel on
        // the phone drivers, which is why this is a quad.
        world += (u.right.xyz * in.data.x + u.up.xyz * in.data.y) * u.right.w;
    }
    var clip = u.view_proj * vec4<f32>(world, 1.0);
    if (u.light.w > 1.5 && u.light.w < 3.5) {
        // Selection outline / edit overlay: pull the draw a hair
        // toward the camera in depth so it wins against the
        // solid face it sits on instead of z-fighting into
        // dashes. Hidden edges are far behind the face, so they
        // stay occluded.
        clip.z = max(clip.z - 0.002 * clip.w, 0.0);
    }
    out.clip = clip;
    out.world = world;
    out.local = in.position.xy;
    out.grid_kind = in.data.x;
    out.normal = normal_matrix(u.model) * in.normal;
    out.uv = in.uv;
    out.color = vec4<f32>(in.color * u.tint.rgb, u.tint.a);
    return out;
}

// 3x3 PCF shadow factor for one shadow map. Points outside the
// shadow frustum are lit. `normal_offset` (world units, along
// the surface normal) plus a small depth bias keep acne off
// without peter-panning at phone shadow resolutions.
fn shadow_factor(
    index: i32,
    world: vec3<f32>,
    normal: vec3<f32>,
    texel_world: f32,
    n_dot_l: f32,
) -> f32 {
    let pos = world + normal * texel_world * 1.5;
    let clip = scene_lights.shadow_view_proj[index] * vec4<f32>(pos, 1.0);
    if (clip.w <= 0.0) {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z > 1.0) {
        return 1.0;
    }
    let bias = max(0.0015 * (1.0 - n_dot_l), 0.0004);
    let depth = ndc.z - bias;
    let texel = 1.0 / max(scene_lights.params.w, 1.0);
    var sum = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let offset = vec2<f32>(f32(dx), f32(dy)) * texel;
            if (index == 0) {
                sum += textureSampleCompare(
                    shadow_map_0, shadow_sampler, uv + offset, depth);
            } else {
                sum += textureSampleCompare(
                    shadow_map_1, shadow_sampler, uv + offset, depth);
            }
        }
    }
    return sum / 9.0;
}

// GGX-lite specular: Trowbridge-Reitz distribution, Schlick
// fresnel, Smith geometry with the cheap Schlick-GGX remap.
// No image-based lighting (phone budget): metals get their
// look from direct specular plus a tinted ambient term.
fn specular_ggx(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    roughness: f32,
    f0: vec3<f32>,
) -> vec3<f32> {
    let h = normalize(v + l);
    let n_dot_l = max(dot(n, l), 0.0);
    let n_dot_v = max(dot(n, v), 0.0);
    let n_dot_h = max(dot(n, h), 0.0);
    let v_dot_h = max(dot(v, h), 0.0);
    let alpha = max(roughness * roughness, 0.001);
    let alpha2 = alpha * alpha;
    let denom = n_dot_h * n_dot_h * (alpha2 - 1.0) + 1.0;
    let distribution = alpha2 / max(3.14159265 * denom * denom, 0.0001);
    let k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
    let geometry = (n_dot_l / (n_dot_l * (1.0 - k) + k))
        * (n_dot_v / (n_dot_v * (1.0 - k) + k));
    let fresnel = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - v_dot_h, 5.0);
    return distribution * geometry * fresnel
        / max(4.0 * n_dot_l * n_dot_v, 0.001);
}

fn shade_pbr(in: VertexOut, front: bool) -> vec4<f32> {
    let tex = textureSample(material_texture, material_sampler, in.uv);
    let base = u.material * tex;
    if (base.a < 0.01) {
        discard;
    }
    var n = normalize(in.normal);
    if (!front) {
        // Double-sided draws (plane, edit cage, open shells):
        // the back face shades with the flipped normal.
        n = -n;
    }
    let v = normalize(u.camera.xyz - in.world);
    let metallic = u.material_params.x;
    let roughness = clamp(u.material_params.y, 0.03, 1.0);
    let f0 = mix(vec3<f32>(0.04), base.rgb, metallic);

    // Hemisphere ambient: sky from above, ground bounce below.
    // This is the only light in a scene with no lights, so it
    // never goes fully black.
    let hemi = mix(0.16, 0.40, n.z * 0.5 + 0.5) * scene_lights.params.z;
    var color = base.rgb * (1.0 - metallic) * hemi
        + f0 * hemi * 0.35;

    let count = i32(scene_lights.params.x);
    for (var i = 0; i < 8; i++) {
        if (i >= count) {
            break;
        }
        let light = scene_lights.lights[i];
        let kind = light.position_type.w;
        var l: vec3<f32>;
        var attenuation = 1.0;
        if (kind < 0.5) {
            // Sun: direction only, no falloff.
            l = normalize(-light.direction_range.xyz);
        } else {
            let to_light = light.position_type.xyz - in.world;
            let distance = length(to_light);
            l = to_light / max(distance, 0.0001);
            let radius = max(light.direction_range.w, 0.01);
            let falloff = clamp(1.0 - distance / radius, 0.0, 1.0);
            attenuation = falloff * falloff;
            if (kind > 1.5) {
                // Spot cone: smooth edge between inner and
                // outer cosines.
                let cos_angle = dot(-l, normalize(light.direction_range.xyz));
                attenuation *= smoothstep(
                    light.spot_shadow.y, light.spot_shadow.x, cos_angle);
            }
        }
        let n_dot_l = max(dot(n, l), 0.0);
        if (n_dot_l <= 0.0 || attenuation <= 0.0) {
            continue;
        }
        var shadow = 1.0;
        let shadow_index = i32(light.spot_shadow.z);
        if (shadow_index >= 0) {
            shadow = shadow_factor(
                shadow_index, in.world, n, light.spot_shadow.w, n_dot_l);
        }
        let radiance = light.color_strength.rgb
            * light.color_strength.w * attenuation * shadow;
        let diffuse = base.rgb * (1.0 - metallic) * n_dot_l;
        let specular = specular_ggx(n, v, l, roughness, f0) * n_dot_l;
        color += radiance * (diffuse + specular);
    }

    color += u.emissive.rgb * u.material_params.z;
    return vec4<f32>(color, base.a);
}

@fragment
fn fs_main(in: VertexOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let mode = u.light.w;
    if (mode < 0.5 || mode > 3.5) {
        // Solid (0) and edit cage (4) shade with materials and
        // lights. Wireframe shading sets the unlit flag and
        // keeps the flat edge color.
        if (u.light.y > 0.5) {
            return in.color;
        }
        var color = shade_pbr(in, front);
        if (mode > 3.5 && !front) {
            // Edit cage backface: dark red-brown so the inside
            // of an open shell reads apart from the outside.
            color = vec4<f32>(color.rgb * vec3<f32>(0.45, 0.18, 0.15), color.a);
        }
        return color;
    }
    var color = in.color;
    if (mode > 0.5 && mode < 1.5) {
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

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
// 4 edit cage (PBR with backface tint),
// 5 ground (cheap diffuse-only shading, horizon fade to the
// clear color; no texture fetch, no GGX — the floor covers
// half the viewport, so it must not pay the object price),
// 6 weight overlay (vertex colors, hemisphere shade only so
// the weight ramp reads at any material/lighting).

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
    // w shadow map size in texels (also selects the PCF kernel:
    // 2048 = High keeps 3x3, 1024/512 use a 4-tap rotated grid).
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

// Viewport background in linear space, matching CLEAR_COLOR in
// lib.rs (near-black graphite, written there as display values).
// The ground fades to exactly this so its edge never shows as a
// gray slab against the black theme.
const BACKGROUND_LINEAR: vec3<f32> = vec3<f32>(0.0027, 0.0031, 0.0039);

// A fully shadowed surface still receives this fraction of the
// direct light, on top of hemisphere ambient. Without a floor a
// shadow on the dark ground is pure black — the hard black slab
// seen on the phone — because the ground's ambient term alone
// is nearly zero.
const SHADOW_FLOOR: f32 = 0.32;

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
    if (u.light.w > 6.5) {
        // Silhouette mask (7) at depth 0; shifted copies (8)
        // a hair behind it, offset in screen space by light.xz.
        var depth = 0.0;
        if (u.light.w > 7.5) {
            clip = vec4<f32>(clip.xy + u.light.xz * clip.w, clip.zw);
            depth = 0.000001;
        }
        clip.z = depth * clip.w;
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

fn sample_shadow(index: i32, uv: vec2<f32>, depth: f32) -> f32 {
    if (index == 0) {
        return textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv, depth);
    }
    return textureSampleCompareLevel(shadow_map_1, shadow_sampler, uv, depth);
}

// PCF shadow factor for one shadow map, in [SHADOW_FLOOR, 1].
// Points outside the shadow frustum are lit, and the factor
// fades to lit at the map border so the frustum edge can never
// cut a straight hard line across the ground. The normal offset
// grows at grazing angles (where acne lives) and stays small
// facing the light (where a big offset peter-pans).
//
// Kernel by tier, from the map size: High (2048) keeps a 3x3
// kernel; Balanced/Performance (1024/512) use 4 taps on a
// rotated grid. The comparison sampler already filters each
// tap 2x2 in hardware, so 4 taps at +-0.75 texel cover about
// the same soft footprint as the old 3x3 at +-1 for less than
// half the texture fetches on the ground's half-screen fill.
fn shadow_factor(
    index: i32,
    world: vec3<f32>,
    normal: vec3<f32>,
    texel_world: f32,
    n_dot_l: f32,
) -> f32 {
    let normal_offset = texel_world * (1.0 + 2.5 * (1.0 - n_dot_l));
    let pos = world + normal * normal_offset;
    let clip = scene_lights.shadow_view_proj[index] * vec4<f32>(pos, 1.0);
    if (clip.w <= 0.0) {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z > 1.0) {
        return 1.0;
    }
    let bias = max(0.003 * (1.0 - n_dot_l), 0.0008);
    let depth = ndc.z - bias;
    let texel = 1.0 / max(scene_lights.params.w, 1.0);
    var pcf = 0.0;
    if (scene_lights.params.w >= 2048.0) {
        // High: 3x3, taps spaced 1.5 texels. The four corners go
        // first; when they agree the pixel is not on a shadow
        // edge and the other five fetches are skipped.
        let step = texel * 1.5;
        let corners = sample_shadow(index, uv + vec2<f32>(-step, -step), depth)
            + sample_shadow(index, uv + vec2<f32>(step, -step), depth)
            + sample_shadow(index, uv + vec2<f32>(-step, step), depth)
            + sample_shadow(index, uv + vec2<f32>(step, step), depth);
        if (corners <= 0.0 || corners >= 4.0) {
            pcf = corners * 0.25;
        } else {
            pcf = corners + sample_shadow(index, uv, depth)
                + sample_shadow(index, uv + vec2<f32>(-step, 0.0), depth)
                + sample_shadow(index, uv + vec2<f32>(step, 0.0), depth)
                + sample_shadow(index, uv + vec2<f32>(0.0, -step), depth)
                + sample_shadow(index, uv + vec2<f32>(0.0, step), depth);
            pcf /= 9.0;
        }
    } else {
        // Balanced/Performance: 4-tap rotated grid.
        let r = texel * 0.75;
        pcf = sample_shadow(index, uv + vec2<f32>(-r, -r), depth)
            + sample_shadow(index, uv + vec2<f32>(r, -r), depth)
            + sample_shadow(index, uv + vec2<f32>(-r, r), depth)
            + sample_shadow(index, uv + vec2<f32>(r, r), depth);
        pcf *= 0.25;
    }
    let shadowed = mix(SHADOW_FLOOR, 1.0, pcf);
    // Fade to fully lit near the map border (16% of the map,
    // widened from 8%: the slab edge still showed at the side
    // of the ground on the phone). A shadow that runs off the
    // fitted frustum dissolves instead of ending on the
    // frustum's straight edge; the CPU bounds fit also pads
    // wider now so real shadows rarely reach this band.
    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    let edge_fade = smoothstep(0.0, 0.16, edge);
    return mix(1.0, shadowed, edge_fade);
}

// Exposure + soft highlight rolloff. Material base colors are
// authored as display-ish values but shaded as linear, so a
// default-gray top face under the 1.15 sun summed past 0.65
// linear and displayed blown white. The 0.9 exposure plus the
// Reinhard-style shoulder caps highlights (0.65 -> ~0.42
// linear, clearly gray) while barely touching the dark ground
// and shadow sides, and emissive still pushes past 1.
fn tonemap(color: vec3<f32>) -> vec3<f32> {
    let exposed = max(color, vec3<f32>(0.0)) * 0.9;
    return exposed / (vec3<f32>(1.0) + exposed * 0.65);
}

// Direction to one light plus its attenuation, shared by the
// object and ground paths. Returns l in xyz, attenuation in w
// (0 = light does not reach this fragment).
fn light_vector(light: Light, world: vec3<f32>) -> vec4<f32> {
    let kind = light.position_type.w;
    if (kind < 0.5) {
        // Sun: direction only, no falloff.
        return vec4<f32>(normalize(-light.direction_range.xyz), 1.0);
    }
    let to_light = light.position_type.xyz - world;
    let distance = length(to_light);
    let l = to_light / max(distance, 0.0001);
    let radius = max(light.direction_range.w, 0.01);
    let falloff = clamp(1.0 - distance / radius, 0.0, 1.0);
    var attenuation = falloff * falloff;
    if (kind > 1.5) {
        // Spot cone: smooth edge between inner and outer cosines.
        let cos_angle = dot(-l, normalize(light.direction_range.xyz));
        attenuation *= smoothstep(
            light.spot_shadow.y, light.spot_shadow.x, cos_angle);
    }
    return vec4<f32>(l, attenuation);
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

// Material node graph slot (Phase 6). The renderer replaces
// this marker line with either the flat-material stub or one
// material's generated node graph (forge-core to_wgsl), which
// defines NodeMaterial + ainforge_node_material(uv, view_dot,
// tex_color). One pipeline set per distinct graph, cached.
// __AINFORGE_NODE_GRAPH__

fn shade_pbr(in: VertexOut, front: bool) -> vec4<f32> {
    let tex = textureSample(material_texture, material_sampler, in.uv);
    var n = normalize(in.normal);
    if (!front) {
        // Double-sided draws (plane, edit cage, open shells):
        // the back face shades with the flipped normal.
        n = -n;
    }
    let v = normalize(u.camera.xyz - in.world);
    let node = ainforge_node_material(
        in.uv, clamp(dot(n, v), 0.0, 1.0), tex);
    // Vertex colors (Phase 7) multiply the material base,
    // like glTF COLOR_0. Unpainted vertices carry white.
    let base = vec4<f32>(node.base_color.rgb * in.color.rgb, node.alpha);
    // Bump: perturb the normal from the screen-space gradient
    // of the graph's bump height (the classic derivative
    // perturb; no tangent frame needed). Height units are the
    // graph's, scaled by its Bump node strength. Derivatives
    // run before the alpha discard so they stay valid.
    if (node.bump != 0.0) {
        let d_hx = dpdx(node.bump);
        let d_hy = dpdy(node.bump);
        let sigma_x = dpdx(in.world);
        let sigma_y = dpdy(in.world);
        let r1 = cross(sigma_y, n);
        let r2 = cross(n, sigma_x);
        let det = dot(sigma_x, r1);
        if (abs(det) > 1e-8) {
            let grad = sign(det) * (d_hx * r1 + d_hy * r2);
            n = normalize(abs(det) * n - grad);
        }
    }
    if (base.a < 0.01) {
        discard;
    }
    let metallic = clamp(node.metallic, 0.0, 1.0);
    let roughness = clamp(node.roughness, 0.03, 1.0);
    let f0 = mix(vec3<f32>(0.04), base.rgb, metallic);

    // Hemisphere ambient: sky from above, ground bounce below.
    // This is the only light in a scene with no lights, so it
    // never goes fully black.
    let hemi = mix(0.16, 0.40, n.z * 0.5 + 0.5) * scene_lights.params.z;
    var color = base.rgb * (1.0 - metallic) * hemi
        + f0 * hemi * 0.35;

    // Bounded by the actual light count: a one-sun scene runs
    // one iteration, not eight with a break check.
    let count = i32(scene_lights.params.x);
    for (var i = 0; i < count; i++) {
        let light = scene_lights.lights[i];
        let lv = light_vector(light, in.world);
        let l = lv.xyz;
        let n_dot_l = max(dot(n, l), 0.0);
        if (n_dot_l <= 0.0 || lv.w <= 0.0) {
            continue;
        }
        var shadow = 1.0;
        let shadow_index = i32(light.spot_shadow.z);
        if (shadow_index >= 0) {
            shadow = shadow_factor(
                shadow_index, in.world, n, light.spot_shadow.w, n_dot_l);
        }
        let radiance = light.color_strength.rgb
            * light.color_strength.w * lv.w * shadow;
        let diffuse = base.rgb * (1.0 - metallic) * n_dot_l;
        let specular = specular_ggx(n, v, l, roughness, f0) * n_dot_l;
        color += radiance * (diffuse + specular);
    }

    color += node.emissive;
    return vec4<f32>(tonemap(color), base.a);
}

// Ground (mode 5): diffuse + ambient + shadow only. No texture
// fetch and no GGX — at roughness 0.95 the specular was a broad
// sheen nobody could see on a near-black floor, paid on every
// ground pixel. Fades to the background color by radius from
// the origin, well inside the 40x40 plane edge, so the horizon
// is the black theme itself and the shadow fades with the
// ground it lands on.
fn shade_ground(in: VertexOut, front: bool) -> vec4<f32> {
    var n = normalize(in.normal);
    if (!front) {
        n = -n;
    }
    let base = u.material.rgb;
    let hemi = mix(0.16, 0.40, n.z * 0.5 + 0.5) * scene_lights.params.z;
    var color = base * hemi;
    let count = i32(scene_lights.params.x);
    for (var i = 0; i < count; i++) {
        let light = scene_lights.lights[i];
        let lv = light_vector(light, in.world);
        let n_dot_l = max(dot(n, lv.xyz), 0.0);
        if (n_dot_l <= 0.0 || lv.w <= 0.0) {
            continue;
        }
        var shadow = 1.0;
        let shadow_index = i32(light.spot_shadow.z);
        if (shadow_index >= 0) {
            shadow = shadow_factor(
                shadow_index, in.world, n, light.spot_shadow.w, n_dot_l);
        }
        color += light.color_strength.rgb * light.color_strength.w
            * lv.w * shadow * base * n_dot_l;
    }
    let radius = length(in.world.xy);
    // Subtle studio gradient: a soft lift under the model
    // falling to the background, never a flat black void.
    color += base * 0.55 * (1.0 - smoothstep(0.0, 9.0, radius));
    let horizon = smoothstep(8.0, 17.0, radius);
    return vec4<f32>(mix(tonemap(color), BACKGROUND_LINEAR, horizon), 1.0);
}

@fragment
fn fs_main(in: VertexOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let mode = u.light.w;
    if (mode > 6.5) {
        return u.tint;
    }
    if (mode > 5.5) {
        // Weight overlay: vertex color with a cheap hemisphere
        // term so the form still reads under the ramp.
        var n = normalize(in.normal);
        if (!front) {
            n = -n;
        }
        let shade = 0.55 + 0.45 * (n.z * 0.5 + 0.5);
        return vec4<f32>(in.color.rgb * shade, 1.0);
    }
    if (mode > 4.5) {
        return shade_ground(in, front);
    }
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
            // Minor lines are a close-up reference, not floor
            // texture: half alpha even nearby, gone by 9 units
            // or once a pixel spans 0.38 world units (lines
            // under ~2.6 px apart), so the mid-ground reads as
            // clean floor instead of a dense mesh.
            fade = 0.38 * (1.0 - smoothstep(2.5, 7.0, dist))
                * clamp((0.30 - density) / 0.22, 0.0, 1.0);
        } else if (in.grid_kind < 2.5) {
            fade = 0.65 * (1.0 - smoothstep(6.0, 13.0, dist))
                * clamp((1.1 - density) / 0.8, 0.0, 1.0);
        } else {
            fade = 1.0 - smoothstep(11.0, 18.0, dist);
        }
        color.a *= fade;
    }
    return color;
}

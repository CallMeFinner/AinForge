// Upscale blit for the reduced-resolution 3D viewport: one
// fullscreen triangle, drawn inside the viewport rect (the
// caller sets viewport + scissor), sampling the offscreen
// viewport texture with linear filtering. The egui shell is
// drawn afterwards at native resolution, so only the 3D view
// softens at lower quality tiers.

@group(0) @binding(0) var viewport_texture: texture_2d<f32>;
@group(0) @binding(1) var viewport_sampler: sampler;

struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOut {
    // Triangle covering the viewport: (-1,-1), (3,-1), (-1,3).
    // UV y is flipped: NDC y is up, texture v is down.
    var out: VertexOut;
    let x = f32(i32(index & 1u) * 4 - 1);
    let y = f32(i32(index >> 1u) * 4 - 1);
    out.clip = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>((x + 1.0) * 0.5, 1.0 - (y + 1.0) * 0.5);
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    return textureSample(viewport_texture, viewport_sampler, in.uv);
}

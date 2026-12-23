// SMAA (Subpixel Morphological Anti-Aliasing) — Blend Pass
// Reconstructs subpixel coverage on detected edges: neighbors are blended
// along the dominant edge direction only, weighted by local luma contrast.

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@group(0) @binding(0) var t_input: texture_2d<f32>;
@group(0) @binding(1) var s_input: sampler;
@group(0) @binding(2) var t_edges: texture_2d<f32>;

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> VsOut {
    var out: VsOut;
    let x = f32((vi & 1u) << 2u);
    let y = f32((vi & 2u) << 1u);
    out.pos = vec4<f32>(x - 1.0, 1.0 - y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5, y * 0.5);
    return out;
}

fn rgb2luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let texel = 1.0 / vec2<f32>(textureDimensions(t_input));
    let center = textureSample(t_input, s_input, in.uv);
    let edge = textureSampleLevel(t_edges, s_input, in.uv, 0.0).r;

    let top = textureSample(t_input, s_input, in.uv + vec2<f32>(0.0, -texel.y));
    let bottom = textureSample(t_input, s_input, in.uv + vec2<f32>(0.0, texel.y));
    let left = textureSample(t_input, s_input, in.uv + vec2<f32>(-texel.x, 0.0));
    let right = textureSample(t_input, s_input, in.uv + vec2<f32>(texel.x, 0.0));

    let lc = rgb2luma(center.rgb);
    let lt = rgb2luma(top.rgb);
    let lb = rgb2luma(bottom.rgb);
    let ll = rgb2luma(left.rgb);
    let lr = rgb2luma(right.rgb);

    // Gradient strength across the horizontal and vertical axes.
    let gx = abs(lr - ll);
    let gy = abs(lb - lt);

    // A strong horizontal change means a vertical edge: filter across it
    // (left/right) and suppress filtering along it (top/bottom), and vice versa.
    let sx = smoothstep(0.02, 0.16, gx);
    let sy = smoothstep(0.02, 0.16, gy);
    let wx = sx * (1.0 - 0.5 * sy);
    let wy = sy * (1.0 - 0.5 * sx);
    let wsum = wx + wy;
    let horizontal = select(0.0, wx / max(wsum, 1.0e-4), wsum > 1.0e-4);
    let vertical = select(0.0, wy / max(wsum, 1.0e-4), wsum > 1.0e-4);

    let blend_h = (left.rgb + right.rgb) * 0.5;
    let blend_v = (top.rgb + bottom.rgb) * 0.5;
    // Conservative blur strength keeps edges crisp while removing stair-steps.
    let strength = 0.5 * step(0.5, edge);
    let filtered = (blend_h * horizontal + blend_v * vertical) * strength;
    let kept = center.rgb * (1.0 - strength * (horizontal + vertical));
    let rgb = kept + filtered;
    return vec4<f32>(rgb, center.a);
}

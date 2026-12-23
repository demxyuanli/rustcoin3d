// Fullscreen FXAA (LDR path): luminance edge search with directional subpixel
// filtering. Unlike a 5-tap blur this follows detected edges so thin CAD
// silhouettes and boundary lines keep their sharpness while stair steps smooth out.

@group(0) @binding(0) var scene_tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var uvs = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(2.0, 1.0),
        vec2<f32>(0.0, -1.0),
    );
    var o: VsOut;
    o.clip_pos = vec4<f32>(positions[vi], 0.0, 1.0);
    o.uv = uvs[vi];
    return o;
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.299, 0.587, 0.114));
}

@fragment
fn fs_fxaa(i: VsOut) -> @location(0) vec4<f32> {
    let texel = 1.0 / max(vec2<f32>(textureDimensions(scene_tex)), vec2<f32>(1.0));
    let uv = i.uv;

    let rgb_m = textureSampleLevel(scene_tex, samp, uv, 0.0).rgb;
    let rgb_nw = textureSampleLevel(scene_tex, samp, uv + texel * vec2<f32>(-1.0, -1.0), 0.0).rgb;
    let rgb_ne = textureSampleLevel(scene_tex, samp, uv + texel * vec2<f32>(1.0, -1.0), 0.0).rgb;
    let rgb_sw = textureSampleLevel(scene_tex, samp, uv + texel * vec2<f32>(-1.0, 1.0), 0.0).rgb;
    let rgb_se = textureSampleLevel(scene_tex, samp, uv + texel * vec2<f32>(1.0, 1.0), 0.0).rgb;

    let l_m = luma(rgb_m);
    let l_nw = luma(rgb_nw);
    let l_ne = luma(rgb_ne);
    let l_sw = luma(rgb_sw);
    let l_se = luma(rgb_se);

    let l_min = min(l_m, min(min(l_nw, l_ne), min(l_sw, l_se)));
    let l_max = max(l_m, max(max(l_nw, l_ne), max(l_sw, l_se)));
    let l_range = l_max - l_min;
    let threshold = max(0.0312, l_max * 0.125);
    if (l_range < threshold) {
        return vec4<f32>(rgb_m, 1.0);
    }

    let dir_x = -((l_nw + l_ne) - (l_sw + l_se));
    let dir_y = (l_nw + l_sw) - (l_ne + l_se);
    let dir_reduce = max((l_nw + l_ne + l_sw + l_se) * 0.03125, 0.0078125);
    let rcp_min = 1.0 / (min(abs(dir_x), abs(dir_y)) + dir_reduce);
    let span_max = 8.0;
    let dir = clamp(
        vec2<f32>(dir_x * rcp_min, dir_y * rcp_min),
        vec2<f32>(-span_max),
        vec2<f32>(span_max),
    ) * texel;

    let rgb_a = 0.5 * (
        textureSampleLevel(scene_tex, samp, uv + dir * (1.0 / 3.0 - 0.5), 0.0).rgb +
        textureSampleLevel(scene_tex, samp, uv + dir * (2.0 / 3.0 - 0.5), 0.0).rgb
    );
    let rgb_b = rgb_a * 0.5 + 0.25 * (
        textureSampleLevel(scene_tex, samp, uv - dir * 0.5, 0.0).rgb +
        textureSampleLevel(scene_tex, samp, uv + dir * 0.5, 0.0).rgb
    );
    let l_b = luma(rgb_b);
    if (l_b < l_min || l_b > l_max) {
        return vec4<f32>(rgb_a, 1.0);
    }
    return vec4<f32>(rgb_b, 1.0);
}

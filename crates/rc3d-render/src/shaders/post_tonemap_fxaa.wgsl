// Post-processing: ACES tonemapping, Bloom compositing, SSAO application, FXAA.

@group(0) @binding(0) var t_hdr: texture_2d<f32>;
@group(0) @binding(1) var t_bloom: texture_2d<f32>;
@group(0) @binding(2) var t_ssao: texture_2d<f32>;
@group(0) @binding(3) var s_point: sampler;

struct PostParams {
    vignette: f32,
    chromatic: f32,
    bloom_str: f32,
    grain: f32,
    exposure: f32,
    halftone: f32,
    glitch: f32,
    _pad: f32,
}
@group(0) @binding(4) var<uniform> params: PostParams;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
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

fn tonemap_aces(hdr: vec3<f32>) -> vec3<f32> {
    // ACES filmic (Narkowicz 2015 fit)
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((hdr * (a * hdr + b)) / (hdr * (c * hdr + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.299, 0.587, 0.114));
}

@fragment
fn fs_main(i: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(t_hdr));
    let r = 1.0 / max(dims, vec2<f32>(1.0));

    // Directional FXAA on the HDR scene using tonemapped luminance for edge
    // detection so highlights do not dominate the search.
    let c_m = textureSampleLevel(t_hdr, s_point, i.uv, 0.0).rgb;
    let c_nw = textureSampleLevel(t_hdr, s_point, i.uv + r * vec2<f32>(-1.0, -1.0), 0.0).rgb;
    let c_ne = textureSampleLevel(t_hdr, s_point, i.uv + r * vec2<f32>(1.0, -1.0), 0.0).rgb;
    let c_sw = textureSampleLevel(t_hdr, s_point, i.uv + r * vec2<f32>(-1.0, 1.0), 0.0).rgb;
    let c_se = textureSampleLevel(t_hdr, s_point, i.uv + r * vec2<f32>(1.0, 1.0), 0.0).rgb;
    let l_m = luma(tonemap_aces(c_m));
    let l_nw = luma(tonemap_aces(c_nw));
    let l_ne = luma(tonemap_aces(c_ne));
    let l_sw = luma(tonemap_aces(c_sw));
    let l_se = luma(tonemap_aces(c_se));
    let l_min = min(l_m, min(min(l_nw, l_ne), min(l_sw, l_se)));
    let l_max = max(l_m, max(max(l_nw, l_ne), max(l_sw, l_se)));
    var filtered = c_m;
    if (l_max - l_min >= max(0.0312, l_max * 0.125)) {
        let dir_x = -((l_nw + l_ne) - (l_sw + l_se));
        let dir_y = (l_nw + l_sw) - (l_ne + l_se);
        let dir_reduce = max((l_nw + l_ne + l_sw + l_se) * 0.03125, 0.0078125);
        let rcp_min = 1.0 / (min(abs(dir_x), abs(dir_y)) + dir_reduce);
        let span_max = 8.0;
        let dir = clamp(
            vec2<f32>(dir_x * rcp_min, dir_y * rcp_min),
            vec2<f32>(-span_max),
            vec2<f32>(span_max),
        ) * r;
        let rgb_a = 0.5 * (
            textureSampleLevel(t_hdr, s_point, i.uv + dir * (1.0 / 3.0 - 0.5), 0.0).rgb +
            textureSampleLevel(t_hdr, s_point, i.uv + dir * (2.0 / 3.0 - 0.5), 0.0).rgb
        );
        let rgb_b = rgb_a * 0.5 + 0.25 * (
            textureSampleLevel(t_hdr, s_point, i.uv - dir * 0.5, 0.0).rgb +
            textureSampleLevel(t_hdr, s_point, i.uv + dir * 0.5, 0.0).rgb
        );
        let l_b = luma(tonemap_aces(rgb_b));
        filtered = select(rgb_b, rgb_a, l_b < l_min || l_b > l_max);
    }

    // Chromatic aberration: offset R and B channels
    if params.chromatic > 0.0 {
        let center = i.uv - 0.5;
        let dist = length(center);
        let offset = center * dist * params.chromatic * 0.02;
        let r_sample = textureSampleLevel(t_hdr, s_point, i.uv + offset, 0.0).r;
        let b_sample = textureSampleLevel(t_hdr, s_point, i.uv - offset, 0.0).b;
        filtered = vec3<f32>(r_sample, filtered.g, b_sample);
    }

    // Bloom compositing
    let bloom_sample = textureSampleLevel(t_bloom, s_point, i.uv, 0.0).rgb;
    filtered = filtered + bloom_sample * params.bloom_str;

    // SSAO application (clamped to avoid over-darkening enclosed geometry)
    let ao = textureSampleLevel(t_ssao, s_point, i.uv, 0.0).r;
    filtered = filtered * mix(0.92, 1.0, ao);

    // ACES tonemapping
    let ldr = tonemap_aces(filtered);

    // Vignette: radial darkening
    let vig = 1.0 - dot(i.uv - 0.5, i.uv - 0.5) * params.vignette * 2.0;
    let vig_ldr = ldr * clamp(vig, 0.0, 1.0);

    // Film grain
    let grain_noise = fract(sin(dot(i.clip_pos.xy, vec2<f32>(12.9898, 78.233))) * 43758.5453);
    let grain_ldr = vig_ldr + (grain_noise - 0.5) * params.grain;

    // Dither to break sRGB quantization banding (especially visible in dark vignette)
    let dither = (grain_noise - 0.5) / 255.0;
    let dithered = grain_ldr + dither;

    var out_c = dithered;
    if (params.halftone > 0.001) {
        let cell = mix(16.0, 4.0, clamp(params.halftone, 0.0, 1.0));
        let g = fract(i.clip_pos.xy / cell);
        let d = length(g - 0.5);
        let lum = luma(out_c);
        let dots = vec3<f32>(step(d, lum * 0.72));
        out_c = mix(out_c, dots, clamp(params.halftone, 0.0, 1.0));
    }
    if (params.glitch > 0.001) {
        let slice = floor(i.uv.y * 48.0);
        let off = (fract(sin(slice * 91.13) * 43758.5) - 0.5) * params.glitch * 0.08;
        let gcol = textureSampleLevel(t_hdr, s_point, i.uv + vec2<f32>(off, 0.0), 0.0).rgb;
        out_c = mix(out_c, tonemap_aces(gcol), clamp(params.glitch, 0.0, 1.0));
    }

    return vec4<f32>(out_c, 1.0);
}

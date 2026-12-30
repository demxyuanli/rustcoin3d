// Anti-aliased line rendering via quad expansion + SDF.
//
// Each line segment is pre-expanded into 6 vertices (2 triangles) on the CPU.
// The vertex shader expands the quad to face the camera in screen space,
// and the fragment shader computes a smooth alpha gradient via SDF.

struct LineUniforms {
    mvp: mat4x4<f32>,
    color: vec4<f32>,
    line_params: vec4<f32>,  // (half_width_px, aa_px, viewport_w, viewport_h)
    model: mat4x4<f32>,
    clip_planes: array<vec4<f32>, 6>,
    clip_count: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: LineUniforms;

struct LineVertexExpandedInput {
    @location(0) position: vec3<f32>,
    @location(1) partner: vec3<f32>,
    @location(2) side: f32,
    @location(3) end: f32,
}

struct LineExpandedOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) side: f32,
    @location(1) world_pos: vec3<f32>,
}

@vertex
fn vs_line_expanded(in: LineVertexExpandedInput) -> LineExpandedOutput {
    let m = u.mvp;

    // Project both endpoints to clip space
    let p0 = m * vec4<f32>(in.position, 1.0);
    let p1 = m * vec4<f32>(in.partner, 1.0);

    let p0_ndc = p0.xy / p0.w;
    let p1_ndc = p1.xy / p1.w;
    let p0_z = p0.z / p0.w;
    let p1_z = p1.z / p1.w;

    // Viewport size in pixels (line_params = half_width, aa, width, height).
    let viewport_px = vec2<f32>(u.line_params.z, u.line_params.w);

    // Line direction in pixel space so the expanded width is uniform in x/y
    // even when the target is not square.
    let delta_px = (p1_ndc - p0_ndc) * 0.5 * viewport_px;
    let len_sq = max(dot(delta_px, delta_px), 1e-12);
    let dir_px = delta_px / sqrt(len_sq);
    // The partner endpoint is reversed for vertices placed at the segment end,
    // so flip the normal there to keep both quad edges on consistent sides.
    let dir_sign = select(1.0, -1.0, in.end > 0.5);
    let normal_px = vec2<f32>(-dir_px.y, dir_px.x) * dir_sign;

    let half_width = u.line_params.x;
    let aa_radius = u.line_params.y;
    let total_px = half_width + aa_radius;

    let offset_px = normal_px * in.side * total_px;
    let offset_ndc = offset_px * 2.0 / viewport_px;
    let ndc = p0_ndc + offset_ndc;
    let w = p0.w;
    var out: LineExpandedOutput;
    out.position = vec4<f32>(ndc * w, p0_z * w, w);
    out.side = in.side;
    out.world_pos = (u.model * vec4<f32>(in.position, 1.0)).xyz;
    return out;
}

@fragment
fn fs_line_aa(in: LineExpandedOutput) -> @location(0) vec4<f32> {
    let clip_count = i32(u.clip_count.x);
    for (var i = 0; i < clip_count; i = i + 1) {
        let plane = u.clip_planes[i];
        if dot(plane.xyz, in.world_pos) + plane.w < 0.0 {
            discard;
        }
    }
    let half_width = u.line_params.x;
    let aa_radius = u.line_params.y;
    let total = half_width + aa_radius;

    let dist = abs(in.side) * total;
    let coverage = 1.0 - smoothstep(half_width, total, dist);
    // Cap the peak opacity slightly below 1 so thin lines keep a soft dark-gray
    // core and overlapping AA quads at shared segment endpoints do not stack
    // into heavy black knots.
    let alpha = clamp(coverage * 0.88, 0.0, 1.0);
    return vec4<f32>(u.color.rgb, u.color.a * alpha);
}

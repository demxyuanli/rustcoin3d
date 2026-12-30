// Section cap fill: fullscreen triangle at the clip plane, masked by the
// stencil winding count of the clipped solid. Fragment depth and world
// position come from intersecting each view ray with the clip plane, so the
// cap is a true planar cross-section with optional procedural hatching.

struct SectionCapUniforms {
    clip_to_world: mat4x4<f32>,
    color: vec4<f32>,
    plane: vec4<f32>,
    params: vec4<f32>,
    hatch_color: vec4<f32>,
    hatch_params: vec4<f32>,
    hatch_extra: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u: SectionCapUniforms;

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOutput {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let uv = positions[vid] * 0.5 + 0.5;
    var o: VertexOutput;
    o.clip_pos = vec4<f32>(positions[vid], 0.5, 1.0);
    o.uv = uv;
    return o;
}

struct FragmentOutput {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

fn plane_tangent(n: vec3<f32>) -> vec3<f32> {
    let helper = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.9);
    return normalize(cross(n, helper));
}

fn hatch_stripe(world_pos: vec3<f32>, dir: vec3<f32>, spacing: f32) -> f32 {
    let s = dot(world_pos, dir) / max(spacing, 1e-5);
    let t = fract(s);
    let fw = max(fwidth(s), 1e-4);
    let d = min(t, 1.0 - t);
    // Screen-space 1px AA hatch line: coverage reaches 1 at the line center
    // and falls to 0 one pixel away (integrated width = 1px at any zoom).
    return 1.0 - smoothstep(0.0, fw, d);
}

@fragment
fn fs_main(in: VertexOutput) -> FragmentOutput {
    // wgpu NDC: x, y in [-1, 1], z in [0, 1].
    let ndc_x = in.uv.x * 2.0 - 1.0;
    let ndc_y = in.uv.y * 2.0 - 1.0;

    // world_h = clip_to_world * vec4(ndc_x, ndc_y, z, 1)
    //         = col0*ndc_x + col1*ndc_y + col2*z + col3
    // Solve dot(plane, world_h) = 0 for z.
    let ct = u.clip_to_world;
    let col0 = ct[0];
    let col1 = ct[1];
    let col2 = ct[2];
    let col3 = ct[3];
    let p = u.plane;
    let c0 = ndc_x * dot(p, col0);
    let c1 = ndc_y * dot(p, col1);
    let c3 = dot(p, col3);
    let c2 = dot(p, col2);
    if abs(c2) < 1e-12 {
        discard;
    }
    let ndc_z = -(c0 + c1 + c3) / c2;
    if ndc_z < 0.0 || ndc_z > 1.0 {
        discard;
    }
    let world_h = col0 * ndc_x + col1 * ndc_y + col2 * ndc_z + col3;
    if abs(world_h.w) < 1e-9 {
        discard;
    }
    let world_pos = world_h.xyz / world_h.w;

    var color = u.color;
    if u.hatch_params.w > 0.5 {
        let n = normalize(p.xyz);
        let planar = world_pos - n * (dot(n, world_pos) + p.w);
        let u_axis = plane_tangent(n);
        let v_axis = normalize(cross(n, u_axis));
        let ang = u.hatch_params.y;
        let ca = cos(ang);
        let sa = sin(ang);
        let dir0 = normalize(u_axis * ca + v_axis * sa);
        let spacing = u.hatch_params.x;
        var h = hatch_stripe(planar, dir0, spacing);
        if u.hatch_extra.x > 0.5 {
            let dir1 = normalize(u_axis * (-sa) + v_axis * ca);
            h = max(h, hatch_stripe(planar, dir1, spacing));
        }
        color = mix(color, u.hatch_color, h);
    }

    // Push the written depth slightly away from the camera (sign supplied via
    // params.x: + for forward-Z, - for reversed-Z) so coplanar cut-contour
    // lines and mesh feature edges reliably pass the depth test despite
    // inverse-VP float precision differences between analytic and rasterized
    // depth. Pipeline depth bias is ignored for shader-written frag_depth.
    var out: FragmentOutput;
    out.color = color;
    out.depth = clamp(ndc_z + u.params.x, 0.0, 1.0);
    return out;
}

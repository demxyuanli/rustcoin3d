use super::{CompExecStep, CompNode, CompPing};

pub(super) fn copy_step(src: CompPing, dst: CompPing, n: &CompNode) -> CompExecStep {
    base_step(0, src, CompPing::Black, dst, n)
}

pub(super) fn mix_step(a: CompPing, b: CompPing, dst: CompPing, n: &CompNode) -> CompExecStep {
    let mut s = base_step(1, a, b, dst, n);
    s.mix_mode = n.mix_blend.gpu_code();
    s
}

pub(super) fn blur_step(src: CompPing, dst: CompPing, n: &CompNode, dir: [f32; 2]) -> CompExecStep {
    let mut s = base_step(2, src, CompPing::Black, dst, n);
    s.dir = dir;
    s
}

pub(super) fn bc_step(src: CompPing, dst: CompPing, n: &CompNode) -> CompExecStep {
    base_step(3, src, CompPing::Black, dst, n)
}

pub(super) fn ramp_step(src: CompPing, dst: CompPing, n: &CompNode) -> CompExecStep {
    let mut s = base_step(4, src, CompPing::Black, dst, n);
    s.stop_count = n.ramp_count.clamp(2, 4);
    for i in 0..4 {
        let (t, rgb) = n.ramp[i];
        s.stops[i] = [rgb[0], rgb[1], rgb[2], t];
    }
    s
}

/// Op codes 6.. mirror `hdr_main` in compositor.wgsl.
pub(super) fn rgb_step(dst: CompPing, n: &CompNode) -> CompExecStep {
    let mut s = base_step(6, CompPing::Black, CompPing::Black, dst, n);
    s.color = n.color;
    s
}

pub(super) fn value_step(dst: CompPing, n: &CompNode) -> CompExecStep {
    let mut s = base_step(7, CompPing::Black, CompPing::Black, dst, n);
    s.scalars0 = [n.value, 0.0, 0.0, 0.0];
    s
}

pub(super) fn math_step(a: CompPing, b: CompPing, dst: CompPing, n: &CompNode) -> CompExecStep {
    let mut s = base_step(8, a, b, dst, n);
    s.mix_mode = n.math_op.gpu_code();
    s.scalars0 = [n.value, n.value_a, 0.0, 0.0];
    s
}

pub(super) fn alpha_over_step(a: CompPing, b: CompPing, dst: CompPing, n: &CompNode) -> CompExecStep {
    let mut s = base_step(9, a, b, dst, n);
    s.fac = n.fac.clamp(0.0, 1.0);
    s
}

pub(super) fn exposure_step(src: CompPing, dst: CompPing, n: &CompNode) -> CompExecStep {
    let mut s = base_step(10, src, CompPing::Black, dst, n);
    s.scalars1 = [0.0, 0.0, 1.0, n.value];
    s
}

pub(super) fn gamma_step(src: CompPing, dst: CompPing, n: &CompNode) -> CompExecStep {
    let mut s = base_step(11, src, CompPing::Black, dst, n);
    s.scalars1 = [0.0, 0.0, n.value.max(1.0e-4), 0.0];
    s
}

pub(super) fn hue_sat_step(src: CompPing, dst: CompPing, n: &CompNode) -> CompExecStep {
    let mut s = base_step(12, src, CompPing::Black, dst, n);
    s.scalars2 = [n.hsv[0], n.hsv[1], n.hsv[2], 0.0];
    s
}

pub(super) fn invert_step(src: CompPing, dst: CompPing, n: &CompNode) -> CompExecStep {
    let mut s = base_step(13, src, CompPing::Black, dst, n);
    s.scalars2 = [0.0, 0.0, 0.0, n.invert_fac.clamp(0.0, 1.0)];
    s
}

pub(super) fn translate_step(src: CompPing, dst: CompPing, n: &CompNode) -> CompExecStep {
    let mut s = base_step(14, src, CompPing::Black, dst, n);
    s.scalars0 = [n.transform[0], n.transform[1], 0.0, 0.0];
    s
}

pub(super) fn rotate_step(src: CompPing, dst: CompPing, n: &CompNode) -> CompExecStep {
    let mut s = base_step(15, src, CompPing::Black, dst, n);
    s.scalars1 = [n.transform[2], 1.0, 0.0, 0.0];
    s
}

pub(super) fn scale_step(src: CompPing, dst: CompPing, n: &CompNode) -> CompExecStep {
    let mut s = base_step(16, src, CompPing::Black, dst, n);
    s.scalars1 = [0.0, n.transform[3].max(1.0e-4), 0.0, 0.0];
    s
}

pub(super) fn crop_step(src: CompPing, dst: CompPing, n: &CompNode) -> CompExecStep {
    let mut s = base_step(17, src, CompPing::Black, dst, n);
    s.crop = [
        n.crop[0].clamp(0.0, 1.0),
        n.crop[1].clamp(0.0, 1.0),
        n.crop[2].clamp(0.0, 1.0),
        n.crop[3].clamp(0.0, 1.0),
    ];
    s
}

pub(super) fn morph_step(src: CompPing, dst: CompPing, n: &CompNode) -> CompExecStep {
    let mut s = base_step(18, src, CompPing::Black, dst, n);
    s.morph = n.morph_amount.clamp(-16, 16);
    s
}

pub(super) fn preview_step(src: CompPing) -> CompExecStep {
    CompExecStep {
        op_code: 5,
        mix_mode: 0,
        fac: 0.0,
        radius: 0.0,
        brightness: 0.0,
        contrast: 0.0,
        dir: [0.0, 0.0],
        stop_count: 0,
        stops: [[0.0; 4]; 4],
        color: [0.0; 4],
        scalars0: [0.0; 4],
        scalars1: [0.0; 4],
        scalars2: [0.0; 4],
        crop: [0.0; 4],
        morph: 0,
        src_a: src,
        src_b: CompPing::Black,
        dst_is_b: false,
        write_preview: true,
    }
}

pub(super) fn base_step(op: u32, a: CompPing, b: CompPing, dst: CompPing, n: &CompNode) -> CompExecStep {
    CompExecStep {
        op_code: op,
        mix_mode: 0,
        fac: n.fac.clamp(0.0, 1.0),
        radius: n.blur_radius.max(0.0),
        brightness: n.brightness.clamp(-1.0, 1.0),
        contrast: n.contrast.clamp(-1.0, 1.0),
        dir: [0.0, 0.0],
        stop_count: n.ramp_count,
        stops: [[0.0; 4]; 4],
        color: [0.0; 4],
        scalars0: [0.0; 4],
        scalars1: [0.0; 4],
        scalars2: [0.0; 4],
        crop: [0.0; 4],
        morph: 0,
        src_a: a,
        src_b: b,
        dst_is_b: matches!(dst, CompPing::B),
        write_preview: false,
    }
}

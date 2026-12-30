use rc3d_core::math::Vec3;

use super::ObjError;

#[derive(Debug, Clone, Copy)]
pub(super) struct FaceCorner {
    pub v: u32,
    pub vt: Option<u32>,
    pub vn: Option<u32>,
}

const FAST_F32_NEG_POW10: [f64; 16] = [
    1.0,
    0.1,
    0.01,
    0.001,
    0.0001,
    0.00001,
    0.000001,
    0.0000001,
    0.00000001,
    0.000000001,
    0.0000000001,
    0.00000000001,
    0.000000000001,
    0.0000000000001,
    0.00000000000001,
    0.000000000000001,
];

/// Fast path for plain decimal floats; falls back to `str::parse` for
/// exponents, non-finite spellings, or oversized digit strings.
#[inline]
fn parse_f32_fast(s: &str) -> Option<f32> {
    let b = s.as_bytes();
    if b.is_empty() {
        return None;
    }
    let mut i = 0usize;
    let neg = b[0] == b'-';
    if neg || b[0] == b'+' {
        i = 1;
        if i == b.len() {
            return None;
        }
    }
    let mut int_part: u64 = 0;
    let mut frac_part: u64 = 0;
    let mut frac_digits: usize = 0;
    let mut digits: usize = 0;
    let mut seen_dot = false;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_digit() {
            digits += 1;
            if digits > 15 {
                return None;
            }
            let d = (c - b'0') as u64;
            if seen_dot {
                frac_part = frac_part * 10 + d;
                frac_digits += 1;
            } else {
                int_part = int_part * 10 + d;
            }
            i += 1;
        } else if c == b'.' && !seen_dot {
            seen_dot = true;
            i += 1;
        } else {
            return None;
        }
    }
    if digits == 0 {
        return None;
    }
    let mut val = int_part as f64 + frac_part as f64 * FAST_F32_NEG_POW10[frac_digits];
    if neg {
        val = -val;
    }
    Some(val as f32)
}

#[inline]
fn parse_f32_token(s: &str) -> Option<f32> {
    parse_f32_fast(s).or_else(|| s.parse::<f32>().ok())
}

pub(super) fn parse_vec3(s: &str, line_num: usize) -> Result<Vec3, ObjError> {
    let mut parts = s.split_whitespace();
    let (Some(xs), Some(ys), Some(zs)) = (parts.next(), parts.next(), parts.next()) else {
        return Err(ObjError::Parse { line: line_num, message: "expected 3 floats for vertex".into() });
    };
    let x = parse_f32_token(xs).ok_or_else(|| ObjError::Parse { line: line_num, message: "invalid x".into() })?;
    let y = parse_f32_token(ys).ok_or_else(|| ObjError::Parse { line: line_num, message: "invalid y".into() })?;
    let z = parse_f32_token(zs).ok_or_else(|| ObjError::Parse { line: line_num, message: "invalid z".into() })?;
    Ok(Vec3::new(x, y, z))
}

pub(super) fn parse_vt(s: &str, line_num: usize) -> Result<[f32; 2], ObjError> {
    let mut parts = s.split_whitespace();
    let Some(us) = parts.next() else {
        return Err(ObjError::Parse { line: line_num, message: "expected u [v] for vt".into() });
    };
    let u = parse_f32_token(us).ok_or_else(|| ObjError::Parse { line: line_num, message: "invalid vt u".into() })?;
    let v = match parts.next() {
        Some(vs) => parse_f32_token(vs).ok_or_else(|| ObjError::Parse { line: line_num, message: "invalid vt v".into() })?,
        None => 0.0,
    };
    Ok([u, v])
}

pub(super) fn parse_face_with_uv(
    s: &str,
    line_num: usize,
    vertex_count: usize,
    tex_count: usize,
    normal_count: usize,
    out: &mut Vec<FaceCorner>,
) -> Result<u32, ObjError> {
    let start = out.len();
    for part in s.split_whitespace() {
        out.push(parse_face_corner(
            part,
            line_num,
            vertex_count,
            tex_count,
            normal_count,
        )?);
    }
    let count = out.len() - start;
    if count < 3 {
        out.truncate(start);
        return Err(ObjError::Parse { line: line_num, message: "face needs at least 3 vertices".into() });
    }
    Ok(count as u32)
}

fn parse_face_corner(
    part: &str,
    line_num: usize,
    vertex_count: usize,
    tex_count: usize,
    normal_count: usize,
) -> Result<FaceCorner, ObjError> {
    let mut it = part.split('/');
    let v_str = it.next().filter(|s| !s.is_empty()).ok_or_else(|| ObjError::Parse {
        line: line_num,
        message: format!("invalid face token: {part}"),
    })?;
    let vt_str = it.next();
    let vt_str = vt_str.and_then(|s| if s.is_empty() { None } else { Some(s) });
    let vn_str = it.next();
    let vn_str = vn_str.and_then(|s| if s.is_empty() { None } else { Some(s) });

    let v = parse_obj_index(v_str, vertex_count, line_num, "vertex")?;
    let vt = if let Some(ts) = vt_str {
        Some(parse_obj_index(ts, tex_count, line_num, "texture coordinate")?)
    } else {
        None
    };
    let vn = if let Some(ns) = vn_str {
        Some(parse_obj_index(ns, normal_count, line_num, "normal")?)
    } else {
        None
    };
    Ok(FaceCorner { v, vt, vn })
}

fn parse_obj_index(s: &str, count: usize, line_num: usize, kind: &str) -> Result<u32, ObjError> {
    let bytes = s.as_bytes();
    if let Some(&first) = bytes.first() {
        if first.is_ascii_digit() {
            let mut n: u64 = 0;
            let mut ok = true;
            for &b in bytes {
                if !b.is_ascii_digit() {
                    ok = false;
                    break;
                }
                n = n * 10 + (b - b'0') as u64;
                if n > count as u64 {
                    ok = false;
                    break;
                }
            }
            if ok {
                if n >= 1 && n <= count as u64 {
                    return Ok(n as u32 - 1);
                }
                return Err(ObjError::Parse {
                    line: line_num,
                    message: format!("{kind} index out of range: {s}"),
                });
            }
        }
    }
    if count == 0 {
        return Err(ObjError::Parse {
            line: line_num,
            message: format!("no {kind} data for index"),
        });
    }
    if s.starts_with('-') {
        let n: i32 = s.parse().map_err(|_| ObjError::Parse {
            line: line_num,
            message: format!("invalid relative {kind} index: {s}"),
        })?;
        let idx = count as i32 + n;
        if idx < 0 || idx >= count as i32 {
            return Err(ObjError::Parse {
                line: line_num,
                message: format!("{kind} index out of range: {s}"),
            });
        }
        Ok(idx as u32)
    } else {
        let n: u32 = s.parse().map_err(|_| ObjError::Parse {
            line: line_num,
            message: format!("invalid {kind} index: {s}"),
        })?;
        if n < 1 || n as usize > count {
            return Err(ObjError::Parse {
                line: line_num,
                message: format!("{kind} index out of range: {s}"),
            });
        }
        Ok(n - 1)
    }
}

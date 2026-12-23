//! Offscreen high-resolution snapshot options (OCCT/Mayo `V3d_View::ToPixMap`
//! parity: custom width/height, keep-ratio, 4x antialiasing via supersampling).

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotOptions {
    /// Requested output width in pixels.
    pub width: u32,
    /// Requested output height in pixels (adjusted when `keep_aspect_ratio`).
    pub height: u32,
    /// Keep the current viewport aspect ratio by trimming height.
    pub keep_aspect_ratio: bool,
    /// Supersampling anti-aliasing factor (1, 2 or 4). The frame is rendered
    /// at `factor * size` and box-filtered down to the output size.
    pub supersample: u32,
}

impl Default for SnapshotOptions {
    fn default() -> Self {
        Self {
            width: 1920,
            height: 1080,
            keep_aspect_ratio: true,
            supersample: 2,
        }
    }
}

impl SnapshotOptions {
    pub fn clamped(self) -> Self {
        Self {
            width: self.width.clamp(1, 16_384),
            height: self.height.clamp(1, 16_384),
            keep_aspect_ratio: self.keep_aspect_ratio,
            supersample: self.supersample.clamp(1, 4),
        }
    }

    /// Output size after applying `keep_aspect_ratio` against the viewport.
    pub fn output_size(self, surface: (u32, u32)) -> (u32, u32) {
        let s = self.clamped();
        let (sw, sh) = (surface.0.max(1) as f32, surface.1.max(1) as f32);
        if s.keep_aspect_ratio && sw > 0.0 && sh > 0.0 {
            let aspect = sw / sh;
            let w = s.width.max(1);
            let h = s.height.max(1);
            let target_h = (w as f32 / aspect).round().max(1.0) as u32;
            let target_w = (h as f32 * aspect).round().max(1.0) as u32;
            // Trim the larger delta so the requested dimension is preserved.
            if (target_h as i64 - h as i64).abs() >= (target_w as i64 - w as i64).abs() {
                return (w, target_h);
            }
            return (target_w, h);
        }
        (s.width, s.height)
    }
}

/// Box-filter an RGBA8 image down by an integer factor.
pub fn downsample_rgba(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    factor: u32,
) -> (u32, u32, Vec<u8>) {
    let f = factor.max(1);
    if f == 1 {
        return (src_w, src_h, src.to_vec());
    }
    let dst_w = (src_w / f).max(1);
    let dst_h = (src_h / f).max(1);
    let mut out = vec![0u8; (dst_w * dst_h * 4) as usize];
    let f2 = f * f;
    for y in 0..dst_h {
        for x in 0..dst_w {
            let mut acc = [0u32; 4];
            for dy in 0..f {
                let sy = (y * f + dy).min(src_h - 1) as usize;
                for dx in 0..f {
                    let sx = (x * f + dx).min(src_w - 1) as usize;
                    let idx = (sy * src_w as usize + sx) * 4;
                    for c in 0..4 {
                        acc[c] += u32::from(src[idx + c]);
                    }
                }
            }
            let dst_idx = ((y * dst_w + x) * 4) as usize;
            let round = f2 / 2;
            for c in 0..4 {
                out[dst_idx + c] = ((acc[c] + round) / f2).min(255) as u8;
            }
        }
    }
    (dst_w, dst_h, out)
}

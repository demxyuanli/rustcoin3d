//! Float hashing and composite-key helpers (f32 + f64).

use std::hash::{BuildHasherDefault, Hasher};

/// Fast non-cryptographic hasher for internal integer/vertex keys.
#[derive(Default, Clone, Copy)]
pub struct FastHasher {
    hash: u64,
}

impl FastHasher {
    #[inline]
    fn add(&mut self, value: u64) {
        self.hash = (self.hash.rotate_left(5) ^ value).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let v = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3],
                chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            self.add(v);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut buf = [0u8; 8];
            buf[..rem.len()].copy_from_slice(rem);
            self.add(u64::from_le_bytes(buf));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(i as u64);
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add(i as u64);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }

    #[inline]
    fn write_u128(&mut self, i: u128) {
        self.add(i as u64);
        self.add((i >> 64) as u64);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }

    #[inline]
    fn write_i8(&mut self, i: i8) {
        self.add(i as i64 as u64);
    }

    #[inline]
    fn write_i16(&mut self, i: i16) {
        self.add(i as i64 as u64);
    }

    #[inline]
    fn write_i32(&mut self, i: i32) {
        self.add(i as i64 as u64);
    }

    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.add(i as u64);
    }

    #[inline]
    fn write_isize(&mut self, i: isize) {
        self.add(i as i64 as u64);
    }
}

pub type FastHashMap<K, V> = std::collections::HashMap<K, V, BuildHasherDefault<FastHasher>>;
pub type FastHashSet<T> = std::collections::HashSet<T, BuildHasherDefault<FastHasher>>;

// ── f32 (rendering) ──

/// Convert a slice of `f32` to a `Vec<u32>` via `to_bits()`.
pub fn f32_slice_to_bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

/// Convert a `[f32; 3]` to `[u32; 3]` for use as a hash/comparison key.
#[inline]
pub fn f32x3_to_bits(v: [f32; 3]) -> [u32; 3] {
    [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()]
}

/// Quantized hash key for vertex deduplication (f32).
#[inline]
pub fn f32x3_quantized_bits(v: [f32; 3]) -> [u32; 3] {
    let q = |x: f32| (x * 1e5).round().to_bits();
    [q(v[0]), q(v[1]), q(v[2])]
}

/// Convert a `[f32; 4]` to `[u32; 4]`.
#[inline]
pub fn f32x4_to_bits(v: [f32; 4]) -> [u32; 4] {
    [v[0].to_bits(), v[1].to_bits(), v[2].to_bits(), v[3].to_bits()]
}

/// Total-order key for `f32` (handles NaN and -0.0).
#[inline]
pub fn f32_total_key(v: f32) -> u32 {
    let bits = v.to_bits();
    bits ^ (((bits as i32) >> 31) as u32)
}

// ── f64 (geometry kernel) ──

/// Convert a slice of `f64` to a `Vec<u64>` via `to_bits()`.
pub fn f64_slice_to_bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|f| f.to_bits()).collect()
}

/// Convert a `[f64; 3]` to `[u64; 3]` for use as a hash/comparison key.
#[inline]
pub fn f64x3_to_bits(v: [f64; 3]) -> [u64; 3] {
    [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()]
}

/// Quantized hash key for vertex deduplication (f64).
#[inline]
pub fn f64x3_quantized_bits(v: [f64; 3]) -> [u64; 3] {
    let q = |x: f64| (x * 1e5).round().to_bits();
    [q(v[0]), q(v[1]), q(v[2])]
}

/// Convert a `[f64; 4]` to `[u64; 4]`.
#[inline]
pub fn f64x4_to_bits(v: [f64; 4]) -> [u64; 4] {
    [v[0].to_bits(), v[1].to_bits(), v[2].to_bits(), v[3].to_bits()]
}

/// Total-order key for `f64` (handles NaN and -0.0).
#[inline]
pub fn f64_total_key(v: f64) -> u64 {
    let bits = v.to_bits();
    bits ^ (((bits as i64) >> 63) as u64)
}

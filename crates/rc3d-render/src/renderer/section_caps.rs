//! Section-plane capping: per-part stencil parity + planar fill + cut contour.
use crate::pipelines::DepthModePipelines;
use crate::renderer::Renderer;
use crate::vertex::LineUniforms;
use glam::{Mat4, Vec3};
use std::hash::{Hash, Hasher};
use wgpu::util::DeviceExt;

const CONTOUR_PARALLEL_TRI_THRESHOLD: usize = 50_000;
const CONTOUR_PARALLEL_SORT_THRESHOLD: usize = 50_000;
/// Signed ndc-z offset applied to the analytic cap depth so coplanar contour
/// lines pass the depth test (sign flips with reversed-Z).
const SECTION_CAP_DEPTH_BIAS: f32 = 5.0e-5;

/// Cached per-plane cut contour geometry (plane-surface intersection curves).
#[derive(Default)]
pub(crate) struct SectionContourCache {
    entries: Vec<SectionContourEntry>,
    /// Per-group closed-shell classification cached across plane moves.
    topologies: std::collections::HashMap<u64, GroupClosedTopology>,
}

/// Closed-shell classification for one capping group (one solid/mesh instance).
struct GroupClosedTopology {
    /// One 0/1 flag per triangle of each draw call in the group (aligned with
    /// `CapGroupBuild::draws`). `1` = triangle belongs to a closed manifold shell.
    masks: Vec<Vec<u8>>,
}

struct SectionContourEntry {
    plane: [u32; 4],
    signature: u64,
    vertex_count: u32,
    buffer: Option<wgpu::Buffer>,
    /// Packed planar fan triangles for every cap group (slice via `groups`).
    fan_buffer: Option<wgpu::Buffer>,
    /// Per-part cap groups, mirroring OCCT's per closed-shell capping groups.
    groups: Vec<SectionCapGroup>,
}

#[derive(Clone, Copy)]
struct SectionCapGroup {
    /// Linear RGB albedo of the cut part (used when object material is on).
    color: [f32; 4],
    fan_start: u32,
    fan_count: u32,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
}

fn contour_signature(
    plane: [f32; 4],
    entries: &[(usize, crate::gpu_resource::MeshId)],
    draw_calls: &[&crate::render_action::DrawCall],
    contours_enabled: bool,
) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    plane.map(f32::to_bits).hash(&mut hasher);
    contours_enabled.hash(&mut hasher);
    entries.len().hash(&mut hasher);
    for &(i, _) in entries {
        let dc = draw_calls[i];
        (std::sync::Arc::as_ptr(&dc.vertices) as usize).hash(&mut hasher);
        match dc.indices.as_ref() {
            Some(indices) => {
                true.hash(&mut hasher);
                (std::sync::Arc::as_ptr(indices) as usize).hash(&mut hasher);
            }
            None => false.hash(&mut hasher),
        }
        dc.index_first.hash(&mut hasher);
        dc.index_draw_count.hash(&mut hasher);
        dc.model_matrix
            .to_cols_array()
            .map(f32::to_bits)
            .hash(&mut hasher);
        dc.mesh_hash.hash(&mut hasher);
        [
            dc.base_color.x,
            dc.base_color.y,
            dc.base_color.z,
            dc.opacity,
        ]
        .map(f32::to_bits)
        .hash(&mut hasher);
    }
    hasher.finish()
}

/// True when the world-space AABB straddles the section plane.
#[inline]
fn aabb_straddles_plane(n: Vec3, plane_w: f32, aabb: &rc3d_core::Aabb) -> bool {
    let mut min_d = f32::INFINITY;
    let mut max_d = f32::NEG_INFINITY;
    let xs = [aabb.min.x, aabb.max.x];
    let ys = [aabb.min.y, aabb.max.y];
    let zs = [aabb.min.z, aabb.max.z];
    for &x in &xs {
        for &y in &ys {
            for &z in &zs {
                let d = n.x * x + n.y * y + n.z * z + plane_w;
                if d < min_d {
                    min_d = d;
                }
                if d > max_d {
                    max_d = d;
                }
            }
        }
    }
    min_d < 0.0 && max_d > 0.0
}

/// Canonicalize a float coordinate for exact-bit duplicate detection.
#[inline]
fn canon_bits(v: f32) -> u32 {
    if v == 0.0 {
        0
    } else {
        v.to_bits()
    }
}

/// Remove coincident duplicate segments (shared cut edges from adjacent
/// triangles, duplicated shells/parts) so overlapping AA quads do not stack.
fn dedup_segments(segs: Vec<[f32; 3]>) -> Vec<[f32; 3]> {
    if segs.len() < 4 {
        return segs;
    }
    let mut keys: Vec<[[u32; 3]; 2]> = Vec::with_capacity(segs.len() / 2);
    for pair in segs.chunks_exact(2) {
        let a = [
            canon_bits(pair[0][0]),
            canon_bits(pair[0][1]),
            canon_bits(pair[0][2]),
        ];
        let b = [
            canon_bits(pair[1][0]),
            canon_bits(pair[1][1]),
            canon_bits(pair[1][2]),
        ];
        keys.push(if a <= b { [a, b] } else { [b, a] });
    }
    if keys.len() >= CONTOUR_PARALLEL_SORT_THRESHOLD {
        use rayon::prelude::*;
        keys.par_sort_unstable();
    } else {
        keys.sort_unstable();
    }
    keys.dedup();
    let mut out = Vec::with_capacity(keys.len() * 2);
    for [a, b] in keys {
        out.push([
            f32::from_bits(a[0]),
            f32::from_bits(a[1]),
            f32::from_bits(a[2]),
        ]);
        out.push([
            f32::from_bits(b[0]),
            f32::from_bits(b[1]),
            f32::from_bits(b[2]),
        ]);
    }
    out
}

/// Oriented intersection segment of one triangle with the section plane, in
/// world space. Segment direction follows `n_world x N_world` so closed
/// outer shells and inward-oriented void shells wind in opposite directions.
fn segment_from_triangle(
    n_world: Vec3,
    n_local: Vec3,
    offset: f32,
    model: Mat4,
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
) -> Option<([f32; 3], [f32; 3])> {
    let da = n_local.dot(Vec3::from(a)) + offset;
    let db = n_local.dot(Vec3::from(b)) + offset;
    let dc = n_local.dot(Vec3::from(c)) + offset;
    let positive = (da > 0.0) as u8 + (db > 0.0) as u8 + (dc > 0.0) as u8;
    if positive == 0 || positive == 3 {
        return None;
    }
    let edges = [(a, b, da, db), (b, c, db, dc), (c, a, dc, da)];
    let mut points = [[0.0f32; 3]; 2];
    let mut count = 0usize;
    for (v0, v1, d0, d1) in edges {
        if (d0 > 0.0) != (d1 > 0.0) {
            if count < 2 {
                let denom = d0 - d1;
                let t = if denom.abs() > 1e-30 { d0 / denom } else { 0.0 };
                points[count] = [
                    v0[0] + (v1[0] - v0[0]) * t,
                    v0[1] + (v1[1] - v0[1]) * t,
                    v0[2] + (v1[2] - v0[2]) * t,
                ];
            }
            count += 1;
        }
    }
    if count != 2 {
        return None;
    }
    let (p0, p1) = (points[0], points[1]);
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let dz = p1[2] - p0[2];
    if dx * dx + dy * dy + dz * dz < 1e-18 {
        return None;
    }
    let w0 = model.transform_point3(Vec3::from(p0));
    let w1 = model.transform_point3(Vec3::from(p1));
    let wa = model.transform_point3(Vec3::from(a));
    let wb = model.transform_point3(Vec3::from(b));
    let wc = model.transform_point3(Vec3::from(c));
    let tri_n = (wb - wa).cross(wc - wa);
    let dir = n_world.cross(tri_n);
    let (a_w, b_w) = if (w1 - w0).dot(dir) < 0.0 {
        (w1.to_array(), w0.to_array())
    } else {
        (w0.to_array(), w1.to_array())
    };
    Some((a_w, b_w))
}

fn contour_segments_for_entry(
    n_world: Vec3,
    plane_w: f32,
    dc: &crate::render_action::DrawCall,
    closed_mask: Option<&[u8]>,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
    let mut all = Vec::new();
    let mut closed = Vec::new();
    if let Some(aabb) = dc.aabb.as_ref() {
        if !aabb_straddles_plane(n_world, plane_w, aabb) {
            return (all, closed);
        }
    }
    let model = dc.model_matrix;
    let n_local = Vec3::new(
        n_world.dot(model.x_axis.truncate()),
        n_world.dot(model.y_axis.truncate()),
        n_world.dot(model.z_axis.truncate()),
    );
    if n_local.length_squared() < 1e-24 {
        return (all, closed);
    }
    let offset = n_world.dot(model.w_axis.truncate()) + plane_w;
    let verts = &dc.vertices;
    let is_closed = |ord: usize| {
        closed_mask
            .and_then(|mask| mask.get(ord))
            .copied()
            .unwrap_or(0)
            != 0
    };
    if let Some(indices) = dc.indices.as_deref() {
        let (start, end) = match dc.index_draw_range() {
            Some((first, count)) => {
                let s = (first as usize).min(indices.len());
                let e = s.saturating_add(count as usize).min(indices.len());
                (s, e)
            }
            None => (0, indices.len()),
        };
        let tris = &indices[start..end];
        if tris.len() >= CONTOUR_PARALLEL_TRI_THRESHOLD {
            use rayon::prelude::*;
            let (mut par_all, mut par_closed) = tris
                .par_chunks(3)
                .enumerate()
                .fold(
                    || (Vec::new(), Vec::new()),
                    |mut acc, (ord, tri)| {
                        if tri.len() == 3 {
                            let (i0, i1, i2) =
                                (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                            if i0 < verts.len() && i1 < verts.len() && i2 < verts.len() {
                                if let Some((p0, p1)) = segment_from_triangle(
                                    n_world,
                                    n_local,
                                    offset,
                                    model,
                                    verts[i0].position,
                                    verts[i1].position,
                                    verts[i2].position,
                                ) {
                                    acc.0.push(p0);
                                    acc.0.push(p1);
                                    if is_closed(ord) {
                                        acc.1.push(p0);
                                        acc.1.push(p1);
                                    }
                                }
                            }
                        }
                        acc
                    },
                )
                .reduce(
                    || (Vec::new(), Vec::new()),
                    |mut a, mut b| {
                        a.0.append(&mut b.0);
                        a.1.append(&mut b.1);
                        a
                    },
                );
            all.append(&mut par_all);
            closed.append(&mut par_closed);
            return (all, closed);
        }
        for (ord, tri) in tris.chunks_exact(3).enumerate() {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= verts.len() || i1 >= verts.len() || i2 >= verts.len() {
                continue;
            }
            if let Some((p0, p1)) = segment_from_triangle(
                n_world,
                n_local,
                offset,
                model,
                verts[i0].position,
                verts[i1].position,
                verts[i2].position,
            ) {
                all.push(p0);
                all.push(p1);
                if is_closed(ord) {
                    closed.push(p0);
                    closed.push(p1);
                }
            }
        }
        return (all, closed);
    }
    if verts.len() >= CONTOUR_PARALLEL_TRI_THRESHOLD {
        use rayon::prelude::*;
        let (mut par_all, mut par_closed) = verts
            .par_chunks(3)
            .enumerate()
            .fold(
                || (Vec::new(), Vec::new()),
                |mut acc, (ord, tri)| {
                    if tri.len() == 3 {
                        if let Some((p0, p1)) = segment_from_triangle(
                            n_world,
                            n_local,
                            offset,
                            model,
                            tri[0].position,
                            tri[1].position,
                            tri[2].position,
                        ) {
                            acc.0.push(p0);
                            acc.0.push(p1);
                            if is_closed(ord) {
                                acc.1.push(p0);
                                acc.1.push(p1);
                            }
                        }
                    }
                    acc
                },
            )
            .reduce(
                || (Vec::new(), Vec::new()),
                |mut a, mut b| {
                    a.0.append(&mut b.0);
                    a.1.append(&mut b.1);
                    a
                },
            );
        all.append(&mut par_all);
        closed.append(&mut par_closed);
        return (all, closed);
    }
    for (ord, tri) in verts.chunks_exact(3).enumerate() {
        if let Some((p0, p1)) = segment_from_triangle(
            n_world,
            n_local,
            offset,
            model,
            tri[0].position,
            tri[1].position,
            tri[2].position,
        ) {
            all.push(p0);
            all.push(p1);
            if is_closed(ord) {
                closed.push(p0);
                closed.push(p1);
            }
        }
    }
    (all, closed)
}

struct CapGroupBuild {
    mesh_id: crate::gpu_resource::MeshId,
    draws: Vec<usize>,
    color: [f32; 4],
    bounds_min: Vec3,
    bounds_max: Vec3,
}

/// Group draw calls into capping units like OCCT's closed-shell groups.
/// Material-split runs of the same solid share one mesh/model and are merged
/// so their section contour closes into the original solid's loops.
fn collect_cap_groups(
    entries: &[(usize, crate::gpu_resource::MeshId)],
    draw_calls: &[&crate::render_action::DrawCall],
) -> Vec<CapGroupBuild> {
    use std::collections::HashMap;
    let mut groups: Vec<CapGroupBuild> = Vec::new();
    let mut lookup: HashMap<(crate::gpu_resource::MeshId, [u32; 16]), usize> = HashMap::new();
    for &(i, mesh_id) in entries {
        let dc = draw_calls[i];
        let key = (mesh_id, dc.model_matrix.to_cols_array().map(f32::to_bits));
        if let Some(&gi) = lookup.get(&key) {
            let group = &mut groups[gi];
            group.draws.push(i);
            if let Some(aabb) = dc.aabb.as_ref() {
                group.bounds_min = group.bounds_min.min(aabb.min);
                group.bounds_max = group.bounds_max.max(aabb.max);
            }
        } else {
            let gi = groups.len();
            lookup.insert(key, gi);
            let (mut bounds_min, mut bounds_max) = (
                Vec3::splat(f32::INFINITY),
                Vec3::splat(f32::NEG_INFINITY),
            );
            if let Some(aabb) = dc.aabb.as_ref() {
                bounds_min = aabb.min;
                bounds_max = aabb.max;
            }
            groups.push(CapGroupBuild {
                mesh_id,
                draws: vec![i],
                color: [dc.base_color.x, dc.base_color.y, dc.base_color.z, 1.0],
                bounds_min,
                bounds_max,
            });
        }
    }
    groups
}

/// Stable cache key for a group's closed-shell topology.
fn group_topology_signature(
    group: &CapGroupBuild,
    draw_calls: &[&crate::render_action::DrawCall],
) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    group.mesh_id.hash(&mut hasher);
    group.draws.len().hash(&mut hasher);
    for &i in &group.draws {
        let dc = draw_calls[i];
        dc.model_matrix
            .to_cols_array()
            .map(f32::to_bits)
            .hash(&mut hasher);
        (std::sync::Arc::as_ptr(&dc.vertices) as usize).hash(&mut hasher);
        dc.vertices.len().hash(&mut hasher);
        match dc.indices.as_ref() {
            Some(indices) => {
                true.hash(&mut hasher);
                (std::sync::Arc::as_ptr(indices) as usize).hash(&mut hasher);
                indices.len().hash(&mut hasher);
            }
            None => false.hash(&mut hasher),
        }
        dc.index_draw_range().hash(&mut hasher);
        dc.mesh_hash.hash(&mut hasher);
    }
    hasher.finish()
}

fn draw_triangle_count(dc: &crate::render_action::DrawCall) -> usize {
    match dc.indices.as_deref() {
        Some(indices) => {
            let (start, end) = match dc.index_draw_range() {
                Some((first, count)) => {
                    let s = (first as usize).min(indices.len());
                    (s, s.saturating_add(count as usize).min(indices.len()))
                }
                None => (0, indices.len()),
            };
            (end - start) / 3
        }
        None => dc.vertices.len() / 3,
    }
}

/// Vertex-welding union-find builder for closed-shell topology analysis.
struct ShellTopologyBuilder {
    origin: Vec3,
    eps: f32,
    welded: std::collections::HashMap<[i32; 3], u32>,
    parent: Vec<u32>,
    rank: Vec<u8>,
}

impl ShellTopologyBuilder {
    fn new(origin: Vec3, eps: f32) -> Self {
        Self {
            origin,
            eps,
            welded: std::collections::HashMap::new(),
            parent: Vec::new(),
            rank: Vec::new(),
        }
    }

    fn weld(&mut self, pos: [f32; 3]) -> Result<u32, ()> {
        let p = Vec3::from(pos);
        if !p.is_finite() {
            return Err(());
        }
        let d = (p - self.origin) / self.eps;
        let key = [
            d.x.round().clamp(-1.0e6, 1.0e6) as i32,
            d.y.round().clamp(-1.0e6, 1.0e6) as i32,
            d.z.round().clamp(-1.0e6, 1.0e6) as i32,
        ];
        if let Some(&id) = self.welded.get(&key) {
            return Ok(id);
        }
        let id = self.parent.len() as u32;
        self.parent.push(id);
        self.rank.push(0);
        self.welded.insert(key, id);
        Ok(id)
    }

    fn find(&mut self, x: u32) -> u32 {
        let mut root = x;
        while self.parent[root as usize] != root {
            root = self.parent[root as usize];
        }
        let mut cur = x;
        while self.parent[cur as usize] != root {
            let next = self.parent[cur as usize];
            self.parent[cur as usize] = root;
            cur = next;
        }
        root
    }

    fn union(&mut self, a: u32, b: u32) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        let (lo, hi) = if self.rank[ra as usize] < self.rank[rb as usize] {
            (ra, rb)
        } else {
            (rb, ra)
        };
        self.parent[lo as usize] = hi;
        if self.rank[lo as usize] == self.rank[hi as usize] {
            self.rank[hi as usize] += 1;
        }
    }
}

fn record_topology_triangle(
    builder: &mut ShellTopologyBuilder,
    edge_map: &mut std::collections::HashMap<u64, (u32, i32)>,
    positions: [[f32; 3]; 3],
) -> u32 {
    let (Ok(a), Ok(b), Ok(c)) = (
        builder.weld(positions[0]),
        builder.weld(positions[1]),
        builder.weld(positions[2]),
    ) else {
        return u32::MAX;
    };
    if a == b || b == c || c == a {
        return u32::MAX;
    }
    for (u, v) in [(a, b), (b, c), (c, a)] {
        builder.union(u, v);
        let (key, forward) = if u < v {
            (((u as u64) << 32) | v as u64, 1i32)
        } else {
            (((v as u64) << 32) | u as u64, -1i32)
        };
        let entry = edge_map.entry(key).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += forward;
    }
    a
}

/// Classify each triangle of a capping group as belonging to a closed manifold
/// shell (OCCT closed-shell filter: open shells / non-closed surfaces never
/// receive section caps). Each undirected edge of a closed component must be
/// shared by exactly two triangles with opposite orientation.
fn analyze_group_closed_shells(
    group: &CapGroupBuild,
    draw_calls: &[&crate::render_action::DrawCall],
) -> GroupClosedTopology {
    let mut masks: Vec<Vec<u8>> = group
        .draws
        .iter()
        .map(|&i| vec![0u8; draw_triangle_count(draw_calls[i])])
        .collect();
    let total_tris: usize = masks.iter().map(Vec::len).sum();
    if total_tris == 0 {
        return GroupClosedTopology { masks };
    }
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for &i in &group.draws {
        for v in draw_calls[i].vertices.iter() {
            let p = Vec3::from(v.position);
            if p.is_finite() {
                bmin = bmin.min(p);
                bmax = bmax.max(p);
            }
        }
    }
    if !bmin.is_finite() || !bmax.is_finite() {
        return GroupClosedTopology { masks };
    }
    let extent = (bmax - bmin).max_element();
    let eps = (extent * 1.0e-6).max(1.0e-12);
    let mut builder = ShellTopologyBuilder::new(bmin, eps);
    let mut tri_rep = vec![u32::MAX; total_tris];
    let mut draw_offsets = Vec::with_capacity(group.draws.len());
    let mut edge_map: std::collections::HashMap<u64, (u32, i32)> =
        std::collections::HashMap::with_capacity(total_tris * 3);
    let mut cursor = 0usize;
    for (j, &i) in group.draws.iter().enumerate() {
        draw_offsets.push(cursor);
        let dc = draw_calls[i];
        let verts = &dc.vertices;
        let expected = masks[j].len();
        if let Some(indices) = dc.indices.as_deref() {
            let (start, end) = match dc.index_draw_range() {
                Some((first, count)) => {
                    let s = (first as usize).min(indices.len());
                    (s, s.saturating_add(count as usize).min(indices.len()))
                }
                None => (0, indices.len()),
            };
            let tris = &indices[start..end];
            for (t, tri) in tris.chunks_exact(3).take(expected).enumerate() {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if i0 >= verts.len() || i1 >= verts.len() || i2 >= verts.len() {
                    continue;
                }
                tri_rep[cursor + t] = record_topology_triangle(
                    &mut builder,
                    &mut edge_map,
                    [
                        verts[i0].position,
                        verts[i1].position,
                        verts[i2].position,
                    ],
                );
            }
        } else {
            for (t, tri) in verts.chunks_exact(3).take(expected).enumerate() {
                tri_rep[cursor + t] = record_topology_triangle(
                    &mut builder,
                    &mut edge_map,
                    [tri[0].position, tri[1].position, tri[2].position],
                );
            }
        }
        cursor += expected;
    }
    let mut bad = vec![false; builder.parent.len()];
    for (&key, &(count, balance)) in &edge_map {
        if count != 2 || balance != 0 {
            let u = (key >> 32) as u32;
            let root = builder.find(u);
            bad[root as usize] = true;
        }
    }
    for j in 0..group.draws.len() {
        let off = draw_offsets[j];
        let count = masks[j].len();
        for t in 0..count {
            let rep = tri_rep[off + t];
            if rep == u32::MAX {
                continue;
            }
            let root = builder.find(rep);
            if !bad[root as usize] {
                masks[j][t] = 1;
            }
        }
    }
    GroupClosedTopology { masks }
}

enum CapScissor {
    Full,
    Rect(u32, u32, u32, u32),
    Empty,
}

/// Project a draw group's world AABB to a tightly scissored viewport rectangle
/// so every per-part cap pass only rasterizes the part's screen footprint.
fn cap_group_scissor(
    scene_vp: Mat4,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    vp: crate::viewport::ViewportRect,
) -> CapScissor {
    let valid = bounds_min
        .iter()
        .chain(bounds_max.iter())
        .all(|v| v.is_finite())
        && bounds_min[0] <= bounds_max[0]
        && bounds_min[1] <= bounds_max[1]
        && bounds_min[2] <= bounds_max[2];
    if !valid {
        return CapScissor::Full;
    }
    let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
    for corner in 0..8 {
        let x = if corner & 1 == 0 { bounds_min[0] } else { bounds_max[0] };
        let y = if corner & 2 == 0 { bounds_min[1] } else { bounds_max[1] };
        let z = if corner & 4 == 0 { bounds_min[2] } else { bounds_max[2] };
        let clip = scene_vp * glam::Vec4::new(x, y, z, 1.0);
        if !clip.w.is_finite() || clip.w <= 1.0e-6 {
            return CapScissor::Full;
        }
        let nx = clip.x / clip.w;
        let ny = clip.y / clip.w;
        if !nx.is_finite() || !ny.is_finite() {
            return CapScissor::Full;
        }
        min_x = min_x.min(nx);
        max_x = max_x.max(nx);
        min_y = min_y.min(ny);
        max_y = max_y.max(ny);
    }
    if max_x < -1.0 || min_x > 1.0 || max_y < -1.0 || min_y > 1.0 {
        return CapScissor::Empty;
    }
    let vp_x = vp.x as f32;
    let vp_y = vp.y as f32;
    let vp_w = vp.width.max(1) as f32;
    let vp_h = vp.height.max(1) as f32;
    let px0 = vp_x + (min_x.clamp(-1.0, 1.0) * 0.5 + 0.5) * vp_w;
    let px1 = vp_x + (max_x.clamp(-1.0, 1.0) * 0.5 + 0.5) * vp_w;
    let py0 = vp_y + (0.5 - max_y.clamp(-1.0, 1.0) * 0.5) * vp_h;
    let py1 = vp_y + (0.5 - min_y.clamp(-1.0, 1.0) * 0.5) * vp_h;
    let x0 = ((px0.floor() as i64) - 2).max(vp.x as i64);
    let y0 = ((py0.floor() as i64) - 2).max(vp.y as i64);
    let x1 = ((px1.ceil() as i64) + 2).min((vp.x + vp.width) as i64);
    let y1 = ((py1.ceil() as i64) + 2).min((vp.y + vp.height) as i64);
    if x1 <= x0 || y1 <= y0 {
        return CapScissor::Empty;
    }
    CapScissor::Rect(
        x0 as u32,
        y0 as u32,
        (x1 - x0) as u32,
        (y1 - y0) as u32,
    )
}

/// Build planar fan triangles (origin, a, b) from one group's cut segments.
/// With the stencil `Invert` parity rule, points inside solid wall material
/// end odd and nested void shells flip parity back to even (cavity stays open).
fn build_cap_stencil_vertices(plane: [f32; 4], segs: &[[f32; 3]]) -> Vec<[f32; 3]> {
    if segs.len() < 2 {
        return Vec::new();
    }
    let n_raw = Vec3::new(plane[0], plane[1], plane[2]);
    let len = n_raw.length();
    if len < 1e-12 {
        return Vec::new();
    }
    let n = n_raw / len;
    let plane_w = plane[3] / len;
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for p in segs {
        let v = Vec3::from(*p);
        bmin = bmin.min(v);
        bmax = bmax.max(v);
    }
    let center = (bmin + bmax) * 0.5;
    let origin = center - n * (n.dot(center) + plane_w);
    let o = origin.to_array();
    let mut out = Vec::with_capacity((segs.len() / 2) * 3);
    for pair in segs.chunks_exact(2) {
        out.push(o);
        out.push(pair[0]);
        out.push(pair[1]);
    }
    out
}
impl Renderer {
    /// Recompute cut-contour line geometry and planar cap stencil fans for
    /// changed planes and cache GPU buffers.
    fn update_section_contours(
        &mut self,
        cap_specs: &[([f32; 4], rc3d_scene::SectionCapStyle)],
        entries: &[(usize, crate::gpu_resource::MeshId)],
        draw_calls: &[&crate::render_action::DrawCall],
    ) {
        let mut old = std::mem::take(&mut self.section_contour_cache.entries);
        let mut fresh = Vec::with_capacity(cap_specs.len());
        let max_size = self.device.limits().max_buffer_size;
        let build_groups = collect_cap_groups(entries, draw_calls);
        let group_keys: Vec<u64> = build_groups
            .iter()
            .map(|group| group_topology_signature(group, draw_calls))
            .collect();
        {
            let active: std::collections::HashSet<u64> = group_keys.iter().copied().collect();
            self.section_contour_cache
                .topologies
                .retain(|key, _| active.contains(key));
        }
        for (gi, group) in build_groups.iter().enumerate() {
            let key = group_keys[gi];
            if !self.section_contour_cache.topologies.contains_key(&key) {
                let topology = analyze_group_closed_shells(group, draw_calls);
                self.section_contour_cache.topologies.insert(key, topology);
            }
        }
        let contours_enabled = self.section_contours_enabled;
        for (idx, &(plane, _)) in cap_specs.iter().enumerate() {
            let plane_bits = plane.map(f32::to_bits);
            let signature = contour_signature(plane, entries, draw_calls, contours_enabled);
            if let Some(old_entry) = old.get_mut(idx) {
                if old_entry.plane == plane_bits && old_entry.signature == signature {
                    fresh.push(SectionContourEntry {
                        plane: plane_bits,
                        signature,
                        vertex_count: old_entry.vertex_count,
                        buffer: old_entry.buffer.take(),
                        fan_buffer: old_entry.fan_buffer.take(),
                        groups: std::mem::take(&mut old_entry.groups),
                    });
                    continue;
                }
            }
            let n = Vec3::new(plane[0], plane[1], plane[2]);
            let mut raw: Vec<[f32; 3]> = Vec::new();
            let mut fan_all: Vec<[f32; 3]> = Vec::new();
            let mut cap_groups: Vec<SectionCapGroup> = Vec::new();
            if n.length_squared() >= 1e-24 && !build_groups.is_empty() {
                for (gi, group) in build_groups.iter().enumerate() {
                    let topology = self.section_contour_cache.topologies.get(&group_keys[gi]);
                    let mut segs: Vec<[f32; 3]> = Vec::new();
                    let mut closed_segs: Vec<[f32; 3]> = Vec::new();
                    for (j, &i) in group.draws.iter().enumerate() {
                        let mask = topology
                            .and_then(|t| t.masks.get(j))
                            .map(Vec::as_slice);
                        let (mut part, mut part_closed) =
                            contour_segments_for_entry(n, plane[3], draw_calls[i], mask);
                        segs.append(&mut part);
                        closed_segs.append(&mut part_closed);
                    }
                    if segs.is_empty() {
                        continue;
                    }
                    raw.extend_from_slice(&segs);
                    // OCCT closed-shell filter: only triangles belonging to closed
                    // manifold shells contribute to the capping fan.
                    if closed_segs.is_empty() {
                        continue;
                    }
                    let fan = build_cap_stencil_vertices(plane, &closed_segs);
                    if fan.is_empty() {
                        continue;
                    }
                    let fan_start = fan_all.len() as u32;
                    let fan_count = fan.len() as u32;
                    fan_all.extend_from_slice(&fan);
                    cap_groups.push(SectionCapGroup {
                        color: group.color,
                        fan_start,
                        fan_count,
                        bounds_min: group.bounds_min.to_array(),
                        bounds_max: group.bounds_max.to_array(),
                    });
                }
            }
            let fan_byte_len = (fan_all.len() * std::mem::size_of::<[f32; 3]>()) as u64;
            let fan_buffer = if !fan_all.is_empty() && fan_byte_len <= max_size {
                Some(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Section cap group fan VB"),
                    contents: bytemuck::cast_slice(&fan_all),
                    usage: wgpu::BufferUsages::VERTEX,
                }))
            } else {
                cap_groups.clear();
                None
            };
            let (buffer, vertex_count) = if self.section_contours_enabled && !raw.is_empty() {
                let segments = dedup_segments(raw);
                let expanded =
                    crate::gpu_resource::GpuResourceManager::expand_edge_vertices(&segments);
                let byte_len = (expanded.len()
                    * std::mem::size_of::<crate::vertex::LineVertexExpanded>())
                    as u64;
                if !expanded.is_empty() && byte_len <= max_size {
                    let vb = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("Section contour expanded VB"),
                        contents: bytemuck::cast_slice(&expanded),
                        usage: wgpu::BufferUsages::VERTEX,
                    });
                    (Some(vb), expanded.len() as u32)
                } else {
                    (None, 0)
                }
            } else {
                (None, 0)
            };
            fresh.push(SectionContourEntry {
                plane: plane_bits,
                signature,
                vertex_count,
                buffer,
                fan_buffer,
                groups: cap_groups,
            });
        }
        self.section_contour_cache.entries = fresh;
    }

    /// Render section caps from scene context (called from render_passes).
    pub fn render_section_caps_from_ctx(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        shade_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        draw_calls: &[&crate::render_action::DrawCall],
        solid_order: &[usize],
        mesh_handles: &[Option<crate::gpu_resource::MeshId>],
        scene_pl: &DepthModePipelines,
        scene_vp: Mat4,
        inv_vp: Mat4,
    ) {
        let cap_specs: Vec<([f32; 4], rc3d_scene::SectionCapStyle)> = self
            .frame
            .section_cap_tints
            .iter()
            .zip(self.frame.clip_planes.iter())
            .filter_map(|(t, p)| t.map(|c| (*p, c)))
            .collect();
        if cap_specs.is_empty() {
            return;
        }
        let entries: Vec<(usize, crate::gpu_resource::MeshId)> = solid_order
            .iter()
            .filter_map(|&i| {
                if !draw_calls[i].appearance().wants_filled() {
                    return None;
                }
                mesh_handles[i].map(|m| (i, m))
            })
            .collect();
        if entries.is_empty() {
            return;
        }
        self.update_section_contours(&cap_specs, &entries, draw_calls);
        self.render_section_caps(
            encoder,
            shade_view,
            depth_view,
            scene_pl,
            &cap_specs,
            &entries,
            draw_calls,
            scene_vp,
            inv_vp,
        );
    }

    /// Render true planar section caps: each capping group (solid) draws its
    /// planar contour fan with stencil parity inversion, then a scissored
    /// fullscreen triangle fills only pixels with odd parity, computing
    /// per-pixel depth and procedural hatch from the ray/plane intersection.
    /// Cut-contour lines follow the plane/surface intersection curves.
    #[allow(clippy::too_many_arguments)]
    pub fn render_section_caps(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        shade_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        scene_pl: &DepthModePipelines,
        cap_specs: &[([f32; 4], rc3d_scene::SectionCapStyle)],
        entries: &[(usize, crate::gpu_resource::MeshId)],
        _draw_calls: &[&crate::render_action::DrawCall],
        scene_vp: Mat4,
        inv_vp: Mat4,
    ) {
        if cap_specs.is_empty() || entries.is_empty() {
            return;
        }
        let cached: Vec<(
            Option<(wgpu::Buffer, u32)>,
            Option<wgpu::Buffer>,
            Vec<SectionCapGroup>,
        )> = (0..cap_specs.len())
            .map(|idx| {
                self.section_contour_cache
                    .entries
                    .get(idx)
                    .map(|entry| {
                        (
                            entry
                                .buffer
                                .clone()
                                .map(|buffer| (buffer, entry.vertex_count)),
                            entry.fan_buffer.clone(),
                            entry.groups.clone(),
                        )
                    })
                    .unwrap_or((None, None, Vec::new()))
            })
            .collect();
        let viewport = self.current_pass_viewport();
        let viewport_w = viewport.width.max(1) as f32;
        let viewport_h = viewport.height.max(1) as f32;
        let contour_color = self.section_contour_color;
        let contour_half_width_px = (self.section_contour_width * 0.8).max(0.4);
        let contour_aa_px = 0.6;
        let use_object_material = self.section_cap_use_object_material;
        let depth_bias_sign = if self.frame.scene_depth_reversed_z {
            -1.0
        } else {
            1.0
        };
        let cap_depth_bias = SECTION_CAP_DEPTH_BIAS * depth_bias_sign;
        let flat_uniforms = crate::vertex::FlatUniforms {
            mvp: scene_vp.to_cols_array_2d(),
            color: [0.0; 4],
            model: Mat4::IDENTITY.to_cols_array_2d(),
            clip_count: [0.0; 4],
            ..Default::default()
        };
        for (idx, &(plane, style)) in cap_specs.iter().enumerate() {
            let Some((contour_buffer, fan_buffer, groups)) = cached.get(idx) else {
                continue;
            };
            if let Some(fan_buffer) = fan_buffer.as_ref() {
                let flat_offset = self.gpu.flat_pool.push_flat(&flat_uniforms);
                for group in groups {
                    let scissor = cap_group_scissor(
                        scene_vp,
                        group.bounds_min,
                        group.bounds_max,
                        viewport,
                    );
                    if matches!(scissor, CapScissor::Empty) {
                        continue;
                    }
                    let (fill_color, hatch_color) = if use_object_material {
                        let c = group.color;
                        (
                            c,
                            [c[0] * 0.10, c[1] * 0.10, c[2] * 0.10, 1.0],
                        )
                    } else {
                        (style.color, style.hatch_color)
                    };
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("Section cap part (stencil parity)"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: shade_view,
                            resolve_target: None,
                            depth_slice: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: depth_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(0),
                                store: wgpu::StoreOp::Store,
                            }),
                        }),
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    self.apply_scene_viewport(&mut pass);
                    if let CapScissor::Rect(x, y, w, h) = scissor {
                        pass.set_scissor_rect(x, y, w, h);
                    }
                    if let Some(offset) = flat_offset {
                        pass.set_pipeline(&scene_pl.section_cap_contour);
                        pass.set_bind_group(0, self.gpu.flat_pool.bind_group(), &[offset]);
                        pass.set_vertex_buffer(0, fan_buffer.slice(..));
                        pass.draw(group.fan_start..group.fan_start + group.fan_count, 0..1);
                    }
                    pass.set_pipeline(&scene_pl.section_cap_fill);
                    let cap_uniforms = crate::vertex::SectionCapUniforms {
                        clip_to_world: inv_vp.to_cols_array_2d(),
                        color: fill_color,
                        plane,
                        params: [cap_depth_bias, 0.0, 0.0, 0.0],
                        hatch_color,
                        hatch_params: style.hatch_params_gpu(),
                        hatch_extra: style.hatch_extra_gpu(),
                    };
                    if let Some(offset) = self.gpu.section_cap_pool.push_section_cap(&cap_uniforms) {
                        pass.set_bind_group(0, self.gpu.section_cap_pool.bind_group(), &[offset]);
                        pass.draw(0..3, 0..1);
                    }
                }
            }
            if let Some((buffer, vertex_count)) = contour_buffer.as_ref() {
                if *vertex_count > 0 {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("Section cut contour lines"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: shade_view,
                            resolve_target: None,
                            depth_slice: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: depth_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            }),
                        }),
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    self.apply_scene_viewport(&mut pass);
                    let line_uniforms = LineUniforms {
                        mvp: scene_vp.to_cols_array_2d(),
                        color: contour_color,
                        line_params: [
                            contour_half_width_px,
                            contour_aa_px,
                            viewport_w,
                            viewport_h,
                        ],
                        model: Mat4::IDENTITY.to_cols_array_2d(),
                        clip_planes: [[0.0; 4]; 6],
                        clip_count: [0.0, 0.0, 0.0, 0.0],
                    };
                    if let Some(offset) = self.gpu.section_line_pool.push_line(&line_uniforms) {
                        pass.set_pipeline(&scene_pl.edge_overlay_aa);
                        pass.set_bind_group(0, self.gpu.section_line_pool.bind_group(), &[offset]);
                        pass.set_vertex_buffer(0, buffer.slice(..));
                        pass.draw(0..*vertex_count, 0..1);
                    }
                }
            }
        }
    }
}

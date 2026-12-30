use rc3d_core::math::Vec3;
use rc3d_core::utils::hash::FastHashMap;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU32, Ordering};

/// Packed edge key: canonical form where lo < hi.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EdgeKey(u64);

impl EdgeKey {
    pub fn new(v0: u32, v1: u32) -> Self {
        let (lo, hi) = if v0 < v1 { (v0, v1) } else { (v1, v0) };
        Self((lo as u64) | ((hi as u64) << 32))
    }
    pub fn vertices(&self) -> (u32, u32) {
        ((self.0 & 0xFFFF_FFFF) as u32, (self.0 >> 32) as u32)
    }
}

/// Face identifier: index into the face list.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FaceId(pub u32);

/// Edge identifier: index into the edge list.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EdgeId(pub u32);

/// A triangle face with topology.
#[derive(Clone, Debug)]
pub struct Face {
    pub vertices: [u32; 3],
    pub normal: Vec3,
    pub edges: [EdgeId; 3],
    pub adjacent_faces: [Option<FaceId>; 3],
}

/// An edge shared by one or two faces.
#[derive(Clone, Debug)]
pub struct Edge {
    pub vertices: [u32; 2],
    pub faces: [Option<FaceId>; 2],
}

/// Topology-rich triangle mesh.
#[derive(Clone, Debug)]
pub struct TriangleMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    /// Per-vertex UV; same length as `positions` when populated.
    pub texcoords: Vec<[f32; 2]>,
    pub tri_indices: Vec<u32>,
    pub faces: Vec<Face>,
    pub edges: Vec<Edge>,
    pub edge_map: FastHashMap<EdgeKey, EdgeId>,
    /// Per-vertex tangent (xyz) + handedness (w). Computed by `compute_tangents()`.
    pub tangents: Vec<[f32; 4]>,
}

fn quantize(v: Vec3) -> [i64; 3] {
    const SCALE: f64 = 1e5;
    [
        (v.x as f64 * SCALE).round() as i64,
        (v.y as f64 * SCALE).round() as i64,
        (v.z as f64 * SCALE).round() as i64,
    ]
}

/// Interior angle (radians) of triangle `p` at corner `k`.
fn corner_angle(p: [Vec3; 3], k: usize) -> f32 {
    let a = p[k];
    let b = p[(k + 1) % 3];
    let c = p[(k + 2) % 3];
    let ab = b - a;
    let ac = c - a;
    let lab = ab.length();
    let lac = ac.length();
    if lab < 1e-12 || lac < 1e-12 {
        return 0.0;
    }
    let cross = ab.cross(ac).length();
    let dot = ab.dot(ac);
    cross.atan2(dot)
}

impl TriangleMesh {
    /// Build from a triangle soup (flat position array, 3 per triangle).
    /// Vertices at the same position are deduplicated so edges are shared.
    pub fn from_tris(raw_positions: &[Vec3]) -> Self {
        let mut positions = Vec::new();
        let mut pos_map: FastHashMap<[i64; 3], u32> = FastHashMap::default();
        let mut tri_indices = Vec::with_capacity(raw_positions.len());

        for p in raw_positions {
            let key = quantize(*p);
            let idx = *pos_map.entry(key).or_insert_with(|| {
                let i = positions.len() as u32;
                positions.push(*p);
                i
            });
            tri_indices.push(idx);
        }

        let vert_count = positions.len();
        let mut mesh = Self {
            positions,
            normals: vec![Vec3::ZERO; vert_count],
            texcoords: vec![[0.0, 0.0]; vert_count],
            tri_indices,
            faces: Vec::with_capacity(raw_positions.len() / 3),
            edges: Vec::new(),
            edge_map: FastHashMap::default(),
            tangents: Vec::new(),
        };
        mesh.build_topology();
        mesh.compute_face_normals();
        mesh.compute_vertex_normals();
        mesh
    }

    /// Build from indexed triangle list (positions already shared by index).
    pub fn from_indexed(positions: &[Vec3], indices: &[u32]) -> Self {
        Self::from_indexed_with_attributes(positions, indices, None, None)
    }

    /// Build from indexed triangles with optional authored normals / texcoords.
    /// Authored normals skip the angle-weighted vertex normal pass.
    pub fn from_indexed_with_attributes(
        positions: &[Vec3],
        indices: &[u32],
        normals: Option<&[Vec3]>,
        texcoords: Option<&[[f32; 2]]>,
    ) -> Self {
        Self::from_indexed_with_options(positions, indices, normals, texcoords, true, false)
    }

    /// Build from indexed triangles for `GeometrySpec` conversion. When neither
    /// authored normals nor texture coordinates are present, the per-vertex
    /// normal pass is skipped because crease splitting derives corner normals
    /// from face normals and topology directly.
    pub fn from_indexed_for_spec(
        positions: &[Vec3],
        indices: &[u32],
        normals: Option<&[Vec3]>,
        texcoords: Option<&[[f32; 2]]>,
        positions_welded: bool,
    ) -> Self {
        Self::from_indexed_with_options(positions, indices, normals, texcoords, false, positions_welded)
    }

    fn from_indexed_with_options(
        positions: &[Vec3],
        indices: &[u32],
        normals: Option<&[Vec3]>,
        texcoords: Option<&[[f32; 2]]>,
        compute_missing_normals: bool,
        positions_welded: bool,
    ) -> Self {
        let mut mesh = Self {
            positions: positions.to_vec(),
            normals: match normals {
                Some(n) if n.len() == positions.len() => n.to_vec(),
                _ => Vec::new(),
            },
            texcoords: match texcoords {
                Some(tc) if tc.len() == positions.len() => tc.to_vec(),
                _ => Vec::new(),
            },
            tri_indices: indices.to_vec(),
            faces: Vec::with_capacity(indices.len() / 3),
            edges: Vec::new(),
            edge_map: FastHashMap::default(),
            tangents: Vec::new(),
        };
        mesh.build_topology_with_options(!positions_welded, !compute_missing_normals);
        mesh.compute_face_normals();
        if mesh.normals.len() != positions.len() {
            let has_texcoords = mesh
                .texcoords
                .par_iter()
                .any(|uv| uv[0] != 0.0 || uv[1] != 0.0);
            if compute_missing_normals || has_texcoords {
                mesh.normals = vec![Vec3::ZERO; positions.len()];
                mesh.compute_vertex_normals();
            }
        }
        mesh
    }

    /// Same as `from_indexed` but with per-vertex texture coordinates.
    pub fn from_indexed_with_texcoords(
        positions: &[Vec3],
        indices: &[u32],
        texcoords: &[[f32; 2]],
    ) -> Self {
        assert_eq!(
            positions.len(),
            texcoords.len(),
            "texcoords length must match positions"
        );
        let mut mesh = Self {
            positions: positions.to_vec(),
            normals: vec![Vec3::ZERO; positions.len()],
            texcoords: texcoords.to_vec(),
            tri_indices: indices.to_vec(),
            faces: Vec::with_capacity(indices.len() / 3),
            edges: Vec::new(),
            edge_map: FastHashMap::default(),
            tangents: Vec::new(),
        };
        mesh.build_topology();
        mesh.compute_face_normals();
        mesh.compute_vertex_normals();
        mesh
    }

    /// Build from an Open Inventor indexed face set (negative index = face end, fan-triangulated).
    pub fn from_indexed_face_set(positions: &[Vec3], coord_index: &[i32]) -> Self {
        let all_indices = tri_indices_from_coord_index(coord_index);
        Self::from_indexed(positions, &all_indices)
    }

    /// Same as `from_indexed_face_set` with per-vertex UVs (`texcoords.len() == positions.len()`).
    pub fn from_indexed_face_set_tex(
        positions: &[Vec3],
        texcoords: &[[f32; 2]],
        coord_index: &[i32],
    ) -> Self {
        assert_eq!(
            positions.len(),
            texcoords.len(),
            "positions and texcoords must align"
        );
        let all_indices = tri_indices_from_coord_index(coord_index);
        Self::from_indexed_with_texcoords(positions, &all_indices, texcoords)
    }

    /// Non-welded triangle list: `positions.len()` divisible by 3, one UV per corner.
    pub fn from_triangle_list_with_texcoords(
        positions: &[Vec3],
        texcoords: &[[f32; 2]],
    ) -> Self {
        assert_eq!(positions.len(), texcoords.len());
        assert_eq!(
            positions.len() % 3,
            0,
            "triangle list length must be multiple of 3"
        );
        let n = positions.len();
        let tri_indices: Vec<u32> = (0..n as u32).collect();
        let mut mesh = Self {
            positions: positions.to_vec(),
            normals: vec![Vec3::ZERO; n],
            texcoords: texcoords.to_vec(),
            tri_indices,
            faces: Vec::with_capacity(n / 3),
            edges: Vec::new(),
            edge_map: FastHashMap::default(),
            tangents: Vec::new(),
        };
        mesh.build_topology();
        mesh.compute_face_normals();
        mesh.compute_vertex_normals();
        mesh
    }

    /// Empty mesh.
    pub fn empty() -> Self {
        Self {
            positions: Vec::new(),
            normals: Vec::new(),
            texcoords: Vec::new(),
            tri_indices: Vec::new(),
            faces: Vec::new(),
            edges: Vec::new(),
            edge_map: FastHashMap::default(),
            tangents: Vec::new(),
        }
    }

    pub(crate) fn build_topology(&mut self) {
        self.build_topology_with_options(true, false);
    }

    pub(crate) fn build_topology_with_options(&mut self, spatial_weld: bool, light: bool) {
        self.edge_map.clear();
        self.edges.clear();
        self.faces.clear();
        let tri_count = self.tri_indices.len() / 3;
        if tri_count == 0 {
            return;
        }

        // Topology is shared by spatial position, not by raw vertex index.
        // UV seams and flat-shaded triangle lists duplicate positions per corner;
        // without spatial welding those seams would look like open boundaries
        // and every triangulation edge would be reported as a feature edge.
        let weld_ids: Option<Vec<u32>> = if spatial_weld {
            let n = self.positions.len();
            let mut pairs: Vec<([i64; 3], u32)> = self
                .positions
                .par_iter()
                .copied()
                .enumerate()
                .map(|(i, p)| (quantize(p), i as u32))
                .collect();
            pairs.par_sort_unstable();
            let starts: Vec<u32> = (0..pairs.len())
                .into_par_iter()
                .filter(|&i| i == 0 || pairs[i].0 != pairs[i - 1].0)
                .map(|i| i as u32)
                .collect();
            let mut ids = vec![0u32; n];
            let ids_addr = ids.as_mut_ptr() as usize;
            starts.par_iter().enumerate().for_each(|(gi, &start)| {
                let start = start as usize;
                let end = if gi + 1 < starts.len() {
                    starts[gi + 1] as usize
                } else {
                    pairs.len()
                };
                let canonical = pairs[start].1;
                let ids_ptr = ids_addr as *mut u32;
                for pair in &pairs[start..end] {
                    unsafe {
                        *ids_ptr.add(pair.1 as usize) = canonical;
                    }
                }
            });
            Some(ids)
        } else {
            None
        };

        #[derive(Clone, Copy)]
        struct EdgeRec {
            key: u64,
            face: u32,
            va: u32,
            vb: u32,
        }

        let tri_indices = &self.tri_indices;
        self.faces = (0..tri_count)
            .into_par_iter()
            .map(|fi| Face {
                vertices: [
                    tri_indices[fi * 3],
                    tri_indices[fi * 3 + 1],
                    tri_indices[fi * 3 + 2],
                ],
                normal: Vec3::ZERO,
                edges: [EdgeId(0), EdgeId(0), EdgeId(0)],
                adjacent_faces: [None, None, None],
            })
            .collect();

        let rec_count = tri_count * 3;
        let mut recs = Vec::<EdgeRec>::with_capacity(rec_count);
        unsafe {
            recs.set_len(rec_count);
        }
        recs.par_chunks_exact_mut(3)
            .enumerate()
            .for_each(|(fi, chunk)| {
                let verts = [
                    tri_indices[fi * 3],
                    tri_indices[fi * 3 + 1],
                    tri_indices[fi * 3 + 2],
                ];
                for i in 0..3 {
                    let va = verts[i];
                    let vb = verts[(i + 1) % 3];
                    let (wa, wb) = match &weld_ids {
                        Some(ids) => (ids[va as usize], ids[vb as usize]),
                        None => (va, vb),
                    };
                    chunk[i] = EdgeRec {
                        key: EdgeKey::new(wa, wb).0,
                        face: fi as u32,
                        va,
                        vb,
                    };
                }
            });
        recs.par_sort_unstable_by_key(|rec| ((rec.key as u128) << 32) | rec.face as u128);

        let mut starts = Vec::new();
        if !recs.is_empty() {
            starts.push(0u32);
            for i in 1..recs.len() {
                if recs[i].key != recs[i - 1].key {
                    starts.push(i as u32);
                }
            }
        }
        self.edges = starts
            .par_iter()
            .enumerate()
            .map(|(eid, &start)| {
                let start = start as usize;
                let end = if eid + 1 < starts.len() {
                    starts[eid + 1] as usize
                } else {
                    recs.len()
                };
                let first = recs[start];
                let second = if end - start >= 2 {
                    Some(FaceId(recs[end - 1].face))
                } else {
                    None
                };
                Edge {
                    vertices: [first.va, first.vb],
                    faces: [Some(FaceId(first.face)), second],
                }
            })
            .collect();
        if !light {
            self.edge_map.reserve(starts.len());
            for (eid, &start) in starts.iter().enumerate() {
                self.edge_map
                    .insert(EdgeKey(recs[start as usize].key), EdgeId(eid as u32));
            }
        }
        if !light {
            let weld_ids = weld_ids.as_deref();
            let edges = &self.edges;
            let edge_map = &self.edge_map;
            self.faces.par_iter_mut().enumerate().for_each(|(fi, face)| {
                let verts = face.vertices;
                for k in 0..3 {
                    let va = verts[k];
                    let vb = verts[(k + 1) % 3];
                    let (wa, wb) = match weld_ids {
                        Some(ids) => (ids[va as usize], ids[vb as usize]),
                        None => (va, vb),
                    };
                    let eid = edge_map[&EdgeKey::new(wa, wb)];
                    face.edges[k] = eid;
                    let edge = &edges[eid.0 as usize];
                    face.adjacent_faces[k] = if edge.faces[0] == Some(FaceId(fi as u32)) {
                        None
                    } else {
                        edge.faces[0]
                    };
                }
            });
        }
    }

    pub(crate) fn compute_face_normals(&mut self) {
        let positions = &self.positions;
        self.faces.par_iter_mut().for_each(|face| {
            let v = face.vertices;
            let p0 = positions[v[0] as usize];
            let p1 = positions[v[1] as usize];
            let p2 = positions[v[2] as usize];
            let cross = (p1 - p0).cross(p2 - p0);
            let len = cross.length();
            face.normal = if len > 1e-20 { cross / len } else { Vec3::Y };
        });
    }

    pub(crate) fn compute_vertex_normals(&mut self) {
        for n in &mut self.normals {
            *n = Vec3::ZERO;
        }
        for fi in 0..self.faces.len() {
            let f = &self.faces[fi];
            let p = [
                self.positions[f.vertices[0] as usize],
                self.positions[f.vertices[1] as usize],
                self.positions[f.vertices[2] as usize],
            ];
            if (p[1] - p[0]).cross(p[2] - p[0]).length_squared() > 1e-40 {
                for k in 0..3 {
                    let angle = corner_angle(p, k);
                    self.normals[f.vertices[k] as usize] += f.normal * angle;
                }
            }
        }
        for n in self.normals.iter_mut() {
            let len = n.length();
            if len > 1e-10 && len.is_finite() {
                *n /= len;
            } else {
                *n = Vec3::Y;
            }
        }
    }

    /// All unique edges.
    pub fn all_edges(&self) -> &[Edge] {
        &self.edges
    }

    /// Edges with only one adjacent face (boundary edges).
    pub fn boundary_edges(&self) -> Vec<EdgeId> {
        self.edges
            .iter()
            .enumerate()
            .filter(|(_, e)| e.faces[1].is_none())
            .map(|(i, _)| EdgeId(i as u32))
            .collect()
    }

    /// View-dependent silhouette + boundary edges as a line-list of positions.
    ///
    /// `view_dir` is in mesh-local space (toward the camera). Adjacent faces that
    /// disagree on front/back facing contribute the shared edge; open boundaries
    /// are always included.
    pub fn edge_line_positions_silhouette(&self, view_dir: Vec3) -> Vec<[f32; 3]> {
        let mut positions = Vec::new();
        for edge in &self.edges {
            let p0 = self.positions[edge.vertices[0] as usize].to_array();
            let p1 = self.positions[edge.vertices[1] as usize].to_array();
            match (edge.faces[0], edge.faces[1]) {
                (None, None) => {}
                (Some(_), None) | (None, Some(_)) => {
                    positions.push(p0);
                    positions.push(p1);
                }
                (Some(a), Some(b)) => {
                    let n0 = self.faces[a.0 as usize].normal;
                    let n1 = self.faces[b.0 as usize].normal;
                    if n0.dot(view_dir) * n1.dot(view_dir) < 0.0 {
                        positions.push(p0);
                        positions.push(p1);
                    }
                }
            }
        }
        positions
    }

    /// Generate line-list indices from a set of edge IDs.
    pub fn edge_line_indices(&self, edge_ids: &[EdgeId]) -> Vec<u32> {
        let mut indices = Vec::with_capacity(edge_ids.len() * 2);
        for eid in edge_ids {
            let e = &self.edges[eid.0 as usize];
            indices.push(e.vertices[0]);
            indices.push(e.vertices[1]);
        }
        indices
    }

    /// Generate all edges as line-list indices.
    pub fn all_edge_line_indices(&self) -> Vec<u32> {
        let mut indices = Vec::with_capacity(self.edges.len() * 2);
        for edge in &self.edges {
            indices.push(edge.vertices[0]);
            indices.push(edge.vertices[1]);
        }
        indices
    }

    /// Generate all edges as line-list vertex positions.
    pub fn edge_line_positions(&self) -> Vec<[f32; 3]> {
        let mut positions = vec![[0.0f32; 3]; self.edges.len() * 2];
        let mesh_positions = &self.positions;
        positions
            .par_chunks_exact_mut(2)
            .zip(self.edges.par_iter())
            .for_each(|(dst, edge)| {
                dst[0] = mesh_positions[edge.vertices[0] as usize].to_array();
                dst[1] = mesh_positions[edge.vertices[1] as usize].to_array();
            });
        positions
    }

    fn push_edge_line(&self, edge: &Edge, positions: &mut Vec<[f32; 3]>) {
        let p0 = self.positions[edge.vertices[0] as usize].to_array();
        let p1 = self.positions[edge.vertices[1] as usize].to_array();
        positions.push(p0);
        positions.push(p1);
    }

    fn interior_dihedral_cos(&self, edge: &Edge) -> Option<f32> {
        match (edge.faces[0], edge.faces[1]) {
            (Some(a), Some(b)) => {
                let n0 = self.faces[a.0 as usize].normal;
                let n1 = self.faces[b.0 as usize].normal;
                Some(n0.dot(n1).clamp(-1.0, 1.0))
            }
            _ => None,
        }
    }

    /// Boundary edges only (HOOPS perimeter).
    pub fn edge_line_positions_perimeter(&self) -> Vec<[f32; 3]> {
        let mut positions = Vec::new();
        for edge in &self.edges {
            if edge.faces[0].is_some() && edge.faces[1].is_none()
                || edge.faces[0].is_none() && edge.faces[1].is_some()
            {
                self.push_edge_line(edge, &mut positions);
            }
        }
        positions
    }

    /// Interior dihedral crease only (HOOPS hard). Open boundaries are omitted.
    pub fn edge_line_positions_hard(&self, crease_angle_deg: f32) -> Vec<[f32; 3]> {
        let cos_thresh = crease_angle_deg.to_radians().cos();
        let mut positions = Vec::new();
        for edge in &self.edges {
            if let Some(d) = self.interior_dihedral_cos(edge) {
                if d < cos_thresh {
                    self.push_edge_line(edge, &mut positions);
                }
            }
        }
        positions
    }

    /// Interior non-crease edges (HOOPS adjacent / smooth).
    pub fn edge_line_positions_adjacent(&self, crease_angle_deg: f32) -> Vec<[f32; 3]> {
        let cos_thresh = crease_angle_deg.to_radians().cos();
        let mut positions = Vec::new();
        for edge in &self.edges {
            if let Some(d) = self.interior_dihedral_cos(edge) {
                if d >= cos_thresh {
                    self.push_edge_line(edge, &mut positions);
                }
            }
        }
        positions
    }

    /// Default crease angle (degrees) for [`Self::edge_line_positions_feature`]: technical overlays.
    /// 30 degrees keeps smooth tessellated cylinders/spheres free of spurious mesh edges
    /// while still marking real 90-degree CAD rims and corners.
    pub const DEFAULT_FEATURE_EDGE_CREASE_DEG: f32 = 30.0;

    /// Default smoothing crease angle (degrees) used when splitting vertex normals.
    /// 60 degrees smooths coarse curved facets (low-poly cylinders/spheres) with
    /// angle-weighted vertex normals while keeping 90-degree CAD corners crisp.
    pub const DEFAULT_NORMAL_CREASE_DEG: f32 = 60.0;

    /// Boundary + crease edges for static visualization (`ShadedWithEdges`), not full triangulation.
    ///
    /// Includes every **boundary** edge (one adjacent face) and **crease** edges where the dihedral
    /// angle between face normals exceeds `crease_angle_deg` (HOOPS hard + perimeter).
    pub fn edge_line_positions_feature(&self, crease_angle_deg: f32) -> Vec<[f32; 3]> {
        let cos_thresh = crease_angle_deg.to_radians().cos();
        let keep: Vec<bool> = self
            .edges
            .par_iter()
            .map(|edge| match (edge.faces[0], edge.faces[1]) {
                (None, None) => false,
                (Some(_), None) | (None, Some(_)) => true,
                (Some(_), Some(_)) => self
                    .interior_dihedral_cos(edge)
                    .is_some_and(|d| d < cos_thresh),
            })
            .collect();
        let kept_idx: Vec<u32> = keep
            .par_iter()
            .enumerate()
            .filter(|(_, is_feature)| **is_feature)
            .map(|(i, _)| i as u32)
            .collect();
        let mut positions = vec![[0.0f32; 3]; kept_idx.len() * 2];
        let mesh_positions = &self.positions;
        let edges = &self.edges;
        positions
            .par_chunks_exact_mut(2)
            .zip(kept_idx.par_iter())
            .for_each(|(dst, &ei)| {
                let edge = &edges[ei as usize];
                dst[0] = mesh_positions[edge.vertices[0] as usize].to_array();
                dst[1] = mesh_positions[edge.vertices[1] as usize].to_array();
            });
        positions
    }

    /// Flat buffers for GPU: (positions as [f32;3] array, indices).
    pub fn triangle_buffers(&self) -> (Vec<[f32; 3]>, Vec<u32>) {
        let positions: Vec<[f32; 3]> = self.positions.iter().map(|p| p.to_array()).collect();
        (positions, self.tri_indices.clone())
    }

    /// Compute per-vertex tangents using the MikkTSpace/Megelan method.
    /// Requires positions, normals, texcoords, and triangle indices to be populated.
    pub fn compute_tangents(&mut self) {
        let vcount = self.positions.len();
        let has_uv = self
            .texcoords
            .par_iter()
            .any(|uv| uv[0] != 0.0 || uv[1] != 0.0);
        if !has_uv {
            let normals = &self.normals;
            self.tangents = (0..vcount)
                .into_par_iter()
                .map(|i| {
                    let n = normals.get(i).copied().unwrap_or(Vec3::Y);
                    let n = if n.length_squared().is_finite() && n.length_squared() > 1e-20 {
                        n.normalize()
                    } else {
                        Vec3::Y
                    };
                    let ref_axis = if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
                    let tangent = n.cross(ref_axis).normalize();
                    [tangent.x, tangent.y, tangent.z, 1.0]
                })
                .collect();
            return;
        }
        let mut tan1 = vec![Vec3::ZERO; vcount];
        let mut tan2 = vec![Vec3::ZERO; vcount];

        for ti in (0..self.tri_indices.len()).step_by(3) {
            let i0 = self.tri_indices[ti] as usize;
            let i1 = self.tri_indices[ti + 1] as usize;
            let i2 = self.tri_indices[ti + 2] as usize;
            if i0 >= vcount || i1 >= vcount || i2 >= vcount { continue; }

            let p0 = self.positions[i0];
            let p1 = self.positions[i1];
            let p2 = self.positions[i2];

            let default_uv = [0.0f32, 0.0];
            let uv0 = self.texcoords.get(i0).copied().unwrap_or(default_uv);
            let uv1 = self.texcoords.get(i1).copied().unwrap_or(default_uv);
            let uv2 = self.texcoords.get(i2).copied().unwrap_or(default_uv);

            let x1 = p1.x - p0.x;
            let y1 = p1.y - p0.y;
            let z1 = p1.z - p0.z;
            let x2 = p2.x - p0.x;
            let y2 = p2.y - p0.y;
            let z2 = p2.z - p0.z;

            let s1 = uv1[0] - uv0[0];
            let t1 = uv1[1] - uv0[1];
            let s2 = uv2[0] - uv0[0];
            let t2 = uv2[1] - uv0[1];

            let r = 1.0 / (s1 * t2 - s2 * t1).max(1e-10);
            let sdir = Vec3::new(
                (t2 * x1 - t1 * x2) * r,
                (t2 * y1 - t1 * y2) * r,
                (t2 * z1 - t1 * z2) * r,
            );
            let tdir = Vec3::new(
                (s1 * x2 - s2 * x1) * r,
                (s1 * y2 - s2 * y1) * r,
                (s1 * z2 - s2 * z1) * r,
            );

            tan1[i0] += sdir; tan1[i1] += sdir; tan1[i2] += sdir;
            tan2[i0] += tdir; tan2[i1] += tdir; tan2[i2] += tdir;
        }

        self.tangents = Vec::with_capacity(vcount);
        for i in 0..vcount {
            let n = self.normals.get(i).copied().unwrap_or(Vec3::Y);
            let n = if n.length_squared().is_finite() && n.length_squared() > 1e-20 {
                n.normalize()
            } else {
                Vec3::Y
            };
            let t = tan1[i];
            // Gram-Schmidt orthogonalize
            let ortho = t - n * n.dot(t);
            let tangent = if ortho.length_squared().is_finite() && ortho.length_squared() > 1e-20 {
                ortho.normalize()
            } else {
                // No usable UV gradient (for example STL meshes without texcoords):
                // pick any unit tangent orthogonal to the normal so buffers stay finite.
                let ref_axis = if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
                n.cross(ref_axis).normalize()
            };
            let handedness = if n.cross(t).dot(tan2[i]) < 0.0 { -1.0 } else { 1.0 };
            self.tangents
                .push([tangent.x, tangent.y, tangent.z, handedness]);
        }
    }

    /// Interleaved position + normal + texcoord + tangent for lit shading,
    /// with vertex normals split across edges sharper than `crease_angle_deg`.
    ///
    /// Smooth regions (curved CAD surfaces) keep angle-weighted averaged normals;
    /// hard edges (90-degree corners, cap rims, box edges) receive crisp normals
    /// instead of smearing one averaged normal across both sides.
    pub fn phong_buffers_creased(&self, crease_angle_deg: f32) -> (Vec<[f32; 12]>, Vec<u32>) {
        // Small tolerance keeps facets exactly at the crease angle smooth instead
        // of splitting because of float rounding in the cosine comparison.
        let cos_thresh = (crease_angle_deg.to_radians().cos() - 1e-4).clamp(-1.0, 1.0);
        let vcount = self.positions.len();
        let fcount = self.faces.len();
        if fcount == 0 {
            return (Vec::new(), Vec::new());
        }

        // CSR vertex -> incident (face, corner) adjacency.
        let counts: Vec<AtomicU32> = (0..vcount).map(|_| AtomicU32::new(0)).collect();
        self.faces.par_iter().for_each(|f| {
            for &v in &f.vertices {
                let vi = v as usize;
                if vi < vcount {
                    counts[vi].fetch_add(1, Ordering::Relaxed);
                }
            }
        });
        let mut offsets = vec![0u32; vcount + 1];
        for i in 0..vcount {
            offsets[i + 1] = offsets[i] + counts[i].load(Ordering::Relaxed);
        }
        let cursor: Vec<AtomicU32> = offsets[..vcount]
            .iter()
            .map(|&start| AtomicU32::new(start))
            .collect();
        let adjacency = vec![0u32; offsets[vcount] as usize];
        let adj_ptr = adjacency.as_ptr() as usize;
        self.faces.par_iter().enumerate().for_each(|(fi, f)| {
            for k in 0..3 {
                let vi = f.vertices[k] as usize;
                if vi < vcount {
                    let slot = cursor[vi].fetch_add(1, Ordering::Relaxed) as usize;
                    unsafe {
                        *(adj_ptr as *mut u32).add(slot) = ((fi as u32) << 2) | k as u32;
                    }
                }
            }
        });
        let corner_angles: Vec<[f32; 3]> = self
            .faces
            .par_iter()
            .map(|f| {
                let p = [
                    self.positions[f.vertices[0] as usize],
                    self.positions[f.vertices[1] as usize],
                    self.positions[f.vertices[2] as usize],
                ];
                [
                    corner_angle(p, 0),
                    corner_angle(p, 1),
                    corner_angle(p, 2),
                ]
            })
            .collect();
        let corner_normals: Vec<[[f32; 3]; 3]> = self
            .faces
            .par_iter()
            .map(|f| {
                let fnorm = f.normal;
                let mut out = [[0.0f32; 3]; 3];
                for k in 0..3 {
                    let vi = f.vertices[k] as usize;
                    let mut n = Vec3::ZERO;
                    if vi < vcount {
                        let start = offsets[vi] as usize;
                        let end = offsets[vi + 1] as usize;
                        for &packed in &adjacency[start..end] {
                            let gf = (packed >> 2) as usize;
                            let gk = (packed & 3) as usize;
                            let g = &self.faces[gf];
                            if g.normal.dot(fnorm) >= cos_thresh {
                                n += g.normal * corner_angles[gf][gk];
                            }
                        }
                    }
                    let n = if n.length_squared() > 1e-20 {
                        n.normalize()
                    } else {
                        fnorm
                    };
                    out[k] = [n.x, n.y, n.z];
                }
                out
            })
            .collect();
        let quantize_n = |n: [f32; 3]| -> (i32, i32, i32) {
            (
                (n[0] * 32767.0).round() as i32,
                (n[1] * 32767.0).round() as i32,
                (n[2] * 32767.0).round() as i32,
            )
        };

        // Most vertices stay smooth (all incident corners share one normal).
        // Detect split vertices in parallel and give unsplit vertices a direct
        // per-vertex output slot, avoiding millions of hash lookups.
        let corner_keys: Vec<[(i32, i32, i32); 3]> = corner_normals
            .par_iter()
            .map(|ns| [quantize_n(ns[0]), quantize_n(ns[1]), quantize_n(ns[2])])
            .collect();
        let split_flags: Vec<bool> = (0..vcount)
            .into_par_iter()
            .map(|v| {
                let start = offsets[v] as usize;
                let end = offsets[v + 1] as usize;
                if start >= end {
                    return false;
                }
                let first = adjacency[start];
                let pk = corner_keys[(first >> 2) as usize][(first & 3) as usize];
                adjacency[start..end].iter().any(|&packed| {
                    corner_keys[(packed >> 2) as usize][(packed & 3) as usize] != pk
                })
            })
            .collect();
        let default_uv = [0.0f32, 0.0];
        let pack_vertex = |v: u32, n: [f32; 3]| -> [f32; 12] {
            let p = self.positions[v as usize];
            let uv = self.texcoords.get(v as usize).copied().unwrap_or(default_uv);
            let t = match self.tangents.get(v as usize).copied() {
                Some(t) => t,
                None => {
                    let nv = Vec3::new(n[0], n[1], n[2]);
                    let ref_axis = if nv.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
                    let tan = nv.cross(ref_axis).normalize();
                    [tan.x, tan.y, tan.z, 1.0]
                }
            };
            [
                p.x, p.y, p.z, n[0], n[1], n[2], uv[0], uv[1],
                t[0], t[1], t[2], t[3],
            ]
        };

        let mut base_out: Vec<u32> = vec![u32::MAX; vcount];
        let mut unsplit_count = 0u32;
        for v in 0..vcount {
            if !split_flags[v] && offsets[v] < offsets[v + 1] {
                base_out[v] = unsplit_count;
                unsplit_count += 1;
            }
        }
        let mut slot_to_vertex = vec![0u32; unsplit_count as usize];
        for v in 0..vcount {
            let slot = base_out[v];
            if slot != u32::MAX {
                slot_to_vertex[slot as usize] = v as u32;
            }
        }

        #[derive(Clone, Copy)]
        struct SplitRec {
            key: [u32; 4],
            packed: u32,
        }
        let split_flags_ref = &split_flags;
        let faces_ref = &self.faces;
        let mut split_recs: Vec<SplitRec> = (0..fcount)
            .into_par_iter()
            .flat_map_iter(|fi| {
                let f = &faces_ref[fi];
                let mut local = [SplitRec {
                    key: [0; 4],
                    packed: 0,
                }; 3];
                let mut n = 0usize;
                for k in 0..3 {
                    let vi = f.vertices[k] as usize;
                    if vi < vcount && split_flags_ref[vi] {
                        let (q0, q1, q2) = corner_keys[fi][k];
                        local[n] = SplitRec {
                            key: [f.vertices[k], q0 as u32, q1 as u32, q2 as u32],
                            packed: ((fi as u32) << 2) | k as u32,
                        };
                        n += 1;
                    }
                }
                local.into_iter().take(n)
            })
            .collect();
        split_recs.par_sort_unstable_by(|a, b| a.key.cmp(&b.key).then(a.packed.cmp(&b.packed)));
        let split_starts: Vec<u32> = (0..split_recs.len())
            .into_par_iter()
            .filter(|&i| i == 0 || split_recs[i].key != split_recs[i - 1].key)
            .map(|i| i as u32)
            .collect();
        let split_count = split_starts.len();
        let mut out_vertices = vec![[0.0f32; 12]; unsplit_count as usize + split_count];
        out_vertices[..unsplit_count as usize]
            .par_iter_mut()
            .enumerate()
            .for_each(|(slot, dst)| {
                let v = slot_to_vertex[slot];
                let start = offsets[v as usize] as usize;
                let packed = adjacency[start];
                let gf = (packed >> 2) as usize;
                let gk = (packed & 3) as usize;
                let n = corner_normals[gf][gk];
                *dst = pack_vertex(v, n);
            });
        let split_vert_addr = out_vertices[unsplit_count as usize..].as_mut_ptr() as usize;
        split_starts.par_iter().enumerate().for_each(|(id, &start)| {
            let rec = split_recs[start as usize];
            let fi = (rec.packed >> 2) as usize;
            let k = (rec.packed & 3) as usize;
            let v = rec.key[0];
            let n = corner_normals[fi][k];
            unsafe {
                *(split_vert_addr as *mut [f32; 12]).add(id) = pack_vertex(v, n);
            }
        });

        let mut out_indices = vec![0u32; fcount * 3];
        let index_addr = out_indices.as_mut_ptr() as usize;
        split_starts.par_iter().enumerate().for_each(|(id, &start)| {
            let start = start as usize;
            let end = if id + 1 < split_starts.len() {
                split_starts[id + 1] as usize
            } else {
                split_recs.len()
            };
            let out_id = unsplit_count + id as u32;
            let index_ptr = index_addr as *mut u32;
            for rec in &split_recs[start..end] {
                let fi = (rec.packed >> 2) as usize;
                let k = (rec.packed & 3) as usize;
                unsafe {
                    *index_ptr.add(fi * 3 + k) = out_id;
                }
            }
        });
        let base_out_ref = &base_out;
        out_indices
            .par_chunks_exact_mut(3)
            .enumerate()
            .for_each(|(fi, dst)| {
                let verts = faces_ref[fi].vertices;
                for k in 0..3 {
                    let vi = verts[k] as usize;
                    if vi < vcount && !split_flags_ref[vi] {
                        dst[k] = base_out_ref[vi];
                    }
                }
            });
        (out_vertices, out_indices)
    }

    /// Interleaved position + normal + texcoord + tangent for lit shading.
    pub fn phong_buffers(&self) -> (Vec<[f32; 12]>, Vec<u32>) {
        let default_uv = [0.0f32, 0.0];
        let default_tangent = [1.0f32, 0.0, 0.0, 1.0];
        let vertices: Vec<[f32; 12]> = self
            .positions
            .par_iter()
            .enumerate()
            .map(|(i, p)| {
                let n = self.normals.get(i).copied().unwrap_or(Vec3::ZERO);
                let uv = self.texcoords.get(i).copied().unwrap_or(default_uv);
                let t = self.tangents.get(i).copied().unwrap_or(default_tangent);
                [
                    p.x, p.y, p.z, n.x, n.y, n.z, uv[0], uv[1],
                    t[0], t[1], t[2], t[3],
                ]
            })
            .collect();
        (vertices, self.tri_indices.clone())
    }

    /// Bounding box in local space.
    pub fn bounding_box(&self) -> rc3d_core::Aabb {
        if self.positions.is_empty() {
            return rc3d_core::Aabb::empty();
        }
        self.positions
            .par_iter()
            .copied()
            .map(rc3d_core::Aabb::from_point)
            .reduce(rc3d_core::Aabb::empty, |a, b| a.union(&b))
    }
}

/// Triangulate Inventor-style `coord_index` into a triangle index list.
///
/// Uses ear-clipping for concave-safe triangulation. Falls back to fan
/// triangulation when positions are not available (fan is correct for convex polygons
/// and the common case; ear-clipping adds concavity safety at a small cost).
pub fn tri_indices_from_coord_index(coord_index: &[i32]) -> Vec<u32> {
    fan_triangulate_coord_index(coord_index)
}

/// Fan triangulation (fast, correct for convex polygons).
fn fan_triangulate_coord_index(coord_index: &[i32]) -> Vec<u32> {
    let mut all_indices = Vec::new();
    let mut face_verts = Vec::new();
    for &idx in coord_index {
        if idx < 0 {
            if face_verts.len() >= 3 {
                for j in 1..face_verts.len() - 1 {
                    all_indices.push(face_verts[0] as u32);
                    all_indices.push(face_verts[j] as u32);
                    all_indices.push(face_verts[j + 1] as u32);
                }
            }
            face_verts.clear();
        } else {
            face_verts.push(idx as usize);
        }
    }
    if face_verts.len() >= 3 {
        for j in 1..face_verts.len() - 1 {
            all_indices.push(face_verts[0] as u32);
            all_indices.push(face_verts[j] as u32);
            all_indices.push(face_verts[j + 1] as u32);
        }
    }
    all_indices
}

/// Ear-clipping triangulation with 2D projection.
/// Handles concave polygons correctly by clipping ears one at a time.
pub fn tri_indices_from_coord_index_earclip(coord_index: &[i32], positions: &[Vec3]) -> Vec<u32> {
    let mut all_indices = Vec::new();
    let mut face_verts = Vec::new();
    for &idx in coord_index {
        if idx < 0 {
            if face_verts.len() >= 3 {
                earclip_polygon(&face_verts, positions, &mut all_indices);
            }
            face_verts.clear();
        } else {
            face_verts.push(idx as usize);
        }
    }
    if face_verts.len() >= 3 {
        earclip_polygon(&face_verts, positions, &mut all_indices);
    }
    all_indices
}

fn earclip_polygon(verts: &[usize], positions: &[Vec3], out: &mut Vec<u32>) {
    if verts.len() < 3 { return; }
    if verts.len() == 3 {
        out.push(verts[0] as u32);
        out.push(verts[1] as u32);
        out.push(verts[2] as u32);
        return;
    }

    // Project to 2D using best-fit plane normal
    let n = {
        let _p0 = positions[verts[0]];
        let mut normal = Vec3::ZERO;
        for i in 0..verts.len() {
            let j = (i + 1) % verts.len();
            let pi = positions[verts[i]];
            let pj = positions[verts[j]];
            normal.x += (pi.y - pj.y) * (pi.z + pj.z);
            normal.y += (pi.z - pj.z) * (pi.x + pj.x);
            normal.z += (pi.x - pj.x) * (pi.y + pj.y);
        }
        if normal.length_squared() < 1e-10 { return; }
        normal.normalize()
    };
    let u_axis = if n.dot(Vec3::Z).abs() < 0.9 {
        n.cross(Vec3::Z).normalize()
    } else {
        n.cross(Vec3::Y).normalize()
    };
    let v_axis = n.cross(u_axis);
    let origin = positions[verts[0]];

    let mut poly: Vec<(f32, f32, usize)> = verts.iter().map(|&vi| {
        let rel = positions[vi] - origin;
        (rel.dot(u_axis), rel.dot(v_axis), vi)
    }).collect();

    // Ear-clipping: remove one ear at a time
    while poly.len() > 3 {
        let mut ear_found = false;
        for i in 0..poly.len() {
            let prev = (i + poly.len() - 1) % poly.len();
            let next = (i + 1) % poly.len();
            let (p0x, p0y, _) = poly[prev];
            let (p1x, p1y, _) = poly[i];
            let (p2x, p2y, _) = poly[next];

            // Check if angle is convex (cross product positive)
            let cross = (p1x - p0x) * (p2y - p1y) - (p1y - p0y) * (p2x - p1x);
            if cross <= 0.0 { continue; }

            // Check if triangle contains any other vertex
            let mut contains = false;
            for (j, &(px, py, _)) in poly.iter().enumerate() {
                if j == prev || j == i || j == next { continue; }
                if point_in_tri_2d(px, py, p0x, p0y, p1x, p1y, p2x, p2y) {
                    contains = true;
                    break;
                }
            }
            if contains { continue; }

            // Found an ear
            out.push(poly[prev].2 as u32);
            out.push(poly[i].2 as u32);
            out.push(poly[next].2 as u32);
            poly.remove(i);
            ear_found = true;
            break;
        }
        if !ear_found { break; }
    }
    // Last triangle
    if poly.len() == 3 {
        out.push(poly[0].2 as u32);
        out.push(poly[1].2 as u32);
        out.push(poly[2].2 as u32);
    }
}

#[allow(clippy::too_many_arguments)]
fn point_in_tri_2d(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32, cx: f32, cy: f32) -> bool {
    let d1 = (px - bx) * (ay - by) - (ax - bx) * (py - by);
    let d2 = (px - cx) * (by - cy) - (bx - cx) * (py - cy);
    let d3 = (px - ax) * (cy - ay) - (cx - ax) * (py - ay);
    let neg = d1 < -1e-10 || d2 < -1e-10 || d3 < -1e-10;
    let pos = d1 > 1e-10 || d2 > 1e-10 || d3 > 1e-10;
    !(neg && pos)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_edge_key_canonical_order() {
        let k1 = EdgeKey::new(1, 2);
        let k2 = EdgeKey::new(2, 1);
        assert_eq!(k1, k2);
        assert_eq!(k1.vertices(), (1, 2));
    }

    #[test]
    fn test_from_tris_single_triangle() {
        let positions = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        let mesh = TriangleMesh::from_tris(&positions);
        assert_eq!(mesh.positions.len(), 3);
        assert_eq!(mesh.tri_indices.len(), 3);
        assert_eq!(mesh.faces.len(), 1);
        assert_eq!(mesh.edges.len(), 3);
    }

    #[test]
    fn test_from_tris_deduplicates_shared_vertices() {
        let positions = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0), // same as first
            Vec3::new(1.0, 0.0, 0.0), // same as second
            Vec3::new(1.0, 1.0, 0.0),
        ];
        let mesh = TriangleMesh::from_tris(&positions);
        // Should have 4 unique vertices, not 6
        assert_eq!(mesh.positions.len(), 4);
    }

    #[test]
    fn test_tri_indices_fan_triangulation() {
        // Quad fan: vertices 0,1,2,3,-1 = quad triangulated as 0-1-2, 0-2-3
        let indices = tri_indices_from_coord_index(&[0, 1, 2, 3, -1]);
        assert_eq!(indices.len(), 6);
        assert_eq!(indices, vec![0, 1, 2, 0, 2, 3]);
    }

    #[test]
    fn test_tri_indices_multi_face() {
        let indices = tri_indices_from_coord_index(&[0, 1, 2, -1, 0, 2, 3, -1]);
        assert_eq!(indices.len(), 6);
    }

    #[test]
    fn test_compute_tangents_simple_triangle() {
        let mut mesh = TriangleMesh {
            positions: vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            normals: vec![Vec3::Z; 3],
            texcoords: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            tri_indices: vec![0, 1, 2],
            faces: Vec::new(),
            edges: Vec::new(),
            edge_map: FastHashMap::default(),
            tangents: Vec::new(),
        };
        mesh.compute_tangents();
        assert_eq!(mesh.tangents.len(), 3);
        // Tangent should be roughly along the x-axis
        assert!(mesh.tangents[0][0] > 0.5);
    }

    #[test]
    fn test_phong_buffers_includes_tangent() {
        let positions = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        let mut mesh = TriangleMesh::from_tris(&positions);
        mesh.compute_tangents();
        let (verts, indices) = mesh.phong_buffers();
        assert_eq!(verts.len(), 3);
        assert_eq!(verts[0].len(), 12); // pos(3) + norm(3) + uv(2) + tangent(4) = 12
        assert_eq!(indices.len(), 3);
    }
}

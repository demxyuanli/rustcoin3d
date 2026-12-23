use rc3d_core::fidelity::GeometryFidelity;
use rc3d_core::geometry_spec::{GeometryPart, GeometrySpec, RefinementMode};
use rc3d_core::math::Vec3;
use rc3d_core::NodeId;
use rc3d_mesh::fidelity::{mesh_to_geometry_spec, MeshSpecOptions};
use rc3d_scene::node_entry::dirty_flags::GEOMETRY;
use rc3d_scene::{NodeData, SceneGraph};
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};

use crate::dirty_flags::mark_node_dirty;

type MeshLodStage = (Vec<Vec3>, Option<Vec<[f32; 2]>>, Vec<i32>);

fn lod_stage_geometry_spec(
    points: &[Vec3],
    tex: Option<&[[f32; 2]]>,
    coord_index: &[i32],
) -> GeometrySpec {
    let indices = rc3d_mesh::tri_indices_from_coord_index(coord_index);
    if points.is_empty() || indices.len() < 3 {
        return GeometrySpec::default();
    }
    let mut mesh = rc3d_mesh::TriangleMesh::from_indexed(points, &indices);
    if let Some(tex) = tex {
        if tex.len() == mesh.positions.len() {
            mesh.texcoords = tex.to_vec();
        }
    }
    let fidelity = GeometryFidelity::imported_mesh(false);
    let options = MeshSpecOptions {
        feature_crease_angle_deg: crate::shape_cache::feature_crease_angle(),
        ..Default::default()
    };
    mesh_to_geometry_spec(&mesh, fidelity, &options)
}

fn assign_if_spec_mirrors(
    ifs: &mut rc3d_scene::node_data::IndexedFaceSetNode,
    spec: GeometrySpec,
) {
    ifs.fidelity = Some(spec.fidelity);
    ifs.feature_edges = spec.feature_edges();
    ifs.wire_edges = spec.wire_edges();
    ifs.geometry_spec = Some(spec);
}

const PREVIEW_TRIANGLE_THRESHOLD: usize = 1_000_000;

/// Gaussian-CDF streaming: approx erf function (Abramowitz & Stegun 7.1.26, max error 1.5e-7).
fn erf_approx(x: f64) -> f64 {
    let a1 = 0.254829592;
    let a2 = -0.284496736;
    let a3 = 1.421413741;
    let a4 = -1.453152027;
    let a5 = 1.061405429;
    let p = 0.3275911;
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + p * ax);
    let y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * (-ax * ax).exp();
    sign * y
}

fn normal_cdf(x: f64) -> f64 {
    0.5 * (1.0 + erf_approx(x / std::f64::consts::SQRT_2))
}

const STREAM_SIGMA: f64 = 0.22;
const STREAM_DURATION_S: f64 = 2.2;
const STREAM_LOD_TARGETS: &[usize] = &[
    12_000, 30_000, 60_000, 110_000, 180_000, 280_000, 430_000, 660_000, 1_000_000,
];
const STREAM_STEP_MS: u64 = 180;

pub struct FullResPatch {
    pub coord_node: Option<rc3d_core::NodeId>,
    pub ifs_node: rc3d_core::NodeId,
    pub tex_node: Option<rc3d_core::NodeId>,
    pub full_points: Vec<Vec3>,
    pub full_tex: Option<Vec<[f32; 2]>>,
    pub full_coord_index: Vec<i32>,
    pub full_spec: Option<GeometrySpec>,
    /// Stage documents rebuilt directly from a spec-backed node. When non-empty
    /// they take precedence over `stream_stages`.
    pub spec_stages: Vec<GeometrySpec>,
    pub total_full_tris: usize,
    pub stream_stages: Vec<MeshLodStage>,
    pub stage_tri_counts: Vec<usize>,
    pub current_stage: usize,
    pub stream_start: Option<std::time::Instant>,
}

fn apply_spec_lod_stage_to_graph(
    graph: &mut SceneGraph,
    ifs_id: rc3d_core::NodeId,
    spec: &GeometrySpec,
) {
    let coord_index: Vec<i32> = spec
        .indices
        .chunks_exact(3)
        .flat_map(|tri| [tri[0] as i32, tri[1] as i32, tri[2] as i32, -1])
        .collect();
    if let Some(ifs_mut) = graph.get_mut(ifs_id) {
        if let NodeData::IndexedFaceSet(ifs) = &mut ifs_mut.data {
            ifs.coord_index = coord_index;
            assign_if_spec_mirrors(ifs, spec.clone());
        }
    }
    mark_node_dirty(graph, ifs_id, GEOMETRY);
}

pub fn apply_lod_stage_to_graph(
    graph: &mut SceneGraph,
    coord_id: NodeId,
    ifs_id: NodeId,
    tex_node: Option<NodeId>,
    stage: &MeshLodStage,
    stage_spec: Option<&GeometrySpec>,
) {
    let (points, tex, coord_index) = stage;
    {
        if let Some(coord_mut) = graph.get_mut(coord_id) {
            if let NodeData::Coordinate3(c) = &mut coord_mut.data {
                c.point = points.clone();
            }
        }
        if let (Some(tid), Some(tex_pts)) = (tex_node, tex.as_ref()) {
            if let Some(tex_mut) = graph.get_mut(tid) {
                if let NodeData::TextureCoordinate2(t) = &mut tex_mut.data {
                    t.point = tex_pts.clone();
                }
            }
        }
        if let Some(ifs_mut) = graph.get_mut(ifs_id) {
            if let NodeData::IndexedFaceSet(ifs) = &mut ifs_mut.data {
                ifs.coord_index = coord_index.clone();
                if let Some(spec) = stage_spec {
                    assign_if_spec_mirrors(ifs, spec.clone());
                } else if ifs.geometry_spec.as_ref().is_some_and(|s| {
                    s.refinement == RefinementMode::Static
                }) {
                    let spec = lod_stage_geometry_spec(points, tex.as_deref(), coord_index);
                    if spec.vertices.is_empty() {
                        ifs.geometry_spec = None;
                    } else {
                        assign_if_spec_mirrors(ifs, spec);
                    }
                }
            }
        }
    }
    mark_node_dirty(graph, coord_id, GEOMETRY);
    mark_node_dirty(graph, ifs_id, GEOMETRY);
    if let Some(tid) = tex_node {
        mark_node_dirty(graph, tid, GEOMETRY);
    }
}

impl FullResPatch {
    pub fn apply_stage_to_graph(&self, graph: &mut SceneGraph, stage_i: usize) {
        if let Some(coord_id) = self.coord_node {
            let Some(stage) = self.stream_stages.get(stage_i) else {
                return;
            };
            let stage_spec = self.spec_stages.get(stage_i);
            apply_lod_stage_to_graph(
                graph,
                coord_id,
                self.ifs_node,
                self.tex_node,
                stage,
                stage_spec,
            );
            return;
        }
        if let Some(spec) = self.spec_stages.get(stage_i) {
            apply_spec_lod_stage_to_graph(graph, self.ifs_node, spec);
        }
    }

    pub fn apply_full_to_graph(self, graph: &mut SceneGraph) {
        if let Some(coord_id) = self.coord_node {
            {
                if let Some(coord_mut) = graph.get_mut(coord_id) {
                    if let NodeData::Coordinate3(c) = &mut coord_mut.data {
                        c.point = self.full_points;
                    }
                }
                if let (Some(tex_id), Some(full_tex)) = (self.tex_node, self.full_tex) {
                    if let Some(tex_mut) = graph.get_mut(tex_id) {
                        if let NodeData::TextureCoordinate2(t) = &mut tex_mut.data {
                            t.point = full_tex;
                        }
                    }
                }
            }
            mark_node_dirty(graph, coord_id, GEOMETRY);
            if let Some(tid) = self.tex_node {
                mark_node_dirty(graph, tid, GEOMETRY);
            }
        }
        if let Some(ifs_mut) = graph.get_mut(self.ifs_node) {
            if let NodeData::IndexedFaceSet(ifs) = &mut ifs_mut.data {
                ifs.coord_index = self.full_coord_index;
                if let Some(spec) = self.full_spec {
                    assign_if_spec_mirrors(ifs, spec);
                }
            }
        }
        mark_node_dirty(graph, self.ifs_node, GEOMETRY);
    }

    pub fn stage_for_budget(&self, budget: usize) -> Option<usize> {
        let n = self.stage_tri_counts.len();
        if n == 0 || budget == 0 {
            return None;
        }
        let mut lo = 0usize;
        let mut hi = n;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.stage_tri_counts[mid] <= budget {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == 0 {
            None
        } else {
            Some(lo - 1)
        }
    }

    pub fn final_stage_index(&self) -> Option<usize> {
        self.spec_stages
            .len()
            .max(self.stream_stages.len())
            .checked_sub(1)
    }
}

pub fn gaussian_triangle_budget(t_s: f64, total_tris: usize) -> usize {
    if t_s <= 0.0 {
        return 0;
    }
    if t_s >= STREAM_DURATION_S {
        return total_tris;
    }
    let x = (t_s / STREAM_DURATION_S - 0.5) / STREAM_SIGMA;
    let fraction = normal_cdf(x).clamp(0.005, 0.999);
    ((total_tris as f64) * fraction) as usize
}

pub fn apply_decimated_preview(graph: &mut SceneGraph) -> Vec<FullResPatch> {
    let mut patches = Vec::new();
    let mut handled: HashSet<NodeId> = HashSet::new();
    for &root in graph.roots().to_vec().iter() {
        collect_preview_patches(graph, root, &mut patches, &mut handled);
    }
    patches
}

type SpecPatchPrep = (
    GeometrySpec,
    Vec<GeometrySpec>,
    Vec<Vec3>,
    Vec<i32>,
    usize,
);

fn prepare_standalone_spec_patch(graph: &SceneGraph, node: NodeId) -> Option<SpecPatchPrep> {
    let entry = graph.get(node)?;
    let NodeData::IndexedFaceSet(ifs) = &entry.data else {
        return None;
    };
    let spec = ifs.geometry_spec.as_ref()?;
    // Screen-space sources own their own refinement loop; only static large
    // meshes are decimated here.
    if spec.refinement != RefinementMode::Static {
        return None;
    }
    let tri_count = spec.triangle_count();
    if tri_count <= PREVIEW_TRIANGLE_THRESHOLD {
        return None;
    }
    let spec_stages = build_spec_stream_stages(spec);
    if spec_stages.is_empty() {
        return None;
    }
    let full_points: Vec<Vec3> = spec
        .vertices
        .iter()
        .map(|v| Vec3::from_array(v.position))
        .collect();
    let full_coord_index: Vec<i32> = spec
        .indices
        .chunks_exact(3)
        .flat_map(|tri| [tri[0] as i32, tri[1] as i32, tri[2] as i32, -1])
        .collect();
    Some((spec.clone(), spec_stages, full_points, full_coord_index, tri_count))
}

fn collect_preview_patches(
    graph: &mut SceneGraph,
    node: NodeId,
    patches: &mut Vec<FullResPatch>,
    handled: &mut HashSet<NodeId>,
) {
    if handled.contains(&node) {
        return;
    }
    if let Some((full_spec, spec_stages, full_points, full_coord_index, tri_count)) =
        prepare_standalone_spec_patch(graph, node)
    {
        handled.insert(node);
        let stage_tri_counts: Vec<usize> =
            spec_stages.iter().map(GeometrySpec::triangle_count).collect();
        apply_spec_lod_stage_to_graph(graph, node, &spec_stages[0]);
        patches.push(FullResPatch {
            coord_node: None,
            ifs_node: node,
            tex_node: None,
            full_points,
            full_tex: None,
            full_coord_index,
            full_spec: Some(full_spec),
            spec_stages,
            total_full_tris: tri_count,
            stream_stages: Vec::new(),
            stage_tri_counts,
            current_stage: 0,
            stream_start: None,
        });
    }
    let children: Vec<NodeId> = graph.children(node).unwrap_or(&[]).to_vec();
    if children.len() >= 3 {
        for trip in children.windows(3) {
            let coord_id = trip[0];
            let tex_id = trip[1];
            let ifs_id = trip[2];
            if handled.contains(&ifs_id) {
                continue;
            }
            let (Some(coord_entry), Some(tex_entry), Some(ifs_entry)) =
                (graph.get(coord_id), graph.get(tex_id), graph.get(ifs_id))
            else {
                continue;
            };
            let (
                NodeData::Coordinate3(coord),
                NodeData::TextureCoordinate2(tex),
                NodeData::IndexedFaceSet(ifs),
            ) = (&coord_entry.data, &tex_entry.data, &ifs_entry.data)
            else {
                continue;
            };
            if tex.point.len() != coord.point.len() {
                continue;
            }
            let tri_count = ifs.coord_index.iter().filter(|&&v| v == -1).count();
            if tri_count <= PREVIEW_TRIANGLE_THRESHOLD {
                continue;
            }
            let full_points = coord.point.clone();
            let full_tex = tex.point.clone();
            let full_coord_index = ifs.coord_index.clone();
            let full_spec = ifs.geometry_spec.clone();
            let stream_stages =
                build_stream_stages(&full_points, Some(&full_tex), &full_coord_index, tri_count);
            let spec_stages = match full_spec.as_ref() {
                Some(spec) if spec.refinement == RefinementMode::Static => {
                    build_spec_stream_stages(spec)
                }
                _ => Vec::new(),
            };
            let stage_tri_counts: Vec<usize> = if !spec_stages.is_empty() {
                spec_stages.iter().map(GeometrySpec::triangle_count).collect()
            } else {
                stream_stages
                    .iter()
                    .map(|s| s.2.iter().filter(|&&v| v == -1).count())
                    .collect()
            };
            apply_lod_stage_to_graph(
                graph,
                coord_id,
                ifs_id,
                Some(tex_id),
                &stream_stages[0],
                spec_stages.first(),
            );
            handled.insert(ifs_id);
            patches.push(FullResPatch {
                coord_node: Some(coord_id),
                ifs_node: ifs_id,
                tex_node: Some(tex_id),
                full_points,
                full_tex: Some(full_tex),
                full_coord_index,
                full_spec,
                spec_stages,
                total_full_tris: tri_count,
                stream_stages,
                stage_tri_counts,
                current_stage: 0,
                stream_start: None,
            });
        }
    }
    if children.len() >= 2 {
        for pair in children.windows(2) {
            let coord_id = pair[0];
            let ifs_id = pair[1];
            if handled.contains(&ifs_id) {
                continue;
            }
            let (Some(coord_entry), Some(ifs_entry)) = (graph.get(coord_id), graph.get(ifs_id))
            else {
                continue;
            };
            let (NodeData::Coordinate3(coord), NodeData::IndexedFaceSet(ifs)) =
                (&coord_entry.data, &ifs_entry.data)
            else {
                continue;
            };
            let tri_count = ifs.coord_index.iter().filter(|&&v| v == -1).count();
            if tri_count <= PREVIEW_TRIANGLE_THRESHOLD {
                continue;
            }
            let full_points = coord.point.clone();
            let full_coord_index = ifs.coord_index.clone();
            let full_spec = ifs.geometry_spec.clone();
            let stream_stages =
                build_stream_stages(&full_points, None, &full_coord_index, tri_count);
            let spec_stages = match full_spec.as_ref() {
                Some(spec) if spec.refinement == RefinementMode::Static => {
                    build_spec_stream_stages(spec)
                }
                _ => Vec::new(),
            };
            let stage_tri_counts: Vec<usize> = if !spec_stages.is_empty() {
                spec_stages.iter().map(GeometrySpec::triangle_count).collect()
            } else {
                stream_stages
                    .iter()
                    .map(|s| s.2.iter().filter(|&&v| v == -1).count())
                    .collect()
            };
            apply_lod_stage_to_graph(
                graph,
                coord_id,
                ifs_id,
                None,
                &stream_stages[0],
                spec_stages.first(),
            );
            handled.insert(ifs_id);
            patches.push(FullResPatch {
                coord_node: Some(coord_id),
                ifs_node: ifs_id,
                tex_node: None,
                full_points,
                full_tex: None,
                full_coord_index,
                full_spec,
                spec_stages,
                total_full_tris: tri_count,
                stream_stages,
                stage_tri_counts,
                current_stage: 0,
                stream_start: None,
            });
        }
    }
    for child in children {
        if handled.contains(&child) {
            continue;
        }
        collect_preview_patches(graph, child, patches, handled);
    }
}

/// Spec-native decimation of a canonical geometry document.
///
/// Copies vertex attributes verbatim (authored/analytic normals, UVs, tangents
/// are never regenerated), keeps `fidelity`, `edge_sets` and `bounds`, and
/// rebuilds `parts` runs from the source partitions so material slots and
/// CAD face ids survive LOD stages.
pub fn decimate_geometry_spec(spec: &GeometrySpec, target_triangles: usize) -> GeometrySpec {
    let tri_count = spec.triangle_count();
    if tri_count <= target_triangles || tri_count == 0 || spec.indices.len() < 3 {
        return spec.clone();
    }
    let stride = (tri_count / target_triangles.max(1)).max(2);
    let mut vertices = Vec::new();
    let mut indices: Vec<u32> = Vec::with_capacity((tri_count / stride + 1) * 3);
    let mut parts: Vec<GeometryPart> = Vec::new();
    let mut remap: HashMap<u32, u32> = HashMap::new();
    for (tri_idx, tri) in spec.indices.chunks_exact(3).enumerate() {
        if tri_idx % stride != 0 {
            continue;
        }
        let base = (tri_idx * 3) as u32;
        let partition = if spec.parts.is_empty() {
            None
        } else {
            Some(
                spec.parts
                    .iter()
                    .find(|part| part.contains_index(base))
                    .map(|part| (part.material_slot, part.face_id))
                    .unwrap_or((0, tri_idx as u32)),
            )
        };
        let start = indices.len() as u32;
        for &src in tri {
            let mapped = *remap.entry(src).or_insert_with(|| {
                let idx = vertices.len() as u32;
                vertices.push(spec.vertices[src as usize]);
                idx
            });
            indices.push(mapped);
        }
        if let Some((material_slot, face_id)) = partition {
            match parts.last_mut() {
                Some(last)
                    if last.material_slot == material_slot && last.face_id == face_id =>
                {
                    last.index_count += 3;
                }
                _ => parts.push(GeometryPart {
                    index_start: start,
                    index_count: 3,
                    material_slot,
                    face_id,
                }),
            }
        }
    }
    if vertices.is_empty() || indices.is_empty() {
        return spec.clone();
    }
    let mut out = spec.clone();
    out.vertices = vertices;
    out.indices = indices;
    out.parts = parts;
    out
}

fn finish_stage_spec(full: &GeometrySpec, mut stage: GeometrySpec, target: usize) -> GeometrySpec {
    stage.spec_id = full.spec_id;
    let mut h = DefaultHasher::new();
    full.spec_id.hash(&mut h);
    full.source_revision.hash(&mut h);
    target.hash(&mut h);
    stage.content_hash().hash(&mut h);
    stage.source_revision = h.finish();
    if stage.source_revision == full.source_revision {
        stage.source_revision = stage.source_revision.wrapping_add(1);
    }
    stage.refinement = RefinementMode::Static;
    stage.invalidate_key_cache();
    stage
}

fn build_spec_stream_stages(spec: &GeometrySpec) -> Vec<GeometrySpec> {
    if spec.vertices.is_empty() || spec.indices.len() < 3 {
        return Vec::new();
    }
    let tri_count = spec.triangle_count();
    if tri_count == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut last_tris = 0usize;
    for &target in STREAM_LOD_TARGETS {
        if target >= tri_count {
            break;
        }
        let stage = decimate_geometry_spec(spec, target);
        let tris = stage.triangle_count();
        if tris > last_tris && tris < tri_count {
            last_tris = tris;
            out.push(finish_stage_spec(spec, stage, target));
        }
    }
    if out.is_empty() {
        let fallback = STREAM_LOD_TARGETS
            .iter()
            .copied()
            .find(|&x| x < tri_count)
            .unwrap_or(250_000);
        let stage = decimate_geometry_spec(spec, fallback);
        if stage.triangle_count() > 0 && stage.triangle_count() < tri_count {
            out.push(finish_stage_spec(spec, stage, fallback));
        }
    }
    out
}

fn build_stream_stages(
    full_points: &[Vec3],
    tex: Option<&[[f32; 2]]>,
    full_coord_index: &[i32],
    tri_count: usize,
) -> Vec<MeshLodStage> {
    let mut out = Vec::new();
    let n = STREAM_LOD_TARGETS.len();
    let mut last_tris: usize = 0;
    for &t in &STREAM_LOD_TARGETS[..n] {
        if t >= tri_count {
            break;
        }
        let stage = decimate_indexed_face_set(full_points, tex, full_coord_index, t);
        let tris = stage.2.iter().filter(|&&v| v == -1).count();
        if tris > last_tris {
            last_tris = tris;
            out.push(stage);
        }
    }
    if out.is_empty() {
        let fallback = STREAM_LOD_TARGETS
            .iter()
            .copied()
            .find(|&x| x < tri_count)
            .unwrap_or(250_000);
        out.push(decimate_indexed_face_set(
            full_points,
            tex,
            full_coord_index,
            fallback,
        ));
    }
    out
}

fn decimate_indexed_face_set(
    points: &[Vec3],
    tex: Option<&[[f32; 2]]>,
    coord_index: &[i32],
    target_triangles: usize,
) -> (Vec<Vec3>, Option<Vec<[f32; 2]>>, Vec<i32>) {
    if let Some(t) = tex {
        assert_eq!(t.len(), points.len(), "texture coords must match positions");
    }
    let tri_count = coord_index.iter().filter(|&&v| v == -1).count();
    if tri_count <= target_triangles || tri_count == 0 {
        return (
            points.to_vec(),
            tex.map(|t| t.to_vec()),
            coord_index.to_vec(),
        );
    }
    let stride = (tri_count / target_triangles).max(2);
    let mut new_points = Vec::new();
    let mut new_tex: Option<Vec<[f32; 2]>> = tex.map(|_| Vec::new());
    let mut new_index = Vec::new();
    let mut remap: std::collections::HashMap<i32, i32> = std::collections::HashMap::new();

    let mut face = Vec::with_capacity(4);
    let mut face_id = 0usize;
    for &idx in coord_index {
        if idx < 0 {
            if face.len() == 3 && face_id % stride == 0 {
                for &src in &face {
                    let mapped = if let Some(&m) = remap.get(&src) {
                        m
                    } else {
                        let m = new_points.len() as i32;
                        remap.insert(src, m);
                        new_points.push(points[src as usize]);
                        if let (Some(t_in), Some(ref mut t_out)) = (tex, new_tex.as_mut()) {
                            t_out.push(t_in[src as usize]);
                        }
                        m
                    };
                    new_index.push(mapped);
                }
                new_index.push(-1);
            }
            face.clear();
            face_id += 1;
        } else {
            face.push(idx);
        }
    }
    if new_points.is_empty() || new_index.is_empty() {
        return (
            points.to_vec(),
            tex.map(|t| t.to_vec()),
            coord_index.to_vec(),
        );
    }
    (new_points, new_tex, new_index)
}

pub const fn stream_step_ms() -> u64 {
    STREAM_STEP_MS
}

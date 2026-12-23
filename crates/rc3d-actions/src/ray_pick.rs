mod mesh_pick;

use rc3d_core::math::{Mat4, Vec3};
use rc3d_core::NodeId;
use rc3d_scene::{
    scene_traverse, ChildPolicy, NodeData, NodeEntry, SceneGraph, SceneVisitor, TraversalMatrices,
};

use crate::State;

#[derive(Clone, Debug)]
pub struct Ray {
    pub origin: Vec3,
    pub direction: Vec3,
}

impl Ray {
    pub fn new(origin: Vec3, direction: Vec3) -> Self {
        Self {
            origin,
            direction: direction.normalize(),
        }
    }

    /// Create a ray from a screen-space point using inverse view-projection.
    pub fn from_screen_point(
        screen_x: f32,
        screen_y: f32,
        width: f32,
        height: f32,
        view: Mat4,
        projection: Mat4,
    ) -> Self {
        let x = 2.0 * screen_x / width - 1.0;
        let y = -(2.0 * screen_y / height - 1.0);
        let inv_vp = (projection * view).inverse();
        let near = inv_vp * Vec3::new(x, y, 0.0).extend(1.0);
        let far = inv_vp * Vec3::new(x, y, 1.0).extend(1.0);
        let near = near.truncate() / near.w;
        let far = far.truncate() / far.w;
        Ray::new(near, far - near)
    }

    /// Intersect with a sphere. Returns distance if hit.
    pub fn intersect_sphere(&self, center: Vec3, radius: f32) -> Option<f32> {
        let oc = self.origin - center;
        let a = self.direction.dot(self.direction);
        if a <= f32::EPSILON {
            return None;
        }
        let b = 2.0 * oc.dot(self.direction);
        let c = oc.dot(oc) - radius * radius;
        let disc = b * b - 4.0 * a * c;
        if disc < 0.0 {
            return None;
        }
        let t = (-b - disc.sqrt()) / (2.0 * a);
        if t > 0.001 {
            Some(t)
        } else {
            None
        }
    }

    /// Intersect with a triangle. Returns (distance, barycentric coords) if hit.
    pub fn intersect_triangle(&self, v0: Vec3, v1: Vec3, v2: Vec3) -> Option<(f32, Vec3)> {
        let e1 = v1 - v0;
        let e2 = v2 - v0;
        let h = self.direction.cross(e2);
        let a = e1.dot(h);
        if a.abs() < 1e-8 {
            return None;
        }
        let f = 1.0 / a;
        let s = self.origin - v0;
        let u = f * s.dot(h);
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let q = s.cross(e1);
        let v = f * self.direction.dot(q);
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let t = f * e2.dot(q);
        if t > 0.001 {
            Some((t, Vec3::new(1.0 - u - v, u, v)))
        } else {
            None
        }
    }
}

#[derive(Clone, Debug)]
pub struct PickHit {
    pub node: NodeId,
    pub point: Vec3,
    pub normal: Vec3,
    pub distance: f32,
    /// Geometry-local triangle/primitive face index (for `PickMode::Face`/`Edge`).
    pub face_index: Option<u32>,
    /// CAD face id resolved from `GeometrySpec.parts` (or legacy `face_ids`),
    /// carried directly on the hit so callers do not repeat the mapping.
    pub face_id: Option<u32>,
    pub edge_index: Option<u32>,
    /// Barycentric coordinates for triangle hits (when available).
    pub barycentric: Option<[f32; 3]>,
}

/// Structured detail for what was hit (Coin3D SoDetail pattern).
#[derive(Clone, Debug)]
pub enum DetailInfo {
    Face {
        face_index: u32,
        barycentric: [f32; 3],
        texcoord: Option<[f32; 2]>,
    },
    Edge {
        edge_index: u32,
    },
    Point {
        point_index: u32,
    },
    None,
}

/// Enhanced pick result with structured detail.
#[derive(Clone, Debug)]
pub struct PickDetail {
    pub node: NodeId,
    pub point: Vec3,
    pub normal: Vec3,
    pub distance: f32,
    pub detail: DetailInfo,
}

impl PickDetail {
    pub fn from_hit(hit: &PickHit) -> Self {
        let bary0 = [0.33, 0.33, 0.34];
        let detail = match (hit.face_index, hit.edge_index) {
            (Some(fi), _) => DetailInfo::Face {
                face_index: fi,
                barycentric: hit.barycentric.unwrap_or(bary0),
                texcoord: None,
            },
            (_, Some(ei)) => DetailInfo::Edge { edge_index: ei },
            _ => DetailInfo::None,
        };
        Self { node: hit.node, point: hit.point, normal: hit.normal, distance: hit.distance, detail }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PickMode {
    Node,
    Face,
    Edge,
}

pub struct RayPickAction {
    pub state: State,
    pub ray: Ray,
    pub hits: Vec<PickHit>,
    pub mode: PickMode,
    /// Screen-space pick tolerance in pixels. Hits beyond this radius from
    /// the cursor are filtered out. 0 = exact ray intersection only.
    pub tolerance_px: f32,
    /// Cursor position (used with tolerance_px for hit filtering).
    pub cursor_pos: Option<(f32, f32)>,
    /// View/projection matrices (used with tolerance_px for hit filtering).
    pub pick_vp: Option<(Mat4, Mat4)>,
    /// Stack tracking current pickability.
    pickable_stack: Vec<bool>,
    /// NodeId of the active `Coordinate3` node per Separator scope. Coordinates
    /// are resolved from the scene graph at pick time instead of being cloned
    /// into `State`, avoiding a full vertex-buffer copy per traversal.
    coordinate_stack: Vec<Option<NodeId>>,
}

impl RayPickAction {
    pub fn new(ray: Ray) -> Self {
        Self {
            state: State::new(),
            ray,
            hits: Vec::new(),
            mode: PickMode::Node,
            tolerance_px: 0.0,
            cursor_pos: None,
            pick_vp: None,
            pickable_stack: vec![true],
            coordinate_stack: vec![None],
        }
    }

    pub fn with_mode(ray: Ray, mode: PickMode) -> Self {
        Self {
            state: State::new(),
            ray,
            hits: Vec::new(),
            mode,
            tolerance_px: 0.0,
            cursor_pos: None,
            pick_vp: None,
            pickable_stack: vec![true],
            coordinate_stack: vec![None],
        }
    }

    fn is_pickable(&self) -> bool {
        self.pickable_stack.last().copied().unwrap_or(true)
    }

    pub fn details(&self) -> Vec<PickDetail> {
        self.hits.iter().map(PickDetail::from_hit).collect()
    }
}

impl TraversalMatrices for RayPickAction {
    fn model_matrix(&self) -> Mat4 {
        self.state.model_matrix()
    }

    fn set_model_matrix(&mut self, matrix: Mat4) {
        self.state.set_model_matrix(matrix);
    }

    fn view_matrix(&self) -> Mat4 {
        self.state.view_matrix()
    }
}

impl SceneVisitor for RayPickAction {
    fn enter_separator(&mut self) {
        self.state.push_all();
        let top = self.coordinate_stack.last().copied().flatten();
        self.coordinate_stack.push(top);
    }

    fn leave_separator(&mut self) {
        self.state.pop_all();
        if self.coordinate_stack.len() > 1 {
            self.coordinate_stack.pop();
        }
    }

    fn visit_node(
        &mut self,
        graph: &SceneGraph,
        node: NodeId,
        entry: &NodeEntry,
    ) -> ChildPolicy {
        match &entry.data {
            NodeData::PickStyle(ps) => {
                self.pickable_stack.push(ps.pickable);
                for &child in &entry.children {
                    scene_traverse(self, graph, child);
                }
                self.pickable_stack.pop();
                ChildPolicy::Skip
            }
            NodeData::PerspectiveCamera(cam) => {
                self.state.set_view_matrix(cam.view_matrix());
                self.state.set_projection_matrix(cam.projection_matrix());
                ChildPolicy::Skip
            }
            NodeData::OrthographicCamera(cam) => {
                self.state.set_view_matrix(cam.view_matrix());
                self.state.set_projection_matrix(cam.projection_matrix());
                ChildPolicy::Skip
            }
            NodeData::Coordinate3(_) => {
                if let Some(top) = self.coordinate_stack.last_mut() {
                    *top = Some(node);
                }
                ChildPolicy::Recurse
            }
            NodeData::TextureCoordinate2(_) | NodeData::Normal(_) => ChildPolicy::Recurse,
            NodeData::Material(_) => ChildPolicy::Recurse,
            NodeData::DirectionalLight(_)
            | NodeData::PointLight(_)
            | NodeData::SpotLight(_)
            | NodeData::AreaLight(_)
            | NodeData::HemisphereLight(_)
            | NodeData::LightProbe(_)
            | NodeData::Sprite(_) => ChildPolicy::Skip,
            NodeData::Triangle(_) => {
                if self.is_pickable() {
                    if let Some(points) = self.coordinate_points(graph) {
                        if points.len() >= 3 {
                            let model = self.state.model_matrix();
                            let v0 = model.transform_point3(points[0]);
                            let v1 = model.transform_point3(points[1]);
                            let v2 = model.transform_point3(points[2]);
                        if let Some((t, bary)) = self.ray.intersect_triangle(v0, v1, v2) {
                            let point = self.ray.origin + self.ray.direction * t;
                            let c = (v1 - v0).cross(v2 - v0);
                            let normal = rc3d_core::utils::math::safe_normalize(c, Vec3::Y);
                            let face_index = if self.mode != PickMode::Node { Some(0) } else { None };
                            let edge_index = if self.mode == PickMode::Edge {
                                Some(closest_edge_from_bary(&bary))
                            } else {
                                None
                            };
                            self.hits.push(PickHit {
                                node,
                                point,
                                normal,
                                distance: t,
                                face_index,
                                face_id: face_index.map(|_| 0),
                                edge_index,
                                barycentric: Some(bary.to_array()),
                            });
                        }
                        }
                    }
                }
                ChildPolicy::Skip
            }
            NodeData::Cube(cube) => {
                self.pick_cube(node, cube.width, cube.height, cube.depth);
                ChildPolicy::Skip
            }
            NodeData::Sphere(sphere) => {
                self.pick_sphere(node, sphere.radius);
                ChildPolicy::Skip
            }
            NodeData::Cone(cone) => {
                self.pick_cone(node, cone.bottom_radius, cone.height);
                ChildPolicy::Skip
            }
            NodeData::Cylinder(cyl) => {
                self.pick_cylinder(node, cyl.radius, cyl.height);
                ChildPolicy::Skip
            }
            NodeData::Torus(torus) => {
                self.pick_torus(node, torus.major_radius, torus.minor_radius);
                ChildPolicy::Skip
            }
            NodeData::IndexedFaceSet(ifs) => {
                if let Some(spec) = &ifs.geometry_spec {
                    self.pick_geometry_spec(node, spec);
                } else {
                    let points = self.coordinate_points(graph).unwrap_or(&[]);
                    self.pick_indexed_face_set(node, ifs, &ifs.coord_index, points);
                }
                ChildPolicy::Skip
            }
            NodeData::BatchedMesh(batch) => {
                self.pick_batched_mesh(node, batch);
                ChildPolicy::Skip
            }
            _ => ChildPolicy::Recurse,
        }
    }
}

impl RayPickAction {
    /// Resolve the active `Coordinate3` node for the current scope.
    fn active_coordinate(&self) -> Option<NodeId> {
        self.coordinate_stack.last().copied().flatten()
    }

    /// Borrow the active coordinate points directly from the scene graph.
    /// The returned slice borrows only `graph`, never `self`, so pickers can
    /// keep mutating hit state while reading vertex positions.
    fn coordinate_points<'a>(&self, graph: &'a SceneGraph) -> Option<&'a [Vec3]> {
        let id = self.active_coordinate()?;
        match &graph.get(id)?.data {
            NodeData::Coordinate3(coord) => Some(coord.point.as_slice()),
            _ => None,
        }
    }

    fn pick_cube(&mut self, node: NodeId, w: f32, h: f32, d: f32) {
        if !self.is_pickable() { return; }
        let model = self.state.model_matrix();
        let hw = w / 2.0;
        let hh = h / 2.0;
        let hd = d / 2.0;
        let faces: [(Vec3, [Vec3; 4]); 6] = [
            (
                Vec3::new(0.0, 0.0, 1.0),
                [
                    Vec3::new(-hw, -hh, hd),
                    Vec3::new(hw, -hh, hd),
                    Vec3::new(hw, hh, hd),
                    Vec3::new(-hw, hh, hd),
                ],
            ),
            (
                Vec3::new(0.0, 0.0, -1.0),
                [
                    Vec3::new(hw, -hh, -hd),
                    Vec3::new(-hw, -hh, -hd),
                    Vec3::new(-hw, hh, -hd),
                    Vec3::new(hw, hh, -hd),
                ],
            ),
            (
                Vec3::new(1.0, 0.0, 0.0),
                [
                    Vec3::new(hw, -hh, hd),
                    Vec3::new(hw, -hh, -hd),
                    Vec3::new(hw, hh, -hd),
                    Vec3::new(hw, hh, hd),
                ],
            ),
            (
                Vec3::new(-1.0, 0.0, 0.0),
                [
                    Vec3::new(-hw, -hh, -hd),
                    Vec3::new(-hw, -hh, hd),
                    Vec3::new(-hw, hh, hd),
                    Vec3::new(-hw, hh, -hd),
                ],
            ),
            (
                Vec3::new(0.0, 1.0, 0.0),
                [
                    Vec3::new(-hw, hh, hd),
                    Vec3::new(hw, hh, hd),
                    Vec3::new(hw, hh, -hd),
                    Vec3::new(-hw, hh, -hd),
                ],
            ),
            (
                Vec3::new(0.0, -1.0, 0.0),
                [
                    Vec3::new(-hw, -hh, -hd),
                    Vec3::new(hw, -hh, -hd),
                    Vec3::new(hw, -hh, hd),
                    Vec3::new(-hw, -hh, hd),
                ],
            ),
        ];
        let mut tri_idx = 0u32;
        let mut best_t = f32::MAX;
        let mut best_hit: Option<(Vec3, Vec3, u32, Vec3)> = None;
        for (normal, corners) in &faces {
            let v = corners.map(|c| model.transform_point3(c));
            if let Some((t, bary)) = self.ray.intersect_triangle(v[0], v[1], v[2]) {
                if t > 0.001 && t < best_t {
                    best_t = t;
                    let point = self.ray.origin + self.ray.direction * t;
                    let world_normal = model.transform_vector3(*normal).normalize();
                    best_hit = Some((point, world_normal, tri_idx, bary));
                }
            }
            tri_idx += 1;
            if let Some((t, bary)) = self.ray.intersect_triangle(v[0], v[2], v[3]) {
                if t > 0.001 && t < best_t {
                    best_t = t;
                    let point = self.ray.origin + self.ray.direction * t;
                    let world_normal = model.transform_vector3(*normal).normalize();
                    best_hit = Some((point, world_normal, tri_idx, bary));
                }
            }
            tri_idx += 1;
        }
        if let Some((point, normal, tri_idx, bary)) = best_hit {
            self.push_hit_with_face_id(node, point, normal, best_t, tri_idx, Some(tri_idx / 2), &bary);
        }
    }

    fn pick_sphere(&mut self, node: NodeId, radius: f32) {
        self.pick_sphere_with_radius(node, radius);
    }

    fn pick_sphere_with_radius(&mut self, node: NodeId, radius: f32) {
        if !self.is_pickable() { return; }
        let model = self.state.model_matrix();
        let center = model.transform_point3(Vec3::ZERO);
        let sx = model.transform_vector3(Vec3::X).length();
        let sy = model.transform_vector3(Vec3::Y).length();
        let sz = model.transform_vector3(Vec3::Z).length();
        let world_radius = radius * sx.max(sy).max(sz);
        if let Some(t) = self.ray.intersect_sphere(center, world_radius) {
            let point = self.ray.origin + self.ray.direction * t;
            let normal = (point - center).normalize();
            self.push_hit(node, point, normal, t, 0, &Vec3::new(1.0/3.0, 1.0/3.0, 1.0/3.0));
        }
    }

    fn push_hit(
        &mut self,
        node: NodeId,
        point: Vec3,
        normal: Vec3,
        distance: f32,
        tri_idx: u32,
        bary: &Vec3,
    ) {
        self.push_hit_with_face_id(node, point, normal, distance, tri_idx, Some(tri_idx), bary);
    }

    pub(super) fn push_hit_with_face_id(
        &mut self,
        node: NodeId,
        point: Vec3,
        normal: Vec3,
        distance: f32,
        tri_idx: u32,
        face_id: Option<u32>,
        bary: &Vec3,
    ) {
        let face_index = if self.mode != PickMode::Node {
            Some(tri_idx)
        } else {
            None
        };
        let edge_index = if self.mode == PickMode::Edge {
            Some(closest_edge_from_bary(bary))
        } else {
            None
        };
        self.hits.push(PickHit {
            node,
            point,
            normal,
            distance,
            face_index,
            face_id,
            edge_index,
            barycentric: Some([bary.x, bary.y, bary.z]),
        });
    }

    fn pick_cone(&mut self, node: NodeId, radius: f32, height: f32) {
        if !self.is_pickable() { return; }
        let model = self.state.model_matrix();
        let half_h = height / 2.0;
        let segments = 24u32;
        let mut tri_idx = 0u32;
        let mut best_t = f32::MAX;
        let mut best_hit: Option<(Vec3, Vec3, u32, Vec3)> = None;

        for i in 0..segments {
            let t0 = 2.0 * std::f32::consts::PI * i as f32 / segments as f32;
            let t1 = 2.0 * std::f32::consts::PI * (i + 1) as f32 / segments as f32;
            let bl = model.transform_point3(Vec3::new(t0.cos() * radius, -half_h, t0.sin() * radius));
            let br = model.transform_point3(Vec3::new(t1.cos() * radius, -half_h, t1.sin() * radius));
            let tip = model.transform_point3(Vec3::new(0.0, half_h, 0.0));

            if let Some((t, bary)) = self.ray.intersect_triangle(bl, br, tip) {
                if t > 0.001 && t < best_t {
                    best_t = t;
                    let point = self.ray.origin + self.ray.direction * t;
                    let c = (br - bl).cross(tip - bl);
                    let normal = rc3d_core::utils::math::safe_normalize(c, Vec3::Y);
                    best_hit = Some((point, normal, tri_idx, bary));
                }
            }
            tri_idx += 1;
        }

        let center = model.transform_point3(Vec3::new(0.0, -half_h, 0.0));
        for i in 0..segments {
            let t0 = 2.0 * std::f32::consts::PI * i as f32 / segments as f32;
            let t1 = 2.0 * std::f32::consts::PI * (i + 1) as f32 / segments as f32;
            let p0 = model.transform_point3(Vec3::new(t1.cos() * radius, -half_h, t1.sin() * radius));
            let p1 = model.transform_point3(Vec3::new(t0.cos() * radius, -half_h, t0.sin() * radius));
            if let Some((t, bary)) = self.ray.intersect_triangle(center, p0, p1) {
                if t > 0.001 && t < best_t {
                    best_t = t;
                    let point = self.ray.origin + self.ray.direction * t;
                    best_hit = Some((point, Vec3::new(0.0, -1.0, 0.0), tri_idx, bary));
                }
            }
            tri_idx += 1;
        }
        if let Some((point, normal, tri_idx, bary)) = best_hit {
            self.push_hit(node, point, normal, best_t, tri_idx, &bary);
        }
    }

    fn pick_cylinder(&mut self, node: NodeId, radius: f32, height: f32) {
        if !self.is_pickable() { return; }
        let model = self.state.model_matrix();
        let half_h = height / 2.0;
        let segments = 24u32;
        let mut tri_idx = 0u32;
        let mut best_t = f32::MAX;
        let mut best_hit: Option<(Vec3, Vec3, u32, Vec3)> = None;

        for i in 0..segments {
            let t0 = 2.0 * std::f32::consts::PI * i as f32 / segments as f32;
            let t1 = 2.0 * std::f32::consts::PI * (i + 1) as f32 / segments as f32;
            let bl = model.transform_point3(Vec3::new(t0.cos() * radius, -half_h, t0.sin() * radius));
            let br = model.transform_point3(Vec3::new(t1.cos() * radius, -half_h, t1.sin() * radius));
            let tl = model.transform_point3(Vec3::new(t0.cos() * radius, half_h, t0.sin() * radius));
            let tr = model.transform_point3(Vec3::new(t1.cos() * radius, half_h, t1.sin() * radius));

            if let Some((t, bary)) = self.ray.intersect_triangle(bl, br, tl) {
                if t > 0.001 && t < best_t {
                    best_t = t;
                    let point = self.ray.origin + self.ray.direction * t;
                    let c = (br - bl).cross(tl - bl);
                    let n = rc3d_core::utils::math::safe_normalize(c, Vec3::Y);
                    best_hit = Some((point, n, tri_idx, bary));
                }
            }
            tri_idx += 1;
            if let Some((t, bary)) = self.ray.intersect_triangle(br, tr, tl) {
                if t > 0.001 && t < best_t {
                    best_t = t;
                    let point = self.ray.origin + self.ray.direction * t;
                    let c = (tr - br).cross(tl - br);
                    let n = rc3d_core::utils::math::safe_normalize(c, Vec3::Y);
                    best_hit = Some((point, n, tri_idx, bary));
                }
            }
            tri_idx += 1;
        }

        let top_center = model.transform_point3(Vec3::new(0.0, half_h, 0.0));
        for i in 0..segments {
            let t0 = 2.0 * std::f32::consts::PI * i as f32 / segments as f32;
            let t1 = 2.0 * std::f32::consts::PI * (i + 1) as f32 / segments as f32;
            let p0 = model.transform_point3(Vec3::new(t0.cos() * radius, half_h, t0.sin() * radius));
            let p1 = model.transform_point3(Vec3::new(t1.cos() * radius, half_h, t1.sin() * radius));
            if let Some((t, bary)) = self.ray.intersect_triangle(top_center, p0, p1) {
                if t > 0.001 && t < best_t {
                    best_t = t;
                    let point = self.ray.origin + self.ray.direction * t;
                    best_hit = Some((point, Vec3::new(0.0, 1.0, 0.0), tri_idx, bary));
                }
            }
            tri_idx += 1;
        }

        let bot_center = model.transform_point3(Vec3::new(0.0, -half_h, 0.0));
        for i in 0..segments {
            let t0 = 2.0 * std::f32::consts::PI * i as f32 / segments as f32;
            let t1 = 2.0 * std::f32::consts::PI * (i + 1) as f32 / segments as f32;
            let p0 = model.transform_point3(Vec3::new(t1.cos() * radius, -half_h, t1.sin() * radius));
            let p1 = model.transform_point3(Vec3::new(t0.cos() * radius, -half_h, t0.sin() * radius));
            if let Some((t, bary)) = self.ray.intersect_triangle(bot_center, p0, p1) {
                if t > 0.001 && t < best_t {
                    best_t = t;
                    let point = self.ray.origin + self.ray.direction * t;
                    best_hit = Some((point, Vec3::new(0.0, -1.0, 0.0), tri_idx, bary));
                }
            }
            tri_idx += 1;
        }
        if let Some((point, normal, tri_idx, bary)) = best_hit {
            self.push_hit(node, point, normal, best_t, tri_idx, &bary);
        }
    }

    fn pick_torus(&mut self, node: NodeId, major_radius: f32, minor_radius: f32) {
        if !self.is_pickable() { return; }
        let model = self.state.model_matrix();
        let major_segments = 24u32;
        let minor_segments = 12u32;
        let mut best_t = f32::MAX;
        let mut best_hit: Option<(Vec3, Vec3, u32, Vec3)> = None;
        let mut tri_idx = 0u32;

        for i in 0..major_segments {
            let t0 = 2.0 * std::f32::consts::PI * i as f32 / major_segments as f32;
            let t1 = 2.0 * std::f32::consts::PI * (i + 1) as f32 / major_segments as f32;
            for j in 0..minor_segments {
                let p0 = |theta: f32, phi: f32| -> Vec3 {
                    let cos_t = theta.cos();
                    let sin_t = theta.sin();
                    let cos_p = phi.cos();
                    let sin_p = phi.sin();
                    Vec3::new(
                        (major_radius + minor_radius * cos_p) * cos_t,
                        minor_radius * sin_p,
                        (major_radius + minor_radius * cos_p) * sin_t,
                    )
                };
                let phi0 = 2.0 * std::f32::consts::PI * j as f32 / minor_segments as f32;
                let phi1 = 2.0 * std::f32::consts::PI * (j + 1) as f32 / minor_segments as f32;
                let a = model.transform_point3(p0(t0, phi0));
                let b = model.transform_point3(p0(t1, phi0));
                let c = model.transform_point3(p0(t1, phi1));
                let d = model.transform_point3(p0(t0, phi1));

                if let Some((t, bary)) = self.ray.intersect_triangle(a, b, d) {
                    if t > 0.001 && t < best_t {
                        best_t = t;
                        let point = self.ray.origin + self.ray.direction * t;
                        let cross = (b - a).cross(d - a);
                        let n = rc3d_core::utils::math::safe_normalize(cross, Vec3::Y);
                        best_hit = Some((point, n, tri_idx, bary));
                    }
                }
                tri_idx += 1;
                if let Some((t, bary)) = self.ray.intersect_triangle(b, c, d) {
                    if t > 0.001 && t < best_t {
                        best_t = t;
                        let point = self.ray.origin + self.ray.direction * t;
                        let cross = (c - b).cross(d - b);
                        let n = rc3d_core::utils::math::safe_normalize(cross, Vec3::Y);
                        best_hit = Some((point, n, tri_idx, bary));
                    }
                }
                tri_idx += 1;
            }
        }
        if let Some((point, normal, tri_idx, bary)) = best_hit {
            self.push_hit(node, point, normal, best_t, tri_idx, &bary);
        }
    }
}

/// Given barycentric coords (w0, w1, w2), return which edge is closest (0, 1, or 2).
fn closest_edge_from_bary(bary: &Vec3) -> u32 {
    let weights = [bary.x, bary.y, bary.z];
    let min_idx = weights.iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0);
    min_idx as u32
}

impl crate::Action for RayPickAction {
    fn kind(&self) -> crate::ActionKind {
        crate::ActionKind::RayPick
    }

    fn apply(&mut self, graph: &SceneGraph, root: NodeId) {
        scene_traverse(self, graph, root);
        self.hits.sort_by(|a, b| a.distance.total_cmp(&b.distance));
    }
}

/// Headless ray pick against a scene graph without a window or renderer.
///
/// Returns all hits sorted front-to-back. Each [`PickHit`] carries both the
/// geometry-local `face_index` and the resolved CAD `face_id` (from
/// `GeometrySpec.parts`, legacy `face_ids`, or primitive face grouping).
pub fn pick_ray(graph: &SceneGraph, ray: Ray, mode: PickMode) -> Vec<PickHit> {
    let mut action = RayPickAction::with_mode(ray, mode);
    for &root in graph.roots() {
        crate::Action::apply(&mut action, graph, root);
    }
    action.hits.sort_by(|a, b| a.distance.total_cmp(&b.distance));
    action.hits
}

/// Headless nearest-hit ray pick (convenience wrapper over [`pick_ray`]).
pub fn pick_ray_nearest(
    graph: &SceneGraph,
    ray: Ray,
    mode: PickMode,
) -> Option<PickHit> {
    pick_ray(graph, ray, mode).into_iter().next()
}

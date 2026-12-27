use rc3d_core::math::Mat4;
use rc3d_core::{math::Vec3, Aabb, NodeId};
use crate::{
    scene_traverse, ChildPolicy, NodeData, NodeEntry, SceneGraph, SceneVisitor, State,
    TraversalMatrices,
};

pub struct GetBoundingBoxAction {
    pub state: State,
    pub bounding_box: Aabb,
    /// Active Coordinate3 node per Separator scope. Coordinates are resolved
    /// directly from the graph instead of being cloned into `State`.
    coordinate_stack: Vec<Option<NodeId>>,
}

impl GetBoundingBoxAction {
    pub fn new() -> Self {
        Self {
            state: State::new(),
            bounding_box: Aabb::empty(),
            coordinate_stack: vec![None],
        }
    }

    fn union_local_aabb(&mut self, local: Aabb) {
        let world = local.transform(self.state.model_matrix());
        self.bounding_box = self.bounding_box.union(&world);
    }

    fn coordinate_points<'a>(&self, graph: &'a SceneGraph) -> &'a [Vec3] {
        let Some(id) = self.coordinate_stack.last().copied().flatten() else {
            return &[];
        };
        match graph.get(id).map(|entry| &entry.data) {
            Some(NodeData::Coordinate3(coord)) => coord.point.as_slice(),
            _ => &[],
        }
    }
}

impl TraversalMatrices for GetBoundingBoxAction {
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

impl SceneVisitor for GetBoundingBoxAction {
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
            NodeData::IndexedLineSet(ils) => {
                let points = self.coordinate_points(graph);
                let m = self.state.model_matrix();
                for i in (0..ils.coord_index.len()).step_by(2) {
                    if i + 1 < ils.coord_index.len() {
                        let a = ils.coord_index[i].max(0) as usize;
                        let b = ils.coord_index[i + 1].max(0) as usize;
                        if a < points.len() && b < points.len() {
                            let wa = m.transform_point3(points[a]);
                            let wb = m.transform_point3(points[b]);
                            self.bounding_box =
                                self.bounding_box.union(&rc3d_core::Aabb::from_point(wa));
                            self.bounding_box =
                                self.bounding_box.union(&rc3d_core::Aabb::from_point(wb));
                        }
                    }
                }
                ChildPolicy::Recurse
            }
            NodeData::Cube(cube) => {
                let hw = cube.width / 2.0;
                let hh = cube.height / 2.0;
                let hd = cube.depth / 2.0;
                self.union_local_aabb(Aabb {
                    min: Vec3::new(-hw, -hh, -hd),
                    max: Vec3::new(hw, hh, hd),
                });
                ChildPolicy::Skip
            }
            NodeData::Sphere(s) => {
                self.union_local_aabb(Aabb {
                    min: Vec3::splat(-s.radius),
                    max: Vec3::splat(s.radius),
                });
                ChildPolicy::Skip
            }
            NodeData::Sprite(sp) => {
                let r = sp.size.max(0.001) * 0.5;
                self.union_local_aabb(Aabb {
                    min: Vec3::splat(-r),
                    max: Vec3::splat(r),
                });
                ChildPolicy::Skip
            }
            NodeData::Cone(c) => {
                let half_h = c.height / 2.0;
                self.union_local_aabb(Aabb {
                    min: Vec3::new(-c.bottom_radius, -half_h, -c.bottom_radius),
                    max: Vec3::new(c.bottom_radius, half_h, c.bottom_radius),
                });
                ChildPolicy::Skip
            }
            NodeData::Cylinder(c) => {
                let half_h = c.height / 2.0;
                self.union_local_aabb(Aabb {
                    min: Vec3::new(-c.radius, -half_h, -c.radius),
                    max: Vec3::new(c.radius, half_h, c.radius),
                });
                ChildPolicy::Skip
            }
            NodeData::Torus(torus) => {
                let r = torus.major_radius + torus.minor_radius;
                self.union_local_aabb(Aabb {
                    min: Vec3::new(-r, -torus.minor_radius, -r),
                    max: Vec3::new(r, torus.minor_radius, r),
                });
                ChildPolicy::Skip
            }
            NodeData::Volume(vol) => {
                let hx = vol.dimensions[0] as f32 * 0.5;
                let hy = vol.dimensions[1] as f32 * 0.5;
                let hz = vol.dimensions[2] as f32 * 0.5;
                self.union_local_aabb(Aabb {
                    min: Vec3::new(-hx, -hy, -hz),
                    max: Vec3::new(hx, hy, hz),
                });
                ChildPolicy::Recurse
            }
            NodeData::Coordinate3(coord) => {
                if let Some(top) = self.coordinate_stack.last_mut() {
                    *top = Some(node);
                }
                let model = self.state.model_matrix();
                for p in &coord.point {
                    let wp = model.transform_point3(*p);
                    self.bounding_box = self.bounding_box.union(&Aabb::from_point(wp));
                }
                ChildPolicy::Skip
            }
            NodeData::Triangle(_) => {
                let model = self.state.model_matrix();
                for p in self.coordinate_points(graph) {
                    let wp = model.transform_point3(*p);
                    self.bounding_box = self.bounding_box.union(&Aabb::from_point(wp));
                }
                ChildPolicy::Skip
            }
            NodeData::IndexedFaceSet(ifs) => {
                let model = self.state.model_matrix();
                if let Some(spec) = &ifs.geometry_spec {
                    let local = spec.aabb();
                    if model == Mat4::IDENTITY {
                        self.bounding_box = self.bounding_box.union(&local);
                    } else if local.min.x.is_finite()
                        && local.min.y.is_finite()
                        && local.min.z.is_finite()
                        && local.max.x.is_finite()
                        && local.max.y.is_finite()
                        && local.max.z.is_finite()
                        && local.min.x <= local.max.x
                        && local.min.y <= local.max.y
                        && local.min.z <= local.max.z
                    {
                        let mut world = Aabb::empty();
                        for &x in &[local.min.x, local.max.x] {
                            for &y in &[local.min.y, local.max.y] {
                                for &z in &[local.min.z, local.max.z] {
                                    let wp = model.transform_point3(Vec3::new(x, y, z));
                                    world = world.union(&Aabb::from_point(wp));
                                }
                            }
                        }
                        self.bounding_box = self.bounding_box.union(&world);
                    } else {
                        for v in &spec.vertices {
                            let wp = model.transform_point3(Vec3::from_array(v.position));
                            self.bounding_box =
                                self.bounding_box.union(&Aabb::from_point(wp));
                        }
                    }
                    return ChildPolicy::Skip;
                }
                let points = self.coordinate_points(graph);
                for &ci in &ifs.coord_index {
                    if ci >= 0 && (ci as usize) < points.len() {
                        let wp = model.transform_point3(points[ci as usize]);
                        self.bounding_box = self.bounding_box.union(&Aabb::from_point(wp));
                    }
                }
                ChildPolicy::Skip
            }
            NodeData::BatchedMesh(batch) => {
                let parent = self.state.model_matrix();
                for inst in &batch.instances {
                    if !inst.visible {
                        continue;
                    }
                    let Some(geo) = batch.geometries.get(inst.geometry as usize) else {
                        continue;
                    };
                    let model = parent * Mat4::from_cols_array_2d(&inst.transform);
                    let start = geo.index_first as usize;
                    let end = (start + geo.index_count as usize).min(batch.indices.len());
                    for &idx in &batch.indices[start..end] {
                        if let Some(p) = batch.positions.get(idx as usize) {
                            let wp = model.transform_point3(Vec3::from_array(*p));
                            self.bounding_box = self.bounding_box.union(&Aabb::from_point(wp));
                        }
                    }
                }
                ChildPolicy::Skip
            }
            // Property / camera / light leaves — no spatial contribution
            NodeData::Material(_)
            | NodeData::Normal(_)
            | NodeData::TextureCoordinate2(_)
            | NodeData::PerspectiveCamera(_)
            | NodeData::OrthographicCamera(_)
            | NodeData::DirectionalLight(_)
            | NodeData::PointLight(_)
            | NodeData::SpotLight(_)
            | NodeData::HemisphereLight(_)
            | NodeData::LightProbe(_)
            | NodeData::PointCloud(_) => ChildPolicy::Skip,
            // Group-like: recurse children
            _ => ChildPolicy::Recurse,
        }
    }
}

impl Default for GetBoundingBoxAction {
    fn default() -> Self {
        Self::new()
    }
}

impl GetBoundingBoxAction {
    /// Traverse all roots and return the world AABB if non-empty.
    pub fn compute_scene_aabb(graph: &SceneGraph) -> Option<Aabb> {
        let mut action = Self::new();
        for &root in graph.roots() {
            scene_traverse(&mut action, graph, root);
        }
        if action.bounding_box.min.x <= action.bounding_box.max.x {
            Some(action.bounding_box)
        } else {
            None
        }
    }

    pub fn apply(&mut self, graph: &SceneGraph, root: NodeId) {
        scene_traverse(self, graph, root);
    }
}

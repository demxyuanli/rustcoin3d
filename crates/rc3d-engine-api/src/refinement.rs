//! Runtime screen-space refinement loop for GeometrySpec-backed scene nodes.
//!
//! The renderer consumes only decoded GeometrySpec data. This runtime lives in
//! the composition layer (`rc3d-engine-api`):
//! - observes camera changes (single or multi-viewport) and camera settle,
//! - produces plain-data [`GeometrySpecRequestDocument`] values,
//! - resolves them either synchronously (in-process closure/NURBS adapter) or
//!   asynchronously through a request/response queue for worker threads, IPC,
//!   pipes or files,
//! - validates and writes refined [`GeometrySpec`] documents back into the
//!   scene graph, reporting retired revisions so render caches can reclaim them.
//!
//! No renderer type or trait is involved.

use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};

use rc3d_core::fidelity::FidelityPolicy;
use rc3d_core::geometry_spec::{
    GeometrySpec, GeometrySpecError, GeometrySpecRequest, GeometrySpecRequestDocument,
    GeometrySpecResponseDocument, RefinementMode,
};
use rc3d_core::math::{Mat4, Vec3};
use rc3d_core::NodeId;
use rc3d_nurbs::{NurbsGeometrySpecBuilder, NurbsRenderSurface};
use rc3d_render::viewport::ViewportLayout;
use rc3d_scene::node_data::NodeData;
use rc3d_scene::node_entry::dirty_flags::GEOMETRY;
use rc3d_scene::traversal::{ChildPolicy, SceneVisitor, SeparatorPolicy, TraversalMatrices};
use rc3d_scene::{NodeEntry, SceneGraph};

/// Camera snapshot used to build data-only refinement requests.
#[derive(Clone, Copy, Debug)]
pub struct RefinementCamera {
    pub view: Mat4,
    pub projection: Mat4,
    pub camera_pos: Vec3,
    pub viewport: (f32, f32),
    pub light_dir: Vec3,
}

impl RefinementCamera {
    pub fn view_projection(&self) -> Mat4 {
        self.projection * self.view
    }
}

/// First directional light direction in the scene, or a stable fallback.
pub fn scene_light_direction(graph: &SceneGraph) -> Vec3 {
    let mut found: Option<Vec3> = None;
    for root in graph.roots() {
        visit_scene_nodes(graph, *root, &mut |_node, entry| {
            if found.is_some() {
                return;
            }
            if let NodeData::DirectionalLight(light) = &entry.data {
                let d = light.direction;
                if d.length_squared() > 1e-12 {
                    found = Some(d.normalize());
                }
            }
        });
        if found.is_some() {
            break;
        }
    }
    found.unwrap_or_else(|| Vec3::new(-0.5, -1.0, -0.3).normalize())
}

/// Build a request camera snapshot from one camera node in the scene graph.
pub fn camera_from_node(
    graph: &SceneGraph,
    camera_node: NodeId,
    viewport: (f32, f32),
    light_dir: Vec3,
) -> Option<RefinementCamera> {
    let entry = graph.get(camera_node)?;
    match &entry.data {
        NodeData::PerspectiveCamera(cam) => Some(RefinementCamera {
            view: cam.view_matrix(),
            projection: cam.projection_matrix(),
            camera_pos: cam.position,
            viewport,
            light_dir,
        }),
        NodeData::OrthographicCamera(cam) => Some(RefinementCamera {
            view: cam.view_matrix(),
            projection: cam.projection_matrix(),
            camera_pos: cam.position,
            viewport,
            light_dir,
        }),
        _ => None,
    }
}

/// Collect the first scene camera into a request camera snapshot.
pub fn scene_refinement_camera(
    graph: &SceneGraph,
    viewport: (f32, f32),
) -> Option<RefinementCamera> {
    let light_dir = scene_light_direction(graph);
    let mut camera_node: Option<NodeId> = None;
    for root in graph.roots() {
        visit_scene_nodes(graph, *root, &mut |node, entry| {
            if camera_node.is_some() {
                return;
            }
            if matches!(
                entry.data,
                NodeData::PerspectiveCamera(_) | NodeData::OrthographicCamera(_)
            ) {
                camera_node = Some(node);
            }
        });
        if camera_node.is_some() {
            break;
        }
    }
    camera_from_node(graph, camera_node?, viewport, light_dir)
}

/// Collect one refinement camera per layout viewport, falling back to the
/// first scene camera when no viewport cameras are bound.
pub fn layout_refinement_cameras(
    graph: &SceneGraph,
    layout: &ViewportLayout,
    viewport_cameras: &crate::viewport::ViewportCameraSet,
) -> Vec<RefinementCamera> {
    let light_dir = scene_light_direction(graph);
    let mut cameras = Vec::new();
    let mut seen = HashSet::new();
    for vp in &layout.viewports {
        let node = viewport_cameras
            .find(vp.id)
            .map(|vc| vc.camera_node)
            .or(vp.camera_node);
        let Some(node) = node else {
            continue;
        };
        let size = (vp.rect.width.max(1) as f32, vp.rect.height.max(1) as f32);
        if let Some(camera) = camera_from_node(graph, node, size, light_dir) {
            let key = camera_identity_key(&camera);
            if seen.insert(key) {
                cameras.push(camera);
            }
        }
    }
    if cameras.is_empty() {
        let fallback_viewport = layout
            .viewports
            .iter()
            .find(|vp| vp.is_active)
            .map(|vp| (vp.rect.width.max(1) as f32, vp.rect.height.max(1) as f32))
            .unwrap_or_else(|| {
                (
                    layout.region.width.max(1) as f32,
                    layout.region.height.max(1) as f32,
                )
            });
        if let Some(camera) = scene_refinement_camera(graph, fallback_viewport) {
            cameras.push(camera);
        }
    }
    cameras
}

fn visit_scene_nodes(graph: &SceneGraph, node: NodeId, f: &mut impl FnMut(NodeId, &NodeEntry)) {
    let Some(entry) = graph.get(node) else {
        return;
    };
    f(node, entry);
    let children = entry.children.clone();
    for child in children {
        visit_scene_nodes(graph, child, f);
    }
}

type GeometryRefineFn = Box<dyn FnMut(&GeometrySpecRequest) -> GeometrySpec>;

enum RefinementProducer {
    Sync(GeometryRefineFn),
    Async,
}

struct RefinementBinding {
    producer: RefinementProducer,
    last_request_key: Option<u64>,
    pending_request: Option<u64>,
}

struct PendingRequest {
    node: NodeId,
    spec_id: u64,
}

/// Result of feeding a geometry-side response back into the runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefinementApplyOutcome {
    /// A new revision was validated and written into the scene node.
    Applied {
        node: NodeId,
        spec_id: u64,
        source_revision: u64,
    },
    /// The response had identical rendering content; the node was not dirtied.
    Unchanged { node: NodeId, spec_id: u64 },
    /// Unknown request id, superseded request, or node no longer matches.
    Stale,
    /// Response `spec_id` did not match the refined document.
    SpecIdMismatch { expected: u64, found: u64 },
    /// Response document failed [`GeometrySpec::validate`].
    InvalidSpec(GeometrySpecError),
}

impl RefinementApplyOutcome {
    pub fn is_applied(&self) -> bool {
        matches!(self, Self::Applied { .. })
    }
}

struct SpecInfo {
    spec_id: u64,
    source_revision: u64,
    content_hash: u64,
    aabb: rc3d_core::Aabb,
}

fn node_spec_info(graph: &SceneGraph, node: NodeId) -> Option<SpecInfo> {
    let entry = graph.get(node)?;
    let NodeData::IndexedFaceSet(ifs) = &entry.data else {
        return None;
    };
    let spec = ifs.geometry_spec.as_ref()?;
    if spec.refinement != RefinementMode::ScreenSpace {
        return None;
    }
    Some(SpecInfo {
        spec_id: spec.spec_id,
        source_revision: spec.source_revision,
        content_hash: spec.content_hash(),
        aabb: spec.aabb(),
    })
}

fn apply_or_reject_returned(
    info: &SpecInfo,
    mut returned: GeometrySpec,
) -> Result<Option<GeometrySpec>, RefinementApplyOutcome> {
    if let Err(err) = returned.validate() {
        return Err(RefinementApplyOutcome::InvalidSpec(err));
    }
    if returned.spec_id == 0 {
        returned.spec_id = info.spec_id;
    } else if returned.spec_id != info.spec_id {
        return Err(RefinementApplyOutcome::SpecIdMismatch {
            expected: info.spec_id,
            found: returned.spec_id,
        });
    }
    if returned.content_hash() == info.content_hash {
        return Ok(None);
    }
    if returned.source_revision == info.source_revision {
        returned.source_revision = info.source_revision.wrapping_add(1);
        returned.invalidate_key_cache();
    }
    Ok(Some(returned))
}

/// Owns the registered geometry-side adapters, asynchronous request queue and
/// camera-settle state machine.
pub struct GeometryRefinementRuntime {
    bindings: HashMap<NodeId, RefinementBinding>,
    pending: HashMap<u64, PendingRequest>,
    outbox: Vec<GeometrySpecRequestDocument>,
    retired_revisions: Vec<(u64, u64)>,
    next_request_id: u64,
    settle_frames: u32,
    still_frames: u32,
    last_view_key: Option<u64>,
    policy: FidelityPolicy,
    last_refined: usize,
    last_enqueued: usize,
}

impl Default for GeometryRefinementRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl GeometryRefinementRuntime {
    /// Default number of still frames before a refined document is requested.
    pub const DEFAULT_SETTLE_FRAMES: u32 = 2;

    pub fn new() -> Self {
        Self {
            bindings: HashMap::new(),
            pending: HashMap::new(),
            outbox: Vec::new(),
            retired_revisions: Vec::new(),
            next_request_id: 1,
            settle_frames: Self::DEFAULT_SETTLE_FRAMES,
            still_frames: 0,
            last_view_key: None,
            policy: FidelityPolicy::default(),
            last_refined: 0,
            last_enqueued: 0,
        }
    }

    pub fn settle_frames(&self) -> u32 {
        self.settle_frames
    }

    pub fn set_settle_frames(&mut self, frames: u32) {
        self.settle_frames = frames;
    }

    pub fn policy(&self) -> FidelityPolicy {
        self.policy
    }

    pub fn set_policy(&mut self, policy: FidelityPolicy) {
        self.policy = policy;
    }

    pub fn last_refined_count(&self) -> usize {
        self.last_refined
    }

    pub fn last_enqueued_count(&self) -> usize {
        self.last_enqueued
    }

    pub fn pending_request_count(&self) -> usize {
        self.pending.len()
    }

    pub fn binding_count(&self) -> usize {
        self.bindings.len()
    }

    /// Register a synchronous geometry-side closure that consumes a request
    /// document and returns a new geometry document.
    pub fn bind_refiner<F>(&mut self, node: NodeId, refine: F)
    where
        F: FnMut(&GeometrySpecRequest) -> GeometrySpec + 'static,
    {
        self.unbind(node);
        self.bindings.insert(
            node,
            RefinementBinding {
                producer: RefinementProducer::Sync(Box::new(refine)),
                last_request_key: None,
                pending_request: None,
            },
        );
    }

    /// Register a node whose refinement requests are dispatched through the
    /// asynchronous queue (`take_requests` / `submit_response`).
    pub fn bind_async(&mut self, node: NodeId) {
        self.unbind(node);
        self.bindings.insert(
            node,
            RefinementBinding {
                producer: RefinementProducer::Async,
                last_request_key: None,
                pending_request: None,
            },
        );
    }

    /// Convenience binding for a NURBS surface adapter.
    pub fn bind_nurbs_surface(&mut self, node: NodeId, surface: NurbsRenderSurface) {
        let builder = NurbsGeometrySpecBuilder::new(surface);
        self.bind_nurbs_builder(node, builder);
    }

    /// Convenience binding for an already-created NURBS adapter.
    pub fn bind_nurbs_builder(&mut self, node: NodeId, builder: NurbsGeometrySpecBuilder) {
        self.bind_refiner(node, move |request| builder.build_spec(request));
    }

    pub fn unbind(&mut self, node: NodeId) -> bool {
        self.cancel_pending_for_node(node);
        self.bindings.remove(&node).is_some()
    }

    pub fn clear(&mut self) {
        self.bindings.clear();
        self.pending.clear();
        self.outbox.clear();
        self.retired_revisions.clear();
        self.last_view_key = None;
        self.still_frames = 0;
        self.last_refined = 0;
        self.last_enqueued = 0;
    }

    /// Force the next frame to treat the view as changed and cancel in-flight
    /// requests so stale responses are ignored.
    pub fn invalidate_views(&mut self) {
        self.last_view_key = None;
        self.still_frames = 0;
        self.pending.clear();
        self.outbox.clear();
        for binding in self.bindings.values_mut() {
            binding.last_request_key = None;
            binding.pending_request = None;
        }
    }

    /// Forget the cached request signature for one node so it is re-evaluated
    /// on the next settled frame.
    pub fn invalidate_node(&mut self, node: NodeId) {
        self.cancel_pending_for_node(node);
        if let Some(binding) = self.bindings.get_mut(&node) {
            binding.last_request_key = None;
        }
    }

    fn cancel_pending_for_node(&mut self, node: NodeId) {
        if let Some(binding) = self.bindings.get_mut(&node) {
            if let Some(id) = binding.pending_request.take() {
                self.pending.remove(&id);
            }
        }
        let pending = &self.pending;
        self.outbox.retain(|doc| pending.contains_key(&doc.request_id));
    }

    /// Requests waiting to be taken by the host transport.
    pub fn requests(&self) -> &[GeometrySpecRequestDocument] {
        &self.outbox
    }

    /// Take all queued asynchronous refinement requests for dispatch.
    pub fn take_requests(&mut self) -> Vec<GeometrySpecRequestDocument> {
        std::mem::take(&mut self.outbox)
    }

    /// Drain `(spec_id, keep_source_revision)` pairs so the render cache can
    /// reclaim decoded documents for superseded revisions.
    pub fn take_retired_revisions(&mut self) -> Vec<(u64, u64)> {
        let mut drained: Vec<(u64, u64)> = Vec::new();
        for (spec_id, keep) in self.retired_revisions.drain(..) {
            if let Some(existing) = drained.iter_mut().find(|(id, _)| *id == spec_id) {
                existing.1 = keep;
            } else {
                drained.push((spec_id, keep));
            }
        }
        drained
    }

    /// Drive the camera-settle state machine for one camera.
    pub fn update_frame(
        &mut self,
        graph: &mut SceneGraph,
        camera: &RefinementCamera,
        quality_scale: f32,
    ) -> usize {
        self.update_frame_multi(graph, std::slice::from_ref(camera), quality_scale)
    }

    /// Drive the camera-settle state machine for multiple viewport cameras.
    ///
    /// Each bound node gets one request per settled frame; when several layout
    /// viewports see the node, the camera with the highest screen-space demand
    /// (smallest world units per pixel at the node bounds center) wins.
    pub fn update_frame_multi(
        &mut self,
        graph: &mut SceneGraph,
        cameras: &[RefinementCamera],
        quality_scale: f32,
    ) -> usize {
        self.drive(graph, cameras, quality_scale, false)
    }

    /// Evaluate every bound node immediately, bypassing the settle counter.
    pub fn refine_now(
        &mut self,
        graph: &mut SceneGraph,
        camera: &RefinementCamera,
        quality_scale: f32,
    ) -> usize {
        self.refine_now_multi(graph, std::slice::from_ref(camera), quality_scale)
    }

    /// Evaluate every bound node immediately for multiple viewport cameras.
    pub fn refine_now_multi(
        &mut self,
        graph: &mut SceneGraph,
        cameras: &[RefinementCamera],
        quality_scale: f32,
    ) -> usize {
        self.drive(graph, cameras, quality_scale, true)
    }

    fn drive(
        &mut self,
        graph: &mut SceneGraph,
        cameras: &[RefinementCamera],
        quality_scale: f32,
        bypass_settle: bool,
    ) -> usize {
        self.last_refined = 0;
        self.last_enqueued = 0;
        if self.bindings.is_empty() || cameras.is_empty() {
            return 0;
        }

        let view_key = cameras_view_key(cameras, quality_scale);
        if bypass_settle {
            self.last_view_key = Some(view_key);
        } else if self.last_view_key != Some(view_key) {
            self.last_view_key = Some(view_key);
            self.still_frames = 0;
            if self.settle_frames > 0 {
                return 0;
            }
        } else if self.settle_frames > 0 {
            self.still_frames = self.still_frames.saturating_add(1);
            if self.still_frames < self.settle_frames {
                return 0;
            }
        }

        let targets: HashSet<NodeId> = self.bindings.keys().copied().collect();
        let model_matrices = collect_model_matrices(graph, &targets, cameras[0].view);
        let policy = self.policy;

        let mut tasks: Vec<(NodeId, u64, GeometrySpecRequest)> = Vec::new();
        for &node in targets.iter() {
            let Some(info) = node_spec_info(graph, node) else {
                continue;
            };
            let Some(&model) = model_matrices.get(&node) else {
                continue;
            };
            let Some(request) = select_request(cameras, model, &info.aabb, policy, quality_scale) else {
                continue;
            };
            let signature = request_signature(&request);
            if let Some(binding) = self.bindings.get(&node) {
                if binding.last_request_key == Some(signature) {
                    continue;
                }
            }
            tasks.push((node, signature, request));
        }

        for (node, signature, request) in tasks {
            let Some(info) = node_spec_info(graph, node) else {
                continue;
            };
            enum Action {
                Sync(GeometrySpec),
                Async,
            }
            let action = {
                let Some(binding) = self.bindings.get_mut(&node) else {
                    continue;
                };
                if binding.last_request_key == Some(signature) {
                    continue;
                }
                match &mut binding.producer {
                    RefinementProducer::Sync(refine) => Action::Sync(refine(&request)),
                    RefinementProducer::Async => {
                        binding.last_request_key = Some(signature);
                        Action::Async
                    }
                }
            };
            match action {
                Action::Sync(returned) => {
                    match apply_or_reject_returned(&info, returned) {
                        Ok(Some(spec)) => {
                            let revision = spec.source_revision;
                            let spec_id = spec.spec_id;
                            if apply_refined_spec(graph, node, spec) {
                                self.retired_revisions.push((spec_id, revision));
                                self.last_refined += 1;
                            }
                        }
                        Ok(None) => {}
                        Err(_) => {}
                    }
                    if let Some(binding) = self.bindings.get_mut(&node) {
                        binding.last_request_key = Some(signature);
                    }
                }
                Action::Async => {
                    let request_id = self.next_request_id;
                    self.next_request_id = self.next_request_id.wrapping_add(1).max(1);
                    if let Some(old) = self
                        .bindings
                        .get_mut(&node)
                        .and_then(|binding| binding.pending_request.replace(request_id))
                    {
                        self.pending.remove(&old);
                    }
                    self.pending.insert(
                        request_id,
                        PendingRequest {
                            node,
                            spec_id: info.spec_id,
                        },
                    );
                    self.outbox.push(GeometrySpecRequestDocument::new(
                        request_id,
                        info.spec_id,
                        request,
                    ));
                    let pending = &self.pending;
                    self.outbox
                        .retain(|doc| pending.contains_key(&doc.request_id));
                    self.last_enqueued += 1;
                }
            }
        }

        self.last_refined
    }

    /// Feed a geometry-side response back into the scene graph.
    ///
    /// Validates schema/indices/attributes, enforces matching `spec_id`,
    /// guarantees a new revision when rendering content changed, updates
    /// legacy mirror siblings and records the retired revision.
    pub fn submit_response(
        &mut self,
        graph: &mut SceneGraph,
        response: GeometrySpecResponseDocument,
    ) -> RefinementApplyOutcome {
        let Some(pending) = self.pending.remove(&response.request_id) else {
            return RefinementApplyOutcome::Stale;
        };
        let Some(binding) = self.bindings.get_mut(&pending.node) else {
            return RefinementApplyOutcome::Stale;
        };
        if binding.pending_request != Some(response.request_id) {
            return RefinementApplyOutcome::Stale;
        }
        binding.pending_request = None;

        let Some(info) = node_spec_info(graph, pending.node) else {
            return RefinementApplyOutcome::Stale;
        };
        if info.spec_id != pending.spec_id {
            return RefinementApplyOutcome::Stale;
        }

        match apply_or_reject_returned(&info, response.spec) {
            Ok(Some(spec)) => {
                let spec_id = spec.spec_id;
                let revision = spec.source_revision;
                if apply_refined_spec(graph, pending.node, spec) {
                    self.retired_revisions.push((spec_id, revision));
                    self.last_refined += 1;
                    RefinementApplyOutcome::Applied {
                        node: pending.node,
                        spec_id,
                        source_revision: revision,
                    }
                } else {
                    RefinementApplyOutcome::Stale
                }
            }
            Ok(None) => RefinementApplyOutcome::Unchanged {
                node: pending.node,
                spec_id: info.spec_id,
            },
            Err(outcome) => outcome,
        }
    }
}

fn select_request(
    cameras: &[RefinementCamera],
    model: Mat4,
    aabb: &rc3d_core::Aabb,
    policy: FidelityPolicy,
    quality_scale: f32,
) -> Option<GeometrySpecRequest> {
    let aabb_valid = aabb.min.x <= aabb.max.x
        && aabb.min.y <= aabb.max.y
        && aabb.min.z <= aabb.max.z;
    let center = if aabb_valid { aabb.center() } else { Vec3::ZERO };
    let mut best: Option<(f32, GeometrySpecRequest)> = None;
    for camera in cameras {
        if aabb_valid && !camera_sees_aabb(camera, model, aabb) {
            continue;
        }
        let request = GeometrySpecRequest {
            mvp: camera.view_projection() * model,
            viewport: camera.viewport,
            camera_pos: camera.camera_pos,
            light_dir: camera.light_dir,
            policy,
            quality_scale,
        };
        let demand = if aabb_valid {
            request.world_units_per_pixel(center)
        } else {
            1.0
        };
        let should_take = match &best {
            None => true,
            Some((best_demand, _)) => demand < *best_demand,
        };
        if should_take {
            best = Some((demand, request));
        }
    }
    best.map(|(_, request)| request)
}

fn camera_sees_aabb(camera: &RefinementCamera, model: Mat4, aabb: &rc3d_core::Aabb) -> bool {
    let vp = camera.view_projection() * model;
    let xs = [aabb.min.x, aabb.max.x];
    let ys = [aabb.min.y, aabb.max.y];
    let zs = [aabb.min.z, aabb.max.z];
    let mut any_front = false;
    let mut min_ndc = [f32::INFINITY; 3];
    let mut max_ndc = [f32::NEG_INFINITY; 3];
    for &x in &xs {
        for &y in &ys {
            for &z in &zs {
                let clip = vp * Vec3::new(x, y, z).extend(1.0);
                if clip.w <= 1e-6 {
                    continue;
                }
                any_front = true;
                let ndc = clip.truncate() / clip.w;
                for axis in 0..3 {
                    min_ndc[axis] = min_ndc[axis].min(ndc[axis]);
                    max_ndc[axis] = max_ndc[axis].max(ndc[axis]);
                }
            }
        }
    }
    if !any_front {
        return false;
    }
    const MARGIN: f32 = 1.1;
    !(max_ndc[0] < -MARGIN
        || min_ndc[0] > MARGIN
        || max_ndc[1] < -MARGIN
        || min_ndc[1] > MARGIN
        || max_ndc[2] < -MARGIN
        || min_ndc[2] > MARGIN)
}

fn quantized_mat4_hash(m: &Mat4, h: &mut impl Hasher) {
    const Q: f32 = 1.0e-4;
    for v in m.to_cols_array() {
        ((v / Q).round() as i64).hash(h);
    }
}

fn camera_identity_key(camera: &RefinementCamera) -> u64 {
    let mut h = DefaultHasher::new();
    quantized_mat4_hash(&camera.view, &mut h);
    quantized_mat4_hash(&camera.projection, &mut h);
    for c in camera.camera_pos.to_array() {
        ((c / 1.0e-4).round() as i64).hash(&mut h);
    }
    ((camera.viewport.0 / 16.0).round() as i64).hash(&mut h);
    ((camera.viewport.1 / 16.0).round() as i64).hash(&mut h);
    h.finish()
}

fn cameras_view_key(cameras: &[RefinementCamera], quality_scale: f32) -> u64 {
    let mut h = DefaultHasher::new();
    cameras.len().hash(&mut h);
    for camera in cameras {
        camera_identity_key(camera).hash(&mut h);
    }
    quality_scale.to_bits().hash(&mut h);
    h.finish()
}

fn request_signature(request: &GeometrySpecRequest) -> u64 {
    let mut h = DefaultHasher::new();
    request.view_key().hash(&mut h);
    request.policy_key().hash(&mut h);
    for c in request.light_dir.to_array() {
        ((c / 1.0e-4).round() as i64).hash(&mut h);
    }
    h.finish()
}

/// Gather the same model matrices the render traversal will assign to the
/// target nodes, including Separator sibling Transform accumulation.
fn collect_model_matrices(
    graph: &SceneGraph,
    targets: &HashSet<NodeId>,
    view: Mat4,
) -> HashMap<NodeId, Mat4> {
    let mut probe = ModelMatrixProbe {
        targets,
        matrices: HashMap::new(),
        model: Mat4::IDENTITY,
        view,
    };
    for &root in graph.roots() {
        rc3d_scene::traversal::scene_traverse(&mut probe, graph, root);
    }
    probe.matrices
}

struct ModelMatrixProbe<'a> {
    targets: &'a HashSet<NodeId>,
    matrices: HashMap<NodeId, Mat4>,
    model: Mat4,
    view: Mat4,
}

impl TraversalMatrices for ModelMatrixProbe<'_> {
    fn model_matrix(&self) -> Mat4 {
        self.model
    }

    fn set_model_matrix(&mut self, matrix: Mat4) {
        self.model = matrix;
    }

    fn view_matrix(&self) -> Mat4 {
        self.view
    }
}

impl SceneVisitor for ModelMatrixProbe<'_> {
    fn separator_policy(&self) -> SeparatorPolicy {
        SeparatorPolicy::FlattenDirectTransforms
    }

    fn visit_node(
        &mut self,
        _graph: &SceneGraph,
        node: NodeId,
        _entry: &NodeEntry,
    ) -> ChildPolicy {
        if self.targets.contains(&node) {
            self.matrices.insert(node, self.model);
        }
        ChildPolicy::Recurse
    }
}

/// Write a refined document back into the scene node, keeping legacy mirror
/// fields and same-scope legacy property siblings in sync.
pub fn apply_refined_spec(graph: &mut SceneGraph, node: NodeId, spec: GeometrySpec) -> bool {
    if spec.validate().is_err() {
        return false;
    }
    let coord_index: Vec<i32> = spec
        .indices
        .chunks_exact(3)
        .flat_map(|tri| [tri[0] as i32, tri[1] as i32, tri[2] as i32, -1])
        .collect();
    let positions: Vec<Vec3> = spec
        .vertices
        .iter()
        .map(|v| Vec3::from_array(v.position))
        .collect();
    let normals: Vec<Vec3> = spec
        .vertices
        .iter()
        .map(|v| Vec3::from_array(v.normal))
        .collect();
    let uvs: Vec<[f32; 2]> = spec.vertices.iter().map(|v| v.texcoord).collect();
    let feature_edges = spec.feature_edges();
    let wire_edges = spec.wire_edges();
    let fidelity = spec.fidelity;

    let Some(entry) = graph.get_mut(node) else {
        return false;
    };
    let NodeData::IndexedFaceSet(ifs) = &mut entry.data else {
        return false;
    };
    ifs.coord_index = coord_index;
    ifs.fidelity = Some(fidelity);
    ifs.feature_edges = feature_edges;
    ifs.wire_edges = wire_edges;
    ifs.geometry_spec = Some(spec);
    entry.dirty_flags |= GEOMETRY;
    let parent = entry.parent;

    if let Some(parent_id) = parent {
        let siblings: Vec<NodeId> = graph
            .get(parent_id)
            .map(|e| e.children.clone())
            .unwrap_or_default();
        let mut updated_coord = false;
        let mut updated_normal = false;
        let mut updated_tex = false;
        for sibling in siblings {
            if sibling == node {
                continue;
            }
            let Some(sibling_entry) = graph.get_mut(sibling) else {
                continue;
            };
            match &mut sibling_entry.data {
                NodeData::Coordinate3(coord) if !updated_coord => {
                    coord.point = positions.clone();
                    sibling_entry.dirty_flags |= GEOMETRY;
                    updated_coord = true;
                }
                NodeData::Normal(normal) if !updated_normal => {
                    normal.vector = normals.clone();
                    sibling_entry.dirty_flags |= GEOMETRY;
                    updated_normal = true;
                }
                NodeData::TextureCoordinate2(tex) if !updated_tex => {
                    tex.point = uvs.clone();
                    sibling_entry.dirty_flags |= GEOMETRY;
                    updated_tex = true;
                }
                _ => {}
            }
        }
    }
    true
}

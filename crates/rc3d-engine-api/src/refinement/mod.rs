//! Runtime screen-space refinement loop for GeometrySpec-backed scene nodes.
//!
//! The renderer consumes only decoded GeometrySpec data. This runtime lives in
//! the composition layer (`rc3d-engine-api`):
//! - observes camera changes (single or multi-viewport) and camera settle,
//! - produces plain-data `GeometrySpecRequestDocument` values,
//! - resolves them either synchronously (in-process closure/NURBS adapter) or
//!   asynchronously through a request/response queue for worker threads, IPC,
//!   pipes or files,
//! - validates and writes refined `GeometrySpec` documents back into the
//!   scene graph, reporting retired revisions so render caches can reclaim them.
//!
//! No renderer type or trait is involved.
//!
//! Layout:
//! - `camera`: camera snapshots and stable view keys.
//! - `apply`: response validation and scene-node document writes.
//! - `runtime`: binding registry, settle state machine and request queue.

mod apply;
mod camera;
mod runtime;

pub use apply::{apply_refined_spec, RefinementApplyOutcome};
pub use camera::{
    camera_from_node, layout_refinement_cameras, scene_light_direction, scene_refinement_camera,
    RefinementCamera,
};
pub use runtime::GeometryRefinementRuntime;

use rc3d_core::geometry_spec::{GeometrySpecRequestDocument, GeometrySpecResponseDocument};

/// Host-supplied transport bridge for asynchronous refinement.
///
/// `Engine::render_with_overlay` drains queued requests into `send` and feeds
/// documents returned by `poll` back through `submit_response` on the same
/// frame, so a host only supplies thread/IPC/file transport.
pub struct RefinementBridge {
    pub send: Box<dyn FnMut(Vec<GeometrySpecRequestDocument>)>,
    pub poll: Box<dyn FnMut() -> Vec<GeometrySpecResponseDocument>>,
}

impl RefinementBridge {
    pub fn new(
        send: impl FnMut(Vec<GeometrySpecRequestDocument>) + 'static,
        poll: impl FnMut() -> Vec<GeometrySpecResponseDocument> + 'static,
    ) -> Self {
        Self {
            send: Box::new(send),
            poll: Box::new(poll),
        }
    }
}

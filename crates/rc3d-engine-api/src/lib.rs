pub mod camera;
pub mod camera_clip;
pub mod camera_view;
pub mod engine;
pub mod gizmo_bind;
pub mod import;
pub mod overlay;
pub mod nav_cube;
pub mod axis_triad;
pub mod viewport;
pub mod world;
pub mod settings;
pub mod background;
pub mod scene_bridge;
pub mod scene_presentation;
pub mod refinement;
pub mod input_state;
pub mod event_route;
pub mod fps_tracker;

pub use camera::{
    CAD_FRAME_MIN_RADIUS, CAD_VIEW_FIT_FACTOR, CameraController, StandardView, ViewPreset,
};
pub use import::{default_scene_loader, import_file, resolve_file_nodes};
pub use engine::{Engine, OverlayPointerPhase};
pub use event_route::{EventRouteOpts, EventRouteResult};
pub use overlay::{OverlayCorner, OverlayViewport, OVERLAY_NAV_CUBE};
pub use nav_cube::{
    build_overlay as build_nav_cube_overlay, hit_test as nav_cube_hit_test,
    set_label_size as set_nav_cube_label_size, sync_overlay as sync_nav_cube_overlay,
    NavCubeHit, NavCubeLabels, NavFace, NAV_CUBE_LABEL_SIZE, NAV_CUBE_MARGIN,
    NAV_CUBE_ORBIT_SCALE, NAV_CUBE_ORTHO_HALF, NAV_CUBE_SIZE,
};
pub use axis_triad::{
    build_overlay as build_axis_triad_overlay, set_label_size as set_axis_triad_label_size,
    AXIS_TRIAD_LABEL_SIZE, AXIS_TRIAD_MARGIN, AXIS_TRIAD_SIZE, OVERLAY_AXIS_TRIAD,
};
pub use gizmo_bind::{
    camera_node_view_proj, find_transform_for_selection, scene_pick_matrices,
    sync_gizmo_from_selection, viewport_pick_matrices,
};
pub use viewport::{collect_stereo_eyes, ViewportCamera, ViewportCameraSet};
pub use world::World;
pub use scene_bridge::DynamicSurface;
pub use scene_presentation::{
    apply_scene_presentation, HighContrastPreset, LightPreset, MaterialPreset,
    SceneCameraPreset, ScenePresentationConfig,
};
pub use refinement::{
    apply_refined_spec, camera_from_node, layout_refinement_cameras, scene_light_direction,
    scene_refinement_camera, GeometryRefinementRuntime, RefinementApplyOutcome, RefinementBridge,
    RefinementCamera,
};
pub use rc3d_core::geometry_spec::{
    GeometrySpecRequestDocument, GeometrySpecResponseDocument,
};
pub use input_state::InputState;
pub use fps_tracker::FpsTracker;

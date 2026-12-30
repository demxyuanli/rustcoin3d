use std::sync::{Arc, Mutex};

use rc3d_core::aabb::Aabb;
use rc3d_core::NodeId;
use rc3d_engine_api::background::BackgroundSettings;
use rc3d_engine_api::{
    build_nav_cube_overlay, sync_nav_cube_overlay, Engine, NavCubeLabels, NAV_CUBE_MARGIN,
    NAV_CUBE_SIZE, OVERLAY_NAV_CUBE,
};
use rc3d_render::viewport::ViewportRect;
use rc3d_render::{GridKind, GridPlane, GridSettings, ReferencePlanesSettings};
use rc3d_scene::node_data::*;

use crate::i18n::{standard_view_label, t, tf, Locale};
use crate::viewer::{
    ClipAxis, DisplayPreset, ProjectionMode, StatusMsg, ViewerAction, ViewerState, ViewportBg,
};
use crate::viewer_camera::{
    apply_standard_view, camera_frame, fit_all, set_projection, viewport_aspect,
};
use crate::viewer_scene::{
    bbox_result_text, build_bbox_annotation, build_tree_skeleton, collect_geometry_leaves,
    leaf_kept_by_selection, node_effectively_hidden, section_widget, section_widget_lines,
    section_widget_triangles,
    selection_label, selection_stats_lines, update_clip_node, TreeEntry, TreeSkeletonEntry,
};

#[derive(Clone, Copy, PartialEq, Eq)]
struct ClipSnapshot {
    enabled: bool,
    axis: ClipAxis,
    offset_bits: u32,
    flip: bool,
    cap: bool,
    hatch: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct GridSnapshot {
    enabled: bool,
    plane: GridPlane,
    kind: GridKind,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct RefPlanesSnapshot {
    enabled: bool,
    xy: bool,
    xz: bool,
    yz: bool,
}

struct SettingsSnapshot {
    locale: Locale,
    display: DisplayPreset,
    projection: ProjectionMode,
    grid: bool,
    grid_plane: GridPlane,
    grid_kind: GridKind,
    nav_cube: bool,
    bg: ViewportBg,
    nav_cube_hover_slot: Option<u32>,
    nav_cube_rect_px: Option<[u32; 4]>,
    pixels_per_point: f32,
    ref_planes: bool,
    ref_plane_xy: bool,
    ref_plane_xz: bool,
    ref_plane_yz: bool,
    origin_trihedron: bool,
    shadows: bool,
    clip_enabled: bool,
    clip_axis: ClipAxis,
    clip_offset: f32,
    clip_flip: bool,
    clip_cap: bool,
    clip_hatch: bool,
    clip_object_material: bool,
    clip_contours: bool,
    clip_contour_width: f32,
    section_plane_opacity: f32,
    auto_measure_bbox: bool,
}

pub(crate) struct ViewerRuntime {
    clip_node: Option<NodeId>,
    anim_root: Option<NodeId>,
    debug_overlay_root: Option<NodeId>,
    scene_bounds: Option<Aabb>,
    applied_display: Option<DisplayPreset>,
    applied_projection: Option<ProjectionMode>,
    applied_grid: Option<GridSnapshot>,
    applied_ref_planes: Option<RefPlanesSnapshot>,
    applied_bg: Option<ViewportBg>,
    applied_trihedron: Option<bool>,
    applied_shadows: Option<bool>,
    applied_clip: Option<ClipSnapshot>,
    shot_counter: u32,
    tree_skeleton: Vec<TreeSkeletonEntry>,
    tree_ready: bool,
    stats_ready: bool,
    cached_selection: Option<Option<NodeId>>,
    cached_stats: Vec<String>,
    applied_locale: Option<Locale>,
    applied_auto_bbox_measure: bool,
}

impl ViewerRuntime {
    pub(crate) fn new() -> Self {
        Self {
            clip_node: None,
            anim_root: None,
            debug_overlay_root: None,
            scene_bounds: None,
            applied_display: None,
            applied_projection: Some(ProjectionMode::Orthographic),
            applied_grid: None,
            applied_ref_planes: None,
            applied_bg: None,
            applied_trihedron: None,
            applied_shadows: None,
            applied_clip: None,
            shot_counter: 1,
            tree_skeleton: Vec::new(),
            tree_ready: false,
            stats_ready: false,
            cached_selection: None,
            cached_stats: Vec::new(),
            applied_locale: None,
            applied_auto_bbox_measure: false,
        }
    }

    pub(crate) fn reset_for_new_scene(&mut self) {
        self.clip_node = None;
        self.anim_root = None;
        self.debug_overlay_root = None;
        self.scene_bounds = None;
        self.tree_skeleton.clear();
        self.tree_ready = false;
        self.stats_ready = false;
        self.cached_selection = None;
        self.cached_stats.clear();
        self.applied_locale = None;
        self.applied_auto_bbox_measure = false;
    }

    pub(crate) fn bind_scene(
        &mut self,
        clip_node: NodeId,
        anim_root: NodeId,
        debug_overlay_root: NodeId,
        scene_bounds: Option<Aabb>,
    ) {
        self.clip_node = Some(clip_node);
        self.anim_root = Some(anim_root);
        self.debug_overlay_root = Some(debug_overlay_root);
        self.scene_bounds = scene_bounds;
        self.applied_display = None;
        self.applied_projection = Some(ProjectionMode::Orthographic);
        self.applied_grid = None;
        self.applied_ref_planes = None;
        self.applied_trihedron = None;
        self.applied_shadows = None;
        self.applied_clip = None;
        self.tree_skeleton.clear();
        self.tree_ready = false;
        self.stats_ready = false;
        self.cached_selection = None;
        self.cached_stats.clear();
        self.applied_locale = None;
        self.applied_auto_bbox_measure = false;
    }

    pub(crate) fn sync(&mut self, engine: &mut Engine, shared: &Arc<Mutex<ViewerState>>) {
        let (actions, snap) = {
            let mut state = shared.lock().expect("viewer state lock");
            let snap = SettingsSnapshot {
                locale: state.locale,
                display: state.display,
                projection: state.projection,
                grid: state.grid,
                grid_plane: state.grid_plane,
                grid_kind: state.grid_kind,
                nav_cube: state.nav_cube,
                bg: state.bg,
                nav_cube_hover_slot: state.nav_cube_hover_slot,
                nav_cube_rect_px: state.nav_cube_rect_px,
                pixels_per_point: state.pixels_per_point,
                ref_planes: state.ref_planes,
                ref_plane_xy: state.ref_plane_xy,
                ref_plane_xz: state.ref_plane_xz,
                ref_plane_yz: state.ref_plane_yz,
                origin_trihedron: state.origin_trihedron,
                shadows: state.shadows,
                clip_enabled: state.clip_enabled,
                clip_axis: state.clip_axis,
                clip_offset: state.clip_offset,
                clip_flip: state.clip_flip,
                clip_cap: state.clip_cap,
                clip_hatch: state.clip_hatch,
                clip_object_material: state.clip_object_material,
                clip_contours: state.clip_contours,
                clip_contour_width: state.clip_contour_width,
                section_plane_opacity: state.section_plane_opacity,
                auto_measure_bbox: state.auto_measure_bbox,
            };
            (std::mem::take(&mut state.pending), snap)
        };

        for action in actions {
            self.apply_action(engine, shared, action);
        }

        if self.applied_locale != Some(snap.locale) {
            self.applied_locale = Some(snap.locale);
            self.stats_ready = false;
            self.cached_selection = None;
            self.tree_ready = false;
        }

        if self.applied_display != Some(snap.display) {
            engine.set_display_mode(snap.display.mode());
            self.applied_display = Some(snap.display);
        }

        if self.applied_bg != Some(snap.bg) {
            let bg = match snap.bg {
                ViewportBg::Light => BackgroundSettings::mayo_light_gradient(),
                ViewportBg::Dark => BackgroundSettings::mayo_dark_gradient(),
                ViewportBg::Mayo => BackgroundSettings::mayo_cad_gradient(),
            };
            engine.set_background(bg);
            self.applied_bg = Some(snap.bg);
        }

        if self.applied_projection != Some(snap.projection) {
            set_projection(engine, snap.projection);
            self.applied_projection = Some(snap.projection);
        }

        let grid = GridSnapshot {
            enabled: snap.grid,
            plane: snap.grid_plane,
            kind: snap.grid_kind,
        };
        if self.applied_grid != Some(grid) {
            if let Some(renderer) = engine.renderer.as_mut() {
                if snap.grid {
                    let settings =
                        grid_settings(snap.grid_kind, snap.grid_plane, self.scene_bounds.as_ref());
                    renderer.set_grid_settings(settings);
                }
                renderer.set_grid_enabled(snap.grid);
            }
            self.applied_grid = Some(grid);
        }

        self.sync_nav_cube(engine, &snap);

        let ref_planes = RefPlanesSnapshot {
            enabled: snap.ref_planes,
            xy: snap.ref_plane_xy,
            xz: snap.ref_plane_xz,
            yz: snap.ref_plane_yz,
        };
        if self.applied_ref_planes != Some(ref_planes) {
            if let Some(renderer) = engine.renderer.as_mut() {
                renderer.set_reference_planes(ReferencePlanesSettings {
                    enabled: ref_planes.enabled,
                    show_xy: ref_planes.xy,
                    show_xz: ref_planes.xz,
                    show_yz: ref_planes.yz,
                    half_extent: 50.0,
                    fill_opacity: 0.12,
                    auto_fit: true,
                });
            }
            self.applied_ref_planes = Some(ref_planes);
        }

        if self.applied_trihedron != Some(snap.origin_trihedron) {
            if let Some(renderer) = engine.renderer.as_mut() {
                renderer.set_origin_trihedron_auto_fit(snap.origin_trihedron);
                renderer.set_show_origin_trihedron(snap.origin_trihedron);
            }
            self.applied_trihedron = Some(snap.origin_trihedron);
        }

        if self.applied_shadows != Some(snap.shadows) {
            if let Some(renderer) = engine.renderer.as_mut() {
                renderer.set_shadows_enabled(snap.shadows);
                renderer.set_omni_shadows(snap.shadows);
            }
            self.applied_shadows = Some(snap.shadows);
        }

        let clip = ClipSnapshot {
            enabled: snap.clip_enabled,
            axis: snap.clip_axis,
            offset_bits: snap.clip_offset.to_bits(),
            flip: snap.clip_flip,
            cap: snap.clip_cap,
            hatch: snap.clip_hatch,
        };
        if let Some(renderer) = engine.renderer.as_mut() {
            renderer.set_section_cap_object_material(snap.clip_object_material);
            renderer.set_section_contours_enabled(snap.clip_contours);
            renderer.set_section_contour_width(snap.clip_contour_width);
        }
        if self.applied_clip != Some(clip) {
            if let Some(node) = self.clip_node {
                let bounds = self.scene_bounds.clone();
                update_clip_node(
                    &mut engine.world.graph,
                    node,
                    bounds.as_ref(),
                    snap.clip_enabled,
                    snap.clip_axis,
                    snap.clip_offset,
                    snap.clip_flip,
                    snap.clip_cap,
                    snap.clip_hatch,
                );
            }
            self.applied_clip = Some(clip);
        }

        if snap.auto_measure_bbox && !self.applied_auto_bbox_measure {
            if let (Some(root), Some(bounds)) = (self.anim_root, self.scene_bounds.clone()) {
                if let Some(set) = build_bbox_annotation(&bounds, Some(&bounds)) {
                    let child = engine
                        .world
                        .graph
                        .add_child(root, NodeData::AnnotationSet(set));
                    if let Some(entry) = engine.world.graph.get_mut(child) {
                        entry.name = Some("ViewerMeasure".to_string());
                    }
                    self.applied_auto_bbox_measure = true;
                    set_status(shared, bbox_result_text(&bounds));
                }
            }
        }

        if !self.tree_ready {
            if let Some(root) = self.anim_root {
                let mut skip = Vec::new();
                if let Some(overlay) = self.debug_overlay_root {
                    skip.push(overlay);
                }
                if let Some(clip_node) = self.clip_node {
                    skip.push(clip_node);
                }
                let skeleton =
                    build_tree_skeleton(&engine.world.graph, root, &skip, snap.locale);
                if !skeleton.is_empty() {
                    self.tree_skeleton = skeleton;
                    self.tree_ready = true;
                }
            }
        }

        let selected_ids: Vec<NodeId> = engine
            .world
            .graph
            .selected_nodes()
            .iter()
            .copied()
            .collect();
        let first_selected = selected_ids.first().copied();
        if self.cached_selection != Some(first_selected) {
            self.cached_selection = Some(first_selected);
            self.cached_stats = match first_selected {
                Some(node) => selection_stats_lines(&engine.world.graph, node, snap.locale),
                None => Vec::new(),
            };
        }
        let entries: Vec<TreeEntry> = self
            .tree_skeleton
            .iter()
            .map(|entry| TreeEntry {
                node: entry.node,
                label: entry.label.clone(),
                depth: entry.depth,
                hidden: node_effectively_hidden(&engine.world.graph, entry.node, &engine.hidden_nodes),
            })
            .collect();

        let scene_stats = if self.stats_ready {
            None
        } else {
            self.stats_ready = true;
            Some(crate::cli::scene_stats_line(&engine.world.graph, snap.locale))
        };

        let selected_label = selection_label(&engine.world.graph, &selected_ids, snap.locale);
        let hidden_count = engine.hidden_nodes.len().to_string();
        let selection_info = tf(
            snap.locale,
            "selection.info",
            &[("sel", &selected_label), ("n", &hidden_count)],
        );
        let selection_stats = self.cached_stats.clone();
        let frame = camera_frame(engine);
        let region = engine.scene_region();
        let pick_rect = (
            region.x as f32,
            region.y as f32,
            region.width.max(1) as f32,
            region.height.max(1) as f32,
        );
        let bounds_snapshot = self.scene_bounds.clone();
        let (hovered, dragging) = {
            let mut state = shared.lock().expect("viewer state lock");
            state.selection_info = selection_info;
            state.selection_stats = selection_stats;
            state.selected = first_selected;
            state.scene_bounds = bounds_snapshot;
            state.cam_frame = frame;
            state.tree_entries = entries;
            if let Some(stats) = scene_stats {
                state.scene_stats = stats;
            }
            state.pick_rect = pick_rect;
            (state.section_hovered, state.section_drag)
        };

        engine.overlay_line_batches.clear();
        engine.overlay_triangle_batches.clear();
        if snap.clip_enabled {
            if let Some(bounds) = self.scene_bounds.as_ref() {
                if let Some(widget) =
                    section_widget(snap.clip_axis, snap.clip_offset, snap.clip_flip, bounds)
                {
                    let border = if hovered || dragging {
                        [1.0, 0.85, 0.2, 1.0]
                    } else {
                        [0.25, 0.85, 0.95, 1.0]
                    };
                    let alpha = snap.section_plane_opacity.clamp(0.0, 1.0);
                    let fill = [border[0], border[1], border[2], alpha];
                    engine
                        .overlay_triangle_batches
                        .push((section_widget_triangles(&widget), fill));
                    engine
                        .overlay_line_batches
                        .push((section_widget_lines(&widget), border));
                }
            }
        }
    }

    fn sync_nav_cube(&mut self, engine: &mut Engine, snap: &SettingsSnapshot) {
        let labels = nav_cube_labels(snap.locale);
        if engine.overlay_viewport(OVERLAY_NAV_CUBE).is_none() {
            engine.add_overlay_viewport(build_nav_cube_overlay(&labels));
        }
        let rect = nav_cube_rect(engine, snap);
        if let Some(ov) = engine.overlay_viewport_mut(OVERLAY_NAV_CUBE) {
            ov.enabled = snap.nav_cube;
            ov.clear_color = [0.0, 0.0, 0.0, 0.0];
            ov.rect = rect;
            sync_nav_cube_overlay(ov, &labels, snap.nav_cube_hover_slot);
        }
    }

    fn apply_action(
        &mut self,
        engine: &mut Engine,
        shared: &Arc<Mutex<ViewerState>>,
        action: ViewerAction,
    ) {
        match action {
            ViewerAction::FitAll => {
                let Some(bounds) = self.scene_bounds.clone() else {
                    set_status(shared, StatusMsg::FitNoBounds);
                    return;
                };
                let aspect = viewport_aspect(engine);
                let projection = shared.lock().expect("viewer state lock").projection;
                fit_all(&mut engine.controller, &bounds, aspect, projection);
                set_status(shared, StatusMsg::FitAll);
            }
            ViewerAction::StandardView(view) => {
                let Some(bounds) = self.scene_bounds.clone() else {
                    return;
                };
                let aspect = viewport_aspect(engine);
                let (projection, locale) = {
                    let state = shared.lock().expect("viewer state lock");
                    (state.projection, state.locale)
                };
                apply_standard_view(&mut engine.controller, view, &bounds, aspect, projection);
                set_status(
                    shared,
                    StatusMsg::View(standard_view_label(locale, view).to_string()),
                );
            }
            ViewerAction::SetViewFromDirection(dir) => {
                engine.set_view_from_direction(dir);
            }
            ViewerAction::Orbit { yaw, pitch } => {
                engine.orbit_view(yaw, pitch);
            }
            ViewerAction::Zoom(delta) => {
                engine.controller.zoom(delta);
                set_status(
                    shared,
                    if delta >= 0.0 {
                        StatusMsg::ZoomIn
                    } else {
                        StatusMsg::ZoomOut
                    },
                );
            }
            ViewerAction::Turn(delta) => {
                engine.controller.orbit(delta, 0.0);
                set_status(
                    shared,
                    if delta <= 0.0 {
                        StatusMsg::TurnCcw
                    } else {
                        StatusMsg::TurnCw
                    },
                );
            }
            ViewerAction::HideSelection => {
                let selected: Vec<NodeId> = engine
                    .world
                    .graph
                    .selected_nodes()
                    .iter()
                    .copied()
                    .collect();
                if selected.is_empty() {
                    set_status(shared, StatusMsg::HideNone);
                } else {
                    for node in selected {
                        engine.hidden_nodes.insert(node);
                    }
                    set_status(shared, StatusMsg::HiddenSelection);
                }
            }
            ViewerAction::ShowAll => {
                engine.hidden_nodes.clear();
                set_status(shared, StatusMsg::ShowAll);
            }
            ViewerAction::IsolateSelection => {
                let selected: Vec<NodeId> = engine
                    .world
                    .graph
                    .selected_nodes()
                    .iter()
                    .copied()
                    .collect();
                if selected.is_empty() {
                    set_status(shared, StatusMsg::IsolateNone);
                    return;
                }
                if let Some(root) = self.anim_root {
                    let mut leaves = Vec::new();
                    let mut skip = Vec::new();
                    if let Some(overlay) = self.debug_overlay_root {
                        skip.push(overlay);
                    }
                    if let Some(clip) = self.clip_node {
                        skip.push(clip);
                    }
                    collect_geometry_leaves(&engine.world.graph, root, &skip, &mut leaves);
                    let mut hidden = std::collections::HashSet::new();
                    for leaf in leaves {
                        if !leaf_kept_by_selection(&engine.world.graph, leaf, &selected) {
                            hidden.insert(leaf);
                        }
                    }
                    engine.hidden_nodes = hidden;
                    set_status(shared, StatusMsg::IsolatedSelection);
                }
            }
            ViewerAction::ClearSelection => {
                engine.world.graph.clear_selection();
                set_status(shared, StatusMsg::SelectionCleared);
            }
            ViewerAction::SaveImage => {
                let path = self.save_view_image(engine);
                match path {
                    Some(path) => set_status(shared, StatusMsg::SavedView(path)),
                    None => set_status(shared, StatusMsg::SaveFailed),
                }
            }
            ViewerAction::HideNode(node) => {
                engine.hidden_nodes.insert(node);
                let label = node_label(engine, node);
                set_status(shared, StatusMsg::HiddenNode(label));
            }
            ViewerAction::ShowNode(node) => {
                let mut cur = Some(node);
                while let Some(id) = cur {
                    engine.hidden_nodes.remove(&id);
                    cur = engine.world.graph.parent(id);
                }
                let label = node_label(engine, node);
                set_status(shared, StatusMsg::ShownNode(label));
            }
            ViewerAction::SelectNode(node) => {
                engine.world.graph.clear_selection();
                engine.world.graph.select(node);
                let label = node_label(engine, node);
                set_status(shared, StatusMsg::SelectedNode(label));
            }
            ViewerAction::ClearMeasurements => {
                let mut removed = 0usize;
                if let Some(root) = self.anim_root {
                    let ids: Vec<NodeId> = engine
                        .world
                        .graph
                        .children(root)
                        .map(|children| {
                            children
                                .iter()
                                .copied()
                                .filter(|id| {
                                    engine
                                        .world
                                        .graph
                                        .get(*id)
                                        .and_then(|entry| entry.name.as_deref())
                                        == Some("ViewerMeasure")
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    for id in ids {
                        engine.world.graph.remove(id);
                        removed += 1;
                    }
                }
                set_status(shared, StatusMsg::ClearedMeasurements(removed));
            }
        }
    }

    fn save_view_image(&mut self, engine: &mut Engine) -> Option<String> {
        engine.render();
        let draw_calls = engine.world.cached_draw_calls.clone();
        let (width, height) = {
            let renderer = engine.renderer.as_ref()?;
            (renderer.config.width.max(1), renderer.config.height.max(1))
        };
        let renderer = engine.renderer.as_mut()?;
        let (w, h, pixels) =
            renderer.render_to_image(&draw_calls, &engine.world.graph, width, height);
        let path = loop {
            let candidate = format!("import_viewer_view_{:03}.png", self.shot_counter);
            self.shot_counter += 1;
            if !std::path::Path::new(&candidate).exists() {
                break candidate;
            }
        };
        image::save_buffer(&path, &pixels, w, h, image::ExtendedColorType::Rgba8).ok()?;
        Some(path)
    }
}

fn node_label(engine: &Engine, node: NodeId) -> String {
    engine
        .world
        .graph
        .get(node)
        .and_then(|entry| entry.name.clone())
        .unwrap_or_else(|| format!("{:?}", node))
}

fn nice_step(raw: f32) -> f32 {
    if !raw.is_finite() || raw <= 0.0 {
        return 0.1;
    }
    let exp = raw.log10().floor();
    let base = 10f32.powf(exp);
    let frac = raw / base;
    let mult = if frac < 1.5 {
        1.0
    } else if frac < 3.5 {
        2.0
    } else if frac < 7.5 {
        5.0
    } else {
        10.0
    };
    mult * base
}

fn nav_cube_labels(loc: Locale) -> NavCubeLabels {
    let mut labels = NavCubeLabels::default();
    labels.front = t(loc, "nav.front").to_string();
    labels.back = t(loc, "nav.back").to_string();
    labels.top = t(loc, "nav.top").to_string();
    labels.bottom = t(loc, "nav.bottom").to_string();
    labels.left = t(loc, "nav.left").to_string();
    labels.right = t(loc, "nav.right").to_string();
    labels
}

fn nav_cube_rect(engine: &Engine, snap: &SettingsSnapshot) -> ViewportRect {
    if let Some([x, y, w, h]) = snap.nav_cube_rect_px {
        return ViewportRect {
            x,
            y,
            width: w.max(1),
            height: h.max(1),
        };
    }
    let region = engine.scene_region();
    let ppp = snap.pixels_per_point.max(0.5);
    let size = (NAV_CUBE_SIZE * ppp).round().max(1.0) as u32;
    let margin = (NAV_CUBE_MARGIN * ppp).round().max(1.0) as u32;
    let x = region
        .x
        .saturating_add(region.width.saturating_sub(size.saturating_add(margin)));
    let y = region.y.saturating_add(margin);
    ViewportRect {
        x,
        y,
        width: size.min(region.width.max(1)),
        height: size.min(region.height.max(1)),
    }
}

fn grid_settings(kind: GridKind, plane: GridPlane, bounds: Option<&Aabb>) -> GridSettings {
    let rectangular = kind == GridKind::Rectangular;
    let mut settings = GridSettings {
        kind,
        plane,
        auto_fit: rectangular,
        fill_viewport: rectangular,
        major_every: 5,
        color_base: [0.14, 0.17, 0.22, 0.88],
        color_tenth: [0.34, 0.38, 0.45, 0.55],
        ..GridSettings::default()
    };
    if !rectangular {
        if let Some(bounds) = bounds {
            let (u, v, _, _) = plane.basis();
            let center = bounds.center();
            settings.circular_origin = [center.dot(u), center.dot(v)];
            let reach = (bounds.size().length() * 0.5).max(1.0e-3);
            settings.circular_radius = reach * 1.5;
            settings.circular_radius_step = nice_step(reach * 0.5 / 8.0);
            settings.circular_divisions = 12;
        }
    }
    settings
}

fn set_status(shared: &Arc<Mutex<ViewerState>>, msg: StatusMsg) {
    shared.lock().expect("viewer state lock").status = msg;
}

use rc3d_actions::Action;
use rc3d_actions::SectionPlaneAction;
use rc3d_core::NodeId;
use rc3d_render::render_action::DrawCall;
use rc3d_render::viewport::LayoutMode;
use rc3d_render::FrameStats;

use super::{pump_refinement_bridge_fields, reclaim_retired_spec_revisions, Engine};
use crate::world::World;

impl Engine {
    /// Render a single frame.
    ///
    /// Evaluates engines, resets the collector, updates camera nodes from
    /// controller state, traverses the scene graph, and submits draw calls
    /// to the GPU.
    pub fn render(&mut self) -> FrameStats {
        self.render_with_overlay(None)
    }

    /// Render a frame and optionally composite a post-swapchain overlay (egui).
    pub fn render_with_overlay(
        &mut self,
        post_overlay: Option<&mut dyn FnMut(&mut wgpu::CommandEncoder, &wgpu::TextureView)>,
    ) -> FrameStats {
        // Advance smoothed camera input / fly-to animations before any camera
        // node or overlay viewport is updated for this frame.
        self.advance_camera_motion();
        // Keep clip planes around the current scene AABB so zoom-in cannot
        // slice a large assembly with a distance-only near plane.
        self.sync_camera_clip_bounds();
        // Extract pre-render hook to avoid borrow conflict with renderer
        let mut pre_hook = self.pre_render_hook.take();
        self.render_overlay_viewports();
        let renderer = self.renderer.as_mut().expect("renderer not initialized");
        renderer.set_compositor(&self.compositor);

        // CAD look before collector so HiddenLine / edges affect this frame's draw list.
        // Pass flags are applied again after update_tier in the frame scheduler.
        renderer.reapply_cad_tier_constraints();
        renderer.apply_compositor_cad_look();

        // 2. Evaluate engines (animation, simulation, etc.)
        self.world.evaluate_engines();

        if crate::import::resolve_file_nodes(&mut self.world.graph) > 0 {
            self.world.collector.invalidate_mesh_cache();
        }

        // 3. Set materials on renderer (so shader lookups work during draw)
        renderer.set_materials(self.world.materials.clone());

        let dm = renderer.display_mode();

        // 5. Update camera nodes from controller state
        let aspect = renderer
            .viewport_layout()
            .active()
            .map(|v| v.rect.aspect())
            .filter(|a| a.is_finite() && *a > 1.0e-4)
            .unwrap_or_else(|| {
                renderer.config.width as f32 / renderer.config.height.max(1) as f32
            });
        let quad_pack = renderer.viewport_layout().layout_mode == LayoutMode::Quad
            && self.viewport_cameras.cameras.len() >= 4;

        // Legacy path: copy the main orbit onto every camera node.
        // Skip when the four-view pack owns distinct cameras.
        if !quad_pack {
            let roots: Vec<NodeId> = self.world.graph.roots().to_vec();
            for &root in &roots {
                self.controller
                    .update_camera_recursive(&mut self.world.graph, root, aspect);
            }
        }

        // Viewport-camera path: update cameras bound to specific viewports
        let layout = renderer.viewport_layout();
        self.viewport_cameras.update_all(&mut self.world.graph, layout);

        // CAD camera headlight: keep camera-relative directional lights on the
        // current view travel direction before traversal collects lights.
        if !self.camera_relative_lights.is_empty() {
            let eye = self.controller.eye_position();
            let forward = (self.controller.target - eye).normalize_or_zero();
            if forward.length_squared() > 0.5 {
                let nodes = self.camera_relative_lights.clone();
                let mut any_changed = false;
                for node in nodes {
                    let mut changed = false;
                    if let Some(entry) = self.world.graph.get_mut(node) {
                        if let rc3d_scene::NodeData::DirectionalLight(light) = &mut entry.data {
                            if light.direction != forward {
                                light.direction = forward;
                                changed = true;
                            }
                        }
                    }
                    if changed {
                        rc3d_render::dirty_flags::mark_node_dirty(
                            &mut self.world.graph,
                            node,
                            rc3d_scene::node_entry::dirty_flags::TRANSFORM,
                        );
                        any_changed = true;
                    }
                }
                if any_changed {
                    self.traversal_cache_valid = false;
                }
            }
        }

        let graph_state_rev = self.world.graph.state_revision();
        let graph_ptr = &self.world.graph as *const rc3d_scene::SceneGraph as usize;
        let scene_changed = !self.traversal_cache_valid
            || self.world.graph.has_any_dirty()
            || graph_state_rev != self.last_traversal_state_rev;

        // 5a. Screen-space refinement loop: camera change -> GeometrySpecRequest
        // -> geometry-side adapter -> new GeometrySpec written back to the node.
        // Skip camera collection entirely when no node is bound to the runtime.
        if self.geometry_refinement.binding_count() > 0 {
            let refinement_cameras = crate::refinement::layout_refinement_cameras(
                &self.world.graph,
                layout,
                &self.viewport_cameras,
            );
            if !refinement_cameras.is_empty() {
                let quality_scale = if renderer.adaptive_is_low() { 2.0 } else { 1.0 };
                self.geometry_refinement.update_frame_multi(
                    &mut self.world.graph,
                    &refinement_cameras,
                    quality_scale,
                );
            }
        }
        pump_refinement_bridge_fields(
            &mut self.geometry_refinement,
            &mut self.world.graph,
            &mut self.refinement_bridge,
        );
        reclaim_retired_spec_revisions(
            &mut self.geometry_refinement,
            &mut self.world.collector,
        );

        // 5b. Update LOD levels based on camera distance. LOD selection only
        // changes when the graph or the camera eye moved; avoid walking the
        // whole tree on static frames.
        let lod_cam_pos = self.controller.eye_position();
        if scene_changed || lod_cam_pos != self.last_lod_camera_pos {
            self.last_lod_camera_pos = lod_cam_pos;
            self.world.graph.update_lod_levels(lod_cam_pos);
        }

        // Stereo eyes are resolved before traversal so the static-frame fast path
        // can stay conservative for multi-view rendering. Cache by graph revision
        // and surface extent (aspect affects eye frusta).
        let (sw, sh) = (renderer.config.width, renderer.config.height);
        let stereo_key = (graph_ptr, self.world.graph.state_revision(), sw, sh);
        let stereo_eyes = if quad_pack {
            None
        } else {
            if stereo_key != self.stereo_eyes_key {
                self.stereo_eyes_key = stereo_key;
                self.stereo_eyes_cache =
                    crate::viewport::collect_stereo_eyes(&self.world.graph, sw, sh);
            }
            self.stereo_eyes_cache.clone()
        };
        let stereo_pack = stereo_eyes.is_some();

        // Static-frame fast path: when nothing can change the traversal output,
        // reuse cached draw calls and skip reset/traverse/markup/section/light work.
        let static_skip = !quad_pack
            && !stereo_pack
            && self.traversal_cache_valid
            && !self.world.graph.has_any_dirty()
            && self.world.graph.state_revision() == self.last_traversal_state_rev
            && self.hidden_nodes == self.last_traversal_hidden
            && self.world.materials.state_id() == self.last_traversal_materials_rev
            && dm == self.last_traversal_display_mode
            && renderer.ghost_unselected == self.last_traversal_ghost.0
            && renderer.ghost_opacity.to_bits() == self.last_traversal_ghost.1
            && renderer.xray_mode == self.last_traversal_xray
            && self.world.collector.cache_revision() == self.last_traversal_collector_cache_rev;

        if !static_skip {
            // 4. Reset collector for this frame
            self.world.reset_collector(dm);
            self.world.collector.set_hidden_nodes(&self.hidden_nodes);

            // 6. Traverse scene graph to populate draw calls
            self.world.traverse_all_roots();

            // 7. (reserved for future use)

            // 8. Collect markup overlay vertices (annotations, text, dimensions)
            let markup_root = self.world.graph.roots().first().copied().unwrap_or_default();
            renderer.collect_markup_vertices(&self.world.graph, markup_root);

            // 9. Transfer light sets from collector to renderer
            let light_sets = std::mem::take(&mut self.world.collector.light_sets);
            renderer.set_light_sets(light_sets);
            renderer.set_light_probe(
                self.world.collector.light_probe_sh,
                self.world.collector.light_probe_intensity,
            );

            // 9b. Collect section planes from scene graph
            let mut section_action = SectionPlaneAction::new();
            let roots: Vec<NodeId> = self.world.graph.roots().to_vec();
            for &root in &roots {
                section_action.apply(&self.world.graph, root);
            }
            renderer.set_clip_planes(section_action.planes, section_action.cap_tints);

            // 9c. Scene bounds drive scene-fitted reference overlays (grid/datum planes).
            let reference_bounds =
                rc3d_scene::GetBoundingBoxAction::compute_scene_aabb(&self.world.graph);
            renderer.set_reference_scene_bounds(reference_bounds);
        }

        // 10. Fallback: when the scene graph contains no camera node (e.g. an
        // empty viewport), derive view/projection from the active
        // CameraController every frame so orbit, pan and zoom still drive
        // world-space overlays such as the grid and datum planes. This must
        // not rely on the collector matrices from the previous frame, because
        // the static-frame fast path keeps them when traversal is skipped.
        let camera_cache_key = (graph_ptr, self.world.graph.state_revision());
        let has_camera_node = match self.camera_node_cache {
            Some((ptr, rev, value)) if ptr == camera_cache_key.0 && rev == camera_cache_key.1 => {
                value
            }
            _ => {
                let mut has_camera = false;
                let mut stack: Vec<NodeId> = self.world.graph.roots().to_vec();
                while let Some(cur) = stack.pop() {
                    let Some(entry) = self.world.graph.get(cur) else {
                        continue;
                    };
                    if matches!(
                        entry.data,
                        rc3d_scene::NodeData::PerspectiveCamera(_)
                            | rc3d_scene::NodeData::OrthographicCamera(_)
                    ) {
                        has_camera = true;
                        break;
                    }
                    stack.extend(entry.children.iter().copied());
                }
                self.camera_node_cache =
                    Some((camera_cache_key.0, camera_cache_key.1, has_camera));
                has_camera
            }
        };
        if !has_camera_node {
            let controller = self
                .viewport_cameras
                .active()
                .map(|vc| &vc.controller)
                .unwrap_or(&self.controller);
            let (eye, near, far) = controller.fitted_view_camera(false);
            let mut camera = rc3d_scene::node_data::PerspectiveCameraNode::look_at(
                eye,
                controller.target,
                controller.up,
                std::f32::consts::FRAC_PI_4,
                aspect,
            );
            camera.near = near;
            camera.far = far;
            self.world.collector.view_matrix = camera.view_matrix();
            self.world.collector.projection_matrix = camera.projection_matrix();
            self.world.collector.camera_pos = eye;
        }

        if !static_skip {
            // 11. Apply camera matrices to draw calls (single-view path only)
            if !quad_pack && !stereo_pack {
                rc3d_render::render_action::apply_world_camera(
                    &mut self.world.collector.draw_calls,
                    self.world.collector.view_matrix,
                    self.world.collector.projection_matrix,
                    self.world.collector.camera_pos,
                );
            }

            rc3d_render::apply_ghost_unselected(
                &mut self.world.collector.draw_calls,
                renderer.ghost_unselected,
                renderer.ghost_opacity,
            );
            rc3d_render::apply_xray(
                &mut self.world.collector.draw_calls,
                renderer.xray_mode,
                rc3d_render::XRAY_FILL_OPACITY,
            );

            // 10. Cache draw calls for static-frame fast path
            // Swap the buffers instead of deep-cloning the draw list every frame;
            // the collector's old vector (with its allocation) is reused next frame.
            std::mem::swap(
                &mut self.world.cached_draw_calls,
                &mut self.world.collector.draw_calls,
            );
            self.world.collector.draw_calls.clear();
            self.world.cached_effect_commands = self.world.collector.effect_commands.clone();
            // Clear stale dirty flags after full traversal
            rc3d_render::dirty_flags::clear_all_dirty_flags(&mut self.world.graph);
            self.traversal_cache_valid = true;
            self.last_traversal_state_rev = self.world.graph.state_revision();
            self.last_traversal_hidden.clone_from(&self.hidden_nodes);
            self.last_traversal_materials_rev = self.world.materials.state_id();
            self.last_traversal_display_mode = dm;
            self.last_traversal_ghost = (renderer.ghost_unselected, renderer.ghost_opacity.to_bits());
            self.last_traversal_xray = renderer.xray_mode;
            self.last_traversal_collector_cache_rev = self.world.collector.cache_revision();
        } else {
            // Replay cached effect commands (taken by renderer each frame).
            self.world.collector.effect_commands = self.world.cached_effect_commands.clone();
        }

        // 11. Send effect commands to renderer (annotation labels are projected in render pass)
        let effect_cmds = std::mem::take(&mut self.world.collector.effect_commands);
        renderer.set_effect_commands(effect_cmds);
        renderer.set_scene_view_projection(
            self.world.collector.view_matrix,
            self.world.collector.projection_matrix,
        );

        // 12. Call pre-render hook (before GPU submission)
        if let Some(ref mut h) = pre_hook {
            h(renderer);
        }

        let gizmo_sync_key = (graph_ptr, self.world.graph.state_revision());
        if gizmo_sync_key != self.last_gizmo_sync_key {
            self.last_gizmo_sync_key = gizmo_sync_key;
            crate::gizmo_bind::sync_gizmo_from_selection(&mut self.gizmo, &self.world.graph);
        }
        renderer.gizmo_line_batches.clear();
        if self.gizmo.visible {
            renderer.gizmo_line_batches = self.gizmo.generate_lines();
        }
        renderer
            .gizmo_line_batches
            .extend(self.overlay_line_batches.iter().cloned());
        renderer.gizmo_triangle_batches.clear();
        renderer
            .gizmo_triangle_batches
            .extend(self.overlay_triangle_batches.iter().cloned());

        renderer.update_cube_cameras_for_revision(
            &self.world.graph,
            &self.world.cached_draw_calls,
            self.world.graph.state_revision(),
        );
        renderer.set_scene_input_static(static_skip);

        // 15. Render using cached draw calls for consistent state
        let stats = if quad_pack {
            let eyes = self
                .viewport_cameras
                .collect_quad_eyes(&self.world.graph, renderer.viewport_layout());
            if let Some(eye) = eyes.iter().find(|e| !e.orthographic).or(eyes.first()) {
                renderer.set_scene_view_projection(eye.view, eye.projection);
            }
            renderer.render_standard_quad_views_with_overlay(
                &mut self.world.cached_draw_calls,
                &self.world.graph,
                &eyes,
                post_overlay,
            )
        } else if let Some((mode, eyes)) = stereo_eyes {
            if let Some(eye) = eyes.first() {
                renderer.set_scene_view_projection(eye.view, eye.projection);
            }
            let stats = renderer.render_stereo_views(
                &mut self.world.cached_draw_calls,
                &self.world.graph,
                &eyes,
                mode,
            );
            let _ = post_overlay;
            stats
        } else {
            renderer.render_draw_calls_with_overlay(
                &mut self.world.cached_draw_calls,
                &self.world.graph,
                post_overlay,
            )
        };

        // 16. Update HUD overlay (renders FPS + markup text in top-left corner)
        let mut mode_name = format!(
            "{:?} | IBL:{}",
            renderer.display_mode(),
            renderer.ibl_preset_name(),
        );
        if quad_pack {
            mode_name.push_str(" | Quad: Persp/Top/Front/Right");
        }
        if stereo_pack {
            mode_name.push_str(" | Stereo");
        }
        if renderer.enable_wboit {
            mode_name.push_str(" | WBOIT");
        }
        let markup_key = (graph_ptr, self.world.graph.state_revision());
        if markup_key != self.markup_text_key {
            self.markup_text_key = markup_key;
            self.markup_text_cache = renderer.collect_markup_text(&self.world.graph);
        }
        let markup_text = self.markup_text_cache.clone();
        if !markup_text.is_empty() {
            mode_name.push('\n');
            mode_name.push_str(&markup_text.join("\n"));
        }
        if let Some(ref text_hook) = self.hud_text_hook {
            let overlay = text_hook();
            if !overlay.is_empty() {
                mode_name.push('\n');
                mode_name.push_str(&overlay);
            }
        }
        renderer.update_hud(
            self.fps.smoothed_fps(),
            self.fps.average_frame_ms(),
            &stats,
            &mode_name,
        );

        // 14. Report frame time for adaptive quality controller
        renderer.report_frame_time_ms(stats.frame_time_ms as f32, self.adaptive_control);

        // 14. Restore pre-render hook and track FPS
        self.pre_render_hook = pre_hook;
        self.fps.push(stats.frame_time_ms as f32);

        stats
    }

    /// Blit the retained scene film and paint egui once (no PBR).
    /// Returns `false` when blit cannot run (caller should Full-render).
    pub fn present_ui_overlay_only(
        &mut self,
        post_overlay: Option<&mut dyn FnMut(&mut wgpu::CommandEncoder, &wgpu::TextureView)>,
    ) -> bool {
        let renderer = self.renderer.as_mut().expect("renderer not initialized");
        renderer.interaction_active = false;
        if !renderer.present_post_overlay_only(post_overlay) {
            return false;
        }
        true
    }

    /// Hint the renderer that the user is actively orbiting/panning (enables interaction fast paths).
    pub fn set_interaction_active(&mut self, active: bool) {
        if let Some(renderer) = self.renderer.as_mut() {
            renderer.interaction_active = active;
        }
    }

    /// Composite the four-view pack to an RGBA image (layout is restored afterwards).
    pub fn render_quad_pack_image(&mut self, width: u32, height: u32) -> (u32, u32, Vec<u8>) {
        let _ = self.render();
        let renderer = self.renderer.as_mut().expect("renderer not initialized");
        let (ow, oh) = (renderer.config.width, renderer.config.height);
        let saved_mode = renderer.viewport_layout().layout_mode;
        renderer.viewport_layout_mut().layout_mode = LayoutMode::Quad;
        renderer.viewport_layout_mut().rebuild(width.max(1), height.max(1));
        self.viewport_cameras
            .remap_viewport_ids_from_layout(renderer.viewport_layout());
        self.viewport_cameras
            .bind_camera_nodes(renderer.viewport_layout_mut());
        self.viewport_cameras
            .update_all(&mut self.world.graph, renderer.viewport_layout());
        let eyes = self
            .viewport_cameras
            .collect_quad_eyes(&self.world.graph, renderer.viewport_layout());
        let mut dcs = self.world.cached_draw_calls.clone();
        let image = renderer.render_standard_quad_to_image(
            &mut dcs,
            &self.world.graph,
            &eyes,
            width.max(1),
            height.max(1),
        );
        let renderer = self.renderer.as_mut().expect("renderer not initialized");
        renderer.viewport_layout_mut().layout_mode = saved_mode;
        renderer.viewport_layout_mut().rebuild(ow, oh);
        self.viewport_cameras
            .remap_viewport_ids_from_layout(renderer.viewport_layout());
        self.viewport_cameras
            .bind_camera_nodes(renderer.viewport_layout_mut());
        image
    }

    /// Handle window resize.
    pub fn resize(&mut self, width: u32, height: u32) {
        self.input.window_size = (width, height);
        if let Some(ref mut r) = self.renderer {
            r.resize(width, height);
            self.scene_region = rc3d_render::viewport::ViewportRect {
                x: 0,
                y: 0,
                width: width.max(1),
                height: height.max(1),
            };
            r.set_scene_region(self.scene_region);
        }
        if let Some(ref mut r) = self.renderer {
            let layout = r.viewport_layout_mut();
            self.viewport_cameras
                .remap_viewport_ids_from_layout(layout);
            self.viewport_cameras.bind_camera_nodes(layout);
        }
    }

    /// Access the wgpu device (for external rendering integration).
    pub fn wgpu_device(&self) -> &wgpu::Device {
        &self.renderer.as_ref().expect("renderer not initialized").device
    }

    /// Access the wgpu queue.
    pub fn wgpu_queue(&self) -> &wgpu::Queue {
        &self.renderer.as_ref().expect("renderer not initialized").queue
    }

    /// Current surface texture format.
    pub fn surface_format(&self) -> wgpu::TextureFormat {
        self.renderer
            .as_ref()
            .expect("renderer not initialized")
            .surface_format()
    }

    /// Return the currently collected draw calls (for inspection or external rendering).
    pub fn draw_calls(&self) -> &[DrawCall] {
        if self.world.cached_draw_calls.is_empty() {
            &self.world.collector.draw_calls
        } else {
            &self.world.cached_draw_calls
        }
    }

    /// Mutable access to the world for advanced use.
    pub fn world_mut(&mut self) -> &mut World {
        &mut self.world
    }

    /// Render the current scene to an offscreen RGBA8 image at `width` x
    /// `height` without changing the main viewport size or camera projection.
    ///
    /// The draw calls keep their main-view aspect; `Renderer::render_to_image`
    /// scales the clip-space X axis to the capture aspect when they differ.
    pub fn render_to_image(&mut self, width: u32, height: u32) -> (u32, u32, Vec<u8>) {
        if self.renderer.is_none() {
            return (0, 0, Vec::new());
        }
        self.render();
        let renderer = self.renderer.as_mut().expect("renderer initialized");
        renderer.render_to_image(
            &self.world.cached_draw_calls,
            &self.world.graph,
            width,
            height,
        )
    }

    /// Render an offscreen snapshot with snapshot options (keep-ratio,
    /// supersampling) without changing the main viewport size or camera
    /// projection.
    pub fn render_to_image_with_options(
        &mut self,
        options: rc3d_render::SnapshotOptions,
    ) -> (u32, u32, Vec<u8>) {
        if self.renderer.is_none() {
            return (0, 0, Vec::new());
        }
        self.render();
        let renderer = self.renderer.as_mut().expect("renderer initialized");
        renderer.render_to_image_with_options(
            &self.world.cached_draw_calls,
            &self.world.graph,
            options,
        )
    }
}

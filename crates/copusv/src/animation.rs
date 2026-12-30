use std::sync::{Arc, Mutex};

use rc3d_core::math::{Mat4, Vec3};
use rc3d_core::NodeId;
use rc3d_editor::RenderFeaturePanelState;
use rc3d_engine::Engine as EngineTrait;
use rc3d_scene::node_data::*;
use rc3d_scene::SceneGraph;

#[derive(Debug)]
pub(crate) struct ModelAnimationEngine {
    target_transform: NodeId,
    debug_overlay_root: NodeId,
    brep_edges_root: Option<NodeId>,
    exploded_views: Vec<NodeId>,
    panel: Arc<Mutex<RenderFeaturePanelState>>,
    playback_time: f32,
    last_time: Option<f64>,
}

impl ModelAnimationEngine {
    pub(crate) fn new(
        target_transform: NodeId,
        debug_overlay_root: NodeId,
        brep_edges_root: Option<NodeId>,
        exploded_views: Vec<NodeId>,
        panel: Arc<Mutex<RenderFeaturePanelState>>,
    ) -> Self {
        Self {
            target_transform,
            debug_overlay_root,
            brep_edges_root,
            exploded_views,
            panel,
            playback_time: 0.0,
            last_time: None,
        }
    }
}

impl EngineTrait for ModelAnimationEngine {
    fn evaluate(&mut self, graph: &mut SceneGraph, time: f64) {
        let mut s = self.panel.lock().expect("panel state lock");
        let dt = if let Some(prev) = self.last_time {
            (time - prev).max(0.0) as f32
        } else {
            0.0
        };
        self.last_time = Some(time);
        let step_dt = s.advance_time(dt);
        self.playback_time += step_dt;

        let t = self.playback_time;
        let channel_a_wave = (t * 1.2).sin() * 0.02;
        let channel_b_wave = (t * 3.0).sin();
        let channel_c_wave = (t * 6.0).sin();
        let tx = s.channel_b_weight * channel_b_wave * 0.15
            + s.channel_c_weight * channel_c_wave * 0.32;
        let ty = s.channel_a_weight * channel_a_wave
            + s.channel_b_weight * channel_b_wave.abs() * 0.04
            + s.channel_c_weight * channel_c_wave.abs() * 0.08;
        let yaw = s.channel_b_weight * (t * 1.2).sin() * 0.2
            + s.channel_c_weight * (t * 2.4).sin() * 0.45;
        let scale = if s.show_model {
            Vec3::ONE
        } else {
            Vec3::splat(0.0001)
        };
        let debug_scale = if s.show_debug_overlay {
            Vec3::ONE
        } else {
            Vec3::splat(0.0001)
        };
        let brep_edge_scale = if s.show_brep_edges {
            Vec3::ONE
        } else {
            Vec3::splat(0.0001)
        };
        let explode_factor = s.explode_factor.clamp(0.0, 4.0);
        drop(s);

        // Only touch transform nodes when the values actually change so an
        // idle scene keeps the static-frame fast path in the renderer.
        let translation = Vec3::new(tx, ty, 0.0);
        let rotation = Mat4::from_rotation_y(yaw);
        let target_changed = matches!(
            graph.get(self.target_transform).map(|entry| &entry.data),
            Some(NodeData::Transform(tr))
                if tr.translation != translation
                    || tr.rotation != rotation
                    || tr.scale != scale
        );
        if target_changed {
            if let Some(entry) = graph.get_mut(self.target_transform) {
                if let NodeData::Transform(tr) = &mut entry.data {
                    tr.translation = translation;
                    tr.rotation = rotation;
                    tr.scale = scale;
                }
            }
        }
        let debug_changed = matches!(
            graph.get(self.debug_overlay_root).map(|entry| &entry.data),
            Some(NodeData::Transform(tr)) if tr.scale != debug_scale
        );
        if debug_changed {
            if let Some(entry) = graph.get_mut(self.debug_overlay_root) {
                if let NodeData::Transform(tr) = &mut entry.data {
                    tr.scale = debug_scale;
                }
            }
        }
        if let Some(brep_root) = self.brep_edges_root {
            let brep_changed = matches!(
                graph.get(brep_root).map(|entry| &entry.data),
                Some(NodeData::Transform(tr)) if tr.scale != brep_edge_scale
            );
            if brep_changed {
                if let Some(entry) = graph.get_mut(brep_root) {
                    if let NodeData::Transform(tr) = &mut entry.data {
                        tr.scale = brep_edge_scale;
                    }
                }
            }
        }
        for &view in &self.exploded_views {
            let explode_changed = matches!(
                graph.get(view).map(|entry| &entry.data),
                Some(NodeData::ExplodedView(ev)) if (ev.factor - explode_factor).abs() > 1.0e-5
            );
            if explode_changed {
                if let Some(entry) = graph.get_mut(view) {
                    if let NodeData::ExplodedView(ev) = &mut entry.data {
                        ev.factor = explode_factor;
                    }
                }
                rc3d_render::dirty_flags::mark_node_dirty(
                    graph,
                    view,
                    rc3d_scene::node_entry::dirty_flags::TRANSFORM,
                );
            }
        }
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

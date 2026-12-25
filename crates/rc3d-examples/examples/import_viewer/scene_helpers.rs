use rc3d_core::geometry_spec::RefinementMode;
use rc3d_core::math::Vec3;
use rc3d_core::NodeId;
use rc3d_io::StepRefinementSession;
use rc3d_scene::node_data::*;
use rc3d_scene::SceneGraph;

pub(crate) fn collect_refine_targets(
    graph: &SceneGraph,
    node: NodeId,
    session: &StepRefinementSession,
    out: &mut Vec<(NodeId, u64)>,
) {
    let Some(entry) = graph.get(node) else {
        return;
    };
    if let NodeData::IndexedFaceSet(ifs) = &entry.data {
        if let Some(spec) = &ifs.geometry_spec {
            if spec.refinement == RefinementMode::ScreenSpace && session.contains_spec(spec.spec_id)
            {
                out.push((node, spec.spec_id));
            }
        }
    }
    for &child in &entry.children {
        collect_refine_targets(graph, child, session, out);
    }
}

pub(crate) fn insert_animation_root(graph: &mut SceneGraph) -> NodeId {
    let scene_root = graph.add_root(NodeData::Separator(SeparatorNode));
    graph.add_child(scene_root, NodeData::Transform(TransformNode::default()));
    let old_roots: Vec<NodeId> = graph
        .roots()
        .iter()
        .copied()
        .filter(|r| *r != scene_root)
        .collect();

    fn clone_subtree(src: &SceneGraph, dst: &mut SceneGraph, src_id: NodeId, parent: NodeId) {
        let Some(src_entry) = src.get(src_id) else {
            return;
        };
        let new_id = dst.add_child(parent, src_entry.data.clone());
        if let Some(dst_entry) = dst.get_mut(new_id) {
            dst_entry.name = src_entry.name.clone();
            dst_entry.display_mode = src_entry.display_mode;
        }
        for &child in &src_entry.children {
            clone_subtree(src, dst, child, new_id);
        }
    }

    let snapshot = std::mem::take(graph);
    let mut rebuilt = SceneGraph::new();
    let rebuilt_scene_root = rebuilt.add_root(NodeData::Separator(SeparatorNode));
    let rebuilt_anim_root = rebuilt.add_child(
        rebuilt_scene_root,
        NodeData::Transform(TransformNode::default()),
    );
    for root in old_roots {
        clone_subtree(&snapshot, &mut rebuilt, root, rebuilt_anim_root);
    }
    *graph = rebuilt;
    rebuilt_anim_root
}

pub(crate) fn attach_import_debug_overlay(
    graph: &mut SceneGraph,
    parent: NodeId,
    center: Vec3,
    orbit_radius: f32,
) -> NodeId {
    let root = graph.add_child(parent, NodeData::Separator(SeparatorNode));
    let overlay_root = graph.add_child(
        root,
        NodeData::Transform(TransformNode::from_translation(center)),
    );
    let axis_len = orbit_radius.max(1.0) * 0.45;
    let axis_thickness = (axis_len * 0.02).max(0.01);
    let box_extent = axis_len * 0.7;

    // X axis helper
    let x_sep = graph.add_child(overlay_root, NodeData::Separator(SeparatorNode));
    graph.add_child(
        x_sep,
        NodeData::Transform(TransformNode {
            translation: Vec3::new(axis_len * 0.5, 0.0, 0.0),
            scale: Vec3::new(axis_len, axis_thickness, axis_thickness),
            ..Default::default()
        }),
    );
    graph.add_child(
        x_sep,
        NodeData::Material(MaterialNode {
            diffuse_color: Vec3::new(1.0, 0.25, 0.25),
            ambient_color: Vec3::new(0.2, 0.05, 0.05),
            specular_color: Vec3::ZERO,
            shininess: 2.0,
            base_color: Vec3::new(1.0, 0.25, 0.25),
            metallic: 0.0,
            roughness: 0.9,
            opacity: 0.65,
            ..Default::default()
        }),
    );
    graph.add_child(x_sep, NodeData::Cube(CubeNode::default()));

    // Y axis helper
    let y_sep = graph.add_child(overlay_root, NodeData::Separator(SeparatorNode));
    graph.add_child(
        y_sep,
        NodeData::Transform(TransformNode {
            translation: Vec3::new(0.0, axis_len * 0.5, 0.0),
            scale: Vec3::new(axis_thickness, axis_len, axis_thickness),
            ..Default::default()
        }),
    );
    graph.add_child(
        y_sep,
        NodeData::Material(MaterialNode {
            diffuse_color: Vec3::new(0.25, 1.0, 0.25),
            ambient_color: Vec3::new(0.05, 0.2, 0.05),
            specular_color: Vec3::ZERO,
            shininess: 2.0,
            base_color: Vec3::new(0.25, 1.0, 0.25),
            metallic: 0.0,
            roughness: 0.9,
            opacity: 0.65,
            ..Default::default()
        }),
    );
    graph.add_child(y_sep, NodeData::Cube(CubeNode::default()));

    // Z axis helper
    let z_sep = graph.add_child(overlay_root, NodeData::Separator(SeparatorNode));
    graph.add_child(
        z_sep,
        NodeData::Transform(TransformNode {
            translation: Vec3::new(0.0, 0.0, axis_len * 0.5),
            scale: Vec3::new(axis_thickness, axis_thickness, axis_len),
            ..Default::default()
        }),
    );
    graph.add_child(
        z_sep,
        NodeData::Material(MaterialNode {
            diffuse_color: Vec3::new(0.25, 0.45, 1.0),
            ambient_color: Vec3::new(0.05, 0.1, 0.2),
            specular_color: Vec3::ZERO,
            shininess: 2.0,
            base_color: Vec3::new(0.25, 0.45, 1.0),
            metallic: 0.0,
            roughness: 0.9,
            opacity: 0.65,
            ..Default::default()
        }),
    );
    graph.add_child(z_sep, NodeData::Cube(CubeNode::default()));

    // Bounding helper cube
    let b_sep = graph.add_child(overlay_root, NodeData::Separator(SeparatorNode));
    graph.add_child(
        b_sep,
        NodeData::Transform(TransformNode {
            translation: Vec3::ZERO,
            scale: Vec3::splat(box_extent),
            ..Default::default()
        }),
    );
    graph.add_child(
        b_sep,
        NodeData::Material(MaterialNode {
            diffuse_color: Vec3::new(1.0, 0.9, 0.3),
            ambient_color: Vec3::new(0.2, 0.18, 0.06),
            specular_color: Vec3::ZERO,
            shininess: 2.0,
            base_color: Vec3::new(1.0, 0.9, 0.3),
            metallic: 0.0,
            roughness: 0.95,
            opacity: 0.18,
            ..Default::default()
        }),
    );
    graph.add_child(b_sep, NodeData::Cube(CubeNode::default()));

    overlay_root
}

/// Locate the B-Rep edge overlay transform added by STEP import (`name = "BRepEdges"`).
pub(crate) fn find_brep_edges_transform(graph: &SceneGraph) -> Option<NodeId> {
    fn walk(graph: &SceneGraph, node: NodeId) -> Option<NodeId> {
        let entry = graph.get(node)?;
        if entry.name.as_deref() == Some("BRepEdges") {
            for &child in &entry.children {
                if matches!(graph.get(child)?.data, NodeData::Transform(_)) {
                    return Some(child);
                }
            }
        }
        for &child in &entry.children {
            if let Some(found) = walk(graph, child) {
                return Some(found);
            }
        }
        None
    }

    for &root in graph.roots() {
        if let Some(found) = walk(graph, root) {
            return Some(found);
        }
    }
    None
}

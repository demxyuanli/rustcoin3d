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
    let old_roots: Vec<NodeId> = graph.roots().to_vec();
    let scene_root = graph.add_root(NodeData::Separator(SeparatorNode));
    let anim_root = graph.add_child(scene_root, NodeData::Transform(TransformNode::default()));
    for root in old_roots {
        let insert_at = graph.get(anim_root).map_or(0, |e| e.children.len());
        graph.reparent(root, Some(anim_root), insert_at);
    }
    graph.reparent(scene_root, None, 0);
    anim_root
}

fn node_has_geometry(graph: &SceneGraph, node: NodeId) -> bool {
    let Some(entry) = graph.get(node) else {
        return false;
    };
    match &entry.data {
        NodeData::Coordinate3(_)
        | NodeData::IndexedFaceSet(_)
        | NodeData::Cube(_)
        | NodeData::Sphere(_)
        | NodeData::Cone(_)
        | NodeData::Cylinder(_)
        | NodeData::Torus(_)
        | NodeData::Triangle(_)
        | NodeData::BatchedMesh(_) => true,
        NodeData::PerspectiveCamera(_)
        | NodeData::OrthographicCamera(_)
        | NodeData::DirectionalLight(_)
        | NodeData::PointLight(_)
        | NodeData::SpotLight(_)
        | NodeData::HemisphereLight(_)
        | NodeData::LightProbe(_)
        | NodeData::Material(_) => false,
        _ => entry
            .children
            .iter()
            .any(|&child| node_has_geometry(graph, child)),
    }
}

/// Insert `ExplodedView` nodes so geometry parts of each model root explode
/// radially from the scene center while cameras, lights and materials stay put.
pub(crate) fn insert_exploded_view_root(
    graph: &mut SceneGraph,
    anim_root: NodeId,
    center: Vec3,
) -> Vec<NodeId> {
    let roots: Vec<NodeId> = graph
        .children(anim_root)
        .map(|list| list.to_vec())
        .unwrap_or_default();
    let mut ev_nodes = Vec::new();
    for root in roots {
        if !node_has_geometry(graph, root) {
            continue;
        }
        if matches!(graph.get(root).map(|e| &e.data), Some(NodeData::Separator(_))) {
            // Flat assembly container (STEP root has one shape node per part):
            // explode the shape children under a dedicated ExplodedView node.
            let local_center = graph
                .get(root)
                .and_then(|e| e.data.local_matrix())
                .map(|m| m.inverse().transform_point3(center))
                .unwrap_or(center);
            let ev = graph.add_child(
                root,
                NodeData::ExplodedView(ExplodedViewNode {
                    direction: Vec3::ZERO,
                    factor: 0.0,
                    center: local_center,
                }),
            );
            if let Some(entry) = graph.get_mut(ev) {
                entry.name = Some("ExplodedView".to_string());
            }
            let parts: Vec<NodeId> = graph
                .children(root)
                .map(|list| {
                    list.iter()
                        .copied()
                        .filter(|&c| c != ev && node_has_geometry(graph, c))
                        .collect()
                })
                .unwrap_or_default();
            for (index, part) in parts.into_iter().enumerate() {
                graph.reparent(part, Some(ev), index);
            }
            ev_nodes.push(ev);
        } else {
            let ev = graph.add_child(
                anim_root,
                NodeData::ExplodedView(ExplodedViewNode {
                    direction: Vec3::ZERO,
                    factor: 0.0,
                    center,
                }),
            );
            if let Some(entry) = graph.get_mut(ev) {
                entry.name = Some("ExplodedView".to_string());
            }
            graph.reparent(root, Some(ev), 0);
            ev_nodes.push(ev);
        }
    }
    ev_nodes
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

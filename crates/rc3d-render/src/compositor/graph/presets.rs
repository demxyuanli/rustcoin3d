use super::{CompOp, CompositorGraph};

impl CompositorGraph {
    pub fn identity() -> Self {
        Self::from_chain(&[])
    }

    pub fn preset_industrial() -> Self {
        Self::from_chain(&[CompOp::Ssao, CompOp::Taa, CompOp::ColorGrade, CompOp::Shadows])
    }

    pub fn preset_product() -> Self {
        Self::from_chain(&[
            CompOp::Ssao,
            CompOp::Taa,
            CompOp::ColorGrade,
            CompOp::Ssr,
            CompOp::Fog,
            CompOp::Dof,
            CompOp::Shadows,
        ])
    }

    pub fn preset_hidden_line() -> Self {
        Self::from_chain(&[CompOp::HiddenLine])
    }

    pub fn preset_xray_edges() -> Self {
        Self::from_chain(&[CompOp::Xray, CompOp::Edges])
    }

    pub fn preset_ssao_taa() -> Self {
        Self::from_chain(&[CompOp::Ssao, CompOp::Taa])
    }

    pub fn preset_edges_only() -> Self {
        Self::from_chain(&[CompOp::Edges])
    }

    fn from_chain(ops: &[CompOp]) -> Self {
        let mut g = Self {
            nodes: Vec::new(),
            edges: Vec::new(),
            next_id: 1,
            has_cycle: false,
        };
        let beauty = g.add_node(CompOp::RenderLayers, [40.0, 80.0]);
        let mut prev = beauty;
        let mut x = 260.0;
        for &op in ops {
            let id = g.add_node(op, [x, 80.0]);
            g.connect(prev, id, 0);
            prev = id;
            x += 220.0;
        }
        let viewer = g.add_node(CompOp::Viewer, [x, 80.0]);
        g.connect(prev, viewer, 0);
        g
    }
}

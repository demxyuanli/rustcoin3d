use crate::vertex::{LineVertex, LineVertexExpanded, Vertex};

pub(super) fn build_depth_mode_pipelines(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    depth_reversed_z: bool,
    lit_pll: &wgpu::PipelineLayout,
    flat_pll: &wgpu::PipelineLayout,
    lit_shader: &wgpu::ShaderModule,
    flat_shader: &wgpu::ShaderModule,
    section_cap_shader: &wgpu::ShaderModule,
    line_aa_shader: &wgpu::ShaderModule,
    sample_count: u32,
) -> super::DepthModePipelines {
    let stencil_op_keep = |cmp: wgpu::CompareFunction| wgpu::StencilFaceState {
        compare: cmp,
        fail_op: wgpu::StencilOperation::Keep,
        depth_fail_op: wgpu::StencilOperation::Keep,
        pass_op: wgpu::StencilOperation::Keep,
    };

    let stencil_unchanged = wgpu::StencilState {
        front: stencil_op_keep(wgpu::CompareFunction::Always),
        back: stencil_op_keep(wgpu::CompareFunction::Always),
        read_mask: 0xff,
        write_mask: 0x00,
    };

    let (depth_cmp_prepass, depth_cmp_main, depth_cmp_overlay, depth_cmp_hidden) =
        if depth_reversed_z {
            (
                wgpu::CompareFunction::Greater,
                wgpu::CompareFunction::GreaterEqual,
                wgpu::CompareFunction::GreaterEqual,
                wgpu::CompareFunction::Less,
            )
        } else {
            (
                wgpu::CompareFunction::Less,
                wgpu::CompareFunction::LessEqual,
                wgpu::CompareFunction::LessEqual,
                wgpu::CompareFunction::Greater,
            )
        };

    let depth_stencil = wgpu::DepthStencilState {
        format: depth_format,
        depth_write_enabled: Some(true),
        depth_compare: Some(depth_cmp_prepass),
        stencil: stencil_unchanged.clone(),
        bias: wgpu::DepthBiasState::default(),
    };

    // CAD polygon offset (OCCT uses glPolygonOffset(1, 1) on fills): push filled
    // triangles slightly away so coplanar boundary/feature lines always win the
    // depth test, including LineList pipelines that cannot carry their own bias.
    // Reversed-Z flips the sign of a positive depth offset.
    let fill_bias = if depth_reversed_z {
        wgpu::DepthBiasState { constant: -4, slope_scale: -1.0, clamp: 0.0 }
    } else {
        wgpu::DepthBiasState { constant: 4, slope_scale: 1.0, clamp: 0.0 }
    };
    // Edge lines sit on the same surface as the biased fills, so pull them
    // slightly toward the camera (opposite sign of `fill_bias`) to keep
    // coplanar boundary edges from failing the depth test against fills.
    let edge_bias = if depth_reversed_z {
        wgpu::DepthBiasState { constant: 8, slope_scale: 2.0, clamp: 0.0 }
    } else {
        wgpu::DepthBiasState { constant: -8, slope_scale: -2.0, clamp: 0.0 }
    };

    let depth_stencil_solid = wgpu::DepthStencilState {
        format: depth_format,
        depth_write_enabled: Some(true),
        depth_compare: Some(depth_cmp_main),
        stencil: wgpu::StencilState {
            front: wgpu::StencilFaceState {
                compare: wgpu::CompareFunction::Always,
                fail_op: wgpu::StencilOperation::Keep,
                depth_fail_op: wgpu::StencilOperation::Keep,
                pass_op: wgpu::StencilOperation::Replace,
            },
            back: wgpu::StencilFaceState {
                compare: wgpu::CompareFunction::Always,
                fail_op: wgpu::StencilOperation::Keep,
                depth_fail_op: wgpu::StencilOperation::Keep,
                pass_op: wgpu::StencilOperation::Keep,
            },
            read_mask: 0xff,
            write_mask: 0xff,
        },
        bias: fill_bias,
    };

    let ms = wgpu::MultisampleState {
        count: sample_count,
        mask: !0,
        alpha_to_coverage_enabled: false,
    };

    let solid = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("PBR solid"),
        layout: Some(lit_pll),
        vertex: wgpu::VertexState {
            module: lit_shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(Vertex::desc())],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: lit_shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: Some(depth_stencil_solid.clone()),
        multisample: ms,
        multiview_mask: None,
        cache: None,
    });

    let solid_depth_prepass = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("Solid depth prepass"),
        layout: Some(lit_pll),
        vertex: wgpu::VertexState {
            module: lit_shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(Vertex::desc())],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: lit_shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::empty(),
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: Some(depth_stencil_solid),
        multisample: ms,
        multiview_mask: None,
        cache: None,
    });

    let wireframe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: Some(flat_pll),
        vertex: wgpu::VertexState {
            module: flat_shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(Vertex::desc())],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: flat_shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            polygon_mode: wgpu::PolygonMode::Line,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            depth_write_enabled: Some(false),
            ..depth_stencil.clone()
        }),
        multisample: ms,
        multiview_mask: None,
        cache: None,
    });

    let flat_solid = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("Flat solid"),
        layout: Some(flat_pll),
        vertex: wgpu::VertexState {
            module: flat_shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(Vertex::desc())],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: flat_shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            depth_compare: Some(depth_cmp_main),
            bias: fill_bias,
            ..depth_stencil.clone()
        }),
        multisample: ms,
        multiview_mask: None,
        cache: None,
    });

    // Flat depth-only prepass used to rebuild the single-sample occlusion depth
    // consumed by screen-space overlays (grid, markup, HUD annotation glyphs)
    // when the main scene renders into a multisampled target.
    let flat_solid_depth_prepass = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("Flat solid depth prepass"),
        layout: Some(flat_pll),
        vertex: wgpu::VertexState {
            module: flat_shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(Vertex::desc())],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: flat_shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::empty(),
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            depth_compare: Some(depth_cmp_main),
            bias: fill_bias,
            ..depth_stencil.clone()
        }),
        multisample: ms,
        multiview_mask: None,
        cache: None,
    });

    let edge_overlay = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: Some(flat_pll),
        vertex: wgpu::VertexState {
            module: flat_shader,
            entry_point: Some("vs_line"),
            buffers: &[Some(LineVertex::desc())],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: flat_shader,
            entry_point: Some("fs_line_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                depth_write_enabled: Some(false),
                depth_compare: Some(depth_cmp_overlay),
                // wgpu 30 rejects depth bias on LineList; overlay uses LessEqual/GreaterEqual instead.
                bias: wgpu::DepthBiasState::default(),
                ..depth_stencil.clone()
            }),
        multisample: ms,
        multiview_mask: None,
        cache: None,
    });

    let edge_overlay_aa = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("Edge Overlay AA"),
        layout: Some(flat_pll),
        vertex: wgpu::VertexState {
            module: line_aa_shader,
            entry_point: Some("vs_line_expanded"),
            buffers: &[Some(LineVertexExpanded::desc())],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: line_aa_shader,
            entry_point: Some("fs_line_aa"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            depth_write_enabled: Some(false),
            depth_compare: Some(depth_cmp_overlay),
            bias: edge_bias,
            ..depth_stencil.clone()
        }),
        multisample: ms,
        multiview_mask: None,
        cache: None,
    });

    let edge_overlay_hidden = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("Edge Overlay Hidden (dashed)"),
        layout: Some(flat_pll),
        vertex: wgpu::VertexState {
            module: flat_shader,
            entry_point: Some("vs_line_hidden"),
            buffers: &[Some(LineVertex::desc())],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: flat_shader,
            entry_point: Some("fs_line_hidden"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::LineList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            depth_write_enabled: Some(false),
            depth_compare: Some(depth_cmp_hidden),
            bias: wgpu::DepthBiasState::default(),
            ..depth_stencil.clone()
        }),
        multisample: ms,
        multiview_mask: None,
        cache: None,
    });

    // Planar contour stencil pass: fan triangles built from one capping group's
    // exact cut contour segments on the clip plane. OCCT/Mayo parity rule:
    // every triangle inverts stencil bit 0 regardless of face orientation, so
    // solid walls end odd and nested void shells flip parity back to even.
    let section_cap_contour = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("Section cap contour stencil"),
        layout: Some(flat_pll),
        vertex: wgpu::VertexState {
            module: flat_shader,
            entry_point: Some("vs_line"),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: 12,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 0,
                }],
            })],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: flat_shader,
            entry_point: Some("fs_line_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::empty(),
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: depth_format,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState {
                // OCCT/Mayo parity rule: each triangle flips bit 0 regardless
                // of winding. Closed solids leave parity 1 inside material and
                // nested void shells flip it back to 0, orientation-independent.
                front: wgpu::StencilFaceState {
                    compare: wgpu::CompareFunction::Always,
                    fail_op: wgpu::StencilOperation::Keep,
                    depth_fail_op: wgpu::StencilOperation::Keep,
                    pass_op: wgpu::StencilOperation::Invert,
                },
                back: wgpu::StencilFaceState {
                    compare: wgpu::CompareFunction::Always,
                    fail_op: wgpu::StencilOperation::Keep,
                    depth_fail_op: wgpu::StencilOperation::Keep,
                    pass_op: wgpu::StencilOperation::Invert,
                },
                read_mask: 0x01,
                write_mask: 0x01,
            },
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: ms,
        multiview_mask: None,
        cache: None,
    });

    // Planar section cap fill: one fullscreen triangle, stencil-masked to the
    // solid cross-section, with fragment depth and world position derived from
    // the intersection of each view ray with the clip plane.
    let section_cap_fill = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("Section cap fill"),
        layout: Some(flat_pll),
        vertex: wgpu::VertexState {
            module: section_cap_shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: section_cap_shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: depth_format,
            depth_write_enabled: Some(true),
            depth_compare: Some(if depth_reversed_z {
                wgpu::CompareFunction::GreaterEqual
            } else {
                wgpu::CompareFunction::LessEqual
            }),
            stencil: wgpu::StencilState {
                front: wgpu::StencilFaceState {
                    compare: wgpu::CompareFunction::NotEqual,
                    fail_op: wgpu::StencilOperation::Keep,
                    depth_fail_op: wgpu::StencilOperation::Keep,
                    pass_op: wgpu::StencilOperation::Keep,
                },
                back: wgpu::StencilFaceState {
                    compare: wgpu::CompareFunction::NotEqual,
                    fail_op: wgpu::StencilOperation::Keep,
                    depth_fail_op: wgpu::StencilOperation::Keep,
                    pass_op: wgpu::StencilOperation::Keep,
                },
                read_mask: 0x01,
                write_mask: 0x00,
            },
            // Push the analytically derived cap depth slightly away from the
            // camera (same convention as CAD fills) so coplanar cut-contour
            // lines and mesh feature edges reliably win the LessEqual test
            // despite inverse-VP float precision differences.
            bias: fill_bias,
        }),
        multisample: ms,
        multiview_mask: None,
        cache: None,
    });

    let solid_alpha = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("PBR solid alpha"),
        layout: Some(lit_pll),
        vertex: wgpu::VertexState {
            module: lit_shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(Vertex::desc())],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: lit_shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: depth_format,
            depth_write_enabled: Some(false),
            depth_compare: Some(depth_cmp_main),
            stencil: stencil_unchanged.clone(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: ms,
        multiview_mask: None,
        cache: None,
    });

    // WBOIT accumulate pipeline: PBR with MRT output (accum + revealage)
    // RT0 (accum):     additive blending — color * alpha * weight accumulates
    // RT1 (revealage): multiplicative blending — dst *= (1 - alpha)
    let wboit_accum = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("WBOIT Accumulate"),
        layout: Some(lit_pll),
        vertex: wgpu::VertexState {
            module: lit_shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(Vertex::desc())],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: lit_shader,
            entry_point: Some("fs_main_wboit"),
            targets: &[
                // RT0: accum (Rgba16Float, additive blend)
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
                        alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                // RT1: revealage (R8Unorm, multiplicative blend: dst *= src)
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::R8Unorm,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::Src, operation: wgpu::BlendOperation::Add },
                        alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::Src, operation: wgpu::BlendOperation::Add },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                }),
            ],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None, // double-sided for transparent
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: depth_format,
            depth_write_enabled: Some(false),
            depth_compare: Some(depth_cmp_main),
            stencil: stencil_unchanged.clone(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: ms,
        multiview_mask: None,
        cache: None,
    });

    super::DepthModePipelines {
        solid,
        solid_alpha,
        solid_depth_prepass,
        flat_solid,
        flat_solid_depth_prepass,
        wireframe,
        edge_overlay,
        edge_overlay_aa,
        edge_overlay_hidden,
        section_cap_contour,
        section_cap_fill,
        wboit_accum,
    }
}

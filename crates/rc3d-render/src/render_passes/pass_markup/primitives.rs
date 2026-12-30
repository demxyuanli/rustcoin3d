use crate::render_passes::pass_effects::{AnnotationVisibility, ProjectedAnnotation};
use crate::vertex::MarkupVertex;
use crate::world_label::{resolve_label_height_world, WorldLabelCommand};
use glam::Vec3;
use glyphon::{Attrs, FontSystem};
use rc3d_scene::annotation::{datum_cross_points, distance_3d, resolve_length_label};
use rc3d_scene::node_data::{AnnotationElement, DatumTargetType};

use super::projection::project_point_ndc;

mod draw;
use draw::*;

/// Collect all key point coordinates for an annotation element.
fn element_key_points(element: &AnnotationElement) -> Vec<[f32; 3]> {
    match element {
        AnnotationElement::Dimension { start, end, offset_dir, .. } => {
            let s = glam::Vec3::from(start.coords());
            let e = glam::Vec3::from(end.coords());
            vec![start.coords(), end.coords(), ((s + e) * 0.5 + glam::Vec3::from(*offset_dir)).into()]
        }
        AnnotationElement::AngleDimension { center, arm1, arm2, .. } => {
            vec![center.coords(), arm1.coords(), arm2.coords()]
        }
        AnnotationElement::RadialDimension { center, perimeter, .. } => {
            vec![center.coords(), perimeter.coords()]
        }
        AnnotationElement::DiameterDimension { center, p1, p2, .. } => {
            vec![center.coords(), p1.coords(), p2.coords()]
        }
        AnnotationElement::Leader { anchor, .. } => vec![anchor.coords()],
        AnnotationElement::Callout { anchor, .. } => vec![anchor.coords()],
        AnnotationElement::Datum { position, .. } => vec![position.coords()],
        AnnotationElement::GdtFeatureControlFrame { position, leader_target, .. } => {
            let mut pts = vec![position.coords()];
            if let Some(lt) = leader_target {
                pts.push(lt.coords());
            }
            pts
        }
        AnnotationElement::GdtDatumTarget { position, .. } => vec![position.coords()],
        AnnotationElement::ChamferDimension { start, end, offset_dir, .. } => {
            let s = glam::Vec3::from(start.coords());
            let e = glam::Vec3::from(end.coords());
            vec![start.coords(), end.coords(), ((s + e) * 0.5 + glam::Vec3::from(*offset_dir)).into()]
        }
        AnnotationElement::OrdinateDimension { feature, datum, .. } => {
            vec![feature.coords(), datum.coords()]
        }
        AnnotationElement::SurfaceFinish { position, .. } => vec![position.coords()],
        AnnotationElement::WeldSymbol { position, .. } => vec![position.coords()],
        AnnotationElement::DatumIdentifier { position, .. } => vec![position.coords()],
    }
}

/// Get the most representative key point's NDC (for depth sampling).
/// Uses the point farthest from the geometry surface (last in key_points order,
/// which is the offset/pushed-out point for dimensions).
fn element_any_ndc_point(
    element: &AnnotationElement,
    model: glam::Mat4,
    scene_vp: glam::Mat4,
    depth_reversed_z: bool,
) -> Option<[f32; 3]> {
    element_key_points(element).into_iter().rev().find_map(|p| {
        project_point_ndc(glam::Vec3::from(p), model, scene_vp, depth_reversed_z)
    })
}

/// Check if any key point of the element is within NDC bounds.
fn element_any_point_visible(
    element: &AnnotationElement,
    model: glam::Mat4,
    scene_vp: glam::Mat4,
    depth_reversed_z: bool,
) -> bool {
    element_key_points(element).iter().any(|p| {
        project_point_ndc(glam::Vec3::from(*p), model, scene_vp, depth_reversed_z).is_some()
    })
}

/// Check if a point at NDC `p` is occluded by sampling the depth buffer.
/// Returns true if the depth buffer has a closer value than `p.z`.
fn is_ndc_occluded(
    p: [f32; 3],
    depth_buf: &[f32],
    buf_w: u32,
    buf_h: u32,
    depth_reversed_z: bool,
) -> bool {
    let px = ((p[0] * 0.5 + 0.5) * buf_w as f32) as i32;
    let py = ((0.5 - p[1] * 0.5) * buf_h as f32) as i32;
    if px < 0 || py < 0 { return false; }
    let (px, py) = (px as u32, py as u32);
    if px >= buf_w || py >= buf_h { return false; }
    let sampled = depth_buf[(py * buf_w + px) as usize];
    // The occlusion depth grid is downsampled (coarse nearest sampling), so a
    // coplanar annotation can sit a few texels away from the sampled surface.
    // Only cull when the surface is clearly in front of the annotation.
    const DEPTH_TOL: f32 = 0.01;
    if depth_reversed_z {
        sampled > p[2] + DEPTH_TOL // reversed: closer = larger z
    } else {
        sampled < p[2] - DEPTH_TOL // normal: closer = smaller z
    }
}

/// Project 3D annotation elements to overlay lines and world-space labels.
pub(super) fn project_annotation_elements(
    elements: &[ProjectedAnnotation],
    scene_vp: glam::Mat4,
    screen_w: f32,
    screen_h: f32,
    depth_reversed_z: bool,
    occlusion: Option<(&[f32], u32, u32)>, // (depth_buf, buf_w, buf_h)
    mut font_system: Option<(&mut FontSystem, Attrs<'_>)>,
    labels: &mut Vec<WorldLabelCommand>,
) -> Vec<MarkupVertex> {
    let mut out = Vec::new();

    for pa in elements {
        let model = pa.model_matrix;
        let style = &pa.style;

        // --- visibility culling ---
        // Back-face culling skipped: annotation plane normal depends on arbitrary
        // point ordering (start/end, offset sign). NDC culling alone is sufficient.
        // --- visibility culling ---
        let mut visibility = AnnotationVisibility {
            outside_ndc:
                !element_any_point_visible(&pa.element, model, scene_vp, depth_reversed_z),
            ..Default::default()
        };
        // Occlusion: sample depth buffer at anchor NDC
        if let Some((depth_buf, buf_w, buf_h)) = occlusion {
            if let Some(anchor_ndc) = element_any_ndc_point(&pa.element, model, scene_vp, depth_reversed_z) {
                visibility.occluded = is_ndc_occluded(anchor_ndc, depth_buf, buf_w, buf_h, depth_reversed_z);
            }
        }
        if visibility.outside_ndc || visibility.occluded {
            continue;
        }
        // --- end culling ---

        // CAD measurement markup often lies directly on the picked surface.
        // Bias lines and labels slightly toward the camera so they win the
        // depth test against the coplanar faces without z-fighting.
        const MARKUP_DEPTH_BIAS: f32 = 0.0015;
        let depth_sign = if depth_reversed_z {
            MARKUP_DEPTH_BIAS
        } else {
            -MARKUP_DEPTH_BIAS
        };
        let proj_ndc = |p: &[f32; 3]| {
            project_point_ndc(
                Vec3::new(p[0], p[1], p[2]),
                model,
                scene_vp,
                depth_reversed_z,
            )
            .map(|mut ndc| {
                ndc[2] = (ndc[2] + depth_sign).clamp(0.0, 1.0);
                ndc
            })
        };
        let z_grad = Vec3::new(
            scene_vp.x_axis.z,
            scene_vp.y_axis.z,
            scene_vp.z_axis.z,
        );
        let denom = z_grad.length_squared().max(1.0e-8);
        let bias_world = z_grad * (depth_sign / denom);
        let label_model = glam::Mat4::from_translation(bias_world) * model;
        let ctx = LabelCtx {
            model: label_model,
            scene_vp,
            screen_w,
            screen_h,
            depth_reversed_z,
            _marker: std::marker::PhantomData,
        };

        match &pa.element {
            AnnotationElement::Dimension {
                start,
                end,
                offset_dir,
                extension_len,
                arrow_size,
                label,
                label_mode,
                color,
            } => {
                let eff = style.merge_with_element(Some(*extension_len), Some(*arrow_size));
                draw_linear_dimension(
                    &mut out,
                    labels,
                    &proj_ndc,
                    &ctx,
                    start.coords(),
                    end.coords(),
                    *offset_dir,
                    eff.extension_len,
                    eff.arrow_size,
                    label,
                    label_mode,
                    *color,
                    &eff,
                );
            }
            AnnotationElement::AngleDimension {
                center,
                arm1,
                arm2,
                radius,
                label,
                label_mode,
                color,
            } => draw_angle_dimension(
                &mut out,
                labels,
                &proj_ndc,
                &ctx,
                center.coords(),
                arm1.coords(),
                arm2.coords(),
                *radius,
                label,
                label_mode,
                *color,
                style,
            ),
            AnnotationElement::RadialDimension {
                center,
                perimeter,
                label,
                label_mode,
                arrow_size,
                color,
            } => {
                let eff = style.merge_with_element(None, Some(*arrow_size));
                draw_radial_dimension(
                    &mut out,
                    labels,
                    &proj_ndc,
                    &ctx,
                    center.coords(),
                    perimeter.coords(),
                    eff.arrow_size,
                    label,
                    label_mode,
                    *color,
                    &eff,
                );
            }
            AnnotationElement::DiameterDimension {
                center,
                p1,
                p2,
                label,
                label_mode,
                arrow_size,
                color,
            } => {
                let eff = style.merge_with_element(None, Some(*arrow_size));
                draw_diameter_dimension(
                    &mut out,
                    labels,
                    &proj_ndc,
                    &ctx,
                    center.coords(),
                    p1.coords(),
                    p2.coords(),
                    eff.arrow_size,
                    label,
                    label_mode,
                    *color,
                    &eff,
                );
            }
            AnnotationElement::Leader {
                anchor,
                label_offset,
                text,
                color,
            } => draw_leader(
                &mut out,
                labels,
                &proj_ndc,
                &ctx,
                anchor.coords(),
                *label_offset,
                style.leader_offset_scale,
                text,
                *color,
                style,
                None,
                style.arc_segments,
            ),
            AnnotationElement::Callout {
                anchor,
                label_offset,
                text,
                radius,
                color,
            } => draw_leader(
                &mut out,
                labels,
                &proj_ndc,
                &ctx,
                anchor.coords(),
                *label_offset,
                style.leader_offset_scale,
                text,
                *color,
                style,
                Some(*radius),
                style.arc_segments,
            ),
            AnnotationElement::Datum { position, size, color } => {
                let color = *color;
                for (a, b) in datum_cross_points(position.coords(), *size) {
                    push_segment_3d(&mut out, &proj_ndc, a, b, color);
                }
            }
            AnnotationElement::GdtFeatureControlFrame {
                symbol,
                tolerance,
                diameter,
                datum_primary,
                datum_secondary,
                material_condition,
                position,
                leader_target,
                color,
            } => {
                let frame_pos = position.coords();

                // Build text: e.g. "⌓ Ø0.05 Ⓜ A B"
                let sym_str = gdt_symbol_text(*symbol);
                let mut fcf_text = if *diameter {
                    format!("{} Ø{:.2}", sym_str, tolerance)
                } else {
                    format!("{} {:.2}", sym_str, tolerance)
                };
                if let Some(ref mc) = material_condition {
                    fcf_text.push_str(&format!(" {}", gdt_mc_text(*mc)));
                }
                if let Some(ref d1) = datum_primary {
                    fcf_text.push_str(&format!(" {}", d1));
                }
                if let Some(ref d2) = datum_secondary {
                    fcf_text.push_str(&format!(" {}", d2));
                }

                // Leader line from frame to feature
                if let Some(ref target) = leader_target {
                    push_segment_3d(&mut out, &proj_ndc, frame_pos, target.coords(), *color);
                }

                // Frame sizing: try precise text measurement first, fallback to heuristic.
                let mut sized = false;
                if let Some((fs, attrs)) = font_system.as_mut() {
                    if let Some((text_w, text_h)) = measure_text_world(
                        &fcf_text,
                        style.font_size,
                        fs,
                        attrs,
                        frame_pos,
                        [0.0, 1.0, 0.0],
                        ctx.model,
                        ctx.scene_vp,
                        ctx.screen_w,
                        ctx.screen_h,
                        ctx.depth_reversed_z,
                        style.extension_len,
                        style.label_height_factor,
                    ) {
                        let frame_hh = text_h * 0.55;
                        let frame_hw = text_w * 0.5 + text_h * 0.25;
                        draw_fcf_frame(&mut out, &proj_ndc, frame_pos, frame_hw, frame_hh, *color);
                        sized = true;
                    }
                }
                if !sized {
                    // Fallback: heuristic sizing from character count
                    let font_h_world = resolve_label_height_world(
                        style.extension_len,
                        style.label_height_factor,
                        style.font_size,
                        frame_pos,
                        [0.0, 1.0, 0.0], // vertical axis
                        ctx.model,
                        ctx.scene_vp,
                        ctx.screen_w,
                        ctx.screen_h,
                        ctx.depth_reversed_z,
                    );
                    let char_count = fcf_text.chars().count().max(1) as f32;
                    let frame_hh = font_h_world * 0.6;
                    let frame_hw = font_h_world * char_count * 0.3 + font_h_world * 0.3;
                    draw_fcf_frame(&mut out, &proj_ndc, frame_pos, frame_hw, frame_hh, *color);
                }

                push_world_label(
                    labels,
                    &ctx,
                    style,
                    style.extension_len,
                    fcf_text,
                    frame_pos,
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    *color,
                );
            }
            AnnotationElement::GdtDatumTarget {
                position,
                label,
                target_type,
                size,
                color,
            } => {
                let pos = position.coords();
                match target_type {
                    DatumTargetType::Point => {
                        let r = *size * 0.5;
                        push_circle_3d(&mut out, &proj_ndc, pos, r, *color, 16);
                        // Cross within circle
                        push_segment_3d(
                            &mut out,
                            &proj_ndc,
                            [pos[0] - r, pos[1], pos[2]],
                            [pos[0] + r, pos[1], pos[2]],
                            *color,
                        );
                        push_segment_3d(
                            &mut out,
                            &proj_ndc,
                            [pos[0], pos[1] - r, pos[2]],
                            [pos[0], pos[1] + r, pos[2]],
                            *color,
                        );
                    }
                    DatumTargetType::Line => {
                        push_segment_3d(
                            &mut out,
                            &proj_ndc,
                            [pos[0] - *size, pos[1], pos[2]],
                            [pos[0] + *size, pos[1], pos[2]],
                            *color,
                        );
                        push_circle_3d(
                            &mut out,
                            &proj_ndc,
                            [pos[0] - *size, pos[1], pos[2]],
                            *size * 0.1,
                            *color,
                            8,
                        );
                        push_circle_3d(
                            &mut out,
                            &proj_ndc,
                            [pos[0] + *size, pos[1], pos[2]],
                            *size * 0.1,
                            *color,
                            8,
                        );
                    }
                    DatumTargetType::Area => {
                        let r = *size * 0.5;
                        // Hatched rectangle
                        draw_fcf_frame(&mut out, &proj_ndc, pos, r, r, *color);
                        // Diagonal hatch lines
                        for i in 0..4 {
                            let off = (i as f32 - 1.5) * r * 0.5;
                            push_segment_3d(
                                &mut out,
                                &proj_ndc,
                                [pos[0] - r + off, pos[1] - r, pos[2]],
                                [pos[0] + r + off, pos[1] + r, pos[2]],
                                *color,
                            );
                        }
                    }
                }
                push_world_label(
                    labels,
                    &ctx,
                    style,
                    style.extension_len,
                    label.clone(),
                    pos,
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    *color,
                );
            }
            AnnotationElement::ChamferDimension {
                start,
                end,
                offset_dir,
                extension_len,
                arrow_size,
                label,
                label_mode,
                color,
            } => {
                let eff = style.merge_with_element(Some(*extension_len), Some(*arrow_size));
                let formatted_label = if label.is_empty() {
                    "C".to_string()
                } else {
                    format!("C{}", label)
                };
                draw_linear_dimension(
                    &mut out,
                    labels,
                    &proj_ndc,
                    &ctx,
                    start.coords(),
                    end.coords(),
                    *offset_dir,
                    eff.extension_len,
                    eff.arrow_size,
                    &formatted_label,
                    label_mode,
                    *color,
                    &eff,
                );
            }
            AnnotationElement::OrdinateDimension {
                feature,
                datum,
                axis_dir,
                jog_length,
                offset,
                label,
                label_mode,
                color,
            } => {
                let f = feature.coords();
                let d = datum.coords();
                let axis = Vec3::from(*axis_dir);
                let perp = if axis.x.abs() > 0.5 {
                    Vec3::new(0.0, offset.signum(), 0.0)
                } else {
                    Vec3::new(offset.signum(), 0.0, 0.0)
                };
                let jog_start = [
                    d[0] + axis.x * *jog_length,
                    d[1] + axis.y * *jog_length,
                    d[2] + axis.z * *jog_length,
                ];
                let jog_mid = [
                    jog_start[0] + perp.x,
                    jog_start[1] + perp.y,
                    jog_start[2] + perp.z,
                ];
                let label_pt = [
                    jog_mid[0] + axis.x * 0.1,
                    jog_mid[1] + axis.y * 0.1,
                    jog_mid[2] + axis.z * 0.1,
                ];

                // Jogged leader
                push_segment_3d(&mut out, &proj_ndc, f, jog_start, *color);
                push_segment_3d(&mut out, &proj_ndc, jog_start, jog_mid, *color);
                // Short horizontal extension at label
                push_segment_3d(
                    &mut out,
                    &proj_ndc,
                    jog_mid,
                    [
                        jog_mid[0] + axis.x * 0.3,
                        jog_mid[1] + axis.y * 0.3,
                        jog_mid[2] + axis.z * 0.3,
                    ],
                    *color,
                );

                let dist = distance_3d(f, d);
                let text = resolve_length_label(label, label_mode, dist, style);
                push_world_label(
                    labels,
                    &ctx,
                    style,
                    style.extension_len,
                    text,
                    label_pt,
                    axis.into(),
                    [perp.y, -perp.x, 0.0],
                    *color,
                );
            }
            // New annotation types -- rendering to be added later
            AnnotationElement::SurfaceFinish { .. } => {}
            AnnotationElement::WeldSymbol { .. } => {}
            AnnotationElement::DatumIdentifier { .. } => {}
        }
    }

    out
}

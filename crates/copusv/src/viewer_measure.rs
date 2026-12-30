use rc3d_core::aabb::Aabb;
use rc3d_core::math::Vec3;
use rc3d_scene::annotation::{
    world_angle_annotation, world_diameter_annotation, world_distance_annotation,
    world_radius_annotation, AnnotationLabelMode, AnnotationPoint, AnnotationStyle,
};
use rc3d_scene::node_data::*;

use crate::viewer::{MeasureMode, StatusMsg};

const MEASURE_COLOR: [f32; 4] = [1.0, 0.86, 0.18, 1.0];

fn measure_style(bounds: Option<&Aabb>) -> AnnotationStyle {
    let diag = bounds
        .map(|b| b.size().length())
        .filter(|d| d.is_finite() && *d > 1.0e-4)
        .unwrap_or(1.0);
    let mut style = AnnotationStyle::default();
    style.extension_len = diag * 0.02;
    style.arrow_size = diag * 0.012;
    style.leader_offset_scale = diag * 0.002;
    style.decimals = 3;
    style.font_size = 16.0;
    style
}

fn diagonal_scale(bounds: Option<&Aabb>) -> f32 {
    bounds
        .map(|b| b.size().length())
        .filter(|d| d.is_finite() && *d > 1.0e-4)
        .unwrap_or(1.0)
}

pub(crate) fn build_measure_annotation(
    mode: MeasureMode,
    points: &[Vec3],
    bounds: Option<&Aabb>,
) -> Option<AnnotationSetNode> {
    let color = MEASURE_COLOR;
    let style = measure_style(bounds);
    let diag = diagonal_scale(bounds);
    match mode {
        MeasureMode::Distance => {
            if points.len() < 2 {
                return None;
            }
            let a = points[0];
            let b = points[1];
            let mut set = world_distance_annotation(a, b, color, style);
            let d = b - a;
            let offset = if d.length_squared() > 1.0e-12 {
                let dir = d.normalize();
                let up = if dir.cross(Vec3::Y).length_squared() > 1.0e-6 {
                    Vec3::Y
                } else {
                    Vec3::X
                };
                // Offset perpendicular to the measured span in the plane that
                // contains world up so the dimension line and its label stay
                // readable instead of collapsing edge-on along the view axis.
                let in_plane = up - dir * dir.dot(up);
                let side = if in_plane.length_squared() > 1.0e-6 {
                    in_plane.normalize()
                } else {
                    dir.cross(up).normalize()
                };
                [
                    side.x * diag * 0.04,
                    side.y * diag * 0.04,
                    side.z * diag * 0.04,
                ]
            } else {
                [0.0, diag * 0.04, 0.0]
            };
            for element in &mut set.elements {
                if let AnnotationElement::Dimension {
                    offset_dir,
                    extension_len,
                    arrow_size,
                    label_mode,
                    ..
                } = element
                {
                    *offset_dir = offset;
                    *extension_len = diag * 0.02;
                    *arrow_size = diag * 0.012;
                    *label_mode = AnnotationLabelMode::Auto;
                }
            }
            if let Some(AnnotationElement::Dimension { start, end, .. }) =
                set.elements.first_mut()
            {
                *start = AnnotationPoint::local([a.x, a.y, a.z]);
                *end = AnnotationPoint::local([b.x, b.y, b.z]);
            }
            Some(set)
        }
        MeasureMode::Angle => {
            if points.len() < 3 {
                return None;
            }
            let arm0 = points[0];
            let center = points[1];
            let arm2 = points[2];
            let mut set = world_angle_annotation(arm0, center, arm2, color, style);
            if let Some(AnnotationElement::AngleDimension { radius, .. }) =
                set.elements.first_mut()
            {
                let r = (arm0 - center)
                    .length()
                    .max((arm2 - center).length())
                    * 0.35;
                *radius = r.max(diag * 0.02);
            }
            Some(set)
        }
        MeasureMode::Radius => {
            if points.len() < 2 {
                return None;
            }
            let mut set = world_radius_annotation(points[0], points[1], color, style);
            for element in &mut set.elements {
                if let AnnotationElement::RadialDimension { arrow_size, .. } = element {
                    *arrow_size = diag * 0.012;
                }
            }
            Some(set)
        }
        MeasureMode::Diameter => {
            if points.len() < 2 {
                return None;
            }
            let mut set = world_diameter_annotation(points[0], points[1], color, style);
            for element in &mut set.elements {
                if let AnnotationElement::DiameterDimension { arrow_size, .. } = element {
                    *arrow_size = diag * 0.012;
                }
            }
            Some(set)
        }
        MeasureMode::BoundingBox => None,
    }
}

fn dimension_element(
    start: Vec3,
    end: Vec3,
    offset: [f32; 3],
    style: &AnnotationStyle,
) -> AnnotationElement {
    AnnotationElement::Dimension {
        start: AnnotationPoint::local(start.into()),
        end: AnnotationPoint::local(end.into()),
        offset_dir: offset,
        extension_len: style.extension_len,
        arrow_size: style.arrow_size,
        label: String::new(),
        label_mode: AnnotationLabelMode::Auto,
        color: MEASURE_COLOR,
    }
}

pub(crate) fn build_bbox_annotation(
    bbox: &Aabb,
    bounds: Option<&Aabb>,
) -> Option<AnnotationSetNode> {
    let s = bbox.size();
    if !s.x.is_finite() || !s.y.is_finite() || !s.z.is_finite() {
        return None;
    }
    let diag = diagonal_scale(bounds);
    let style = measure_style(bounds);
    let off = (diag * 0.06).max(1.0e-4);
    let (min, max) = (bbox.min, bbox.max);
    let mut set = AnnotationSetNode {
        elements: Vec::new(),
        visible: true,
        style: style.clone(),
        pmi: Vec::new(),
    };
    set.elements.push(dimension_element(
        Vec3::new(min.x, min.y, min.z),
        Vec3::new(max.x, min.y, min.z),
        [0.0, -off, 0.0],
        &style,
    ));
    set.elements.push(dimension_element(
        Vec3::new(max.x, min.y, max.z),
        Vec3::new(max.x, max.y, max.z),
        [off, 0.0, 0.0],
        &style,
    ));
    set.elements.push(dimension_element(
        Vec3::new(max.x, min.y, min.z),
        Vec3::new(max.x, min.y, max.z),
        [off, 0.0, 0.0],
        &style,
    ));
    Some(set)
}

pub(crate) fn measure_result_text(mode: MeasureMode, points: &[Vec3]) -> StatusMsg {
    match mode {
        MeasureMode::Distance => {
            let dist = (points[1] - points[0]).length();
            StatusMsg::MeasureDistance(format!("{:.3}", dist))
        }
        MeasureMode::Angle => {
            let v0 = points[0] - points[1];
            let v2 = points[2] - points[1];
            let angle = if v0.length_squared() > 1.0e-12 && v2.length_squared() > 1.0e-12 {
                v0.normalize()
                    .dot(v2.normalize())
                    .clamp(-1.0, 1.0)
                    .acos()
                    .to_degrees()
            } else {
                0.0
            };
            StatusMsg::MeasureAngle(format!("{:.2}", angle))
        }
        MeasureMode::Radius => {
            let r = (points[1] - points[0]).length();
            StatusMsg::MeasureRadius {
                r: format!("{:.3}", r),
                d: format!("{:.3}", r * 2.0),
            }
        }
        MeasureMode::Diameter => {
            let d = (points[1] - points[0]).length();
            StatusMsg::MeasureDiameter {
                d: format!("{:.3}", d),
                r: format!("{:.3}", d * 0.5),
            }
        }
        MeasureMode::BoundingBox => StatusMsg::MeasuredBbox(String::new()),
    }
}

pub(crate) fn bbox_result_text(bbox: &Aabb) -> StatusMsg {
    let s = bbox.size();
    StatusMsg::MeasuredBbox(format!("{:.3} x {:.3} x {:.3}", s.x, s.y, s.z))
}

pub(crate) fn measure_prompt(mode: MeasureMode) -> StatusMsg {
    match mode {
        MeasureMode::BoundingBox => StatusMsg::MeasureBboxPrompt,
        _ => StatusMsg::MeasurePick { mode, point: 1 },
    }
}

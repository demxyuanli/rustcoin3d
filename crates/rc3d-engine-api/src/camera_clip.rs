use rc3d_core::aabb::Aabb;
use rc3d_core::math::Vec3;

/// Fallback clip planes derived only from orbit distance.
pub fn distance_clip_planes(distance: f32) -> (f32, f32) {
    let near = (distance * 0.001).max(0.01);
    let far = (distance * 20.0).max(100.0);
    (near, far)
}

fn aabb_is_valid(aabb: &Aabb) -> bool {
    aabb.min.x.is_finite()
        && aabb.min.y.is_finite()
        && aabb.min.z.is_finite()
        && aabb.max.x.is_finite()
        && aabb.max.y.is_finite()
        && aabb.max.z.is_finite()
        && aabb.min.x <= aabb.max.x
        && aabb.min.y <= aabb.max.y
        && aabb.min.z <= aabb.max.z
}

fn view_depth_range(eye: Vec3, forward: Vec3, aabb: &Aabb) -> (f32, f32) {
    let mut min_d = f32::MAX;
    let mut max_d = f32::MIN;
    for ix in 0..2 {
        let x = if ix == 0 { aabb.min.x } else { aabb.max.x };
        for iy in 0..2 {
            let y = if iy == 0 { aabb.min.y } else { aabb.max.y };
            for iz in 0..2 {
                let z = if iz == 0 { aabb.min.z } else { aabb.max.z };
                let depth = (Vec3::new(x, y, z) - eye).dot(forward);
                min_d = min_d.min(depth);
                max_d = max_d.max(depth);
            }
        }
    }
    (min_d, max_d)
}

/// Place the camera and choose near/far so the scene AABB stays inside the
/// clip volume. Orthographic zoom keeps the eye in front of the AABB: the
/// projected image depends on view height, so pulling the orbit distance
/// inside a large assembly would otherwise slice the model on the near plane.
pub fn fitted_clip_camera(
    eye: Vec3,
    target: Vec3,
    distance: f32,
    bounds: Option<&Aabb>,
    orthographic: bool,
) -> (Vec3, f32, f32) {
    let (fallback_near, fallback_far) = distance_clip_planes(distance);
    let Some(aabb) = bounds.filter(|bounds| aabb_is_valid(bounds)) else {
        return (eye, fallback_near, fallback_far);
    };

    let mut forward = target - eye;
    if forward.length_squared() < 1.0e-12 {
        return (eye, fallback_near, fallback_far);
    }
    forward = forward.normalize();

    let span = aabb.size().length().max(1.0);
    let pad = (span * 0.02).max(0.05);
    let mut eye = eye;
    let (mut min_d, mut max_d) = view_depth_range(eye, forward, aabb);

    if orthographic {
        let min_front = pad * 2.0;
        if min_d < min_front {
            let push = min_front - min_d;
            eye -= forward * push;
            min_d += push;
            max_d += push;
        }
        let near = (min_d - pad).max(pad);
        let far = (max_d + pad).max(near + pad);
        return (eye, near, far);
    }

    let near = if min_d > pad {
        (min_d - pad).max(0.01)
    } else {
        fallback_near.min(pad).max(0.01)
    };
    let far = (max_d + pad).max(near + pad);
    (eye, near, far)
}

//! Nodal scalar field color presentation (Mayo `MeshVS_NodalColorPrsBuilder`).
//!
//! Maps a per-node scalar field (for example FEA stress or temperature) onto
//! per-vertex RGBA colors using a selectable colormap. The resulting buffer
//! populates `GeometrySpec::nodal_colors` so the renderer interpolates colors
//! across triangles with standard vertex attribute lighting.

use rc3d_core::geometry_spec::GeometrySpec;

/// Built-in colormap presets for nodal scalar visualization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum NodalColorMap {
    /// Blue to white to red (Mayo / ParaView default cool-warm map).
    #[default]
    CoolWarm,
    /// Classic blue-cyan-yellow-red rainbow.
    Jet,
    /// Perceptually uniform dark-purple to yellow.
    Viridis,
    /// Full HSV hue sweep from blue to red.
    Rainbow,
    /// Linear black to white.
    Grayscale,
}

impl NodalColorMap {
    /// Sample the colormap at normalized position `t` in `[0, 1]`.
    pub fn sample(self, t: f32) -> [f32; 3] {
        let t = t.clamp(0.0, 1.0);
        match self {
            Self::CoolWarm => {
                const STOPS: [[f32; 3]; 3] = [
                    [0.23, 0.30, 0.75],
                    [0.86, 0.86, 0.86],
                    [0.71, 0.02, 0.15],
                ];
                sample_stops(&STOPS, t)
            }
            Self::Jet => {
                const STOPS: [[f32; 3]; 5] = [
                    [0.0, 0.0, 0.5],
                    [0.0, 1.0, 1.0],
                    [0.5, 1.0, 0.5],
                    [1.0, 1.0, 0.0],
                    [0.5, 0.0, 0.0],
                ];
                sample_stops(&STOPS, t)
            }
            Self::Viridis => {
                const STOPS: [[f32; 3]; 5] = [
                    [0.267, 0.005, 0.329],
                    [0.283, 0.141, 0.458],
                    [0.254, 0.265, 0.530],
                    [0.207, 0.372, 0.553],
                    [0.128, 0.567, 0.551],
                ];
                sample_stops(&STOPS, t)
            }
            Self::Rainbow => {
                let hue = (1.0 - t) * 240.0 / 360.0;
                hsv_to_rgb(hue, 1.0, 1.0)
            }
            Self::Grayscale => [t, t, t],
        }
    }
}

fn sample_stops(stops: &[[f32; 3]], t: f32) -> [f32; 3] {
    if stops.is_empty() {
        return [1.0; 3];
    }
    if stops.len() == 1 {
        return stops[0];
    }
    let scaled = t * (stops.len() - 1) as f32;
    let index = (scaled.floor() as usize).min(stops.len() - 2);
    let frac = scaled - index as f32;
    let a = stops[index];
    let b = stops[index + 1];
    [
        a[0] + (b[0] - a[0]) * frac,
        a[1] + (b[1] - a[1]) * frac,
        a[2] + (b[2] - a[2]) * frac,
    ]
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    let h = (h.rem_euclid(1.0)) * 6.0;
    let i = h.floor() as i32;
    let f = h - i as f32;
    let p = v * (1.0 - s);
    let q = v * (1.0 - f * s);
    let t = v * (1.0 - (1.0 - f) * s);
    match i {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

/// Presentation builder that converts per-node scalar values into RGBA nodal
/// colors for a mesh (`MeshVS_NodalColorPrsBuilder` equivalent).
#[derive(Clone, Debug)]
pub struct NodalColorPrsBuilder {
    /// Colormap used for scalar to color conversion.
    pub colormap: NodalColorMap,
    /// Fixed lower bound for normalization; `None` uses the field minimum.
    pub scalar_min: Option<f32>,
    /// Fixed upper bound for normalization; `None` uses the field maximum.
    pub scalar_max: Option<f32>,
    /// Output alpha applied to every generated vertex color.
    pub alpha: f32,
    /// Reverse the colormap direction (high values at the low-color end).
    pub invert: bool,
}

impl Default for NodalColorPrsBuilder {
    fn default() -> Self {
        Self {
            colormap: NodalColorMap::CoolWarm,
            scalar_min: None,
            scalar_max: None,
            alpha: 1.0,
            invert: false,
        }
    }
}

impl NodalColorPrsBuilder {
    /// Create a builder using the default cool-warm colormap.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a builder with the specified colormap.
    pub fn with_colormap(colormap: NodalColorMap) -> Self {
        Self {
            colormap,
            ..Self::default()
        }
    }

    /// Set the colormap.
    pub fn colormap(mut self, colormap: NodalColorMap) -> Self {
        self.colormap = colormap;
        self
    }

    /// Set an explicit normalization range.
    pub fn range(mut self, min: f32, max: f32) -> Self {
        self.scalar_min = Some(min);
        self.scalar_max = Some(max);
        self
    }

    /// Set the output alpha.
    pub fn alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha;
        self
    }

    /// Reverse the colormap direction.
    pub fn inverted(mut self, invert: bool) -> Self {
        self.invert = invert;
        self
    }

    fn effective_range(&self, scalars: &[f32]) -> (f32, f32) {
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        for &s in scalars {
            if s.is_finite() {
                min = min.min(s);
                max = max.max(s);
            }
        }
        if !min.is_finite() || !max.is_finite() {
            min = 0.0;
            max = 1.0;
        }
        let min = self.scalar_min.unwrap_or(min);
        let max = self.scalar_max.unwrap_or(max);
        (min, max)
    }

    /// Map a single scalar value to an RGBA vertex color using `[min, max]`.
    pub fn color_for_value(&self, value: f32, min: f32, max: f32) -> [f32; 4] {
        let span = max - min;
        let mut t = if span.abs() > 1e-20 {
            ((value - min) / span).clamp(0.0, 1.0)
        } else {
            0.5
        };
        if self.invert {
            t = 1.0 - t;
        }
        let rgb = self.colormap.sample(t);
        [rgb[0], rgb[1], rgb[2], self.alpha]
    }

    /// Convert a per-node scalar field into per-node RGBA colors.
    ///
    /// Non-finite scalar values map to the midpoint color.
    pub fn build_colors(&self, scalars: &[f32]) -> Vec<[f32; 4]> {
        let (min, max) = self.effective_range(scalars);
        let mid = [0.5f32, 0.5, 0.5, self.alpha];
        scalars
            .iter()
            .map(|&s| {
                if !s.is_finite() {
                    mid
                } else {
                    self.color_for_value(s, min, max)
                }
            })
            .collect()
    }

    /// Write mapped nodal colors into a geometry spec.
    ///
    /// When `scalars.len()` differs from the spec vertex count the scalar
    /// values are cycled or truncated to match the vertex count, mirroring the
    /// legacy coordinate-point ordering.
    pub fn apply_to_spec(&self, spec: &mut GeometrySpec, scalars: &[f32]) {
        if scalars.is_empty() || spec.vertices.is_empty() {
            return;
        }
        let (min, max) = self.effective_range(scalars);
        let mid = [0.5f32, 0.5, 0.5, self.alpha];
        let mut colors = Vec::with_capacity(spec.vertices.len());
        for i in 0..spec.vertices.len() {
            let s = scalars[i % scalars.len()];
            colors.push(if s.is_finite() {
                self.color_for_value(s, min, max)
            } else {
                mid
            });
        }
        spec.nodal_colors = colors;
    }

    /// Write mapped nodal colors into an indexed face set's legacy nodal
    /// color array (aligned with the `Coordinate3` point array).
    pub fn apply_to_face_set(
        &self,
        node: &mut crate::node_data::IndexedFaceSetNode,
        scalars: &[f32],
    ) {
        if scalars.is_empty() {
            return;
        }
        node.nodal_colors = self.build_colors(scalars);
    }
}

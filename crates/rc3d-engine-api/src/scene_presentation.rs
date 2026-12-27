//! Reusable scene presentation presets for CAD-style importers and viewers.
//!
//! The preset covers the three pieces of scene setup that importing
//! applications repeat: default camera, light/material completion, and the
//! optional high-contrast boost. All values are explicit and serializable so
//! hosts can persist profiles and expose them through UI or automation.

use rc3d_core::math::Vec3;
use rc3d_core::NodeId;
use rc3d_scene::node_data::*;
use rc3d_scene::{NodeData, SceneGraph};
use serde::{Deserialize, Serialize};

/// Default camera inserted when a scene has no camera node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneCameraPreset {
    pub position: [f32; 3],
    pub target: [f32; 3],
    pub up: [f32; 3],
    pub fov_y: f32,
    pub aspect: f32,
    pub near: f32,
    pub far: f32,
}

impl Default for SceneCameraPreset {
    fn default() -> Self {
        Self {
            position: [5.0, 5.0, 8.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_y: std::f32::consts::FRAC_PI_4,
            aspect: 800.0 / 600.0,
            near: 0.1,
            far: 100.0,
        }
    }
}

impl SceneCameraPreset {
    pub fn validate(&self) -> Result<(), String> {
        validate_vec3("camera.position", self.position)?;
        validate_vec3("camera.target", self.target)?;
        validate_vec3("camera.up", self.up)?;
        let eye = Vec3::from_array(self.position);
        let target = Vec3::from_array(self.target);
        if (eye - target).length_squared() <= 1e-12 {
            return Err("camera.position must differ from camera.target".to_string());
        }
        if Vec3::from_array(self.up).length_squared() <= 1e-12 {
            return Err("camera.up must be non-zero".to_string());
        }
        if !self.fov_y.is_finite() || self.fov_y <= 0.0 || self.fov_y >= std::f32::consts::PI {
            return Err("camera.fov_y must be within (0, PI)".to_string());
        }
        if !self.aspect.is_finite() || self.aspect <= 0.0 {
            return Err("camera.aspect must be finite and positive".to_string());
        }
        if !self.near.is_finite() || self.near <= 0.0 {
            return Err("camera.near must be finite and positive".to_string());
        }
        if !self.far.is_finite() || self.far <= self.near {
            return Err("camera.far must be finite and greater than camera.near".to_string());
        }
        Ok(())
    }

    fn to_node(&self) -> PerspectiveCameraNode {
        let mut node = PerspectiveCameraNode::look_at(
            Vec3::from_array(self.position),
            Vec3::from_array(self.target),
            Vec3::from_array(self.up),
            self.fov_y,
            self.aspect,
        );
        node.near = self.near;
        node.far = self.far;
        node
    }
}

/// Fallback material inserted when a scene has no material node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MaterialPreset {
    pub diffuse_color: [f32; 3],
    pub ambient_color: [f32; 3],
    pub specular_color: [f32; 3],
    pub shininess: f32,
    pub base_color: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub opacity: f32,
    pub double_sided: bool,
    pub specular_factor: f32,
}

impl Default for MaterialPreset {
    fn default() -> Self {
        Self {
            diffuse_color: [0.7, 0.7, 0.7],
            ambient_color: [0.14, 0.14, 0.14],
            specular_color: [0.5, 0.5, 0.5],
            shininess: 32.0,
            base_color: [0.7, 0.7, 0.7],
            metallic: 0.0,
            roughness: 0.85,
            opacity: 1.0,
            double_sided: false,
            specular_factor: 0.4,
        }
    }
}

impl MaterialPreset {
    pub fn validate(&self) -> Result<(), String> {
        validate_unit_color("material.diffuse_color", self.diffuse_color)?;
        validate_unit_color("material.ambient_color", self.ambient_color)?;
        validate_unit_color("material.specular_color", self.specular_color)?;
        validate_unit_color("material.base_color", self.base_color)?;
        if !self.shininess.is_finite() || self.shininess < 0.0 {
            return Err("material.shininess must be finite and non-negative".to_string());
        }
        validate_unit_scalar("material.metallic", self.metallic)?;
        validate_unit_scalar("material.roughness", self.roughness)?;
        validate_unit_scalar("material.opacity", self.opacity)?;
        validate_unit_scalar("material.specular_factor", self.specular_factor)?;
        Ok(())
    }

    fn to_node(&self) -> MaterialNode {
        let opacity = self.opacity.clamp(0.0, 1.0);
        MaterialNode {
            diffuse_color: Vec3::from_array(self.diffuse_color),
            ambient_color: Vec3::from_array(self.ambient_color),
            specular_color: Vec3::from_array(self.specular_color),
            shininess: self.shininess,
            base_color: Vec3::from_array(self.base_color),
            metallic: self.metallic,
            roughness: self.roughness,
            opacity,
            alpha_mode: if opacity < 0.999 {
                AlphaMode::Blend
            } else {
                AlphaMode::Opaque
            },
            double_sided: self.double_sided,
            specular_factor: self.specular_factor,
            ..Default::default()
        }
    }
}

/// One light entry in a scene presentation preset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LightPreset {
    Directional {
        direction: [f32; 3],
        color: [f32; 3],
        intensity: f32,
    },
    Point {
        location: [f32; 3],
        color: [f32; 3],
        intensity: f32,
    },
    Spot {
        location: [f32; 3],
        direction: [f32; 3],
        color: [f32; 3],
        intensity: f32,
        cut_off_angle: f32,
        drop_off_rate: f32,
    },
    Hemisphere {
        sky_color: [f32; 3],
        ground_color: [f32; 3],
        intensity: f32,
        direction: [f32; 3],
    },
}

impl LightPreset {
    /// Convenience constructor for a directional light (direction normalized).
    pub fn directional(direction: [f32; 3], color: [f32; 3], intensity: f32) -> Self {
        Self::Directional {
            direction,
            color,
            intensity,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        match self {
            Self::Directional {
                direction,
                color,
                intensity,
            } => {
                validate_direction("light.direction", *direction)?;
                validate_color("light.color", *color)?;
                validate_non_negative("light.intensity", *intensity)
            }
            Self::Point {
                location,
                color,
                intensity,
            } => {
                validate_vec3("light.location", *location)?;
                validate_color("light.color", *color)?;
                validate_non_negative("light.intensity", *intensity)
            }
            Self::Spot {
                location,
                direction,
                color,
                intensity,
                cut_off_angle,
                drop_off_rate,
            } => {
                validate_vec3("light.location", *location)?;
                validate_direction("light.direction", *direction)?;
                validate_color("light.color", *color)?;
                validate_non_negative("light.intensity", *intensity)?;
                if !cut_off_angle.is_finite() || *cut_off_angle <= 0.0 {
                    return Err("light.cut_off_angle must be finite and positive".to_string());
                }
                validate_non_negative("light.drop_off_rate", *drop_off_rate)
            }
            Self::Hemisphere {
                sky_color,
                ground_color,
                intensity,
                direction,
            } => {
                validate_color("light.sky_color", *sky_color)?;
                validate_color("light.ground_color", *ground_color)?;
                validate_non_negative("light.intensity", *intensity)?;
                validate_direction("light.direction", *direction)
            }
        }
    }

    fn to_node(&self) -> NodeData {
        match self {
            Self::Directional {
                direction,
                color,
                intensity,
            } => NodeData::DirectionalLight(DirectionalLightNode {
                direction: Vec3::from_array(*direction).normalize(),
                color: Vec3::from_array(*color),
                intensity: *intensity,
                light_group: None,
            }),
            Self::Point {
                location,
                color,
                intensity,
            } => NodeData::PointLight(PointLightNode {
                location: Vec3::from_array(*location),
                color: Vec3::from_array(*color),
                intensity: *intensity,
                light_group: None,
            }),
            Self::Spot {
                location,
                direction,
                color,
                intensity,
                cut_off_angle,
                drop_off_rate,
            } => NodeData::SpotLight(SpotLightNode {
                location: Vec3::from_array(*location),
                direction: Vec3::from_array(*direction).normalize(),
                color: Vec3::from_array(*color),
                intensity: *intensity,
                cut_off_angle: *cut_off_angle,
                drop_off_rate: *drop_off_rate,
                light_group: None,
            }),
            Self::Hemisphere {
                sky_color,
                ground_color,
                intensity,
                direction,
            } => NodeData::HemisphereLight(HemisphereLightNode {
                sky_color: Vec3::from_array(*sky_color),
                ground_color: Vec3::from_array(*ground_color),
                intensity: *intensity,
                direction: Vec3::from_array(*direction).normalize(),
            }),
        }
    }
}

/// High-contrast boost applied to existing lights and materials.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HighContrastPreset {
    pub enabled: bool,
    /// Lights inserted when the scene has no directional light.
    pub fallback_lights: Vec<LightPreset>,
    pub min_light_intensity: f32,
    pub light_color: [f32; 3],
    pub min_diffuse: [f32; 3],
    pub min_ambient: [f32; 3],
    pub min_specular: [f32; 3],
    pub min_shininess: f32,
    pub max_roughness: f32,
}

impl Default for HighContrastPreset {
    fn default() -> Self {
        Self {
            enabled: false,
            fallback_lights: vec![
                LightPreset::Directional {
                    direction: [-1.0, -0.8, -0.6],
                    color: [1.0, 1.0, 1.0],
                    intensity: 2.4,
                },
                LightPreset::Directional {
                    direction: [1.0, -0.5, 0.7],
                    color: [0.9, 0.92, 1.0],
                    intensity: 1.0,
                },
            ],
            min_light_intensity: 2.2,
            light_color: [1.0, 1.0, 1.0],
            min_diffuse: [0.75, 0.75, 0.75],
            min_ambient: [0.4, 0.4, 0.4],
            min_specular: [0.6, 0.6, 0.6],
            min_shininess: 48.0,
            max_roughness: 0.65,
        }
    }
}

impl HighContrastPreset {
    pub fn validate(&self) -> Result<(), String> {
        for light in &self.fallback_lights {
            light.validate()?;
        }
        validate_non_negative("high_contrast.min_light_intensity", self.min_light_intensity)?;
        validate_color("high_contrast.light_color", self.light_color)?;
        validate_unit_color("high_contrast.min_diffuse", self.min_diffuse)?;
        validate_unit_color("high_contrast.min_ambient", self.min_ambient)?;
        validate_unit_color("high_contrast.min_specular", self.min_specular)?;
        validate_non_negative("high_contrast.min_shininess", self.min_shininess)?;
        validate_unit_scalar("high_contrast.max_roughness", self.max_roughness)
    }
}

/// Complete scene presentation preset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ScenePresentationConfig {
    pub ensure_camera: bool,
    pub camera: SceneCameraPreset,
    pub ensure_lights: bool,
    pub lights: Vec<LightPreset>,
    pub ensure_material: bool,
    pub material: MaterialPreset,
    pub high_contrast: HighContrastPreset,
}

impl Default for ScenePresentationConfig {
    fn default() -> Self {
        Self::cad_default()
    }
}

impl ScenePresentationConfig {
    /// Default CAD viewer setup: perspective camera, three directional lights
    /// and a neutral matte fallback material.
    pub fn cad_default() -> Self {
        Self {
            ensure_camera: true,
            camera: SceneCameraPreset::default(),
            ensure_lights: true,
            lights: vec![
                LightPreset::Directional {
                    direction: [-1.0, -1.0, -1.0],
                    color: [1.0, 1.0, 1.0],
                    intensity: 1.0,
                },
                LightPreset::Directional {
                    direction: [1.0, -0.6, 8.0 / 10.0],
                    color: [0.9, 0.92, 1.0],
                    intensity: 0.5,
                },
                LightPreset::Directional {
                    direction: [0.3, 0.8, 1.0],
                    color: [0.85, 0.88, 0.95],
                    intensity: 0.4,
                },
            ],
            ensure_material: true,
            material: MaterialPreset::default(),
            high_contrast: HighContrastPreset::default(),
        }
    }

    /// Mayo/OCCT CAD viewer setup: one white camera headlight plus a neutral
    /// plaster fallback material. `headlight_direction` is the light travel
    /// direction (from the camera toward the scene).
    pub fn mayo_plaster(headlight_direction: [f32; 3]) -> Self {
        const PLASTER_DIFFUSE: f32 = 0.75;
        const PLASTER_AMBIENT: f32 = 0.13;
        const PLASTER_GRAY: [f32; 3] = [0.78, 0.78, 0.78];
        Self {
            ensure_camera: true,
            camera: SceneCameraPreset::default(),
            ensure_lights: true,
            lights: vec![LightPreset::Directional {
                direction: headlight_direction,
                color: [1.0, 1.0, 1.0],
                intensity: PLASTER_DIFFUSE * std::f32::consts::PI,
            }],
            ensure_material: true,
            material: MaterialPreset {
                diffuse_color: PLASTER_GRAY,
                ambient_color: [PLASTER_AMBIENT; 3],
                specular_color: [0.02, 0.02, 0.02],
                shininess: 1.0,
                base_color: PLASTER_GRAY,
                metallic: 0.0,
                roughness: 0.95,
                opacity: 1.0,
                double_sided: false,
                specular_factor: 0.03,
            },
            high_contrast: HighContrastPreset::default(),
        }
    }

    pub fn with_high_contrast(mut self, enabled: bool) -> Self {
        self.high_contrast.enabled = enabled;
        self
    }

    pub fn validate(&self) -> Result<(), String> {
        self.camera.validate()?;
        for light in &self.lights {
            light.validate()?;
        }
        self.material.validate()?;
        self.high_contrast.validate()
    }
}

/// Apply a presentation preset to `graph`.
///
/// Missing camera/lights/material are inserted under the first geometry root;
/// existing ones are never replaced. The high-contrast boost then raises the
/// configured minima on existing lights and materials.
pub fn apply_scene_presentation(
    graph: &mut SceneGraph,
    config: &ScenePresentationConfig,
) -> Result<(), String> {
    config.validate()?;

    let has_camera = scene_has_camera(graph);
    let has_light = scene_has_light(graph);
    let has_material = scene_has_material(graph);
    let target_root = find_geometry_root(graph);

    let mut index = 0usize;
    if config.ensure_camera && !has_camera {
        graph.insert_child(
            target_root,
            index,
            NodeData::PerspectiveCamera(config.camera.to_node()),
        );
        index += 1;
    }
    if config.ensure_lights && !has_light {
        for light in &config.lights {
            graph.insert_child(target_root, index, light.to_node());
            index += 1;
        }
    }
    if config.ensure_material && !has_material {
        graph.insert_child(
            target_root,
            index,
            NodeData::Material(config.material.to_node()),
        );
    }

    if config.high_contrast.enabled {
        apply_high_contrast(graph, &config.high_contrast);
        log::info!("High-contrast scene presentation enabled");
    }
    Ok(())
}

fn apply_high_contrast(graph: &mut SceneGraph, preset: &HighContrastPreset) {
    if !has_directional_light(graph) {
        let target_root = find_geometry_root(graph);
        for (index, light) in preset.fallback_lights.iter().enumerate() {
            graph.insert_child(target_root, index, light.to_node());
        }
    }
    let roots: Vec<NodeId> = graph.roots().to_vec();
    for root in roots {
        boost_contrast_recursive(graph, root, preset);
    }
}

fn boost_contrast_recursive(graph: &mut SceneGraph, node: NodeId, preset: &HighContrastPreset) {
    let children = graph.children(node).unwrap_or(&[]).to_vec();
    if let Some(entry) = graph.get_mut(node) {
        match &mut entry.data {
            NodeData::DirectionalLight(light) => {
                light.intensity = light.intensity.max(preset.min_light_intensity);
                light.color = Vec3::from_array(preset.light_color);
            }
            NodeData::Material(mat) => {
                let min_diffuse = Vec3::from_array(preset.min_diffuse);
                let min_ambient = Vec3::from_array(preset.min_ambient);
                let min_specular = Vec3::from_array(preset.min_specular);
                mat.diffuse_color = mat.diffuse_color.max(min_diffuse);
                mat.base_color = mat.base_color.max(min_diffuse);
                mat.ambient_color = mat.ambient_color.max(min_ambient);
                mat.specular_color = mat.specular_color.max(min_specular);
                mat.shininess = mat.shininess.max(preset.min_shininess);
                mat.roughness = mat.roughness.min(preset.max_roughness);
            }
            _ => {}
        }
    }
    for child in children {
        boost_contrast_recursive(graph, child, preset);
    }
}

fn find_geometry_root(graph: &mut SceneGraph) -> NodeId {
    let roots: Vec<NodeId> = graph.roots().to_vec();
    for root in &roots {
        if let Some(entry) = graph.get(*root) {
            if matches!(entry.data, NodeData::Separator(_))
                && has_geometry_recursive(graph, *root)
            {
                return *root;
            }
        }
    }
    roots
        .first()
        .copied()
        .unwrap_or_else(|| graph.add_root(NodeData::Separator(SeparatorNode)))
}

fn has_geometry_recursive(graph: &SceneGraph, node: NodeId) -> bool {
    let Some(entry) = graph.get(node) else {
        return false;
    };
    match &entry.data {
        NodeData::Coordinate3(_)
        | NodeData::TextureCoordinate2(_)
        | NodeData::IndexedFaceSet(_)
        | NodeData::Cube(_)
        | NodeData::Sphere(_)
        | NodeData::Cone(_)
        | NodeData::Cylinder(_)
        | NodeData::Triangle(_) => return true,
        _ => {}
    }
    for &child in &entry.children {
        if has_geometry_recursive(graph, child) {
            return true;
        }
    }
    false
}

fn scene_has_camera(graph: &SceneGraph) -> bool {
    graph.roots().iter().any(|&root| {
        node_matches_recursive(graph, root, &|data| {
            matches!(
                data,
                NodeData::PerspectiveCamera(_) | NodeData::OrthographicCamera(_)
            )
        })
    })
}

fn scene_has_light(graph: &SceneGraph) -> bool {
    graph.roots().iter().any(|&root| {
        node_matches_recursive(graph, root, &|data| {
            matches!(
                data,
                NodeData::DirectionalLight(_)
                    | NodeData::PointLight(_)
                    | NodeData::SpotLight(_)
                    | NodeData::AreaLight(_)
                    | NodeData::HemisphereLight(_)
                    | NodeData::LightProbe(_)
            )
        })
    })
}

fn scene_has_material(graph: &SceneGraph) -> bool {
    graph
        .roots()
        .iter()
        .any(|&root| node_matches_recursive(graph, root, &|data| matches!(data, NodeData::Material(_))))
}

fn has_directional_light(graph: &SceneGraph) -> bool {
    graph.roots().iter().any(|&root| {
        node_matches_recursive(graph, root, &|data| {
            matches!(data, NodeData::DirectionalLight(_))
        })
    })
}

fn node_matches_recursive(
    graph: &SceneGraph,
    node: NodeId,
    predicate: &dyn Fn(&NodeData) -> bool,
) -> bool {
    let Some(entry) = graph.get(node) else {
        return false;
    };
    if predicate(&entry.data) {
        return true;
    }
    for &child in &entry.children {
        if node_matches_recursive(graph, child, predicate) {
            return true;
        }
    }
    false
}

fn validate_vec3(name: &str, value: [f32; 3]) -> Result<(), String> {
    if value.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(format!("{name} must contain finite values"))
    }
}

fn validate_direction(name: &str, value: [f32; 3]) -> Result<(), String> {
    validate_vec3(name, value)?;
    if Vec3::from_array(value).length_squared() <= 1e-12 {
        Err(format!("{name} must be non-zero"))
    } else {
        Ok(())
    }
}

fn validate_color(name: &str, value: [f32; 3]) -> Result<(), String> {
    validate_vec3(name, value)?;
    if value.iter().all(|v| *v >= 0.0) {
        Ok(())
    } else {
        Err(format!("{name} components must be non-negative"))
    }
}

fn validate_unit_color(name: &str, value: [f32; 3]) -> Result<(), String> {
    validate_vec3(name, value)?;
    if value.iter().all(|v| (0.0..=1.0).contains(v)) {
        Ok(())
    } else {
        Err(format!("{name} components must be within 0..=1"))
    }
}

fn validate_non_negative(name: &str, value: f32) -> Result<(), String> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(format!("{name} must be finite and non-negative"))
    }
}

fn validate_unit_scalar(name: &str, value: f32) -> Result<(), String> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(format!("{name} must be finite and within 0..=1"))
    }
}

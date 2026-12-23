//! Unified geometry fidelity contract shared by exact surfaces and discrete meshes.
//!
//! Render passes consume [`GeometrySpec`](crate::geometry_spec::GeometrySpec) plus [`GeometryFidelity`] metadata and
//! never branch on whether geometry originated from B-Rep, NURBS or a polygon mesh.
//! All decisions (normal recomputation, edge overlay source, cache keys, screen-space
//! refinement) are policy driven from the metadata in this module.

use serde::{Deserialize, Serialize};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use crate::display::EdgeStyle;

/// Where the surface geometry originated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GeometrySourceKind {
    /// Exact boundary-representation face (trimmed surface + topology).
    Brep,
    /// Parametric NURBS surface without a full B-Rep topology graph.
    NurbsSurface,
    /// Imported discrete mesh (STL/OBJ/glTF/FBX).
    ImportedMesh,
    /// Procedural primitive or tessellated shape owned by the engine.
    ProceduralMesh,
    /// Explicit line list (IndexedLineSet).
    ExplicitLineSet,
}

/// Provenance of vertex normals in the produced geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NormalSource {
    /// Evaluated from analytic surface derivatives.
    ExactAnalytic,
    /// Supplied by the source asset or node and preserved verbatim.
    Authored,
    /// Computed from triangle geometry with crease-angle normal splitting.
    CreaseSplit,
    /// Per-face flat normals.
    Faceted,
    /// Not applicable (for example explicit line sets).
    NotApplicable,
}

/// Provenance of feature/wireframe edges in the produced geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EdgeSource {
    /// Exact B-Rep/NURBS trim or boundary curves.
    TopologicalTrim,
    /// Exact topological crease edges.
    TopologicalCrease,
    /// Mesh boundary perimeter and dihedral-angle crease edges.
    MeshCrease,
    /// Explicit line segments supplied by an IndexedLineSet node.
    ExplicitLine,
    /// No edge overlay.
    None,
}

/// Mesh-topology edge extraction requested by an [`EdgeStyle`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MeshEdgeDerive {
    Silhouette,
    Perimeter,
    Hard,
    Adjacent,
}

/// Where the edge overlay pass obtains its line segments from.
///
/// This is resolved from [`GeometryFidelity::edges`] and the requested
/// [`EdgeStyle`] only; render passes never inspect whether the source was B-Rep
/// or mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EdgeOverlaySource {
    /// No overlay lines.
    None,
    /// Use provider-supplied feature/topological edges.
    ProviderEdges,
    /// Use provider-supplied full wireframe edges.
    ProviderWireEdges,
    /// Use provider-supplied view-dependent silhouette edges.
    ProviderSilhouetteEdges,
    /// Derive view/dihedral dependent lines from the tessellated triangles.
    MeshDerived(MeshEdgeDerive),
}

/// Renderer-facing description of how a [`GeometrySpec`](crate::geometry_spec::GeometrySpec) was produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GeometryFidelity {
    pub source: GeometrySourceKind,
    pub normals: NormalSource,
    pub edges: EdgeSource,
    /// True when the provider can re-evaluate geometry for a new view.
    pub screen_space_refinable: bool,
    /// True when exact ray/surface queries are available for picking.
    pub exact_query_capable: bool,
}

impl GeometryFidelity {
    /// Exact B-Rep face: analytic normals, trim-loop edges, view dependent tessellation.
    pub const fn brep() -> Self {
        Self {
            source: GeometrySourceKind::Brep,
            normals: NormalSource::ExactAnalytic,
            edges: EdgeSource::TopologicalTrim,
            screen_space_refinable: true,
            exact_query_capable: true,
        }
    }

    /// Exact NURBS surface patch: analytic normals and boundary curves.
    pub const fn nurbs_surface() -> Self {
        Self {
            source: GeometrySourceKind::NurbsSurface,
            normals: NormalSource::ExactAnalytic,
            edges: EdgeSource::TopologicalTrim,
            screen_space_refinable: true,
            exact_query_capable: true,
        }
    }

    /// Imported polygon mesh. Authored normals are never regenerated.
    pub const fn imported_mesh(authored_normals: bool) -> Self {
        Self {
            source: GeometrySourceKind::ImportedMesh,
            normals: if authored_normals {
                NormalSource::Authored
            } else {
                NormalSource::CreaseSplit
            },
            edges: EdgeSource::MeshCrease,
            screen_space_refinable: false,
            exact_query_capable: false,
        }
    }

    /// Procedural primitive or tessellated shape.
    pub const fn procedural_mesh() -> Self {
        Self {
            source: GeometrySourceKind::ProceduralMesh,
            normals: NormalSource::CreaseSplit,
            edges: EdgeSource::MeshCrease,
            screen_space_refinable: false,
            exact_query_capable: false,
        }
    }

    /// Explicit line list.
    pub const fn line_set() -> Self {
        Self {
            source: GeometrySourceKind::ExplicitLineSet,
            normals: NormalSource::NotApplicable,
            edges: EdgeSource::ExplicitLine,
            screen_space_refinable: false,
            exact_query_capable: false,
        }
    }

    /// True when normals must be preserved instead of being recomputed by mesh averaging.
    pub fn preserves_normals(&self) -> bool {
        matches!(
            self.normals,
            NormalSource::ExactAnalytic | NormalSource::Authored
        )
    }

    /// True when the provider owns the authoritative edge set (exact trim/crease or explicit lines).
    pub fn has_provider_edges(&self) -> bool {
        matches!(
            self.edges,
            EdgeSource::TopologicalTrim
                | EdgeSource::TopologicalCrease
                | EdgeSource::ExplicitLine
        )
    }

    /// Return a copy with a different edge provenance.
    pub const fn with_edges(mut self, edges: EdgeSource) -> Self {
        self.edges = edges;
        self
    }

    /// Return a copy with a different normal provenance.
    pub const fn with_normals(mut self, normals: NormalSource) -> Self {
        self.normals = normals;
        self
    }

    /// Decide where edge overlay lines come from for `style`.
    ///
    /// Exact topological geometry never falls back to dihedral extraction:
    /// provider edges are authoritative for crease/hard/perimeter styles.
    /// Silhouette remains a view-dependent triangle-topology derivation for both
    /// geometry kinds because it is an explicit screen-space outline style.
    pub fn resolve_edge_style(&self, style: EdgeStyle) -> EdgeOverlaySource {
        self.resolve_edge_style_with_silhouette(style, false)
    }

    /// Decide where edge overlay lines come from for `style`, taking into
    /// account whether the geometry data supplied a dedicated silhouette set.
    ///
    /// Exact topological geometry never falls back to dihedral extraction:
    /// provider edges are authoritative for crease/hard/perimeter styles, and
    /// provider silhouette edges replace triangle-derived silhouettes when the
    /// document carries them.
    pub fn resolve_edge_style_with_silhouette(
        &self,
        style: EdgeStyle,
        has_provider_silhouette: bool,
    ) -> EdgeOverlaySource {
        if matches!(self.edges, EdgeSource::None) {
            return match style {
                EdgeStyle::Full => EdgeOverlaySource::ProviderWireEdges,
                _ => EdgeOverlaySource::None,
            };
        }
        match style {
            EdgeStyle::None => EdgeOverlaySource::None,
            EdgeStyle::Full => EdgeOverlaySource::ProviderWireEdges,
            EdgeStyle::Silhouette => {
                if has_provider_silhouette {
                    EdgeOverlaySource::ProviderSilhouetteEdges
                } else {
                    EdgeOverlaySource::MeshDerived(MeshEdgeDerive::Silhouette)
                }
            }
            EdgeStyle::Crease => EdgeOverlaySource::ProviderEdges,
            EdgeStyle::Perimeter | EdgeStyle::Hard | EdgeStyle::Adjacent => {
                if self.has_provider_edges() {
                    EdgeOverlaySource::ProviderEdges
                } else {
                    match style {
                        EdgeStyle::Perimeter => {
                            EdgeOverlaySource::MeshDerived(MeshEdgeDerive::Perimeter)
                        }
                        EdgeStyle::Hard => EdgeOverlaySource::MeshDerived(MeshEdgeDerive::Hard),
                        EdgeStyle::Adjacent => {
                            EdgeOverlaySource::MeshDerived(MeshEdgeDerive::Adjacent)
                        }
                        _ => EdgeOverlaySource::ProviderEdges,
                    }
                }
            }
        }
    }
}

impl Default for GeometryFidelity {
    fn default() -> Self {
        Self::procedural_mesh()
    }
}

/// View independent quality policy plus tolerances for screen-space refinement.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FidelityPolicy {
    /// Maximum projected edge length in pixels for interior regions.
    pub max_px: f32,
    /// Maximum projected edge length in pixels near silhouettes.
    pub silhouette_px: f32,
    /// Maximum projected edge length in pixels near terminator regions.
    pub terminator_px: f32,
    /// Maximum normal deviation in radians between adjacent samples.
    pub angle_tol: f32,
    /// Target maximum screen-space error in pixels for curves and tessellation.
    pub pixel_error_target: f32,
    /// Maximum recursive subdivision depth.
    pub max_depth: usize,
    /// Crease angle used for triangle-mesh normal splitting.
    pub normal_crease_deg: f32,
    /// Crease angle used for triangle-mesh feature edge extraction.
    pub feature_crease_deg: f32,
}

impl Default for FidelityPolicy {
    fn default() -> Self {
        Self {
            max_px: 12.0,
            silhouette_px: 3.0,
            terminator_px: 6.0,
            angle_tol: 0.05,
            pixel_error_target: 0.75,
            max_depth: 8,
            normal_crease_deg: 45.0,
            feature_crease_deg: 30.0,
        }
    }
}

impl FidelityPolicy {
    /// Stable hash of all policy parameters for cache keys.
    pub fn cache_key(&self) -> u64 {
        let mut h = DefaultHasher::new();
        self.max_px.to_bits().hash(&mut h);
        self.silhouette_px.to_bits().hash(&mut h);
        self.terminator_px.to_bits().hash(&mut h);
        self.angle_tol.to_bits().hash(&mut h);
        self.pixel_error_target.to_bits().hash(&mut h);
        self.max_depth.hash(&mut h);
        self.normal_crease_deg.to_bits().hash(&mut h);
        self.feature_crease_deg.to_bits().hash(&mut h);
        h.finish()
    }
}

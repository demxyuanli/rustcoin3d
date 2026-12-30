# Rendering Pipeline Design

## 1. Architecture Overview

```
Scene Graph → RenderAction → DrawCall[] ──┐
                                          ├──> Sorting → GPU Buffers
       Camera → Frustum → BVH Culling ────┘
                                          │
   GPU Compute Culling (parallel) ────────┘
                                          │
          Shadow Maps (CSM 4 Cascades) ───┘
                                          │
     HZB Build (Depth Pyramid) ───────────┘
                                          │
  Solid Pass → Decal → Volume → Wireframe → Edge ─┘
                                          │
        Post FX (SSAO→SSR→DOF→Bloom→TAA) ─┘
                                          │
                    HUD → Swapchain ──────┘
```

## 2. Frame Pipeline (execute_passes order)

### Stage 1: Preparation
1. **Surface acquisition** — Get swapchain texture or offscreen target
2. **Skinning compute** — GPU compute dispatch for skeletal animation
3. **Background pass** — Gradient / image / cubemap background

### Stage 2: Culling
4. **GPU compute culling dispatch** — Compute shader frustum cull (runs alongside CPU)
5. **CSM shadow depth** — 4 cascades, each with CPU frustum cull, depth-only draw
6. **HZB pre-pass + meshlet culling** — For large meshes:
   - First meshlet cull (coarse, no HZB)
   - Depth pre-pass
   - HZB pyramid build (downsample max/min)
   - Second meshlet cull (HZB-accelerated occlusion)

### Stage 3: Lighting
7. **Cluster light culling** — Assign point/spot lights to 3D cluster grid (16×8×24)

### Stage 4: Main Passes
8. **Solid pass** — PBR shading + outline + section caps
9. **Decal pass** — Projected texture decals
10. **Volume pass** — Raymarch volume rendering
11. **Point cloud pass** — Large-scale point rendering
12. **Wireframe pass** — Full topological edges through the AA line pipeline
13. **Edge overlay** — Topological edge lines with depth test through the AA line pipeline
14. **Selection pass** — Selection fill + screen-space outline
15. **Transparent pass** — Alpha-blended, distance-sorted

### Stage 5: Post-Processing (HDR path)
16. **SSAO** — Screen space ambient occlusion
17. **SSR** — Screen space reflections (HIZ-accelerated)
18. **Volumetric fog** — Raymarch atmospheric scattering
19. **Motion blur** — Velocity-buffer post blur
20. **DOF** — Circle-based depth of field
21. **Color grading** — LUT-based color transformation
22. **Bloom** — Prefilter → HDR composite
23. **TAA resolve** — Temporal anti-aliasing (YCoCg, AABB clip)
24. **Tonemap + FXAA** — HDR→LDR with optional FXAA
25. **Blit to swapchain** — Final output

### Stage 6: Overlays
26. **Viewport grid** — Configurable work-plane grid (`rc3d_render::GridSettings`):
    XY/XZ/YZ plane, rectangular or circular layout, lines or point modes,
    adjustable origin/step/size/rotation/divisions and base/tenth colors.
    `fill_viewport` expands the rectangular grid to the camera-visible work-plane
    footprint (`effective_grid_settings_for_view`) and coarsens the step by
    decades when the line budget is exceeded, so the grid spans the viewport at
    any zoom instead of ending as a finite patch. The footprint is solved against
    the full viewport rays, independent of the model-fitted near/far range, and
    grid / datum reference plane / origin trihedron pipelines use the
    `vs_line_overlay` vertex entry, which clamps clip-space Z into the depth
    range while preserving XY clipping and depth tests against scene geometry, so
    reference overlays are never sliced by camera near/far planes on models that
    sit far from the world origin.
    Optional world-origin XYZ trihedron and mesh-node vertex markers
    (`show_origin_trihedron`, `show_mesh_nodes`) share the same line overlay pass.
27. **Viewport borders** — Multi-viewport split dividers
28. **Markup overlay** — Measurement/markup lines + 3D annotation projection:
    - 2D `MarkupNode` elements (screen-space lines, rects, circles) collected via `collect_markup_lines`
    - 3D `AnnotationElement` (Dimension/Leader/Datum) collected via `collect_effect_nodes` → `ProjectedAnnotation`
    - Dimension: 12 3D points computed on annotation plane, projected to screen. Filled arrowheads (4-line V-shape).
    - Leader: 2 3D points (anchor + world-axis offset label position), fixed world axes prevent camera drift.
    - Datum: 5 3D points (center + 4 diagonal cross arms), fixed world XZ-plane diagonals.
    - All projected via `screen_space_ortho` for correct pixel-to-NDC mapping.
29. **HUD text** — glyphon text rendering (FPS stats + scene text)
30. **App callbacks** — Custom post-swapchain overlays

## 3. Culling Pipeline (Dual-Path)

### 3.1 CPU BVH Culling

```
BVH incremental update (dirty AABBs only)
    ↓
Frustum-AABB test per BVH node
    ↓
Visible draw call indices collected
    ↓
Static frame fast path: reuse cached indices if scene+camera unchanged ≥2 frames
```

### 3.2 GPU Compute Culling

```
Frame N: Upload transforms → transform_buffer (128B/object)
         Dispatch object_cull compute shader
         Copy visible indices → staging buffer
Frame N+1: Read staging → replace CPU visibility
         Render with GPU-derived indices
```

- 1-frame latency (GPU results used next frame)
- Activation threshold: `gpu_culling_threshold` objects (default 4096)
- Falls back to CPU culling when GPU results stale
- Shader: `shaders/object_cull.wgsl` — 1 thread/object, 6-plane frustum test

### 3.3 Meshlet Culling (Hierarchical)

For meshes >500K triangles:
```
Level 0 (coarse) → frustum cull
    ↓
Depth pre-pass (visible clusters only)
    ↓
HZB pyramid build (downsample_max)
    ↓
Level 1 (fine) → frustum + HZB occlusion cull
    ↓
Indirect draw with visible cluster counts
```

Shader: `shaders/cluster_tree_cull.wgsl`

## 4. Lighting System

### 4.1 Light Types

| Type | Shadow | Culling | Parameters |
|------|--------|---------|------------|
| DirectionalLight | CSM (4 cascades) | Frustum | direction, color, intensity |
| PointLight | Omni (cubemap) | Cluster | position, color, intensity |
| SpotLight | - | Cluster | position, direction, cutoff, falloff |
| HemisphereLight | - | - | sky/ground color, intensity, up direction |
| LightProbe | - | - | L2 SH 9 RGB coeffs, intensity |
| AreaLight | - | - | position, direction, size, shape |

### 4.2 Cluster-Based Light Culling

- Grid: 16×8×24 (X×Y×Z) in clip space
- Each cell stores: light indices, light count
- Compute shader assigns lights to grid cells
- Fragment shader reads per-cluster light list

### 4.3 LightSetTable (Deduplication)

Each unique combination of light directions/colors/types/positions is stored once:
- `DrawCall.light_set_id: u32` (4 bytes)
- Lookup: `light_sets.get(id) → PackedLights`
- Saving: ~1280B → 4B per draw call (~1.2GB saved @ 1M objects)

### 4.4 Image-Based Lighting (IBL)

- HDR environment map → irradiance convolution + prefiltered envmap
- BRDF LUT (split-sum approximation)
- Precomputed at startup or on environment change

## 5. PBR Shading Model

### 5.1 BRDF Components

- **Diffuse**: Lambertian with Disney diffuse for roughness
- **Specular**: GGX normal distribution, Smith geometry attenuation, Schlick Fresnel
- **IBL**: Split-sum approximation with prefiltered envmap + BRDF LUT

### 5.2 Per-Instance Data (96 bytes)

```hlsl
struct InstanceData {
    model: mat4x4<f32>,     // 64 bytes
    mvp: mat4x4<f32>,       // 64 bytes
    diffuse_color: vec4<f32>,  // 16 bytes
    metallic_roughness: vec4<f32>,
    emissive: vec4<f32>,
    morph_weights: array<f32, 8>,
}
```

### 5.3 Material Pipeline

- `MaterialNode` in scene → `CachedDrawMetadata` (72B, dirty-updated)
- `MaterialUniform` (48B, uploaded with draw data)
- Material binding groups cached by texture path hash
- Alpha modes: Opaque, Mask (threshold discard), Blend

## 6. Shadow Mapping

### 6.1 Cascaded Shadow Maps (CSM)

- 4 cascades with log-uniform split scheme
- Cascade scene bounds aggregate visible draw-call world AABBs
  (`union_draw_call_aabbs`); scene traversal (`aabb_from_scene`) is only a
  fallback when no draw call carries bounds
- Lambda parameter controls split distribution
- Each cascade: orthographic projection from light perspective
- 8% blend zone between cascades
- PCF filtering with configurable kernel radius
- Shadow factor computed in PBR fragment shader

### 6.2 Omni-Directional Shadows

- Point light → cubemap rendering (6 faces)
- Shadow pool texture: 512×512 per face
- Used by cluster light system

## 7. Post-Processing Effects

### 7.1 Temporal Anti-Aliasing (TAA)

- YCoCg color space for better quality
- AABB clipping (3×3 neighborhood) to prevent ghosting
- Motion vector buffer for reprojection
- Blend factor: 0.05–0.1 (configurable)

### 7.2 Screen Space Reflections (SSR)

- HIZ-accelerated ray marching
- Parameters: step count, max distance, thickness, stride, roughness cutoff
- Output: HDR reflection texture

### 7.3 Screen Space Ambient Occlusion (SSAO)

- Hemisphere sampling with 4×4 noise rotation texture
- Parameters: radius (0.8), bias (0.02), power (1.0)
- Separable blur pass after sampling

### 7.4 Depth of Field (DOF)

- Circle-of-confusion based blur
- Parameters: focus distance, aperture, max blur radius

### 7.5 Motion Blur

- Velocity+depth buffer post-process
- Per-pixel velocity from camera + object motion

### 7.6 Volumetric Fog

- Raymarch through volume in HDR space
- Atmospheric scattering model

### 7.7 Color Grading

- LUT-based (lookup table) color transformation
- Applied before tonemapping

### 7.8 Bloom

- Prefilter compute shader → half-resolution bloom target
- Multiple mip levels for wide bloom
- Composite with HDR before tonemap

### 7.9 Auto Exposure

- HDR luminance-based eye adaptation
- Histogram approach with adaptation speed

## 8. Sorting Strategy

| Pass | Sort Key | Purpose |
|------|----------|---------|
| Solid | light_hash → material_key | Group same lights/materials |
| Edge | display_mode → overlay_color → mesh_handle | Reduce state changes |
| Selection | display_mode → mesh_handle | Batching efficiency |
| Transparent | camera_distance (far→near) | Correct alpha blending |

## 9. Draw Call Batching

### 9.1 Material Batching

```
draw_opaque_triangle_batches():
  for each material group:
    set_bind_group(material)
    for each mesh in group:
      skip set_vertex_buffer if same as last
      draw_indexed(instances)
```

### 9.2 Instance Batching

Multiple instances of the same mesh share:
- Vertex buffer (bound once)
- Material bind group (bound once)
- Different per-instance data (model matrix, color) via storage buffer

### 9.3 Indirect Draw (GPU-Driven)

```
GPU compute writes:
  → instance_indices_buffer (visible instance IDs)
  → indirect_args_buffer (DrawIndirectArgs per mesh)

CPU render pass:
  draw_indexed_indirect(indirect_args_buffer)
```

## 10. Performance Modes

### 10.1 Adaptive Quality

5 levels controlled by `AdaptiveQualityMode`:
- Level 0 (idle): Full quality — all effects enabled
- Level 1: Reduced shadow cascade count, larger bloom step
- Level 2: Disable DOF, SSR step reduction
- Level 3: Disable SSR, reduce SSAO samples
- Level 4 (heavy load): Disable most post-effects, force FXAA

### 10.2 Triggers

- Interaction active (camera orbiting/panning/zooming) → immediate reduction
- Triangle count > threshold → gradual reduction
- EMA (exponential moving average) with 30-frame cooldown for prevention of rapid toggling

The visible triangle budget (`PERFORMANCE_MODE_TRIANGLE_THRESHOLD`,
`frame_scheduler.rs` and `execute.rs` `build_frame_stats`) counts each
draw call by its actual drawn range: `index_draw_count / 3` when the draw
call carries an index slice, otherwise the attached index buffer or vertex
count. Multi-part `GeometrySpec` meshes emit several draw calls that share
one full index buffer and select a range via `index_first` /
`index_draw_count`, so counting the full buffer per part would multiply
the total by the part count and falsely trip performance mode. While
performance mode is active, `film.rs` suppresses the hidden-line,
wireframe and edge overlay passes and `pass_orchestration.rs` downgrades
edge-bearing display modes to `Shaded`.

## 11. Display Modes

| Mode | Description | Implementation |
|------|-------------|----------------|
| Shaded | Full PBR shading | Default solid pass |
| ShadedWithEdges | PBR + edge overlay | Solid pass + edge pass (depth-tested) |
| Wireframe | Wireframe only | Wireframe pass using the AA expanded-quad line pipeline |
| HiddenLine | Hidden line removal | Dark fill + visible crease + dashed occluded edges (inverted depth) |
| Flat | Flat (no lighting) | Flat color vertex shader |

Feature edges and full wireframe both use the expanded-quad `line_aa.wgsl`
pipeline (pixel-space expansion, SDF core half-width = `feature_edge_width * 0.4`
clamped to `>= 0.15px`, plus a 0.6px AA feather; the fragment shader caps peak
coverage at 0.88 so AA quads meeting at shared endpoints stay soft dark-gray
rather than stacking into hard black). `Renderer.feature_edge_color` / `set_feature_edge_color` and
`Renderer.feature_edge_width` / `set_feature_edge_width` (0.5..=6.0 px,
default 1.0) are exposed publicly and mirrored in `DisplaySettings`; the
Studio/Editor render inspector edits both. GPU meshes cache expanded vertex
buffers for feature and wireframe edges, with a CPU fallback for non-cached
draw calls. Fill pipelines write biased depth, while `edge_overlay_aa` carries
the opposite signed bias for both forward and reversed-Z so coplanar trim
edges pass the depth test against fills without bleeding through unrelated
surfaces. Edge, wireframe and hidden-line passes receive the same world-space
clip planes / model matrix as the solid pass (`LineUniforms` and `FlatUniforms`
carry `model`, `clip_planes`, `clip_count`) and discard fragments on the
clipped side, so section clipping removes edges together with the solid.

## 12. Dual Fidelity Pipeline (B-Rep + Mesh)

Both exact surfaces (B-Rep/NURBS) and discrete polygon meshes feed one render
contract so passes never branch on geometry origin.

### 12.1 Data-specification contract (no direct interface calls)

Geometry kernels and the renderer are decoupled by a versioned, serializable
data document, not by a trait or callback interface:

- `rc3d_core::geometry_spec` owns `GeometrySpec` (+ `GEOMETRY_SPEC_VERSION`):
  `spec_id`, `source_revision`, `GeometryFidelity`, `GeometryBounds`, named
  `GeometryVertex` attributes, triangle `indices`, optional `parts`
  (material/face ranges), `edge_sets` (feature/wireframe/boundary/silhouette/iso
  with per-set `EdgeSource`) and `RefinementMode`. `GeometrySpecRequest` is the
  plain-data evaluation/refinement request (MVP, viewport, camera/light,
  `FidelityPolicy`, quality scale). `GeometrySpec::key()` / `content_hash()`
  provide cache identity; `validate()` checks structural invariants. The key is
  memoized inside the document (`OnceLock`) so per-frame collection only
  compares cached keys; callers must call `invalidate_key_cache()` after any
  in-place mutation (refinement, LOD staging).
- `GeometryFidelity::resolve_edge_style(EdgeStyle)` maps a requested edge style
  to `EdgeOverlaySource` (`None`, `ProviderEdges`, `ProviderWireEdges`,
  `MeshDerived`) from metadata alone; render passes never inspect
  `GeometrySourceKind`.
- Geometry-side adapters only produce `GeometrySpec` documents:
  - `rc3d-mesh/src/fidelity.rs` — `mesh_to_geometry_spec`: preserves
    authored/analytic normals, crease-splits missing normals, extracts welded
    topology edges or emits explicit topological edges.
  - `rc3d-nurbs/src/spec.rs` — `NurbsGeometrySpecBuilder`: analytic normals,
    screen-space adaptive tessellation driven by `GeometrySpecRequest`, exact
    boundary curve edge sets, content-derived `spec_id` and view-qualified
    `source_revision`.
  - External B-Rep kernel adapter (for example a `dogs`/OCCT process): emits the
    same `GeometrySpec` document (JSON or another serde transport) without
    linking the geometry kernel into the renderer.
  - `rc3d-io::geometry_spec` provides JSON file/string codecs
    (`read_geometry_spec_file`, `parse_geometry_spec_json`, ...) and
    `geometry_spec_to_scene_graph` / `load_geometry_spec_scene` for
    out-of-process or file-based exchange.
  - In-memory path: `IndexedFaceSetNode::from_geometry_spec(spec)` or
    `rc3d_scene_api::Mesh::from_geometry_spec(spec)`; no serialization needed.
  - Inverse adapter: `rc3d_mesh::fidelity::geometry_spec_to_triangle_mesh` and
    `rc3d_scene::resolve_face_set_from_spec` feed CPU-side consumers.
- Render-side adapter `rc3d-render/src/spec_adapter.rs` —
  `decode_geometry_spec(&GeometrySpec)` converts named attributes/edge sets into
  GPU-facing buffers; `GeometrySpecCache` stores decoded documents keyed by
  `(schema_version, spec_id, source_revision, content_hash)`.

### 12.2 Scene data and render-side cache

- `IndexedFaceSetNode.geometry_spec: Option<GeometrySpec>` carries the data
  document through the scene graph. When present, the render collector visits
  it as pure data (`geometry_spec_cache.acquire(spec)`), emits material-group
  draws, and never touches a geometry provider object. Legacy fields
  (`fidelity`, `feature_edges`, `wire_edges`) remain for compatibility, while
  `DynamicSurface` writes both the spec and legacy mirrors.
- `RenderCollector.geometry_spec_cache` (`GeometrySpecCache`) is bounded LRU
  and invalidated by `invalidate_geometry_spec(spec_id)` or
  `invalidate_mesh_cache()`; `collect_geometry_spec(&GeometrySpec, ...)` emits
  a draw call directly from data. `geometry_spec_request(...)` builds a
  `GeometrySpecRequest` document that a host can route to any geometry adapter
  (in-process, worker thread or IPC); the renderer holds no reference to it.
- Internal CPU consumers read the same document: `GetBoundingBoxAction`,
  `RayPickAction`, `IntersectionDetectionAction`, `rc3d-pdf` export and the
  scene-api `Mesh` shape fall back to legacy Coordinate3 data only when
  `geometry_spec` is `None`.
- The render decode path honors `parts` for material groups (`material_slot`
  indexing `IndexedFaceSetNode.materials`) and builds meshlet data for large
  specs; validation rejects malformed part ranges, non-triangle index buffers,
  out-of-range indices and non-finite attributes/bounds. `Silhouette` edge sets
  are decoded separately and override triangle-derived silhouettes through
  `resolve_edge_style_with_silhouette`.
- The pipeline (fill, depth prepass, edge overlay, hidden-line, HLR, wireframe)
  consumes only decoded `GeometrySpec` buffers plus `GeometryFidelity` policy;
  no pass branches on B-Rep vs mesh origin.

### 12.3 Closed-loops

- **World labels**: rasterized glyph masks + SDFs are cached in an LRU inside
  `WorldLabelFont` keyed by font, style, text and raster pixel size.
- **Exact loop**: geometry source -> `GeometrySpec` document ->
  `IndexedFaceSet.geometry_spec` -> render-side decode -> GPU.
  `rc3d-engine-api/src/refinement.rs` (`GeometryRefinementRuntime`) drives the
  runtime loop: after camera updates it snapshots the active camera (or all
  layout viewport cameras via `layout_refinement_cameras`), gathers each bound
  node's render-traversal model matrix, builds a plain-data
  `GeometrySpecRequest` when the view/policy signature changes and the camera
  has settled, invokes the registered geometry-side adapter closure, and writes
  the returned `GeometrySpec` back into the node (plus legacy mirrors and
  same-scope property siblings). Multi-viewport frames merge per-node demand by
  selecting the visible camera with the smallest world units per pixel.
  Synchronous binding via `Engine::geometry_refinement_mut()`
  (`bind_nurbs_builder` / `bind_nurbs_surface` / `bind_refiner`) or
  asynchronous queue binding via `bind_async(node)` +
  `GeometrySpecRequestDocument` / `GeometrySpecResponseDocument` envelopes
  (`Engine::take_refinement_requests` / `submit_refinement_response`), which
  support worker threads, IPC, pipes and JSON files through the `rc3d-io`
  request/response codecs. Responses are validated, matched by request id and
  spec id, normalized to a fresh revision, and retired revisions are reclaimed
  from `RenderCollector.geometry_spec_cache`. The renderer never sees the
  adapter. Feature edges come from exact boundary or trim curves, never
  dihedral angles.
- **Mesh loop**: STL/OBJ/glTF/FBX importers build a `GeometrySpec` at import
  time through `rc3d_io::geometry_spec::geometry_spec_from_imported_mesh`
  (attached via `attach_geometry_spec_to_node` beside legacy mirrors); authored
  attributes stay untouched (OBJ `vn`, glTF/FBX normals/UVs), OBJ material
  slots become `GeometryPart`s, missing normals use crease splitting, and
  feature edges use welded topology. Refinement is limited to LOD/meshlet swaps
  and optional displacement/subdivision data, never re-averaging authored
  normals. `streaming_lod` handles standalone static spec-backed large meshes
  (`IndexedFaceSet.geometry_spec` without legacy `Coordinate3`): it rebuilds
  preview stages directly from the source document into `spec_stages` and
  applies/restores `GeometrySpec` + `coord_index` without requiring vertex
  point arrays; legacy paired nodes still sync their spec mirror at each stage.
  Stage generation uses spec-native `decimate_geometry_spec`, which copies
  vertex attributes verbatim (authored/analytic normals, UVs, tangents),
  preserves `fidelity`, `edge_sets` and `bounds`, and rebuilds `parts`
  (`material_slot` + `face_id`) from the source partitions.
- **Shared render stage**: inverse-transpose normal transform, polygon-offset
  depth stability for fill vs edge overlay, directional FXAA, and the same
  solid/wireframe/edge passes consume both outputs identically.
- **Export loop**: `write_ascii_stl_spec`, `write_binary_stl_spec`,
  `serialize_obj_from_spec` and `write_obj_spec` consume the same
  `GeometrySpec` document (including `parts` material runs); the PDF extractor
  consumes spec-backed nodes and preserves active material textures for both
  spec and legacy paths. `nurbs_spec_viewer` demonstrates the exact NURBS loop
  end to end: `NurbsGeometrySpecBuilder::build_spec(request)` ->
  `IndexedFaceSetNode::from_geometry_spec(spec)` -> render, with the node bound
  to `GeometryRefinementRuntime` for camera-settle re-evaluation.

### 12.4 Interface and integration docs

- Interface contract, API surface, invariants, errors and versioning:
  [geometry-spec-interface.md](geometry-spec-interface.md).
- Third-party geometry kernel / mesh pipeline onboarding (in-process,
  worker thread, IPC, file transport):
  [geometry-spec-integration.md](geometry-spec-integration.md).

## 13. Mayo / OCCT Rendering Parity

Features matched against Mayo CAD (OpenCASCADE AIS/Prs3d/V3d):

| Mayo feature | rustcoin3d implementation |
|---|---|
| `Graphic3d_NOM_PLASTER` default CAD material | `MaterialNode::plaster()` / `MaterialElement::plaster()` / `Material::plaster()` presets; `Renderer::set_cad_plaster_shading(true)` forces matte PBR/Phong shading (metallic 0, roughness 0.95, near-zero specular) across opaque, transparent, instanced and meshlet draw paths |
| Two-sided lighting by primitive facing (OpenGL/OCCT convention) | `pbr.wgsl` `pbr_shade` flips the interpolated normal using `@builtin(front_facing)` instead of `dot(normal, view)`. Grazing silhouette fragments on smooth curved surfaces keep their analytic vertex normal even when it tilts past 90 degrees to the view, avoiding the 180-degree normal inversion that produced dark facet bands; applied to `fs_main` and `fs_main_wboit`. |
| `SetIsoOnTriangulation(true)` parametric curves | `EdgeSetKind::Iso` edge set emitted by `NurbsGeometrySpecBuilder`; `GeometrySpec::feature_edges()` / `wire_edges()` include isolines |
| `Aspect_Grid` privileged planes / circular / points | `rc3d_render::grid::GridSettings` (plane, kind, draw mode, origin, step, size, rotation, divisions, base/tenth colors, `auto_fit`, `fill_viewport`) driven by Studio/Editor render inspector; `fill_viewport` derives the rectangular grid extent from the view-projection work-plane footprint |
| Viewer origin trihedron | `Renderer::show_origin_trihedron` + `origin_trihedron_size` drawn by `pass_origin_trihedron` |
| `MeshVS_DA_DisplayNodes` | `Renderer::show_mesh_nodes` draws world-space vertex crosses derived from mesh draw calls (`pass_mesh_node_markers`) |
| Section capping + hatching | `SectionPlaneNode` / `SectionCapStyle`; OCCT/Mayo-style per-part capping groups: draw calls sharing a mesh/model (material-split runs of one solid) are merged, each group's planar fan is rasterized with stencil parity inversion (`section_cap_contour`: `Invert` on both faces, 1-bit read/write mask) and then a fullscreen ray/plane fill (`section_cap_fill`, `section_cap.wgsl`) paints only pixels with odd parity, so nested void shells cancel and cavities stay open independent of triangle winding. Each group runs in its own stencil-cleared pass scissored to the part's projected world AABB; `Renderer::set_section_cap_object_material(true)` tints caps with the cut part's own albedo and modulates hatch lines like OCCT `SetUseObjectMaterial(true)` (copusv enables it), while `false` keeps the uniform `SectionCapStyle::color`. Cut-boundary contour lines are generated from CPU mesh/plane triangle intersections (cached per plane and draw-call identity in `renderer/section_caps.rs`; draw calls whose world AABB does not straddle the plane are skipped, and coincident duplicate segments are removed by exact-bit canonical sort), rendered once per plane with the AA line pipeline (`section_line_pool`, `edge_overlay_aa`) for continuous CAD section outlines along smooth tessellated faces. The cap fragment shader adds a signed `params.x` depth offset (+ forward-Z, - reversed-Z) to `frag_depth` because pipeline depth bias is ignored for shader-written depth, keeping coplanar contour lines and feature edges above the cap. Closed-shell capping filter (OCCT): per-group triangles are spatially welded into connected components; only components whose undirected edges each have exactly two oppositely oriented incident triangles produce cap fans, so open shells and non-closed surfaces show no cap while cut contours remain. Group classification is cached across plane moves. Style overrides: `Renderer::section_contour_color`, `section_contour_width`, `section_contours_enabled`, `section_cap_use_object_material` (`set_section_contour_*` / `set_section_contours_enabled` / `set_section_cap_object_material`); `copusv` exposes Part Material Cap plus contour-line enable/width controls in the Section Clip panel and Section menu. |
| Hidden line removal (`Prs3d_TOH_PolyAlgo`) | Already covered by `DisplayMode::HiddenLine` (`pass_hidden.rs`) |
| Offscreen high-res snapshot + 4x AA (`V3d_View::ToPixMap`: width/height, keep ratio) | `rc3d_render::SnapshotOptions` (`width`, `height`, `keep_aspect_ratio`, `supersample` 1/2/4) + `Renderer::render_to_image_with_options` / `Engine::render_to_image(_with_options)` (render at `factor * size`, box downsample); when capture aspect differs from the active viewport, draw-call clip-space X is rescaled to the capture aspect without resizing the surface or mutating camera projection; Studio/Editor "Export screenshot" opens the snapshot options dialog |
| Live anti-aliasing (4x MSAA) | Hardware 4x MSAA on the live LDR path: `Renderer` probes `MULTISAMPLE_X4` + `MULTISAMPLE_RESOLVE` for the surface format at startup, allocates 4x scene color/depth targets sized to the active pass target, compiles sample-count 4 solid/flat/edge/AA-line/section-cap pipelines (plus MSAA background, custom-shader and decal/point-cloud passes), renders every 3D pass into the multisampled attachments, resolves into the single-sample LDR shade film and rebuilds single-sample occlusion depth (`pass_overlay_depth`) for grid/markup/HUD overlays. `Renderer::set_ldr_msaa(true)` / `apply_settings` (`PostEffectSettings::ldr_msaa`) and the `LDR MSAA 4x` Studio/Editor toggle select MSAA mutually exclusively with FXAA/SMAA; MSAA 4x is the default LDR anti-aliasing mode on adapters that support it (FXAA is the fallback); `copusv` keeps that renderer default unless `--aa=fxaa|smaa|msaa|off` selects a mode for demos on the LDR path. `PostProcess` GPU timing covers LDR SMAA/FXAA/blit plus HDR post. MSAA frames fall back to the painter transparency path (instead of WBOIT), skip the HZB prepass, and frames with volume commands or HDR post-processing use the regular single-sample path. Offscreen snapshots and overlay viewport tiles keep the FXAA film path plus 1x/2x/4x supersampling. The LDR film path also offers directional FXAA or the two-pass SMAA chain (`smaa_edge.wgsl` -> R8 edge mask -> orientation-aware `smaa_blend.wgsl`). Exposed in Studio/Editor View > Render features as `LDR FXAA` / `LDR SMAA` / `LDR MSAA 4x`; `import_viewer --aa=fxaa|smaa|msaa|off`. |
| Selection fill highlight (`Prs3d_TypeOfHighlight_Selected`) | `selection_outline_composite.wgsl` adds an additive tint over visible selected pixels (mask visibility-gated, occluded pixels excluded) controlled by `Renderer::selection_fill_opacity` (default 0.22) and `Renderer::selection_fill_color` (default Mayo/OCCT sky blue `#80C8FF`), alongside the independently colored screen-space outline. Studio/Editor render inspector exposes both the fill strength slider and fill color picker. |
| Default CAD background gradient | `BackgroundSettings::mayo_cad_gradient()` reproduces the OCCT/Mayo `#8094FF` top to `#FFFFFF` bottom vertical gradient; Studio/Editor View > Background exposes a "Mayo CAD gradient" preset. |
| `MeshVS_DMF_Shrink` / `MeshVS_DA_ShrinkCoeff` | `rc3d_core::geometry_presentation::shrink_geometry_spec` pulls every triangle toward its centroid by the shrink coefficient in `(0, 1]`, de-indexes shared vertices into separated elements, shrinks wireframe/feature edge pairs toward their midpoints and derives a fresh spec identity/cache key; `rc3d_mesh::shrink_mesh` / `TriangleMesh::shrink` provide the CPU-mesh equivalent preserving normals/UVs/tangents; `IndexedFaceSetNode::apply_shrink` toggles the display mode on data-backed nodes. |
| `MeshVS_NodalColorPrsBuilder` | Per-vertex RGBA nodal colors carried in `GeometrySpec::nodal_colors` (validated to match vertex count) and decoded into the GPU `Vertex` attribute location 4 (`color: vec4<f32>` at 16-byte stride); PBR, Phong, flat-color, cube-capture and custom-material shaders multiply vertex color into albedo/alpha so scalar fields interpolate smoothly across triangles. `rc3d_scene::annotation::NodalColorPrsBuilder` + `NodalColorMap` (CoolWarm, Jet, Viridis, Rainbow, Grayscale, optional range/alpha/invert) map per-node scalar fields into colors (`apply_to_spec` / `apply_to_face_set`), and `IndexedFaceSetNode::apply_nodal_colors` exposes the builder on nodes; legacy `IndexedFaceSetNode::nodal_colors` are matched onto decoded spec vertices at traversal time. |
| Frame submission efficiency | `MaterialLibrary` maps use copy-on-write `Arc<HashMap>` with a revision counter so the per-frame collector reset and renderer handoff are O(1) pointer clones; `Engine::render_with_overlay` swaps `collector.draw_calls` with `cached_draw_calls` instead of deep-cloning the draw list each frame. When `SceneGraph::has_any_dirty()` is false and `state_revision`, selection/tints, hidden nodes, materials revision, display mode and ghost/xray settings match the last traversal, the engine's static-frame fast path skips collector reset, scene traversal, markup/section/light collection, camera application and effect re-collection, replaying cached draw calls and effect commands instead. `SceneGraph::get_mut` bumps `state_revision`, so any external mutation safely forces a fresh traversal. FlatDrawCache rebuild is gated to the parallel-traversal path, `update_lod_levels` / `update_camera_recursive` use iterative stacks without per-node child-vector clones, and camera-node updates only touch the graph when camera values actually differ. The engine passes its static-frame decision to `Renderer::set_scene_input_static`; when set, `bvh_frustum_cull` replays cached `static_visible_indices` without BVH AABB diffing or tree queries (incremental BVH updates clear the static cache whenever scene input changes) and pass orchestration skips sorting solid/edge/selected draw orders. Secondary per-frame tree walks (refinement camera harvesting, LOD level updates, stereo eye collection, gizmo synchronization, cube camera probe scans, HUD markup text line layout) are gated on scene revision, camera movement or renderer extent, while `reclaim_retired_spec_revisions` still drains retired geometry-spec caches every frame. In the release `large_scene_stress` benchmark (9997 draws, 9.2M triangles), stationary-frame `bvh_frustum_cull` dropped from ~2.15 ms to ~0.01 ms and sorting from ~0.24 ms to ~0.00 ms (CPU spans logged via `RUST_LOG=rc3d_render=debug`). |

Remaining Mayo-specific differences: none tracked; live 4x MSAA and offscreen 1x/2x/4x supersampling are both implemented.

## 14. Camera Interaction Smoothing & Frame Pacing

Mouse orbit, pan and wheel zoom are decoupled from raw event timing:

- `CameraController::orbit` / `pan` / `zoom` accumulate pending input
  (orbit/pitch deltas, world-space pan translation, log-distance zoom) instead
  of mutating the camera in one event step.
- `CameraController::advance(dt)` eases pending motion into the camera with
  frame-rate independent exponential smoothing (`ORBIT_TAU_SEC` /
  `PAN_TAU_SEC` 35 ms, `ZOOM_TAU_SEC` 70 ms; pitch clamped to the pole limit;
  smoothing step clamped by `MAX_SMOOTH_DT` 33 ms so a frame hitch resolves
  gradually instead of jumping; leftover input snapped to zero within
  `MOTION_EPS`). `Engine::render_with_overlay` calls it (using an
  `Instant`-measured dt clamped to 100 ms) before updating camera nodes or
  overlay viewports, so multiple cursor events delivered between frames become
  continuous motion and discrete wheel notches glide.
- `set_view_preset`, `set_view_from_direction`, `fit_bounds`, bookmark recall and
  walk-mode toggles clear pending motion so presets remain instantaneous.
- Near/far clip planes follow the scene AABB in view space rather than
  `distance * 0.001` / `distance * 20`. Orthographic zoom keeps the camera eye
  in front of that AABB so a large assembly is not sliced when the orbit
  distance shrinks; `Engine::sync_camera_clip_bounds` refreshes the AABB when
  the scene graph revision changes.
- `is_flying` / `is_smoothing` drive continuous redraw. Studio's redraw policy
  (`rc3d-studio/src/redraw.rs`) includes main and all viewport camera
  controllers in `camera_wants_continuous_redraw`. When `should_keep_redrawing`
  is true (camera held, smoothing/fly-to active, gizmo/nav-cube drag,
  markup/selection drag), each presented frame schedules the next
  `RedrawKind::Full`; the event loop itself stays on event-driven
  `ControlFlow::Wait` instead of busy-spinning with `ControlFlow::Poll` against
  the vsync-limited swapchain. Idle pointer motion over UI chrome is coalesced
  by `schedule_pointer_redraw` and only requests `RedrawKind::UiOnly` at most
  once per 16 ms.
- Editor pointer routing (`EventRouteOpts::editor()`) sets `pick_on_move: false`
  and `scene_pointer_pick: false`, so idle cursor motion over the viewport and
  button press/release do not run `HandleEventAction` picking when the scene has
  no enabled `EventCallback` nodes. Pointer routing additionally skips that
  traversal while a camera orbit/pan drag is held, and `interaction::on_cursor_moved`
  bypasses gizmo hover hit testing during camera drag. Cursor icon updates are
  deduplicated in `HostState.last_cursor` so Win32 `SetCursor` is only called when
  the shape actually changes.
- `RayPickAction` (`rc3d-actions/src/ray_pick/mesh_pick.rs`) caches **local-space**
  BVHs: `GeometrySpec` BVHs are keyed by `GeometrySpecKey` alone and procedural
  `IndexedFaceSet` BVHs by `(NodeId, FNV-1a hash of Coordinate3 points + coord_index)`.
  Each cache is a bounded `lru::LruCache` (64 entries, least-recently-used eviction)
  rather than an unbounded map that clears wholesale on overflow. Meshes below 4096
  triangles test triangles directly. Picking transforms the world ray by the node's
  inverse model matrix, casts in local space, then scales `t` back and transforms
  the hit normal by the inverse transpose (sign-corrected for negative determinants).
  Moving, rotating, or scaling a node therefore never rebuilds a BVH. In-place edits
  to legacy `Coordinate3`/`coord_index` data change the content hash and
  automatically invalidate the procedural cache.
  Traversal avoids deep-copying geometry into `State`: `RayPickAction` tracks the
  active `Coordinate3` NodeId per Separator scope and borrows its point slice directly
  from the scene graph, while `Normal`/`TextureCoordinate2`/`Material` payloads are
  not cloned at all.
  `rc3d_mesh::Bvh::from_triangles` builds nodes with precomputed centroids and
  in-place median partitioning, and stores the post-order **root node index** so
  `intersect_ray`/`triangles_touching_frustum` start at the actual root rather than
  node 0. Warm picks on a 22k-triangle STL spend ~0.02 ms in BVH lookup+caster;
  the one-time cold BVH build is ~60 ms in a debug build.
- Renderer and export traversals use the same zero-copy property resolution:
  `RenderCollector` (`render_action/visit.rs`, via `PropertyScope`),
  `GetBoundingBoxAction`, `IntersectionDetectionAction` and the U3D PDF
  `MeshCollector` track the active `Coordinate3` / `Normal` /
  `TextureCoordinate2` `NodeId` per Separator scope and borrow vertex slices
  directly from the scene graph. No vertex/normal/UV buffers are cloned into
  `State`, so `State::push_all()` clones only lightweight property elements even
  with deeply nested Separators and large models.
- Material and light state is shared instead of deep-cloned: `MaterialElement`
  stores its texture paths and `custom_wgsl` as `Option<Arc<str>>`, and
  `LightElement.lights` is an `Arc<Vec<LightData>>` (mutation via
  `Arc::make_mut`). `RenderCollector` memoizes node-to-`MaterialElement`
  resolution per `NodeId` keyed by a content hash of the resolved
  `MaterialNode` (including `MaterialLibrary` overrides), rebuilding only when
  the material changes; `DrawCall` texture/shader paths clone the shared `Arc`
  instead of allocating new strings per draw.
- Overlay viewports (nav cube) cache their per-tile depth textures in
  `QuadViewTile.depth` and reuse them across frames while dimensions match,
  avoiding per-frame GPU texture creation/destruction during camera motion.
- GPU timestamp profiler (`rc3d-render/src/profiler.rs`) performs asynchronous
  readback using a ring of staging buffers: `GpuTimer::collect` kicks
  `map_async` and harvests completed samples with non-blocking
  `device.poll(PollType::Poll)` instead of calling
  `poll(PollType::wait_indefinitely())`. Frame N+1 can therefore be encoded and
  submitted while frame N is still on the GPU, keeping CPU-side UI/input work
  off the vsync critical path and eliminating periodic missed-vsync frame
  pacing gaps during mouse orbit/pan/zoom.

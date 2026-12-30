# GeometrySpec 接口说明

本文档定义 rustcoin3d 精确几何（B-Rep / NURBS）与离散网格统一收敛后的**接口契约**：数据结构、公开 API、不变量、错误语义、缓存键、版本策略与分层边界。接入与集成示例见 [geometry-spec-integration.md](geometry-spec-integration.md)。

## 1. 边界模型

几何侧与渲染侧**只通过数据文档交互**，不共享 trait、回调对象或内存缓冲布局：

```
Geometry producer (rc3d-mesh / rc3d-nurbs / rc3d-io / external kernel)
        │  GeometrySpec (plain data, serde)
        ▼
rc3d-core::geometry_spec  (canonical contract)
        │  IndexedFaceSetNode.geometry_spec
        ▼
rc3d-render::spec_adapter (decode / cache)
        │  DecodedGeometrySpec (GPU-facing buffers)
        ▼
render passes (fill / prepass / edges / wireframe / silhouette)

Refinement loop (rc3d-engine-api::refinement, composition layer)
  camera snapshot -> GeometrySpecRequestDocument -> producer
                  <- GeometrySpecResponseDocument <- refined GeometrySpec written back
```

| 层 | Crate / 模块 | 职责 | 禁止事项 |
|---|---|---|---|
| 数据契约 | `rc3d-core::geometry_spec`, `rc3d-core::fidelity` | 版本化可序列化文档、保真元数据、校验、键与哈希 | 不依赖 scene / render / io / 几何引擎 |
| 几何适配 | `rc3d-mesh::fidelity`, `rc3d-nurbs::spec`, `rc3d-io::geometry_spec` | 生成 `GeometrySpec`、导入/导出转换 | 不依赖 `rc3d-render`，不持有渲染类型 |
| 场景承载 | `rc3d-scene::node_data::shapes`, `rc3d-scene::geometry_view` | 节点保存 `Option<GeometrySpec>`，CPU 查询解包 | 不做几何生成 |
| 渲染消费 | `rc3d-render::spec_adapter`, `render_action`, `streaming_lod` | 校验解码、LRU 缓存、材质分区、边集、LOD 阶段 | 不依赖几何引擎，不按 B-Rep/网格来源分支 |
| 运行时组合 | `rc3d-engine-api::refinement`, `engine` | 相机稳定判定、请求队列、响应回灌、旧 revision 回收 | 不把 producer 对象交给渲染器 |
| CPU 消费者 | `rc3d-actions`, `rc3d-pdf`, `rc3d-scene::get_bounding_box` | 拾取、求交、包围盒、导出读取同一文档 | 仅在无 spec 时回退旧 Coordinate3 路径 |

依赖方向约束：

- `rc3d-render` 仅依赖 `rc3d-core`、`rc3d-fields`、`rc3d-mesh`、`rc3d-scene`；不依赖 `rc3d-nurbs`、`rc3d-io`、`rc3d-engine-api`。
- `rc3d-core` 不依赖任何上层 crate。
- 渲染 pass 只读取 `DecodedGeometrySpec` 与 `GeometryFidelity` 策略元数据。

## 2. 核心数据契约

### 2.1 `GeometrySpec`

定义于 `crates/rc3d-core/src/geometry_spec.rs`，`Clone + Debug + PartialEq + Serialize + Deserialize`。

| 字段 | 类型 | 语义 |
|---|---|---|
| `schema_version` | `u32` | 文档 schema 版本；反序列化缺省为 `GEOMETRY_SPEC_VERSION`（当前 `1`） |
| `spec_id` | `u64` | 几何源的稳定身份（同一 CAD 实体 / 资源内容在刷新前后保持不变） |
| `source_revision` | `u64` | 源数据 revision；内容变化时必须变化，用于渲染缓存区分 revision |
| `fidelity` | `GeometryFidelity` | 来源/法线/边线保真元数据（见 2.3） |
| `bounds` | `GeometryBounds` | 局部空间 AABB；空 bounds 时 `aabb()` 自动从顶点与边集计算 |
| `vertices` | `Vec<GeometryVertex>` | 命名属性顶点数组（非交错 GPU 布局） |
| `indices` | `Vec<u32>` | 三角形索引，长度必须为 3 的倍数 |
| `parts` | `Vec<GeometryPart>` | 材质 / CAD 面分区；为空表示整体一个 draw |
| `edge_sets` | `Vec<GeometryEdgeSet>` | 带来源的显式边集（Feature / Wireframe / Boundary / Silhouette / Iso） |
| `refinement` | `RefinementMode` | `Static`（终态）或 `ScreenSpace`（可按视图请求重评估） |

构造与查询辅助方法：

| API | 说明 |
|---|---|
| `GeometrySpec::new(spec_id, source_revision, fidelity)` | 生成当前 schema 版本的文档 |
| `is_empty()` | `vertices.is_empty() \|\| indices.is_empty()` 时无三角形可渲染 |
| `triangle_count()` | `indices.len() / 3` |
| `edge_set(kind)` / `has_edge_set(kind)` | 查询首个非空指定类型边集 |
| `feature_edges()` | 拼接 `Feature`、`Boundary` 与 `Iso` 边集 |
| `silhouette_edges()` | 拼接 `Silhouette` 边集 |
| `iso_edges()` | 拼接 `Iso` 参数等值线边集 |
| `wire_edges()` | 拼接 `Wireframe` 与 `Iso` 边集 |
| `push_edge_set(kind, source, positions)` | 仅当 `positions` 非空时追加 |
| `aabb()` | 优先有效 `bounds`，否则从顶点与边集计算；已修复非有限值判断 |
| `compute_bounds()` | 从顶点与边集计算 `GeometryBounds` |
| `content_hash()` | 影响渲染的全部字段（含 `bounds`、`parts`、边集）的稳定哈希，不含 `spec_id`/`source_revision` |
| `key()` | 返回 `GeometrySpecKey { schema_version, spec_id, source_revision, content_hash }` |
| `validate()` | 结构/数值校验（见 2.8） |
| `face_id_for_parts(parts, triangle)` / `face_id_for_triangle(triangle)` | 按 `parts` 解析 CAD 面 id；无分区时回退三角形序号 |
| `part_for_index(index)` | 查找包含索引元素的 `GeometryPart` |

### 2.2 `GeometryVertex` / `GeometryPart` / `GeometryEdgeSet`

```rust
pub struct GeometryVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub texcoord: [f32; 2],
    pub tangent: [f32; 4], // xyz + handedness w
}

pub struct GeometryPart {
    pub index_start: u32,
    pub index_count: u32,   // 必须为 3 的倍数
    pub material_slot: u32, // 对应 IndexedFaceSetNode.materials 下标
    pub face_id: u32,       // CAD 面标识
}

pub struct GeometryEdgeSet {
    pub kind: EdgeSetKind,      // Feature | Wireframe | Boundary | Silhouette | Iso
    pub source: EdgeSource,     // TopologicalTrim | TopologicalCrease | MeshCrease | ExplicitLine | None
    pub positions: Vec<[f32; 3]>, // 平铺线段列表，偶数长度
}
```

语义约定：

- `GeometryEdgeSet::Silhouette` 是视图相关轮廓边，渲染侧通过 `resolve_edge_style_with_silhouette` 优先使用它；缺失时按策略回退三角形轮廓推导。
- `GeometryEdgeSet::Boundary` 表示精确边界/周长；`Feature` 表示特征/折痕/修剪边；`Iso` 表示曲面内部的 U/V 参数等值线（对应 OCCT `SetIsoOnTriangulation(true)`），可独立于边界参与特征边/线框叠加。
- `GeometryPart::face_id` 在 `parts` 非空时驱动 `face_id_for_triangle`，供子实体选择与 CAD 面高亮；`RayPickAction` / `pick_ray` / `Engine::pick_screen` 返回的 `PickHit.face_id` 直接携带该 CAD 面 id。
- `GeometrySpec.parts` 非空且节点 `materials` 非空时，渲染侧按 `material_slot` 生成材质分组；否则回退节点旧 `material_groups`。

### 2.3 保真元数据 `GeometryFidelity`

定义于 `crates/rc3d-core/src/fidelity.rs`，`GeometryFidelity` 随文档序列化：

| 字段 | 类型 | 语义 |
|---|---|---|
| `source` | `GeometrySourceKind` | `Brep` / `NurbsSurface` / `ImportedMesh` / `ProceduralMesh` / `ExplicitLineSet` |
| `normals` | `NormalSource` | `ExactAnalytic` / `Authored` / `CreaseSplit` / `Faceted` / `NotApplicable` |
| `edges` | `EdgeSource` | `TopologicalTrim` / `TopologicalCrease` / `MeshCrease` / `ExplicitLine` / `None` |
| `screen_space_refinable` | `bool` | 几何源是否可按视图重评估 |
| `exact_query_capable` | `bool` | 是否具备精确曲面/射线查询能力 |

预置构造函数：

- `GeometryFidelity::brep()`：解析法线 + `TopologicalTrim` 边 + `screen_space_refinable = true` + `exact_query_capable = true`
- `GeometryFidelity::nurbs_surface()`：解析法线 + `TopologicalTrim` 边 + 可细化
- `GeometryFidelity::imported_mesh(authored_normals)`：`Authored` 或 `CreaseSplit` 法线 + `MeshCrease` 边 + 静态
- `GeometryFidelity::procedural_mesh()`：`CreaseSplit` + `MeshCrease` + 静态
- `GeometryFidelity::line_set()`：`ExplicitLine` 边 + 静态

策略方法：

- `preserves_normals()`：`ExactAnalytic | Authored` 为真，渲染/网格适配不得重新平均法线。
- `has_provider_edges()`：`TopologicalTrim | TopologicalCrease | ExplicitLine` 为真。
- `resolve_edge_style(style)` / `resolve_edge_style_with_silhouette(style, has_provider_silhouette)`：仅依据元数据与边线样式返回 `EdgeOverlaySource`，精确几何不回退二面角提取（轮廓样式除外，除非 provider 提供专用 silhouette 集）。

`FidelityPolicy`（视图无关质量策略，`Serialize + Deserialize`，默认值）：

| 字段 | 默认 | 语义 |
|---|---|---|
| `max_px` | `12.0` | 内部区域最大投影边长（像素） |
| `silhouette_px` | `3.0` | 轮廓附近最大投影边长（像素） |
| `terminator_px` | `6.0` | 明暗交界附近最大投影边长（像素） |
| `angle_tol` | `0.05` | 相邻采样最大法线偏差（弧度） |
| `pixel_error_target` | `0.75` | 曲线/曲面屏幕空间误差目标（像素） |
| `max_depth` | `8` | 递归细分最大深度 |
| `normal_crease_deg` | `60.0` | 三角形网格法线拆分折痕角 |
| `feature_crease_deg` | `30.0` | 三角形网格特征边提取折痕角 |

`FidelityPolicy::cache_key()` 对所有参数做稳定哈希。

### 2.4 `GeometrySpecRequest`

定义于 `rc3d-core::geometry_spec`，`Copy + PartialEq + Serialize + Deserialize`：

| 字段 | 类型 | 语义 |
|---|---|---|
| `mvp` | `Mat4` | 模型-视图-投影组合矩阵 |
| `viewport` | `(f32, f32)` | 视口像素尺寸 |
| `camera_pos` | `Vec3` | 相机世界位置 |
| `light_dir` | `Vec3` | 方向光方向 |
| `policy` | `FidelityPolicy` | 视图无关质量策略 |
| `quality_scale` | `f32` | 像素预算倍率；交互降质传 `> 1.0`，稳定默认 `1.0` |

方法：

- `sanitized_quality_scale()`：非有限或 `<= 0` 时回退 `1.0`。
- `effective_max_px()` / `effective_silhouette_px()` / `effective_terminator_px()`：应用倍率后下限 `0.25`。
- `policy_key()`：`policy.cache_key()`。
- `view_key()`：对 `mvp`（量化步长 `1e-4`）、`viewport`（`16px` 量化）、`quality_scale` 的稳定哈希，避免微小相机抖动反复失效。
- `world_units_per_pixel(world_point)`：以 `mvp` 探测该点附近一个像素对应的世界尺寸，用于自适应细分与多视口需求比较。
- `effective_pixel_error_target()`：应用 `quality_scale` 后的像素误差目标，下限 `0.1px`。
- `world_tolerance_at(world_point)`：指定世界点处一个像素预算对应的世界容差。
- `screen_space_deflection(anchor, base_deflection, min_scale)`：给定锚点（通常为包围盒中心）、基础 deflection 与最小缩放比例，返回裁剪后的屏幕空间世界 deflection；供几何适配器与外部桥接层统一使用，避免在下游应用重复实现容差策略。

### 2.5 传输文档（Request / Response）

用于跨线程、跨进程、管道或文件传输的纯数据信封，定义于 `rc3d-core::geometry_spec`，`Clone + Debug + PartialEq + Serialize + Deserialize`：

```rust
pub struct GeometrySpecRequestDocument {
    pub request_id: u64, // 宿主分配的关联 id，响应必须原样回传
    pub spec_id: u64,    // 被细化文档身份
    pub request: GeometrySpecRequest,
}

pub struct GeometrySpecResponseDocument {
    pub request_id: u64,
    pub spec: GeometrySpec,
}
```

关联与修订规则：

1. `request_id` 在整个 runtime 生命周期内唯一递增；`request_id` 未知、已被新请求覆盖、或节点/`spec_id` 已变化时，响应返回 `RefinementApplyOutcome::Stale`。
2. 响应 `spec.validate()` 失败返回 `RefinementApplyOutcome::InvalidSpec`。
3. 响应 `spec.spec_id == 0` 时采用请求目标的 `spec_id`；非零且不等于请求目标时返回 `SpecIdMismatch`。
4. 响应 `content_hash()` 与当前节点文档一致时返回 `Unchanged`，不脏化节点、不刷新缓存。
5. 内容变化但 `source_revision` 与当前文档相同的情况下，runtime 自动改为 `current.source_revision.wrapping_add(1)`，保证缓存键变化。

### 2.6 `GeometrySpecKey`

```rust
pub struct GeometrySpecKey {
    pub schema_version: u32,
    pub spec_id: u64,
    pub source_revision: u64,
    pub content_hash: u64,
}
```

缓存键语义：

- 任何影响渲染的内容（顶点属性、索引、分区、边集、保真元数据、细化模式、bounds）变化都会改变 `content_hash`。
- `spec_id` 标识几何源；`source_revision` 标识该源的某次产出。
- 渲染侧 `GeometrySpecCache` 以完整键作为 LRU 项键；同一 `spec_id` 的旧 revision 可通过 `retain_revision` / `RenderCollector::retain_geometry_spec_revision` 回收。

### 2.7 校验不变量与错误

`GeometrySpec::validate()` 返回 `Result<(), GeometrySpecError>`：

| 错误变体 | 触发条件 |
|---|---|
| `UnsupportedSchemaVersion { found, expected }` | `schema_version != GEOMETRY_SPEC_VERSION` |
| `NonTriangleIndexCount(len)` | `indices.len() % 3 != 0` |
| `IndexOutOfRange { index, vertex_count }` | 任意索引 `>= vertices.len()` |
| `InvalidPartRange { part_index, index_start, index_count, index_buffer_len }` | 分区越界或 `index_count % 3 != 0` |
| `NonFiniteBounds` | 非空 `bounds` 出现 NaN/Inf |
| `NonFiniteAttribute` | 任一顶点属性或边集坐标非有限 |
| `DegenerateEdgeSet(len)` | 边集 `positions.len() % 2 != 0` |

其他隐含约束（生产者应保证，校验器允许但不一定报错）：

- 法线与切线应为单位向量/有限值；零长度法线在反向适配器 `geometry_spec_to_triangle_mesh` 中会保留网格计算结果。
- `parts` 若覆盖三角形，应按 `index_start` 递增且不重叠；未覆盖索引在 `face_id_for_parts` 中回退三角形序号。
- `bounds` 若为空，`aabb()` 与 `compute_bounds()` 可恢复。
- `GeometrySpec::is_empty()` 为真时渲染侧跳过该节点。

`GeometrySpecError` 实现 `Display + std::error::Error`。

### 2.8 版本策略

- `GEOMETRY_SPEC_VERSION = 1`。
- 变更兼容字段可新增带 `#[serde(default)]` 的字段，不提升版本。
- 语义破坏性变化（字段重排导致旧场景文件失效、单位/索引规则变化）必须提升 `GEOMETRY_SPEC_VERSION`，并在 `validate()` 中拒绝旧版本。
- `GeometrySpecKey` 包含 `schema_version`，跨版本缓存天然隔离。
- `.ron` / `.json` 场景反序列化携带 `schema_version`；旧文件在 `serde` 缺省字段处使用 `default_spec_version()`。

## 3. 几何侧适配 API

### 3.1 网格适配（`rc3d-mesh`）

`rc3d-mesh/src/fidelity.rs`：

| API | 说明 |
|---|---|
| `MeshSpecOptions { crease_angle_deg, feature_crease_angle_deg, feature_edges, wire_edges }` | 网格转 spec 的选项，默认值 60° / 30° |
| `mesh_to_geometry_spec(&TriangleMesh, GeometryFidelity, &MeshSpecOptions) -> GeometrySpec` | 生成规范文档；`ExactAnalytic/Authored` 不重算法线，`CreaseSplit` 按折痕角拆分；显式边优先，否则从焊接拓扑提取；bounds、parts 之外的字段完整填充 |
| `geometry_spec_to_triangle_mesh(&GeometrySpec) -> Result<TriangleMesh, GeometrySpecError>` | 反向数据适配器，供 CPU 消费者/导出使用；保留法线/UV/切线，零法线回退计算值 |

`geometry_spec_to_triangle_mesh` 与 `resolve_face_set_from_spec`（`rc3d-scene::geometry_view`）会先调用 `validate()`。

### 3.2 NURBS 适配（`rc3d-nurbs`）

`rc3d-nurbs/src/spec.rs`：

- `NurbsGeometrySpecBuilder::new(surface)`：计算内容身份 `identity`。
- `source_id() -> u64`：稳定内容 id。
- `build_spec(&GeometrySpecRequest) -> GeometrySpec`：
  - 生成 `GeometryFidelity::nurbs_surface()`；
  - 使用请求的像素预算与 `quality_scale` 进行屏幕空间自适应细分；
  - 解析导数法线直接写入顶点，不重平均；
  - 四条边界曲线生成 `Boundary` 与 `Wireframe` 边集（`EdgeSource::TopologicalTrim`）；
  - 曲面内部按 U/V 方向自适应生成参数等值线并写入 `Iso` 边集（每方向 1–4 条，随控制网规模递增，容差使用屏幕空间像素预算）；
  - `spec_id = identity`，`source_revision` 混合 `identity + view_key + policy_key`；
  - `refinement = RefinementMode::ScreenSpace`；bounds 由 `compute_bounds()` 计算。

`GeometryRefinementRuntime` 提供 `bind_nurbs_builder(node, builder)` 与 `bind_nurbs_surface(node, surface)` 快捷绑定。

### 3.3 导入适配（`rc3d-io`）

`rc3d-io/src/geometry_spec.rs`：

| API | 说明 |
|---|---|
| `ImportedMeshSpecInput { positions, normals, texcoords, indices, material_slots }` | 导入网格输入 |
| `parts_from_triangle_slots(&[u32]) -> Vec<GeometryPart>` | 将逐三角形材质槽压缩为连续分区，`face_id = material_slot` |
| `geometry_spec_from_imported_mesh(ImportedMeshSpecInput) -> GeometrySpec` | 清理越界三角形；保留与位置对齐/authorship 有效的法线与 UV；其余走折痕拆分；材质槽转 `parts` |
| `attach_geometry_spec_to_node(&mut IndexedFaceSetNode, GeometrySpec)` | 写入 spec 并同步旧镜像 `fidelity` / `feature_edges` / `wire_edges`（不触碰旧 Coordinate3 兄弟） |
| `geometry_spec_to_scene_graph(GeometrySpec) -> SceneGraph` | 包装成最小场景（Separator + IndexedFaceSet） |
| `load_geometry_spec_scene(path)` | 读取 JSON 文件并包装为场景 |
| `geometry_spec_triangle_positions(&GeometrySpec)` | 校验并返回三角形位置三元组 |

STL / OBJ / glTF / FBX 导入器在导入时构建并附加 spec；OBJ 保留 `vn` 法线、UV 与 `usemtl` 材质槽。

### 3.4 STEP / B-Rep 导入与屏幕空间重网格（`rc3d-io/src/step.rs`、`step_refine.rs`）

| API | 说明 |
|---|---|
| `StepDeflection::{Prs3dHeuristic, Absolute, BBoxRelative}` / `resolve_step_deflection(mode, &TopoShape)` | 偏差模式与单形状求值；`Prs3dHeuristic` 对应 OCCT `Prs3d::GetDeflection`，场景导入按整个模型包围盒统一解析（与 Mayo 对顶层自由形状标签求值一致，不逐部件加密）；角偏差由 `StepImportOptions::angular_deflection_deg`（默认 20°，OCCT `DeviationAngle` / Mayo Normal）控制，边折线按 `CurveTessellator` 取该角度的一半 |
| `StepImportOptions` | `deflection`、`angular_deflection_deg`（角度偏差，度，范围 `(0, 180)`，默认 `DEFAULT_STEP_ANGULAR_DEFLECTION_DEG = 20.0`）、`refinement_mode`、`edge_dedup_tolerance`、`preserve_styles`、`double_sided`、`fallback_style_color` / `fallback_metallic` / `fallback_roughness`；`validate()` 校验范围，支持 serde |
| `parse_step_model(path) -> Result<BRepModel, StepError>` | 解析并保留 `BRepModel` / `TopoShape` / XCAF 样式 |
| `convert_shape_to_geometry_spec` / `convert_shape_with_deflection` | 裸 `TopoShape` 转换（无 XCAF 样式，使用回退样式） |
| `convert_shape_to_geometry_spec_with_styles` / `convert_shape_with_deflection_and_styles` | 裸 `TopoShape` + 可移植 `ShapeStyleSnapshot` 转换：按 `faces_of(shape)` 顺序为每张面映射 `material_slot` 并复用调色板；回退槽材料与 `double_sided` 仍按当前 `StepImportOptions` 求值 |
| `ShapeStyleSnapshot` / `snapshot_model_styles(model, shape, options)` | 在 STEP 解析阶段提取的可序列化面样式快照（材质调色板、`face_slots`、`default_slot`），可跨 worker IPC 传递并在后续重网格/屏幕空间细化时复用，避免丢弃 XCAF 颜色与 PBR 材质 |
| `convert_model_shape_to_geometry_spec` / `convert_model_shape_with_deflection` | 保留 XCAF 面样式与材质调色板，可由调用方传入统一偏差 |
| `ConvertedShape { spec, materials, stats }` / `into_indexed_face_set()` | 转换结果、材质调色板、`ShapeConversionStats`（缺失面、顶点/三角形/parts/材质、`EdgeStats`、分阶段耗时） |
| `parse_step_file_with_session(path, StepRefinementOptions) -> (SceneGraph, StepRefinementSession)` | 一次解析同时得到 `ScreenSpace` 初始场景与持有内核形状的细化会话 |
| `StepRefinementSession::{from_model, from_shape, from_shape_with_styles}` | 以模型、单一形状或带 `ShapeStyleSnapshot` 的轮廓构建会话；解析并缓存基础偏差（`from_model` 按模型整体包围盒解析，与 `parse_step_file_parts` 一致）与每形状包围盒中心锚点；`preserve_styles=true` 时细化保留面材质槽 |
| `StepRefinementSession::refine_request(spec_id, &GeometrySpecRequest)` | 经 `GeometrySpecRequest::screen_space_deflection` 求新线性偏差后调用同一转换实现，返回带 `ScreenSpace` 与确定性 `source_revision` 的 `ConvertedShape` |
| `StepRefinementSession::handle_request(&GeometrySpecRequestDocument)` | 传输层入口：请求文档直接转换为 `GeometrySpecResponseDocument` |
| `StepRefinementOptions { import, min_deflection_scale, anchor_override }` | 会话配置，支持 serde 与 `validate()` |
| `screen_space_step_deflection` / `step_refinement_revision` | 线性偏差与 revision 的公开纯函数 |

## 4. 渲染侧消费 API（`rc3d-render`）

### 4.1 `spec_adapter`

```rust
pub struct DecodedGeometrySpec {
    pub vertices: Arc<Vec<Vertex>>,
    pub indices: Arc<Vec<u32>>,
    pub edge_feature: Arc<Vec<[f32; 3]>>,
    pub edge_full: Arc<Vec<[f32; 3]>>,
    pub edge_silhouette: Arc<Vec<[f32; 3]>>,
    pub local_aabb: Aabb,
    pub fidelity: GeometryFidelity,
    pub parts: Vec<GeometryPart>,
    pub meshlet_data: Option<Arc<MeshletData>>,
}
```

| API | 说明 |
|---|---|
| `decode_geometry_spec(&GeometrySpec) -> DecodedGeometrySpec` | 唯一解读契约处：校验失败返回空 decoded；`parts` 为空补一个全范围分区；三角形数超过 meshlet 阈值时构建 meshlet 数据；边集按类型拆分 |
| `GeometrySpecCache::default()` / `with_capacity(n)` | 有界 LRU（默认 256 项） |
| `acquire(&GeometrySpec) -> (GeometrySpecKey, Arc<DecodedGeometrySpec>)` | 按 `spec.key()` 命中或解码入缓存，并刷新最近使用顺序 |
| `invalidate_spec(spec_id)` | 移除某 `spec_id` 的全部 revision |
| `retain_revision(spec_id, source_revision)` | 仅保留指定 revision，回收旧 revision |
| `len()` / `is_empty()` / `clear()` | 缓存状态 |

`RenderCollector` 公开：

- `geometry_spec_cache: GeometrySpecCache`
- `invalidate_geometry_spec(spec_id)`
- `retain_geometry_spec_revision(spec_id, source_revision)`
- `collect_geometry_spec(&GeometrySpec, ...)`：直接从文档发射 draw call
- `geometry_spec_request(...)`：基于当前 collector 状态构建 `GeometrySpecRequest`

### 4.2 场景承载（`rc3d-scene`）

- `IndexedFaceSetNode.geometry_spec: Option<GeometrySpec>`（serde 默认、跳过空值）。
- `IndexedFaceSetNode::from_geometry_spec(spec)`：写入 spec 并派生 `coord_index`、`fidelity`、`feature_edges`、`wire_edges` 旧镜像。
- 当 `geometry_spec` 存在时，渲染遍历与 CPU 消费者优先读 spec；旧 `Coordinate3` 路径仅作为无 spec 时的回退。

### 4.3 流式 LOD（`rc3d-render::streaming_lod`）

| API | 说明 |
|---|---|
| `FullResPatch { coord_node, ifs_node, tex_node, full_points, full_tex, full_coord_index, full_spec, spec_stages, total_full_tris, stream_stages, stage_tri_counts, current_stage, stream_start }` | 大网格预览阶段与全分辨率恢复描述；`spec_stages` 非空时优先于旧 `stream_stages` |
| `apply_decimated_preview(&mut SceneGraph) -> Vec<FullResPatch>` | 对超过 `PREVIEW_TRIANGLE_THRESHOLD`（1,000,000 三角形）的静态网格生成首阶段预览；支持无 Coordinate3 的纯 spec 节点、根节点、旧三元/二元配对节点 |
| `decimate_geometry_spec(&GeometrySpec, target_triangles) -> GeometrySpec` | spec 原生抽稀：逐属性拷贝顶点（不重算法线/UV/切线），保留 `fidelity`、`edge_sets`、`bounds`，按源分区重建 `parts`（保留 `material_slot` 与 `face_id`） |
| `FullResPatch::apply_stage_to_graph(&SceneGraph, stage_i)` | 应用阶段；配对节点同时更新旧镜像与阶段 spec |
| `FullResPatch::apply_full_to_graph(self, &mut SceneGraph)` | 恢复全分辨率旧镜像与完整 spec |
| `FullResPatch::stage_for_budget(budget)` / `final_stage_index()` | 根据三角形预算选择阶段 / 最终阶段序号 |
| `gaussian_triangle_budget(t_s, total_tris)` / `stream_step_ms()` | 流式预算曲线与步长 |

说明：`RefinementMode::ScreenSpace` 的大网格由细化闭环接管，不参与静态 LOD 抽稀。

## 5. 运行时细化 API（`rc3d-engine-api::refinement`）

### 5.1 相机采集

| API | 说明 |
|---|---|
| `RefinementCamera { view, projection, camera_pos, viewport, light_dir }` | 请求相机快照；`view_projection()` 返回 `projection * view` |
| `scene_light_direction(&SceneGraph) -> Vec3` | 场景首个方向光方向，缺省 `(-0.5, -1.0, -0.3)` 归一化 |
| `camera_from_node(&SceneGraph, camera_node, viewport, light_dir) -> Option<RefinementCamera>` | 从透视/正交相机节点构造快照 |
| `scene_refinement_camera(&SceneGraph, viewport) -> Option<RefinementCamera>` | 取场景首个相机 |
| `layout_refinement_cameras(&SceneGraph, &ViewportLayout, &ViewportCameraSet) -> Vec<RefinementCamera>` | 按布局逐视口采集绑定相机并去重；无绑定视口时回退首个场景相机与活动视口尺寸 |

### 5.2 `GeometryRefinementRuntime`

```rust
pub enum RefinementApplyOutcome {
    Applied { node: NodeId, spec_id: u64, source_revision: u64 },
    Unchanged { node: NodeId, spec_id: u64 },
    Stale,
    SpecIdMismatch { expected: u64, found: u64 },
    InvalidSpec(GeometrySpecError),
}
```

配置与绑定：

| 方法 | 说明 |
|---|---|
| `new()` / `default()` | 默认 `settle_frames = 2`，`policy = FidelityPolicy::default()` |
| `settle_frames()` / `set_settle_frames(u32)` | 相机稳定帧数阈值 |
| `policy()` / `set_policy(FidelityPolicy)` | 请求策略 |
| `bind_refiner(node, FnMut(&GeometrySpecRequest) -> GeometrySpec + 'static)` | 同步几何适配器闭包 |
| `bind_try_refiner(node, FnMut(&GeometrySpecRequest) -> Option<GeometrySpec> + 'static)` | 可失败同步适配器；返回 `None` 保留当前文档 |
| `bind_brep_shape(node, spec_id, Arc<StepRefinementSession>)` | 以 `rc3d_io::StepRefinementSession::refine_request` 为同步适配器，多节点可共享同一会话 |
| `bind_async(node)` | 异步请求模式：由队列产生 `GeometrySpecRequestDocument`，结果经 `submit_response` 回灌 |
| `bind_nurbs_surface(node, surface)` / `bind_nurbs_builder(node, builder)` | NURBS 快捷绑定 |
| `unbind(node)` | 解绑并取消该节点在途请求 |
| `clear()` | 清空绑定、在途请求、出箱请求与待回收 revision |
| `invalidate_views()` | 强制下一帧视为视图变化，清空在途请求与请求签名 |
| `invalidate_node(node)` | 仅重置该节点签名并取消其在途请求 |
| `last_refined_count()` / `last_enqueued_count()` / `pending_request_count()` / `binding_count()` | 运行时计数 |

驱动与传输：

| 方法 | 说明 |
|---|---|
| `update_frame(graph, camera, quality_scale) -> usize` | 单相机稳定判定与请求分发；返回本帧同步写入节点数 |
| `update_frame_multi(graph, cameras, quality_scale) -> usize` | 多视口版本：任一相机变化重置稳定计数；每个绑定节点只产生一个请求，选择可见且 `world_units_per_pixel` 最小（屏幕需求最高）的相机；返回同步写入节点数 |
| `refine_now(graph, camera, quality_scale)` / `refine_now_multi(graph, cameras, quality_scale)` | 绕过稳定计数立即评估，仍更新视图键 |
| `requests() -> &[GeometrySpecRequestDocument]` | 查看未取走的异步请求 |
| `take_requests() -> Vec<GeometrySpecRequestDocument>` | 取走异步请求交给 worker/IPC |
| `submit_response(graph, GeometrySpecResponseDocument) -> RefinementApplyOutcome` | 校验并回灌异步响应 |
| `take_retired_revisions() -> Vec<(u64, u64)>` | 取出 `(spec_id, keep_source_revision)` 对，供渲染缓存回收旧 revision |

行为约束：

1. 仅处理满足以下条件的绑定节点：节点存在且为 `IndexedFaceSet`，`geometry_spec` 为 `Some`，`refinement == ScreenSpace`，且节点具有有效遍历模型矩阵。
2. `SceneTraversal` 模型矩阵采集使用 `SeparatorPolicy::FlattenDirectTransforms`，与渲染遍历一致。
3. 请求签名混合 `view_key`、`policy_key` 与量化光方向；签名未变时不重复请求，也不重复入队。
4. 异步模式同一节点新的请求会覆盖旧在途请求，旧请求响应返回 `Stale`。
5. 同步/异步响应通过 `apply_or_reject_returned` 统一校验、归一化 `spec_id`、检测内容是否未变、必要时推进 revision。
6. 写入节点时 `apply_refined_spec` 同步更新 `coord_index`、`fidelity`、`feature_edges`、`wire_edges`、`geometry_spec`，并更新同父节点下首个 `Coordinate3` / `Normal` / `TextureCoordinate2` 旧镜像并置 `GEOMETRY` 脏标记。

### 5.3 `Engine` 集成入口

`rc3d-engine-api::Engine` 公开：

| API | 说明 |
|---|---|
| `geometry_refinement() -> &GeometryRefinementRuntime` | 只读访问 |
| `geometry_refinement_mut() -> &mut GeometryRefinementRuntime` | 绑定、模式、策略配置 |
| `take_refinement_requests() -> Vec<GeometrySpecRequestDocument>` | 取出异步请求（每帧 `render_with_overlay` 自动驱动 `update_frame_multi`） |
| `submit_refinement_response(GeometrySpecResponseDocument) -> RefinementApplyOutcome` | 回灌响应，并自动将旧 revision 从 `world.collector.geometry_spec_cache` 回收 |
| `set_refinement_bridge(RefinementBridge)` / `refinement_bridge: Option<RefinementBridge>` | 安装异步传输桥：`send: FnMut(Vec<GeometrySpecRequestDocument>)` 与 `poll: FnMut() -> Vec<GeometrySpecResponseDocument>`，由渲染循环自动收发，宿主仅保留线程/IPC/文件传输 |

`render_with_overlay` 中每帧顺序为：更新相机节点 -> `layout_refinement_cameras` -> `update_frame_multi` -> `RefinementBridge` 发送请求并回灌响应 -> 回收 retired revisions -> 场景遍历 -> 提交 GPU。

## 6. 文件 / IPC 编解码（`rc3d-io::geometry_spec`）

统一返回 `GeometrySpecIoError`（`Io` / `Json` / `Invalid`）：

| API | 说明 |
|---|---|
| `serialize_geometry_spec` / `parse_geometry_spec_json` / `read_geometry_spec_file` / `write_geometry_spec_file` | 几何文档 JSON 编解码，序列化前与解析后均校验 |
| `serialize_geometry_spec_request` / `parse_geometry_spec_request_json` / `read_geometry_spec_request_file` / `write_geometry_spec_request_file` | 细化请求文档 JSON；解析时校验 `quality_scale` 有限且为正 |
| `serialize_geometry_spec_response` / `parse_geometry_spec_response_json` / `read_geometry_spec_response_file` / `write_geometry_spec_response_file` | 细化响应文档 JSON；编解码均校验内嵌 `GeometrySpec` |
| `write_ascii_stl_spec` / `write_binary_stl_spec` / `serialize_obj_from_spec` / `write_obj_spec` | 直接从 `GeometrySpec` 导出（见 rc3d-io） |
| `import_file(path)` | STL/OBJ/glTF/FBX 导入并附加 spec |

## 7. 公开导出速查

- `rc3d_core`: 通过 `pub use geometry_spec::*` 与 `pub use fidelity::*` 导出全部契约类型、错误、版本常量。
- `rc3d_render`: 导出契约类型 + `decoded` / `cache` API（`decode_geometry_spec`, `DecodedGeometrySpec`, `GeometrySpecCache`）。
- `rc3d_engine_api`: 导出 `apply_refined_spec`, `camera_from_node`, `layout_refinement_cameras`, `scene_light_direction`, `scene_refinement_camera`, `GeometryRefinementRuntime`, `RefinementApplyOutcome`, `RefinementCamera`, `GeometrySpecRequestDocument`, `GeometrySpecResponseDocument`。
- `rc3d_io`: 导出上述 JSON 编解码、导入适配器与 STL/OBJ 规格导出函数。
- `rc3d_nurbs`: 导出 `NurbsGeometrySpecBuilder`。
- `rc3d_mesh::fidelity`: 透出 `rc3d_core::fidelity::*` 与 `rc3d_core::geometry_spec::*`，并提供 `mesh_to_geometry_spec` / `geometry_spec_to_triangle_mesh`。

## 8. 错误处理与兼容性清单

| 场景 | 期望行为 |
|---|---|
| 生产者返回非法文档（索引越界、非有限值、分区越界等） | 渲染侧 `decode_geometry_spec` 记录警告并返回空 decoded；runtime 返回 `InvalidSpec`；IO 解析返回 `Invalid` |
| 响应 `spec_id` 不匹配 | runtime 返回 `SpecIdMismatch`，不修改节点 |
| 响应过期/重复/已取消 | runtime 返回 `Stale` |
| 响应内容与当前节点渲染数据一致 | runtime 返回 `Unchanged`，不脏化节点 |
| 内容变化但 revision 相同 | runtime 自动推进 `source_revision`，避免旧缓存命中 |
| 节点被删除或改为静态 | 仍在途的请求响应返回 `Stale` |
| 相机连续变化 | 重置 `still_frames`，直到稳定 `settle_frames` 帧才发起请求 |
| 多视口中节点仅部分可见 | 仅在可见相机中挑屏幕需求最高者；全部不可见则不请求 |
| 旧 revision 缓存膨胀 | `apply_refined_spec` 记录 retired revision；`Engine::submit_refinement_response` 或引擎渲染循环自动 `retain_geometry_spec_revision` |
| 源几何整体替换 | 使用新的 `spec_id` 或在场景更新后调用 `collector.invalidate_geometry_spec(old_spec_id)` / `runtime.invalidate_node(node)` |

## 9. 未纳入契约的内容

- 不定义几何引擎回调 trait、渲染器句柄或共享 GPU 缓冲布局。
- 不负责 B-Rep 拓扑持久化格式（STEP/IGES/BREP 由独立几何内核/IO 层处理）。
- 不把精确拾取/求交结果写回文档；CPU 消费者目前解包三角形数据执行查询，精确查询能力通过 `GeometryFidelity::exact_query_capable` 声明供宿主侧规划。
- 不覆盖 PRC 流式 3D PDF 嵌入（U3D 已支持）。

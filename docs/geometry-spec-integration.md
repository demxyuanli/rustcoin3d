# GeometrySpec 接入说明

本文档面向几何内核、网格管线与第三方工具开发者，说明如何把精确几何（B-Rep / NURBS）或离散网格接入 rustcoin3d 的统一数据契约与屏幕空间细化闭环。契约字段、不变量与 API 清单见 [geometry-spec-interface.md](geometry-spec-interface.md)。

## 1. 选择接入方式

| 方式 | 适用场景 | 数据通道 | 是否需要 serde |
|---|---|---|---|
| 内存直传 | 几何已在同一进程内生成（导入器、程序化网格、内置 NURBS） | `GeometrySpec` 值移动/引用 | 否 |
| 同步细化闭包 | 几何计算快、可接受渲染帧内调用 | `bind_refiner` 闭包 | 否 |
| 异步队列（跨线程） | 几何计算耗时，放 worker 线程 | `take_requests` / `submit_response` | 否（类型本身可 Send） |
| IPC / 文件 / 管道 | 外部内核进程（如 `dogs`/OCCT worker）、跨语言 | JSON Request/Response 文档 | 是（JSON 字段） |

推荐路径：**精确几何**使用 `GeometrySpec` + `RefinementMode::ScreenSpace` + 同步或异步细化闭环；**静态离散网格**直接生成一次 `GeometrySpec`，超过 1M 三角形时由渲染侧 `streaming_lod` 自动复用同一文档做预览阶段。

## 2. 最小接入：内存直传

### 2.1 手工构建 `GeometrySpec`

```rust
use rc3d_core::fidelity::GeometryFidelity;
use rc3d_core::geometry_spec::{
    EdgeSetKind, GeometryBounds, GeometryPart, GeometrySpec, GeometryVertex, RefinementMode,
};
use rc3d_core::math::Vec3;

let mut spec = GeometrySpec::new(0xA11CE, 1, GeometryFidelity::brep());
spec.vertices = vec![
    GeometryVertex {
        position: [0.0, 0.0, 0.0],
        normal: [0.0, 0.0, 1.0],
        texcoord: [0.0, 0.0],
        tangent: [1.0, 0.0, 0.0, 1.0],
    },
    GeometryVertex {
        position: [1.0, 0.0, 0.0],
        normal: [0.0, 0.0, 1.0],
        texcoord: [1.0, 0.0],
        tangent: [1.0, 0.0, 0.0, 1.0],
    },
    GeometryVertex {
        position: [0.0, 1.0, 0.0],
        normal: [0.0, 0.0, 1.0],
        texcoord: [0.0, 1.0],
        tangent: [1.0, 0.0, 0.0, 1.0],
    },
];
spec.indices = vec![0, 1, 2];
spec.parts = vec![GeometryPart {
    index_start: 0,
    index_count: 3,
    material_slot: 0,
    face_id: 7,
}];
spec.push_edge_set(
    EdgeSetKind::Boundary,
    spec.fidelity.edges,
    vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
);
spec.bounds = spec.compute_bounds();
spec.refinement = RefinementMode::Static;

spec.validate().expect("valid GeometrySpec");
```

### 2.2 挂到场景节点

```rust
use rc3d_scene::node_data::{IndexedFaceSetNode, SeparatorNode};
use rc3d_scene::{NodeData, SceneGraph};

let mut graph = SceneGraph::new();
let root = graph.add_root(NodeData::Separator(SeparatorNode));
let ifs = graph.add_child(
    root,
    NodeData::IndexedFaceSet(IndexedFaceSetNode::from_geometry_spec(spec)),
);
```

`from_geometry_spec` 会同时派生旧镜像 `coord_index` / `fidelity` / `feature_edges` / `wire_edges`；渲染与 CPU 查询优先读取 `geometry_spec`。

若通过 `rc3d-io` 从文件加载：

```rust
use std::path::Path;

let graph = rc3d_io::load_geometry_spec_scene(Path::new("part.geomspec.json"))?;
```

### 2.3 材料槽

`GeometryPart::material_slot` 对应 `IndexedFaceSetNode.materials` 的下标，每个材质节点可来自 `MaterialNode`：

```rust
use rc3d_scene::node_data::{IndexedFaceSetNode, MaterialNode};

let mut ifs_node = IndexedFaceSetNode::from_geometry_spec(spec);
ifs_node.materials = vec![MaterialNode::default()];
let ifs = graph.add_child(root, NodeData::IndexedFaceSet(ifs_node));
```

`parts` 为空时回退节点 `material_groups` / 遍历材质；`parts.material_slot` 越界时会落入默认材质路径，建议在生成阶段对齐 `materials` 数量。

## 3. 精确几何接入（B-Rep / NURBS）

### 3.1 内置 NURBS 表面

```rust
use rc3d_nurbs::{NurbsGeometrySpecBuilder, NurbsRenderSurface};
use rc3d_core::geometry_spec::RefinementMode;
use rc3d_scene::node_data::{IndexedFaceSetNode, SeparatorNode};
use rc3d_scene::{NodeData, SceneGraph};

let mut builder = NurbsGeometrySpecBuilder::new(surface);
let initial = builder.build_spec(&rc3d_core::geometry_spec::GeometrySpecRequest::default());
assert_eq!(initial.refinement, RefinementMode::ScreenSpace);

let mut graph = SceneGraph::new();
let root = graph.add_root(NodeData::Separator(SeparatorNode));
let ifs_id = graph.add_child(
    root,
    NodeData::IndexedFaceSet(IndexedFaceSetNode::from_geometry_spec(initial)),
);

// In-process synchronous refinement: camera settle -> request -> build_spec -> write back.
engine
    .geometry_refinement_mut()
    .bind_nurbs_builder(ifs_id, builder);
```

运行时每帧由 `Engine::render_with_overlay` 自动采集相机并驱动；相机静止 `settle_frames` 帧后请求新文档，旧 revision 自动从渲染缓存回收。

### 3.2 自定义同步适配器

```rust
use rc3d_core::geometry_spec::{GeometrySpec, GeometrySpecRequest};

engine.geometry_refinement_mut().bind_refiner(ifs_id, move |request: &GeometrySpecRequest| {
    evaluate_my_surface(request, stable_spec_id)
});
```

要求：

- 返回的 `GeometrySpec` 必须满足 `validate()`。
- `spec_id` 保持稳定（内容身份），`source_revision` 随内容/视图变化；runtime 也会兜底：内容变化而 revision 未变时自动推进。
- `fidelity = GeometryFidelity::nurbs_surface()` 或 `GeometryFidelity::brep()`；法线使用解析值，不得重新平均。
- 精确边界/修剪曲线写入 `GeometryEdgeSet`，`source = EdgeSource::TopologicalTrim`。
- 文档声明 `refinement = RefinementMode::ScreenSpace` 才会进入细化循环。

### 3.3 外部 B-Rep 内核（dogs / OCCT worker）

外部内核无需链接 `rc3d-render`。推荐流程：

```
Host (rustcoin3d)                         Kernel process / thread
  render_with_overlay
    update_frame_multi
      -> GeometrySpecRequestDocument  --->  parse request
    take_refinement_requests
      serialize_geometry_spec_request       evaluate view-dependent tessellation
      write file / pipe frame               build GeometrySpec
                                                validate()
  submit_refinement_response  <------------  GeometrySpecResponseDocument
    apply_refined_spec                          serialize_geometry_spec_response
    retain_geometry_spec_revision
```

#### 3.3.1 内核侧评估要求

请求文档中可用的屏幕空间参数：

- `request.viewport` 像素尺寸；
- `request.effective_max_px()` / `effective_silhouette_px()` / `effective_terminator_px()` 像素预算；
- `request.policy.angle_tol` / `pixel_error_target` / `max_depth`；
- `request.world_units_per_pixel(world_point)` 用于将像素误差换算为局部世界误差；
- `request.mvp` / `camera_pos` / `light_dir` 用于轮廓与细分决策。

产出的 `GeometrySpec` 必须：

1. `fidelity = GeometryFidelity::brep()`（或自定义但保持 `source = Brep`、`normals = ExactAnalytic`、`edges = TopologicalTrim`、`screen_space_refinable = true`）。
2. 每个 CAD 面/材质区域生成 `GeometryPart`：`index_start/index_count` 为三角形索引范围，`material_slot` 对齐宿主材质表，`face_id` 为内核面标识。
3. 每个顶点写入解析法线；若有 UV/切线则一并写入。
4. 修剪/边界边写入 `EdgeSetKind::Boundary` 或 `Feature`，来源 `TopologicalTrim`；视图相关轮廓可选写入 `Silhouette`。
5. `spec_id` 等于请求的 `spec_id`（或填 `0`，runtime 会归一化）；`source_revision` 建议混合内核拓扑 revision、`request.view_key()`、`request.policy_key()`。
6. 返回前调用 `spec.validate()`，失败应报告错误而不是回传脏数据。
7. 响应必须携带原 `request.request_id`。

#### 3.3.2 内核侧最小响应代码

```rust
use rc3d_core::fidelity::GeometryFidelity;
use rc3d_core::geometry_spec::{
    GeometrySpec, GeometrySpecRequest, GeometrySpecRequestDocument, GeometrySpecResponseDocument,
    RefinementMode,
};
use std::path::Path;

fn handle_request_doc(doc: GeometrySpecRequestDocument, kernel: &mut Kernel) -> GeometrySpecResponseDocument {
    let spec: GeometrySpec = kernel.evaluate(&doc.request, doc.spec_id);
    GeometrySpecResponseDocument::new(doc.request_id, spec)
}

fn handle_request_file(
    req_path: &Path,
    resp_path: &Path,
    kernel: &mut Kernel,
) -> Result<(), rc3d_io::GeometrySpecIoError> {
    let doc = rc3d_io::read_geometry_spec_request_file(req_path)?;
    let resp = handle_request_doc(doc, kernel);
    rc3d_io::write_geometry_spec_response_file(resp_path, &resp)
}

struct Kernel {
    // OCC / dogs topology + shape handles live here (or in an external process).
}

impl Kernel {
    fn evaluate(&mut self, request: &GeometrySpecRequest, spec_id_hint: u64) -> GeometrySpec {
        let mut spec = GeometrySpec::new(spec_id_hint, 0, GeometryFidelity::brep());
        // 1. Tessellate faces with request.effective_max_px() / angle_tol / pixel_error_target.
        // 2. Push vertices with analytic normals, triangle indices, GeometryPart per face.
        // 3. Push exact boundary/trim curves as EdgeSetKind::Boundary with TopologicalTrim.
        spec.bounds = spec.compute_bounds();
        spec.refinement = RefinementMode::ScreenSpace;
        let mut revision_input = spec.spec_id;
        revision_input = revision_input.wrapping_mul(31) ^ request.view_key();
        revision_input = revision_input.wrapping_mul(31) ^ request.policy_key();
        spec.source_revision = revision_input;
        spec
    }
}
```

#### 3.3.3 宿主侧同步/回灌

跨线程队列：

```rust
use std::sync::mpsc::{channel, Receiver, Sender};
use rc3d_core::geometry_spec::{GeometrySpecRequestDocument, GeometrySpecResponseDocument};

// Setup: mark node as async producer.
engine.geometry_refinement_mut().bind_async(ifs_id);
engine.continuous_redraw = true;

// Main loop, after engine.render_with_overlay(...):
for req in engine.take_refinement_requests() {
    request_tx.send(req).expect("worker alive");
}
while let Ok(resp) = response_rx.try_recv() {
    let _outcome = engine.submit_refinement_response(resp);
}
```

Worker thread：

```rust
fn worker_loop(
    request_rx: Receiver<GeometrySpecRequestDocument>,
    response_tx: Sender<GeometrySpecResponseDocument>,
    mut kernel: Kernel,
) {
    while let Ok(req) = request_rx.recv() {
        let spec = kernel.evaluate(&req.request, req.spec_id);
        if spec.validate().is_err() {
            continue;
        }
        let _ = response_tx.send(GeometrySpecResponseDocument::new(req.request_id, spec));
    }
}
```

文件/管道传输：

```rust
use std::path::Path;

// Host writes a request document, external process writes the response file.
for req in engine.take_refinement_requests() {
    rc3d_io::write_geometry_spec_request_file(Path::new("refine_req.json"), &req)?;
    // Wait for external process to produce refine_resp.json (or poll per frame).
    if Path::new("refine_resp.json").exists() {
        let resp = rc3d_io::read_geometry_spec_response_file(Path::new("refine_resp.json"))?;
        let _ = engine.submit_refinement_response(resp);
        std::fs::remove_file(Path::new("refine_resp.json"))?;
    }
}
```

管道/共享内存：调用 `serialize_geometry_spec_request` / `parse_geometry_spec_request_json` 与 `serialize_geometry_spec_response` / `parse_geometry_spec_response_json`，外层自行加长度前缀或换行分帧。JSON 编解码会校验文档，非法响应在解析阶段即被拒绝。

#### 3.3.4 处理回灌结果

```rust
use rc3d_engine_api::RefinementApplyOutcome;

match engine.submit_refinement_response(resp) {
    RefinementApplyOutcome::Applied { .. } => { /* scene node updated; old revision reclaimed */ }
    RefinementApplyOutcome::Unchanged { .. } => { /* identical render content; nothing dirtied */ }
    RefinementApplyOutcome::Stale => { /* superseded or cancelled request; ignore */ }
    RefinementApplyOutcome::SpecIdMismatch { expected, found } => {
        eprintln!("spec_id mismatch: expected {expected}, got {found}");
    }
    RefinementApplyOutcome::InvalidSpec(err) => {
        eprintln!("invalid refined GeometrySpec: {err}");
    }
}
```

建议：worker 侧只保留每个节点的最新请求（或直接依赖 runtime 的请求覆盖语义），避免长队列堆积；宿主在 `pending_request_count() > 0` 期间保持 `continuous_redraw = true` 以尽快消费响应。

#### 3.3.5 内置 STEP B-Rep 导入（dogs）

`rc3d_io::parse_step_file` / `parse_step_file_with_options` 通过 `dogs`（OCCT 移植）的 `occt-exchange` 与 `occt-topo` 在同一进程内完成 STEP 加载与网格化，`rc3d_io::import_file` 对 `.step` / `.stp` 自动走该路径：

- `parse_step_model` 用 `read_step_file` 解析文档并保留 `BRepModel` / `TopoShape` / XCAF 样式，供需要建模、验证或选择的宿主继续持有。
- 偏差由 `StepDeflection` 描述并提前校验：`Prs3dHeuristic`（OCCT `Prs3d::GetDeflection` 包围盒启发式，默认）、`Absolute(value)`、`BBoxRelative(coef)`；`resolve_step_deflection` 可对单个 `TopoShape` 求值。场景导入按整个模型包围盒统一解析偏差；Mayo 的 `computeBRepMesh` 同样只作用于 `diffTopLevelFreeShapes` 返回的顶层自由形状标签，单根装配体即按整机包围盒解析，因此不做逐部件加密。角度偏差由 `StepImportOptions::angular_deflection_deg` 传入（默认 `DEFAULT_STEP_ANGULAR_DEFLECTION_DEG = 20.0`，即 OCCT `Prs3d_Drawer::DeviationAngle` / Mayo Normal 质量；有效范围 `(0, 180)`），面网格走 `tessellate_shape_with_angle`，边折线走 `edge_to_polyline_with_angular` 并按 `BRepMesh_CurveTessellator` 将线偏差/角偏差各减半，避免圆弧与曲面退化为多边形折线。
- 转换入口公开且与场景导入共用同一实现：`convert_shape_to_geometry_spec`（裸 `TopoShape`，无样式时使用 `fallback_style_color`）、`convert_model_shape_to_geometry_spec` / `convert_model_shape_with_deflection`（保留 XCAF 面样式与材质标签，可由调用方传入模型级统一偏差）。返回 `ConvertedShape { spec, materials, stats }`，其中 `stats` 含偏差、面数、缺失面索引、顶点/三角形/parts/材质数量、边统计（`wire_segments` / `unique_edges` / `duplicate_edges_removed`）与分阶段耗时。
- `StepImportOptions` 统一参数：`deflection`、`angular_deflection_deg`（角度偏差，度，默认 20）、`refinement_mode`（`Static` / `ScreenSpace`）、`edge_dedup_tolerance`（相对偏差，`<= 0` 关闭去重）、`preserve_styles`、`double_sided`、`fallback_style_color`、`fallback_metallic`、`fallback_roughness`，并支持 serde 持久化（`ViewportConfig.import` 与 `viewport.json` 直接承载该字段）。
- 每个 `ModelShape` 输出一个 `IndexedFaceSet` 节点：`tessellate_shape_with_angle`（线性偏差 + `angular_deflection_deg` 角偏差）逐面三角化，顶点法线采用 OCCT 显示管线口径（`StdPrs_ShadedShape::fillTriangles` / `BRepLib_ToolTriangulatedShape::ComputeNormals`）：优先在三角化 UV 节点处解析曲面法线（`occt_topo::shape_mesh::FaceTessellation::normals`），按面 occurrence 朝向/镜像翻转并施加 face location，仅在 UV 或曲面法线不可用时回退到 `compute_vertex_normals`。这样避免各向异性长条三角化在圆柱/圆锥/环面/BSpline 曲面上产生法线平均偏差与可见细长三角形明暗面；面样式经 `dispatch_face_styles` 转为独立 `MaterialNode` 调色板，`GeometryPart.material_slot` 指向对应槽位、`face_id` 为内核面序号；`ConvertedShape::into_indexed_face_set` 将文档与调色板一起挂载。
- `mesh_wireframe` 的折线按焊缝量化去重后写入 `EdgeSetKind::Feature` / `EdgeSource::TopologicalTrim`，由渲染器统一边线管线绘制；`collect_wire_edges` 跳过闭合周期面的 seam 边以及共享面间 `MaxContinuity > C0`（G1/C1 及以上）的光滑边，仅保留 C0 尖锐特征边与单面边界边，避免圆柱/圆角等光滑曲面被内部 patch 边界线切割出条纹（与 CAD 着色显示一致）。
- `GeometrySpec` 携带 `GeometryFidelity::brep()`、配置的 `RefinementMode` 和 `bounds`，经 `validate()` 后挂到 `IndexedFaceSetNode`；OCCT 的 Z-up 坐标在适配层转为渲染端 Y-up（`[x, z, -y]`）。

`rc3d_engine_api::scene_presentation` 提供可复用、可序列化的 CAD 场景预设，替代导入示例中的私有补全逻辑：

- `ScenePresentationConfig::cad_default()` 组合透视相机、三向平行光与中性哑光材质；`apply_scene_presentation(&mut graph, &config)` 仅在缺失时插入相机/灯光/材质。
- `SceneCameraPreset`、`LightPreset`（Directional / Point / Spot / Hemisphere）、`MaterialPreset`、`HighContrastPreset` 均可按需覆盖并经 `validate()` 校验；`high_contrast` 负责补充缺失平行光并提升现有灯光/材质下限。

桌面查看器 `copusv`（由 `import_viewer` 示例迁移而来）直接支持 `file.step` / `file.stp`，`--step-deflection=<value>` 以 `StepDeflection::Absolute` 指定偏差，并通过上述场景预设 API 完成相机、灯光与材质补全。`--step-refine=off|sync|async`（默认 `off`）启用 STEP 屏幕空间重网格：`sync` 用 `bind_brep_shape` 共享 `Arc<StepRefinementSession>`，`async` 用 `bind_async` 加 `RefinementBridge` 将请求/响应投递给持有会话的 worker 线程；`--step-min-scale=<scale>` 配置最小偏差比例。async worker 对同一 `spec_id` 只保留队列中最新请求，并用 Rayon 并行 `handle_request`，每帧最多向场景应用 8 个细化文档，避免整批重网格在单帧卡住主线程。`copusv` 的 `--step-angle` 默认沿用库/OCCT 的 `20` 度，不通过默认加密网格提高曲面圆度；曲面平滑由平滑顶点法线与抗锯齿完成。

`copusv` 同时提供 Mayo 风格的查看与交互控制：拖放文件 / `Ctrl+O` 对话框 / `O` 运行时打开模型、`R` 重新加载、`F11` 全屏切换，`--display=shaded-edges|shaded|hidden-line|wireframe`、`--projection=ortho|persp`、标准视图（`F` 适配，`1`-`7` 前/后/顶/底/左/右/等轴测，`Q`/`E` 旋转，`+/-` 缩放）、`--grid` / `G` 网格、`--trihedron` / `T` 原点三轴、`--clip=xoy|yoz|zox`（`C`/`X`/`V` 开关/轴切换/翻转，`--clip-offset`、`--clip-hatch`、`--clip-no-cap`）带封盖剖切、`M` / `N` / `B` 距离/角度/半径/直径/包围盒拾取测量标注、`H`/`I`/`U` 隐藏/隔离/显示全部、`F12` 导出当前视图；内嵌面板（`View` / `Clip` / `Tree` 分页）同步显示并在选中项上提供包围盒尺寸、三角面与顶点统计。

STEP 屏幕空间重网格复用同一套转换与运行时状态机，worker 不再自行计算偏差、去重边线或维护过期队列：

```rust
use rc3d_core::geometry_spec::{
    GeometrySpecRequestDocument, GeometrySpecResponseDocument, RefinementMode,
};
use rc3d_io::{
    parse_step_file_with_session, StepRefinementOptions, StepRefinementSession,
};

// One parse yields the initial ScreenSpace scene plus a session that owns the
// parsed BRepModel / TopoShape / XCAF styles.
let options = StepRefinementOptions::default(); // import: Prs3d heuristic, min_deflection_scale: 0.1
let (graph, session) = parse_step_file_with_session(path, options)?;

// Async runtime binding: one node per converted shape.
engine.geometry_refinement_mut().bind_async(ifs_node);

// Worker loop: transport only.
fn worker_loop(
    request_rx: std::sync::mpsc::Receiver<GeometrySpecRequestDocument>,
    response_tx: std::sync::mpsc::Sender<GeometrySpecResponseDocument>,
    session: StepRefinementSession,
) {
    while let Ok(req) = request_rx.recv() {
        match session.handle_request(&req) {
            Ok(resp) => {
                let _ = response_tx.send(resp);
            }
            Err(err) => log::warn!("B-Rep refinement failed: {err}"),
        }
    }
}

// In-process alternative for a single node (session shared via Arc for multiple nodes).
let session = std::sync::Arc::new(StepRefinementSession::from_model(model, StepRefinementOptions::default())?);
let spec_id = session.spec_id_for_shape(0).expect("shape 0");
engine.geometry_refinement_mut().bind_brep_shape(ifs_node, spec_id, session);
```

- `StepRefinementSession::from_model` / `from_shape` 缓存每个 `spec_id` 的作者偏差（模型级解析，与 `parse_step_file_with_options` 一致）和渲染空间锚点（形状包围盒中心，可用 `anchor_override` 覆盖）。
- `refine_request` 使用 `GeometrySpecRequest::screen_space_deflection(anchor, base_deflection, min_deflection_scale)` 求新偏差，偏差始终位于 `[base * min_scale, base]`；随后调用 `convert_*_with_deflection` 复用面三角化、法线、XCAF 样式调色板与边线量化去重，并写入 `RefinementMode::ScreenSpace` 与由 `view_key` / `policy_key` / 偏差推导的确定性 `source_revision`。
- 传输层使用 `serialize_geometry_spec_request` / `parse_geometry_spec_request_json` 与对应响应编解码（或文件编解码），worker 只负责 `session.handle_request(&req)`。
- 同步路径由 `GeometryRefinementRuntime::bind_brep_shape(node, spec_id, Arc<StepRefinementSession>)` 提供，失败时保留当前文档。
- `crates/rc3d-examples/examples/step_refine_viewer.rs` 是上述异步 worker 路径的端到端示例：`parse_step_file_with_session` 解析一次，遍历 `RefinementMode::ScreenSpace` 节点后 `bind_async`，每帧 `take_refinement_requests` 投递给持有 `StepRefinementSession` 的 worker 线程，并用 `submit_refinement_response` 回灌结果（支持 `--step-deflection=<value>`、`--step-min-scale=<scale>`、`--high-contrast=on|off`）。

## 4. 离散网格接入

### 4.1 导入器路径（STL / OBJ / glTF / FBX）

`rc3d_io::import_file` 已自动生成并附加 `GeometrySpec`：

- 保留 authored 法线/UV/切线；`GeometryFidelity::imported_mesh(authored_normals)`。
- OBJ `usemtl` 槽位转为连续 `GeometryPart`（`material_slot` 与 `face_id` 均为槽位号）。
- 缺失法线按折痕角拆分；特征边来自焊接拓扑，且特征边折痕角与法线折痕角保持一致（默认 60°），被平滑着色的刻面不会被叠加暗色网格线（低面数圆柱/球体等不会出现条纹）。
- `refinement = Static`。

### 4.2 自定义网格管线

```rust
use rc3d_core::math::Vec3;
use rc3d_io::{geometry_spec_from_imported_mesh, ImportedMeshSpecInput};
use rc3d_core::geometry_spec::GeometrySpec;

let positions: Vec<Vec3> = /* your scan / CAE mesh */;
let authored_normals: Vec<Vec3> = /* from CAD/scan if available */;
let indices: Vec<u32> = /* triangle triples */;
let material_slots: Vec<u32> = /* per triangle */;

let spec: GeometrySpec = geometry_spec_from_imported_mesh(ImportedMeshSpecInput {
    positions: &positions,
    normals: if authored_normals.len() == positions.len() {
        Some(authored_normals.as_slice())
    } else {
        None
    },
    texcoords: None,
    indices: &indices,
    material_slots: Some(&material_slots),
});
```

若已有 `TriangleMesh`（带法线/UV/切线），直接调用：

```rust
use rc3d_mesh::fidelity::{mesh_to_geometry_spec, GeometryFidelity, MeshSpecOptions};

let fidelity = GeometryFidelity::imported_mesh(!mesh.normals.is_empty());
let spec = mesh_to_geometry_spec(&mesh, fidelity, &MeshSpecOptions::default());
```

约束：

- 不要对 `Authored` / `ExactAnalytic` 法线做顶点平均；`mesh_to_geometry_spec` 会按保真元数据决定是否重算。
- 若网格来自 CAE/扫描且需要保留 authored 法线，确保 `normals.len() == positions.len()`；否则设置 `normals = None` 让适配器按折痕角拆分。
- 对于需要动态位移/细分的高保真网格，保持 `refinement = Static` 并采用增量替换 `GeometrySpec`（新 `source_revision`）或自定义外部细化流程；渲染侧不对网格重新平均 authored 法线。

### 4.3 大网格流式 LOD

对于静态、三角形数超过 1,000,000 的 mesh/spec 节点：

```rust
use rc3d_render::streaming_lod::{apply_decimated_preview, gaussian_triangle_budget};

let patches = apply_decimated_preview(&mut graph);
// Each frame, after t seconds since patch.stream_start:
for patch in &mut patches {
    let budget = gaussian_triangle_budget(t_s, patch.total_full_tris);
    if let Some(stage_i) = patch.stage_for_budget(budget) {
        if stage_i != patch.current_stage {
            patch.apply_stage_to_graph(&mut graph, stage_i);
            patch.current_stage = stage_i;
        }
    }
}
// When streaming completes, restore full resolution:
for patch in patches {
    patch.apply_full_to_graph(&mut graph);
}
```

spec 原生阶段由 `decimate_geometry_spec` 生成：顶点属性逐字段拷贝、`fidelity`/`edge_sets`/`bounds` 保留、`parts` 的 `material_slot` 与 `face_id` 保留；不重算法线。纯 spec 节点（无 `Coordinate3`）与旧配对节点（`Coordinate3 + TextureCoordinate2 + IndexedFaceSet`）均支持。

注意：`RefinementMode::ScreenSpace` 的大网格不会进入静态 LOD 抽稀，由第 3 节细化闭环负责。

## 5. 缓存与生命周期管理

### 5.1 何时更换 `spec_id` 与 `source_revision`

| 变化 | 处理 |
|---|---|
| 视图变化导致同一实体重新细分 | 保持 `spec_id`，更新 `source_revision` 或由 runtime 自动推进 |
| 同一资产刷新（重导入、参数修改） | 可保持 `spec_id`，必须更新 `source_revision`（并改变内容哈希） |
| 实体被替换/删除后复用节点 | 建议分配新的 `spec_id` 并 `collector.invalidate_geometry_spec(old_spec_id)` |
| 节点从 ScreenSpace 改为 Static | 调用 `runtime.invalidate_node(node)` / `unbind(node)` 清理在途请求 |
| 外部手动替换节点 `geometry_spec` | 调用 `collector.retain_geometry_spec_revision(spec_id, new_revision)` 或依赖引擎自动回收 |

### 5.2 引擎自动行为

- `render_with_overlay` 每帧调用 `layout_refinement_cameras` 与 `update_frame_multi`，随后自动将 `take_retired_revisions()` 应用到 `world.collector.retain_geometry_spec_revision`。
- `Engine::submit_refinement_response` 回灌后同样自动回收旧 revision。
- `RenderCollector` 的 `geometry_spec_cache` 默认上限 256 项，LRU 复用 decoded 文档；`invalidate_mesh_cache()` 清空 collector 与 renderer GPU 资产缓存。

### 5.3 独立使用 runtime（不经过 Engine）

```rust
use rc3d_engine_api::refinement::{
    layout_refinement_cameras, GeometryRefinementRuntime, RefinementCamera,
};

let mut runtime = GeometryRefinementRuntime::new();
runtime.bind_async(ifs_id);

for camera in cameras {
    runtime.update_frame_multi(&mut graph, &[camera], quality_scale);
}
for req in runtime.take_requests() {
    // dispatch to worker/IPC ...
}
for (spec_id, keep_revision) in runtime.take_retired_revisions() {
    collector.retain_geometry_spec_revision(spec_id, keep_revision);
}
```

## 6. 多视口与立体/布局注意事项

- `ViewportCameraSet` + `ViewportLayout` 为四视口/左右/上下布局各提供一台相机；`layout_refinement_cameras` 按布局逐视口生成请求相机并按相机身份去重。
- 同一节点在多个视口可见时，`update_frame_multi` 对每个节点只产生一个请求，选可见相机中 `world_units_per_pixel(node_center)` 最小者（屏幕需求最高），因此四视口中放大视图会驱动更高细分。
- 被所有视口裁剪的节点本帧不产生新请求；相机重新看到节点时视图键变化会重新触发。
- 若宿主希望强制使用某一视口的相机，可以直接调用 `update_frame(graph, &camera, quality_scale)` 或 `refine_now`。

## 7. 线程与 IPC 约定

- `GeometrySpec`、`GeometrySpecRequest`、`GeometrySpecRequestDocument`、`GeometrySpecResponseDocument` 均为纯数据（`Clone + Send` 自动满足），不持有引用、锁或渲染/几何对象句柄。
- `GeometryRefinementRuntime` 由宿主主线程持有；`drive/update_frame*` 与 `submit_response` 在宿主线程串行调用。
- 跨线程只需传递 Request/Response 文档；worker 可选任意线程池。
- 跨进程：JSON 文档可走文件、命名管道、socket；外部进程语言无关，只需遵守字段语义与 `schema_version = 1`。
- 多线程场景下若外部进程延迟较大：runtime 会以新请求覆盖同一节点旧在途请求，迟到响应返回 `Stale`，不会污染节点。

## 8. 接入自检清单

1. `spec.validate()` 通过（索引范围、三角形个数、分区范围、有限值、边集偶数长度）。
2. `spec.schema_version == GEOMETRY_SPEC_VERSION`。
3. 精确几何：`fidelity = brep()/nurbs_surface()`，法线解析值，边集来源 `TopologicalTrim`，`refinement = ScreenSpace`。
4. 网格：`fidelity = imported_mesh(authored)` 或 `procedural_mesh()`，`refinement = Static`，authored 属性与 `parts` 完整。
5. 响应回传原 `request_id` 与正确 `spec_id`；内容变化时 revision 变化。
6. 接入异步队列后检查 `take_refinement_requests()` 被每帧/定时消费，响应经 `submit_refinement_response` 回灌并处理 `RefinementApplyOutcome`。
7. 多视口下确认 `layout_refinement_cameras` 返回预期相机（视口绑定/回退行为）。
8. 编译验证：`cargo check --workspace --all-targets`；相关测试：`cargo test -p rc3d-core -p rc3d-mesh -p rc3d-render -p rc3d-engine-api -p rc3d-io -p rc3d-nurbs`。

## 9. 常见问题

| 现象 | 排查 |
|---|---|
| 节点完全不显示 | `spec.is_empty()` 是否因 `indices` 为空；`validate()` 是否失败导致 decoded 为空；节点是否被隐藏/裁剪 |
| 材质全走默认材质 | `parts` 为空或 `material_slot` 超出 `IndexedFaceSetNode.materials` 范围 |
| 边线为三角网格折痕而非精确边 | `fidelity.edges` 未设为 `TopologicalTrim` / 边集为空导致回退；检查 `GeometryEdgeSet.source` |
| 细化不触发 | 节点未绑定、`refinement != ScreenSpace`、相机未稳定 `settle_frames` 帧、节点被所有相机裁剪、签名未变化 |
| 外部响应一直 `Stale` | 请求被新视图覆盖、`request_id` 未回传、节点已删除/变静态、`spec_id` 与请求不一致 |
| 旧 revision 占用缓存 | 独立使用 runtime 时确认每帧执行 `take_retired_revisions()` 并调用 `retain_geometry_spec_revision` |
| LOD 阶段丢失材质/法线 | 确认使用新版 `decimate_geometry_spec` / `FullResPatch::spec_stages` 路径；旧 `lod_stage_geometry_spec` 仅作无 spec 配对回退 |
| IPC JSON 解析失败 | 使用 `parse_geometry_spec_response_json` 的校验错误定位；确认字段名与 `GEOMETRY_SPEC_VERSION` 一致 |

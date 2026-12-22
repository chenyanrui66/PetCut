# PetCut 交互编辑接口

适用于 `worker.py` 和 `auto_worker.py` 常驻进程，沿用 [桌面协议](DESKTOP.md) 的 UTF-8 JSON Lines、id 回显和文件输出。界面由应用端实现。[交互实验方案](INTERACTION_EXPERIMENT.md) 单独说明模型评估。

## 接入与兼容

```powershell
python -u auto_worker.py --mock
python -u auto_worker.py --decoder runs/multi/best.pt
```

任选一个。`--mock` 只用圆形模拟点提示，无真实 logits，`used_history` 始终为 false。手动入口 `python -u worker.py` 不加载 YOLO。

- `ready.protocol` 保持 1，新增 `can_edit:true` 和 `edit_ops` 字符串数组。旧服务缺少标志时隐藏编辑工具，保留原有独立 `click` 以及自动模式的 `select`。不要把多次独立 click 当作累积编辑。
- `load` 仍返回方向校正后的 preview、width、height、image_id。自动模式另有 pets 和 default_id，手动模式加载后实例列表为空。两者均可发 `state` 获取完整编辑状态。换图后清空历史，旧 image_id 失效。
- `click` 继续独立单点预测，完全隔离于编辑列表。需要可编辑对象时发 `add_pet`。自动模式可以零检测起步。`select` 接受 pet_id 和可选布尔 refine，返回当前版本的 rgba 路径，沿用旧响应。它不改变编辑目标。当前高亮对象、缩放、命中测试、模式切换由前端维护。
- 所有编辑请求必带 image_id。坐标以 preview 为准，原点左上，整数像素，范围为 `[0,width) × [0,height)`。拖动时在界面预览，松开后提交一次。每张图串行处理请求，用请求 id 和 image_id 丢弃过期响应。
- 初始 revision 为 0。建议修改及 select 时附上最新 revision，过期会返回 ok=false，用 state 刷新后再决定是否重发。成功修改含撤销、重做均使 revision 加一。读取和失败均不推进版本。旧客户端可省略 revision。
- 输出 PNG 由应用管理。按图片建立临时目录并在换图或退出后清理。旧快照的 PNG 被清理时，state 或 select 可重建文件，请使用最新响应的路径。

## 操作职责

| 操作 | 模型执行 | 应用及会话层处理 |
|---|---|---|
| load | 编码一次，自动入口另做检测和初始解码 | 建立初始状态，选中 default_id，注意 0 有效 |
| add_pet | 新实例单正点解码，无先验 | 创建独立编号，类别 unknown，confidence 为 null |
| add_point | 同一实例累计正负点联合解码，默认带上一轮 logits | 显示未满足的点，不改变其他实例 |
| move_point、remove_point | 仅用更新后的全部点重算，清除旧先验 | 拖动、删除、点冲突检查 |
| brush | 无 | 后端按原图像素覆盖，前端提供轨迹 |
| remove_pet、reset_pet、undo、redo | 无 | 按快照恢复，包含点、笔画、掩膜和 logits |
| state、select | 无 | 列表同步、导出或可选边缘精修 |

`label=1` 表示保留，`label=0` 表示排除。点是软提示，同一实例不得有重合点，必须保留至少一个正点。要换掉唯一正点，可移动它或先补另一个正点。笔画为硬约束，重叠时后画覆盖先画，对额外点提示、后续重算和精修均生效。笔画不进入 SAM，不修改 logits。被笔画遮盖的点可能出现在未满足列表中。

## 请求示例

将 `img` 换为 load 返回值，编号使用实际响应。以下假设自动加载了实例 0，初始点为 0，图像至少 500×400。各行独立发送。

```json
{"op":"state","id":1,"image_id":"img"}
{"op":"add_point","id":2,"image_id":"img","revision":0,"pet_id":0,"x":380,"y":260,"label":1,"use_history":true}
{"op":"add_point","id":3,"image_id":"img","pet_id":0,"x":405,"y":300,"label":0}
{"op":"move_point","id":4,"image_id":"img","pet_id":0,"point_id":0,"x":180,"y":160}
{"op":"remove_point","id":5,"image_id":"img","pet_id":0,"point_id":1}
{"op":"brush","id":6,"image_id":"img","pet_id":0,"label":1,"radius":4,"path":[[45,70],[51,74],[60,82]]}
{"op":"brush","id":7,"image_id":"img","pet_id":0,"label":0,"radius":2,"path":[[60,82]]}
{"op":"select","id":8,"image_id":"img","pet_id":0,"refine":true}
{"op":"add_pet","id":9,"image_id":"img","x":490,"y":320}
{"op":"remove_pet","id":10,"image_id":"img","pet_id":0}
{"op":"undo","id":11,"image_id":"img"}
{"op":"redo","id":12,"image_id":"img"}
{"op":"undo","id":13,"image_id":"img"}
{"op":"reset_pet","id":14,"image_id":"img","pet_id":0}
```

- `brush.path` 至少一个 [x,y]，radius 是原图像素半径，正整数，最大为原图长边。整笔一次提交，一次撤销。
- `undo`、`redo` 按整张图片的操作顺序执行，最多保留最近 30 步，能撤销新增和删除实例。撤销后新编辑会丢弃重做分支。`reset_pet` 只恢复指定实例的初始状态，手动宠物回到新增时的状态。
- `state` 和修改操作都返回完整列表。`pet_id` 在本图内稳定，`point_id` 配合 pet_id 使用，不按数组下标引用。add_pet 额外返回新 pet_id 和 point_id，add_point 额外返回新 point_id。删除选中对象后，由前端自行选中剩余项或清空高亮。

示例为单实例的 state 响应。

```json
{"ok":true,"id":1,"image_id":"img","revision":0,"can_undo":false,"can_redo":false,"used_history":false,"pets":[{"pet_id":0,"point":[180,160],"species":"cat","confidence":0.92,"mask":"D:/cache/img_0_mask.png","empty":false,"points":[{"point_id":0,"x":180,"y":160,"label":1,"source":"auto"}],"unmet_point_ids":[],"stroke_count":0}]}
```

`point` 为当前首个正点，保留兼容用途。points 的 source 取 auto、user 或 moved。mask 是应用笔画后的二值图，unmet_point_ids 按这张图检查。`used_history` 只报告本次请求是否实际传入历史 logits，与是否可以撤销无关。

## 推理约定

自动初始化仍按原有规则选择掩膜。保留选中候选的低分辨率 logits，形状为 [1,1,256,256]，存放在 CPU。编辑时图像特征复用，当前宠物的点按 [1,N,2] 联合输入。`add_point.use_history=false` 可对本轮关闭先验，仍会保存本轮新 logits，连续对照实验需每次都传 false。

预训练及旧单掩膜解码器沿用单输出，三候选权重对交互结果依次最小化未满足的手动点数、自动点数，最后按模型分数择优。即使所有候选都违反部分提示，仍返回结果和未满足点。当前不自动联动其他实例，不启用双路径解码。

## 桌面端候选切换扩展

带多候选的对象在 load 和状态快照中包含 candidates，含 sheet（横排等宽 PNG 缩略图）、count、current、recommended。两个索引从 0 开始。无候选或值为 null 时隐藏控件。缩略图为原始推理结果，不包含画笔和边缘精细化。

请求 choose_candidate 携带 image_id、revision、pet_id 和整数 candidate。复用编辑快照及版本校验，切换同步采用本轮对应的二值掩膜与低分辨率 logits，保留 strokes。重复选择返回原状态。undo 和 redo 恢复对象时通过可选 focus_pet 指明受影响对象。所有历史仍按图片维护。

# PetCut 自动选点

多轮修正见 [交互编辑接口](INTERACTION.md)。需要保留手动新增实例时使用 add_pet，独立 click 不改变 pets。

本包已整合自动与手动模式，安装步骤见 [README](../README.md)。

## 最快试用

在 PetCut 根目录运行下列一条命令，替换图片路径。无需点击坐标。可加 --refine 开启精修。以下命令使用 V2 权重自动进行 YOLO 辅助评分。

```powershell
python auto_worker.py --decoder runs/multi/best.pt --image "D:\photos\pets.jpg"
```

终端输出 JSON，默认优先使用 outputs，目录不可写时回退到用户缓存。输出目录中有原图预览、每个实例的二值掩膜及透明 PNG。--refine 只改 RGBA 的 Alpha，保留原始二值掩膜用于点击命中。空列表表示没有通过筛选的候选。换回 python worker.py 即为原版。

## 桌面端

常驻进程启动 python -u auto_worker.py。缓存目录见 ready.output_dir，详见 [Windows 路径约定](WINDOWS.md)。原有 JSON Lines 协议保留。可以加 --mock 在 v1.1 后端目录或桌面模拟目录模拟两只宠物，只用 NumPy 和 Pillow，圆形结果仅测试界面。ready 中新增 can_auto=true。加载原图时在后台线程等待返回。

```json
{"op":"load","id":1,"path":"D:/photos/pets.jpg"}
```

原响应另含 pets 数组和 default_id。每条 pet 包含 pet_id、类别 species、检测分数 confidence、自动提示 point 和二值 PNG 的 mask 绝对路径。默认对象按 YOLO 粗面积乘检测分数选择，可由前端替换。无候选时 pets=[] 且 default_id=null，注意 0 是有效编号。界面取得列表后默认显示选中项，点击在原图坐标下查询各个 mask，多个命中时可用最近自动提示点或提供候选缩略图切换。提示点可能失准，mask 也可能合并两只宠物。

切换时前端可以直接组合 preview 与 mask。也可以发下列消息获取对应 rgba 文件，image_id 取自 load。select 只用缓存，不执行 YOLO 或 SAM。开关精细化用同一消息修改 refine。每次换图后旧编号失效。若漏检，可显式提供“手动补选”，沿用 DESKTOP.md 的 click 消息进行新的单点预测。不要把普通点击切换发成 click。原图未被修改，前端负责清理不用的输出文件。

```json
{"op":"select","id":2,"image_id":"实际返回的图片标识","pet_id":0,"refine":false}
```

## 筛选与限制

YOLO26n-seg 负责定位并提供粗掩膜，输入 512 正方形等比填充，固定在 CPU 上执行，SAM 仍自动选 CUDA 或 CPU。权重以半精度存储、运行时转成单精度。过滤猫狗且分数至少 0.25，框 NMS 0.65，最多 24 个目标。粗掩膜在 256 网格处理，排除与其他候选共享的区域，寻找最大内接正方形中心，并列取靠近独占区域质心的点。半径少于 2 格，或小于原区域最大半径三分之一时放弃。仅将每只的一个正点输入 MobileSAM，原图特征共用，每批最多 4 个独立单点查询。V2 将三个候选恢复到原图分辨率，按 0.3 × SAM 预测分数 + 0.7 × 与 YOLO 粗掩膜的 IoU 择优。若结果不含自己的提示点则丢弃。精修独立可选。检测置信度不代表重叠概率，实际画面中的重叠无法直接知道。

## 初测

Linux CPU、官方预训练 MobileSAM、关闭精修。COCO 2017 val 多宠物子集共 55 张、126 个标注。阈值在同一批照片上试选过，结果用于开发。相同点预测复用之前在同图上得到的原始掩膜，按最终筛选规则汇总。排除窄小残片与未命中自身提示点的结果后，44 张有返回，共 81 个结果。未返回的 11 张不计入点落区比例。

runs/auto_results.csv 每行一个返回的点。image 为 COCO 图片编号，index 为筛选前候选序号。point_hits 是该点命中的真值掩膜数，center_hits、naive_hits 分别为相同候选框中心及未剔除重叠的粗掩膜深处命中数。margin 单位为网格。仅命中单一标注时 target 为该标注编号，否则为 -1。iou 表示与该标注的交并比，best_iou 为与图中任一真值掩膜的最大交并比。76 个唯一命中点涵盖 74 个不同标注，重复取检测分数更高者，平均 IoU 为 76.7%。仅代表该部分结果，不含漏检，不构成全体精度。COCO 多边形可能交叠或遗漏。单点无法保证完整分割。尚未在 Windows 电脑上验证。

## 复现与来源

- 新增定位模块使用 Ultralytics YOLO26n-seg，AGPL-3.0 见 licenses/YOLO-LICENSE.txt。官方源 https://github.com/ultralytics/ultralytics ，导出版本 8.4.238。官方检查点 https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.pt 。转换脚本 tools/rebuild_locator.py 可在单独环境中运行，仅用于复现。MobileSAM 权重及协议见原项目。
- 测试命令 python -m unittest test_auto 。选择原版入口时不加载定位模型。

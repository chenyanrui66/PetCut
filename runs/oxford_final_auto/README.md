# Oxford-IIIT Pet 全量自动分割测试

本次测试使用 [36855222](https://github.com/chenyanrui66/PetCut/tree/36855222563ddff438b7a5e34608ca883036f2bb) 的模型和推理代码。对官方 test.txt 中的 3,669 张照片调用 AutoSession.load。系统按定位区域面积与置信度的乘积选默认对象，按 0.3 × SAM 质量分 + 0.7 × 与 YOLO 粗掩膜的 IoU 选择候选。全程没有人工点击或标注选点。

## 如何读结果

[逐图数据](results.csv) 按官方清单排序。species 为 1 猫、2 犬，breed 为品种编号。returned 是返回的选区数，mask 是默认选区在本次运行中的文件名。仓库不存放预测图片。新运行生成的文件名会变化，跨次对照请使用 name。

忽略 trimap 值为 3 的边界像素。gt、pred、intersection 分别是有效区域内的标注前景、预测前景和交集像素数。每张图的 IoU 为交集除以并集，Dice 为两倍交集除以两者面积之和。标注前景为空的 7 张不计分，其余图片中没有返回目标的 126 张计零分。

[汇总](summary.json) 按全部、猫、犬分别统计。mean、median、dice 是逐图 IoU 均值、中位数及逐图 Dice 均值。high 为 IoU ≥ 0.90 的数量，low 为 IoU < 0.50 的数量，none 为无输出数量。returned_mean 仅统计有输出的有效图。[低分明细](low_iou.csv) 包含 151 张，fp、fn 分别为多选和漏选像素数。fn_major 和 fp_major 只比较有输出的低分图。

部分测试图此前已用于版本对照和错误分析。解读时请区分本次全量测试、早期验证集对照和交互模拟。

## 从仓库复核

在项目根目录执行以下命令。默认仅需 Python 3.10+ 标准库，从像素计数重算分数，核对汇总和低分明细，不修改文件。

```powershell
python runs/oxford_final_auto/audit.py
```

## 重新推理与逐像素核验

按[项目说明](../../README.md)安装完整评估依赖并准备 Oxford 的 images 和 annotations。无需训练或准备 COCO。输出目录必须为新路径，会保存预测图、统计表和输入哈希。

```powershell
$out = "runs/oxford_repeat_$(Get-Date -Format yyyyMMdd_HHmmss)"
python -m runs.oxford_final_auto.run --ox data/Oxford --out $out
python runs/oxford_final_auto/audit.py --dir $out --ox data/Oxford
```

第二条 Python 命令会核对官方清单，并将新生成的掩膜与 trimap 逐像素比较。[输入指纹](sha256.json) 记录原实验的三份权重、测试清单和两份推理源码的 SHA-256。源码按磁盘字节计算，Git 换行转换也会改变哈希。

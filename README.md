# PetCut · 猫狗自动抠图与交互式分割

PetCut 是一个可离线运行的 Python 抠图后端。输入一张照片，可以自动找出多只猫狗，也可以直接点击指定目标。每只宠物都能单独编辑，最终导出原图尺寸的掩膜和透明背景 PNG。仓库提供命令行入口、桌面端通信协议和客户端示例，并包含 PySide6 桌面端。

## 最终模型的自动分割结果

在 Oxford-IIIT Pet 官方测试集上，V2 自动选择默认宠物并生成掩膜。全程未使用人工修正。3,669 张照片中，7 张没有有效标注前景，另有 126 张有效图片未返回目标，按零分计入均值。

| 范围 | 有效图片 | 平均 IoU | 平均 Dice | IoU ≥ 0.90 的图片数 |
|---|---:|---:|---:|---:|
| 全部 | 3,662 | **93.48%** | **94.72%** | **3,235（88.34%）** |
| 猫 | 1,181 | 94.54% | 96.07% | 1,041 |
| 犬 | 2,481 | 92.98% | 94.08% | 2,194 |

部分测试图片此前用于版本对照和错误分析。早期 367 张验证图的结果及[模拟交互实验](runs/interactive_step1/TOLERANCE.md)使用不同的样本或操作条件，应分开解读。

查看[逐图结果](runs/oxford_final_auto/results.csv)、[低分样本](runs/oxford_final_auto/low_iou.csv)及[复现方法](runs/oxford_final_auto/)。在仓库根目录运行 `python runs/oxford_final_auto/audit.py` 即可从像素计数复核汇总，无需下载图片或安装模型依赖。

## 桌面端快速启动

Windows 上双击根目录的 [PetCut.cmd](PetCut.cmd) 启动微调版。移动项目时请保留完整目录，启动器按自身位置查找代码和权重。需要桌面图标时，在目标电脑上为它创建快捷方式即可。

首次使用建议安装 Python 3.11。按第 1 节选择适合本机的 PyTorch，在同一环境运行 `python -m pip install -r requirements-runtime.txt -r app/requirements.txt`。启动器依次检查项目的 `.venv` 或 `venv`、已激活环境、PATH、用户已登记的 Conda 环境和 Python 启动器，不会自动安装依赖。可在 PowerShell 中运行 `.\PetCut.cmd --check` 查看选中的解释器。该检查只核对关键文件和包，实际启动时才加载模型。

也可以在项目根目录运行：

```powershell
python -m app.petcut_app.main --backend auto_worker.py --decoder runs/multi/best.pt
```

省略 `--decoder runs/multi/best.pt` 使用预训练模型。省略全部参数会运行模拟后端，仅供界面测试。

## 从一张照片到透明 PNG

假设照片里有一只猫和一只狗，你只想抠出猫。按第 1 节安装好运行环境后，按需要选择一个入口。两个 Worker 都能作为常驻进程，通过标准输入和输出逐行收发 JSON。

| 入口 | 打开照片时发生什么 | 接下来怎么操作 |
|---|---|---|
| [worker.py](worker.py) · 手动 | `Session.load()` 校正照片方向、生成预览并缓存图像特征 | 点击猫，或新建实例后用多个点标出要保留和排除的区域 |
| [auto_worker.py](auto_worker.py) · 自动 | `AutoSession` 继承 `Session`，在加载后调用 YOLO 定位猫狗，再为每个目标生成初始掩膜 | 从检测结果中选猫。如果漏检，可以手动新增实例 |

自动入口会直接导入手动入口的代码，只需启动一个进程。两者都支持画笔、撤销和重做。旧版 `click` 每次独立分割，连续修正同一只宠物请使用[多轮编辑接口](docs/INTERACTION.md)。

### 模型如何协作

```text
原图 ──→ TinyViT 图像编码器 ──→ 图像特征（同一张图复用） ──┐
                                                          ├→ 掩膜解码器 → 候选掩膜与质量分数
提示点和可选的上轮掩膜 ──→ 提示编码器 ──→ 提示特征 ──────────┘
```

1. **确定目标。** 手动模式由用户给点。自动模式由 YOLO26n-seg 给出每只猫狗的粗掩膜，定位器从目标内部选取一个前景点。首次分割时，MobileSAM 的提示编码器只接收这个点，YOLO 粗掩膜留给后续评分。
2. **生成并选择掩膜。** 图像编码器提取整张图的视觉特征，提示编码器表示点的位置和前景、背景标签，解码器结合两者预测目标轮廓。使用 V2 权重时，每个目标有三个候选。自动模式用 30% 的 SAM 质量分数和 70% 的候选与 YOLO 粗掩膜的重合度（IoU）选出一个，再检查它是否覆盖提示点。
3. **修正同一目标。** 如果漏掉猫尾巴，在尾巴上加正点。如果选中了旁边的狗，在狗身上加负点。模型会联合处理同一实例的多个点，并可接收上轮 SAM 的低分辨率预测值（logits）。多候选时优先满足用户点，其次满足自动点，最后比较 SAM 质量分数。

**微调时**，图像编码器和提示编码器仍参与计算，参数保持冻结。训练集中每个实例的标注用于调整掩膜解码器，让它学习宠物轮廓并估计候选质量。具体训练分支、特征尺寸和损失函数见第 3 节。

## 仓库结构与文件职责

从包含 `README.md` 的项目根目录运行命令。两个 Worker 直接按脚本启动，训练和评估使用模块名，例如 `python -m petcut.training.train`。

### 推理与编辑

| 文件 | 主要职责 |
|---|---|
| [petcut/locator.py](petcut/locator.py) | 加载 YOLO 定位器，处理实例掩膜并选取内部提示点 |
| [petcut/model.py](petcut/model.py) | 封装 MobileSAM，加载权重、编码图片、转换提示坐标，分别处理多个独立目标和同一目标的多点提示 |
| [petcut/selection.py](petcut/selection.py) | `choose()` 为自动检测结果评分，`choose_interactive()` 按交互点约束挑选候选 |
| [petcut/interaction.py](petcut/interaction.py) | `Editor` 管理每只宠物的提示点、掩膜、画笔修改和编辑历史 |
| [petcut/edge.py](petcut/edge.py) | 可选的边缘精修，改善透明通道边界，详见[精修说明](docs/EDGE.md) |
| [petcut/paths.py](petcut/paths.py) · [data_paths.py](petcut/data_paths.py) | 分别处理运行时权重与输出路径、数据集与预处理索引路径 |
| [mobile_sam/](mobile_sam/) | MobileSAM 源码。[build_sam.py](mobile_sam/build_sam.py) 组装网络，[modeling/](mobile_sam/modeling/) 实现编码器、解码器和 Transformer |

### 数据、训练与实验

| 位置 | 仓库中包含的内容和用途 |
|---|---|
| [data/MultiPet/](data/MultiPet/) | 筛选后的 COCO 训练和验证标注、校验清单与 [图片下载脚本](data/MultiPet/download.py) |
| [petcut/training/](petcut/training/) | [get_oxford.py](petcut/training/get_oxford.py) 下载 Oxford，[prepare.py](petcut/training/prepare.py) 统一两套数据的索引和掩膜，[train.py](petcut/training/train.py) 训练、验证并保存解码器 |
| [petcut/evaluation/](petcut/evaluation/) | [eval_oxford.py](petcut/evaluation/eval_oxford.py) 和 [eval_multi.py](petcut/evaluation/eval_multi.py) 评估单宠与多宠，[eval_selection_weights.py](petcut/evaluation/eval_selection_weights.py) 比较评分权重，[eval_interactive.py](petcut/evaluation/eval_interactive.py) 模拟多轮修正 |
| [runs/](runs/) | 两版最佳解码器、训练日志、[Oxford 全量自动测试](runs/oxford_final_auto/)和[交互实验报告](runs/interactive_step1/REPORT.md) |
| [tests/](tests/) | 检查进程协议、模型、候选选择、交互操作、路径和边缘处理等行为 |

### 权重怎么选

| 推理配置 | 实际加载的权重 | 输出方式 |
|---|---|---|
| 省略 `--decoder` | `weights/mobile_sam.pt` | 原始 MobileSAM，单掩膜 |
| `--decoder runs/main/best.pt` | 基础模型加 V1 解码器 | 微调后的单掩膜 |
| `--decoder runs/multi/best.pt` | 基础模型加 V2 解码器 | 每个目标生成三个候选并择优 |

上述权重均随仓库提供。自动模式还会加载 [weights/](weights/) 中的 `locator.ts`，它是导出的 YOLO26n-seg TorchScript 模型。原始训练图片、`prepared/` 预处理结果、续训断点 `last.pt` 和本地推理输出需要另外准备或生成。

### 客户端与部署

- [examples/](examples/) 包含界面预览和 [Python 客户端示例](examples/client_example.py)。接入桌面应用可先看[通信协议](docs/DESKTOP.md)、[自动模式](docs/AUTO.md)和[应用交接说明](docs/APP_HANDOFF.md)。
- [tools/export_backend.py](tools/export_backend.py) 导出独立后端目录，[tools/rebuild_locator.py](tools/rebuild_locator.py) 用于重建定位器。第三方许可证位于 [licenses/](licenses/)。
- [requirements-runtime.txt](requirements-runtime.txt) 用于推理，[requirements.txt](requirements.txt) 用于完整训练与评估。

## Windows 路径与应用部署

- 基础模型由脚本位置定位。`--decoder` 以 `runs/` 或 `weights/` 开头时从项目根目录查找，其他相对解码器路径先查工作目录，再查项目目录。显式传入的相对图片和输出路径仍以启动目录为准。前端可传绝对路径。
- 常驻进程默认使用独立的用户缓存目录，并在 `ready.output_dir` 中返回其位置。单张模式优先写入项目的 `outputs`，不可写时转到用户缓存。指定 `--out` 时严格使用指定位置。详见 [Windows 桌面后端](docs/WINDOWS.md)。
- `prepared/roots.json` 内的相对路径以该文件所在目录为基准。整个项目连同 `data` 和 `prepared` 一起移动时无需重做索引。项目外的绝对路径仍然有效，若单独移动外部数据集，可更新对应根目录。使用旧报告时参阅 [实验复核](docs/INTERACTION_EXPERIMENT.md)。

只需推理时使用 `requirements-runtime.txt`，完整训练与评估环境使用 `requirements.txt`。下列命令把源码、许可证、模型和运行说明复制到**新目录**。工具默认复制 `runs/multi/best.pt` 为独立的 `weights/decoder.pt`，可用 `--decoder` 指定其他权重。它不会覆盖已有目录，也不会打包 Python 解释器或运行库。

```powershell
python tools/export_backend.py --out "dist/PetCut Backend"
python -u "dist/PetCut Backend/auto_worker.py" --decoder weights/decoder.pt
```

## 先试一张照片

完成下面第 1 节安装后，在当前目录执行以下命令，替换图片路径。无需数据集或微调。输出目录中每个候选的 _rgba.png 是透明抠图，_mask.png 是二值掩膜。pets 为空表示没有可靠候选。去掉 --refine 可关闭精细化。

```powershell
python auto_worker.py --image "D:\photos\cat.jpg" --refine
```

- docs/AUTO.md 介绍自动选点、桌面进程和缓存切换。启动自动进程用 python -u auto_worker.py。
- docs/DESKTOP.md 介绍通用通信协议与手动选点。docs/EDGE.md 介绍精细化开关。
- 训练和评估需要第 2 节的图片和标注。给命令追加 `--decoder runs/multi/best.pt` 即可使用三候选自动择优。旧版 runs/main/best.pt 仍按单掩膜方式推理。
- tools/rebuild_locator.py 支持 --source 和 --out，仅用于单独重建已附带的权重，正常运行不用执行，不用安装 Ultralytics。

## 1　Windows 环境

解压到可写目录，在包含 README.md 的目录打开终端。已有 Miniforge 可以直接建独立环境。示例使用 NVIDIA RTX 5060、较新显卡驱动、Python 3.11。已有合适的 torch 和 torchvision 时无需重装。

```powershell
conda create -n petcut python=3.11 pip -y
conda activate petcut
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "import torch;print(torch.__version__,torch.cuda.is_available());print((torch.ones(2,device='cuda')+1).tolist())"
```

仅 CPU 调试将安装命令中的 cu128 改成 cpu，跳过 CUDA 验证。VS Code 选择 petcut 对应的解释器。权重已放在 weights/mobile_sam.pt，不会在首次运行时联网拉取。数据、环境和检查点均保留在本地。若只调界面请看 docs/DESKTOP.md。

## 2　数据准备

如果已经下载，直接使用已有目录，不要重复下载。原图不复制。Oxford 根目录包含 images、annotations，其中 annotations 下有 trimaps、trainval.txt、test.txt。MultiPet 根目录包含 train2017、val2017、annotations 三个目录。此前下载的 COCO-MultiPet 包与本项目格式一致，传入实际解压路径即可。

```powershell
python -m petcut.training.prepare --ox "E:\data\Oxford" --coco "E:\data\MultiPet"
```

如果还没有数据，下面三条依次运行。前两条可在不同终端并行。下载使用系统 curl，Oxford 原包约 0.8 GB，COCO 原图约 209 MB。Oxford 解压及 petcut/training/prepare.py 成功后可删除两份 tar.gz 节约空间，保留解压目录。

```powershell
python -m petcut.training.get_oxford
python data/MultiPet/download.py
python -m petcut.training.prepare
```

已有 Oxford 的 images.tar.gz 和 annotations.tar.gz 放到 data/Oxford 后可运行 `python -m petcut.training.get_oxford` 校验解压。已有图片则无需运行下载脚本。petcut/training/prepare.py 默认严格检查需要的图片。--allow-partial 仅用于临时排错，不能用于正式训练。如果图片或标注内容变化，请重新准备。

### 统一格式

prepared/roots.json 记录原图根目录。train.json、val.json、test.json 每条记录包含 source、相对原图路径 image、目标列表 masks。各目标 PNG 是原图大小的单通道训练标签。0 表示背景，1 表示目标，255 表示忽略。与应用输出的 0/255 Alpha 掩膜不同，不要直接显示训练标签来判断前景。跳过原因写在 skipped.txt。

|来源|处理|训练实例|验证实例|保留测试实例|
|---|---|---:|---:|---:|
|Oxford|原标注 1→1，2→0，3→255|3306|367|3662|
|COCO|逐个解码 polygon / RLE，每个目标保留一个独立 PNG|3291|126|未设独立测试集|

Oxford 按品种在 trainval 内固定种子 42 分配 3312/368，原 test 全部保留。实测有 6/1/7 张没有值为 1 的前景，无法产生正点击，分别排除。COCO 的 train 与 val 维持原划分。每图至少两个有独立分割的猫狗实例，类别 17 和 18，排除群体标注。点左猫时只取左猫的掩膜作为监督，右猫在该次监督中属于背景。保持同一张图里的目标都处在同一数据划分。Oxford 的测试数据不进入训练或选权重。

## 3　模型架构

下表描述 V2 训练和首次单点分割。MobileSAM vit_t 保留官方架构。原图为 H×W×3 RGB。K 是同一张图中一次送入解码器的独立查询数，每个查询恰好一个点。手动点击时 K=1，自动模式每批最多 4 个，超过后继续分批处理。

|步骤|输入及输出|参数处理|
|---|---|---|
|预处理|等比例缩放长边至 1024，按 SAM 均值方差归一化，右侧和下侧补零。坐标使用相同比例|固定|
|TinyViT 图像编码器|1×3×1024×1024 → 1×256×64×64|冻结，eval|
|提示编码器|K×1×2 坐标加 K×1 正标签 → 稀疏点特征和稠密无掩膜特征|冻结，eval|
|掩膜解码器|三候选分支输出 K×3×256×256 logits 和 K×3 个预测 IoU|训练共享部分、三个候选输出头及 IoU 质量头，冻结单掩膜输出头|
|恢复分辨率|先上采样至 1024，再裁掉补边，最后插值至 H×W|训练保留 logits，推理以 0 为阈值|
|精修扩展|petcut/edge.py 中的引导滤波，见 docs/EDGE.md|默认关闭|

训练时每图编码一次，每个实例从确定前景均匀抽取一个正点。每个实例的三个候选分别计算 BCEWithLogits + soft Dice，取最小值作为分割损失。三个预测得分都用对应候选的实际 IoU 做均方误差监督。两项损失等权相加，都忽略标签 255。累计至少 8 个实例或到轮末按实际实例数平均梯度再更新。

旧版 `click` 单击推理时，每个点独立选择预测 IoU 最高的候选，只将选中的掩膜恢复至原图尺寸。自动模式将三个候选恢复到原图尺寸后进行 YOLO 辅助评分。训练验证时固定点击位置，按 SAM 自身评分选中掩膜的验证集平均 IoU 保存最佳权重。

## 4　运行

```powershell
python -m petcut.training.train --smoke --out "runs/smoke_$(Get-Date -Format yyyyMMdd_HHmmss)"
python -m petcut.training.train --epochs 5 --lr 0.00001
```

第一条各取一张 Oxford 和 COCO 的训练图及验证图，验证反向传播和存盘，输出到带时间戳的新目录（省略 --out 时会复用 runs/multi_smoke）。第二条默认 AdamW，从 MobileSAM 预训练权重开始训练 5 轮，自动选择 CUDA 或 CPU。观察终端 Device 和 runs/multi/log.jsonl。不要拿 smoke 权重当正式结果。

- runs/multi/best.pt 含最佳解码器、三候选标志和本轮信息，使用时仍依赖 weights/mobile_sam.pt。
- runs/multi/last.pt 含优化器状态等，使用 python -m petcut.training.train --resume --epochs 8 从上轮结束处继续到第 8 轮。仅支持从新版断点续训。
- 另开训练用 python -m petcut.training.train --out runs/second。默认不覆盖已有正式训练。
- python -m unittest discover -s tests -v 检查忽略区域、梯度、独立提示批处理与进程协议。

### 单宠物自动抠图与验证

加载 V2 三候选权重后，自动模式固定采用已验证的 YOLO 辅助评分。每个候选得分等于 0.3 × SAM 预测分数 + 0.7 × 候选与对应 YOLO 粗掩膜的 IoU。重合度在原图分辨率计算，选出最高分后检查是否覆盖定位点。无需传入策略参数。手动点击没有粗掩膜，沿用 SAM 预测分数。

```powershell
python auto_worker.py --decoder runs/multi/best.pt --image "D:\photos\cat.jpg"
python -m petcut.evaluation.eval_selection --decoder runs/multi/best.pt --out runs/oxford_val_new
```

验证只使用 prepared/val.json 中的 Oxford 图片，每张评估默认宠物。漏检记零分，忽略标注为 255 的像素。历史消融记录保存在 runs/selection_val。

### 本地评估

在项目根目录的 PowerShell 中执行。每次重测时重新生成时间戳，避免覆盖旧结果。

```powershell
$ck = "runs/multi/best.pt"
$stamp = Get-Date -Format yyyyMMdd_HHmmss
python -m petcut.evaluation.eval_oxford --decoder $ck --out "runs/oxford_$stamp"
```

- 正式训练完成前，可将 $ck 换成 runs/multi_smoke/best.pt 并在评估命令末尾加 --limit 5 检查流程。旧版权重用 runs/main/best.pt。省略 --decoder 时使用原始 MobileSAM。
- Oxford 使用官方测试集，--ox 可指定包含 annotations 和 images 的目录（默认 data/Oxford）。计算默认宠物的 mean_iou 和 mean_dice。没有检测结果时该图记零分，无有效前景标注的图片单独列出。
- 输出目录须为新目录。summary.json 汇总结果，results.csv 保存逐图明细。仅评估部分图片时，摘要中的 partial 为 true。

## 5　不等训练也能试用

替换图片路径及点坐标。第一行用官方权重，第二行用正式训练生成的解码器。两者都输出原图大小的透明 PNG 和单通道 Alpha PNG。

```powershell
python examples/client_example.py "D:\photos\cat.jpg" 120 150
python examples/client_example.py "D:\photos\cat.jpg" 120 150 --decoder runs/multi/best.pt
```

坐标以 EXIF 方向纠正后的图像左上角为原点。可用 python -u worker.py 常驻进程进行桌面集成，详见 docs/DESKTOP.md。每张图仅编码一次；换图后丢弃旧图特征。推理默认用预训练权重，必须显式传 --decoder 才会使用微调结果。

## 6　来源与验证范围

- [MobileSAM](https://github.com/ChaoningZhang/MobileSAM/tree/f706ad9c4eb7f219c00d9050e46328518ffb65d2) 的 mobile_sam 包、官方权重与许可证随附，见 licenses/MobileSAM-LICENSE。权重 SHA256 为 6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f。
- [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) 原图及标注自行下载，按数据集说明使用。
- [COCO 2017](https://cocodataset.org/#download) 随包附筛选后的标注与校验清单，标注来源 COCO Consortium，遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。图像许可依各图 license 字段而定。
- 三候选版本已在 Windows/CUDA 上完成小样本训练和推理流程验证。桌面端操作见[使用说明](app/使用说明.md)。

## 实验分析与组员交接

每人交付可编辑的 Word 图文报告（REPORT.docx）、同版 Markdown 和一页摘要（SUMMARY.md），分别放在 `analysis/model/` 和 `analysis/interaction/`。组员先看 [任务单](docs/ANALYSIS.md)。使用 AI 协助时，再让它读取 [AI 分析指南](docs/ANALYSIS_AI.md)，其中列出了数据路径、统计口径、校验值和复核命令。A 负责训练、微调及候选选择，B 负责交互收益和退化分析。仅统计表格可直接用仓库中的 runs。查看原图或复算指标时，另取共同验证包和对应的预测包，解压到项目根目录。负责人本地的交接包放在 `dist/analysis/`，该目录不随 Git 同步。

Git 保留基础模型、两版最佳解码器、训练日志和主要报告。原始图片、prepared、历史源码快照、恢复训练所需的 last.pt、逐图预测掩膜和大部分中间结果仅在本地。新克隆的仓库可直接按第 1 节安装并推理，完整训练须按第 2 节准备数据。续训需要另外取得对应断点。共同验证包仅适用于验证和离线分析。

**数据划分**　`runs/oxford_base` 与 `runs/oxford_finetuned` 是 367 张验证图的历史实验。`runs/paired_small` 使用 74 张官方测试图。`runs/oxford_final_auto` 覆盖官方测试清单中的全部 3,669 张图片，按 3,662 张有效图片计算指标。

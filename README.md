# PetCut　自动选点整合版

已包含两个运行权重和完整后端。weights/locator.ts 是 YOLO26n-seg 导出的 TorchScript，weights/mobile_sam.pt 是 MobileSAM 原始预训练权重。模型可离线运行。应用界面由前端另行开发。自动定位可能漏检或合并，手动模式仍然可用。

多轮编辑见 [交互接口](docs/INTERACTION.md) 和 [实验方案](docs/INTERACTION_EXPERIMENT.md)。两个常驻进程均支持新增实例、多正负点、历史掩膜反馈、画笔、撤销与重做。旧版 click 保持独立单击行为。

## 实验分析与组员交接

每人交付可编辑的 Word 图文报告（REPORT.docx）、同版 Markdown 和一页摘要（SUMMARY.md），分别放在 `analysis/model/` 和 `analysis/interaction/`。组员先看 [任务单](docs/ANALYSIS.md)。使用 AI 协助时，再让它读取 [AI 分析指南](docs/ANALYSIS_AI.md)，其中列出了数据路径、统计口径、校验值和复核命令。A 负责训练、微调及候选选择，B 负责交互收益和退化分析。仅统计表格可直接用仓库中的 runs。查看原图或复算指标时，另取共同验证包和对应的预测包，解压到项目根目录。负责人本地的交接包放在 `dist/analysis/`，该目录不随 Git 同步。

Git 保留基础模型、两版最佳解码器、训练日志和主要报告。原始图片、prepared、历史源码快照、恢复训练所需的 last.pt、逐图预测掩膜和大部分中间结果仅在本地。新克隆的仓库可直接按第 1 节安装并推理，完整训练须按第 2 节准备数据。续训需要另外取得对应断点。共同验证包仅适用于验证和离线分析。

**数据划分**　runs/oxford_base 与 oxford_finetuned 是 367 张验证图的历史实验。paired_small 使用 74 张官方测试图，paired_5 为未完成的历史实验。目前 eval_oxford 脚本使用官方测试集。请分开报告各组结果，最终评估前冻结配置并说明历史测试集使用情况。

## 目录与启动方式

从项目根目录（包含 `README.md` 和 `worker.py`）执行本文命令。桌面端仍可直接启动 `worker.py` 和 `auto_worker.py`。训练和评估脚本改为模块启动，例如原来的 `python train.py` 对应 `python -m petcut.training.train`，后面的参数保持不变。

|位置|用途|
|---|---|
|[petcut/](petcut/)|模型、自动定位、候选选择、交互编辑、边缘精修。[paths.py](petcut/paths.py) 统一定位项目根目录和模型权重|
|[petcut/training/](petcut/training/)|Oxford 下载、数据准备、解码器训练|
|[petcut/evaluation/](petcut/evaluation/)|单宠与多宠评估、版本对比、交互模拟、指标和结果复核|
|[examples/](examples/) · [tools/](tools/)|桌面客户端示例、可选的定位器重建工具|
|[tests/](tests/)|自动化测试，包含自动选点和缓存测试|
|[docs/](docs/)|[自动模式](docs/AUTO.md)、[桌面协议](docs/DESKTOP.md)、[边缘精修](docs/EDGE.md)、[交互接口](docs/INTERACTION.md)、[实验方案](docs/INTERACTION_EXPERIMENT.md)|
|[mobile_sam/](mobile_sam/) · [licenses/](licenses/)|随附的 MobileSAM 源码和第三方许可证|
|`data/` · `prepared/`|原始数据集、预处理索引与掩膜|
|`weights/` · `runs/` · `outputs/`|基础权重、训练与评估记录、推理图片|
|`archives/`|旧版本快照，保留各自的目录结构和说明|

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
- 训练和评估需要第 2 节的图片和标注。训练完给命令追加 --decoder runs/multi/best.pt 即可使用三候选自动择优。旧版 runs/main/best.pt 仍按单掩膜方式推理。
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

MobileSAM vit_t 保留官方架构。原图为 H×W×3 RGB。K 是同一张图中一次送入解码器的独立查询数，每个查询恰好一个点。手动点击时 K=1，自动模式每批最多 4 个，超过后继续分批处理。

|步骤|输入及输出|参数处理|
|---|---|---|
|预处理|等比例缩放长边至 1024，按 SAM 均值方差归一化，右侧和下侧补零。坐标使用相同比例|固定|
|TinyViT 图像编码器|1×3×1024×1024 → 1×256×64×64|冻结，eval|
|提示编码器|K×1×2 坐标加 K×1 正标签 → 稀疏点特征和稠密无掩膜特征|冻结，eval|
|掩膜解码器|三候选分支输出 K×3×256×256 logits 和 K×3 个预测 IoU|训练共享部分、三个候选输出头及 IoU 质量头，冻结单掩膜输出头|
|恢复分辨率|先上采样至 1024，再裁掉补边，最后插值至 H×W|训练保留 logits，推理以 0 为阈值|
|精修扩展|petcut/edge.py 中的引导滤波，见 docs/EDGE.md|默认关闭|

训练时每图编码一次，每个实例从确定前景均匀抽取一个正点。每个实例的三个候选分别计算 BCEWithLogits + soft Dice，取最小值作为分割损失。三个预测得分都用对应候选的实际 IoU 做均方误差监督。两项损失等权相加，都忽略标签 255。累计至少 8 个实例或到轮末按实际实例数平均梯度再更新。

手动推理时每个点独立选择预测 IoU 最高的候选，只将选中的掩膜恢复至原图尺寸。自动模式将三个候选恢复到原图尺寸后进行 YOLO 辅助评分。验证时固定点击位置，按自动选中掩膜的验证集平均 IoU 保存最佳权重。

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
- 三候选版本已在 Windows/CUDA 上完成小样本训练和推理流程验证。未提供桌面 GUI。

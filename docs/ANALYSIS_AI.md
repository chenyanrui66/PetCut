# PetCut 实验分析｜AI 执行指南

先读同目录的 [组员任务单](ANALYSIS.md)，按用户指定的 A 或 B 分工执行。下列路径均相对于项目根目录。若只拿到交接文件，先定位包含 petcut 和 runs 的项目目录。备用表格包只能支持表格分析，不能单独运行项目脚本。

## 执行顺序

1. 只读检查当前 Git 版本、对应输入和补充包。列出可做的分析和缺失材料。只用 Git 内的表格也能先做大部分统计。缺图时跳过像素复算与案例图，不要编造或用其他样本代替。
2. 把原始输入当作只读文件。只在本人交付目录写脚本、统计表和图，复核工具在临时副本运行。不要重新训练、重跑官方测试、改动模型参数或提交文件。只处理本地数据。
3. 下文数字仅用于验收。先从逐条记录独立计算，再与汇总表比对。若不一致，写明文件、筛选条件、分母和差异，不能把参考数值硬编码进结果。检查重复键、未匹配记录和空值，区分缺失预测与缺失文件。
4. 交付时先用两三句话回答任务单的问题，列出依据和局限。附脚本运行命令、图表路径、版本及尚未验证的项目。图注用中文，明确指标分母、单位和分组。

## 材料清单

两人使用同一份仓库快照。负责人在提交并推送后发出分支名和 `git rev-parse HEAD` 的结果，组员在克隆目录核对。确认仓库中包含 `runs/` 下的表格和报告。如果还没推送，先用负责人提供的实验表格快照。只统计现有表格时，不需要图片、模型、GPU 或重新训练。

| 收件人 | Git 中已有的主要材料 | 额外文件（按需） |
|---|---|---|
| 两人 | README、实验脚本、两份训练日志、运行权重、主要 CSV 和报告 | 查看原图、复算指标时都要 `Common-Val.zip`，另附 `SHA256SUMS.txt` |
| A 模型与自动分割 | `runs/main/`、`multi/`、`oxford_*/`、`multi_compare/`、`paired_small/`、`selection_val/`、`selection_weights_20261217/`，均在 runs 下 | `A-Models.zip` 含 702 张 Oxford 预测、163 张 MultiPet 预测和 paired_small 抽样清单 |
| B 交互效果 | `runs/interactive_step1/` 中的报告、配置、CSV 和图例，另见 [实验方案](INTERACTION_EXPERIMENT.md) | `B-Interaction.zip` 含 493 份逐目标 NPZ，保存 base、fresh、history 三组压缩掩膜 |

共同包包含 422 张验证原图、493 张真值掩膜、`prepared/val.json` 和 `prepared/roots.json`。仅供验证分析，缺少训练集、测试集和 Oxford 原始 trimap。不要在这个子集上运行完整数据准备脚本。无需分发整个 archives、last.pt、环境目录或下载压缩包。组内使用原图与图例，公开展示前核对数据来源和许可。

## 接收与复核

使用新的工作副本，在含 README 的根目录运行。下例假设压缩包放在上一级的 materials 文件夹。先用 Get-FileHash 与 SHA256SUMS.txt 对照，再解压共同包和自己负责的一个包。压缩包内已保留相对路径，合并目录即可。已有同名文件时先检查，避免覆盖。

```powershell
git rev-parse HEAD
Get-FileHash ..\materials\*.zip -Algorithm SHA256
Expand-Archive ..\materials\Common-Val.zip -DestinationPath .
# A 执行下一行，B 把文件名换为 B-Interaction.zip
Expand-Archive ..\materials\A-Models.zip -DestinationPath .
Get-FileHash prepared\val.json -Algorithm SHA256
```

验证清单哈希应与 `runs/interactive_step1/config.json` 的 hashes.val.json 一致。配置保留原实验机器的路径与版本，勿照抄盘符。离线复核用 Python 3.11 或更新版本，在独立环境安装 `python -m pip install numpy Pillow` 即可。重跑模型才需要完整项目依赖。若 Git 忽略了某些包内文件，它们在本机仍可使用。

## A 的任务与验收

1. 从 main 和 multi 的 log.jsonl 分别画 5 轮训练、验证曲线。两版损失定义不同，V1 未记录逐轮 mIoU。不可用损失绝对大小判断谁更好。
2. 在 Oxford **验证集**按 name 配对 oxford_base、oxford_finetuned 的 results.csv。367 张全部计入，缺失预测记 0。复核 mIoU 78.74% → 89.65%，改善、退化、持平分别为 221、110、36 张。图片在 `data/Oxford/images/{name}.jpg`，真值在 `prepared/masks/ox/{name}.png`，预测相对于对应实验目录。真值 1 为前景、255 忽略；预测大于 0 为前景。挑选改善和退化样本各两张，统一裁切比例并标注 IoU。
3. MultiPet 用 multi_compare 的 base.csv 和 tuned.csv。按 image 对齐，Recall@50 为所有 tp50 之和除以所有 gt 之和，预期 70/126 → 74/126。masks 列为 JSON 数组，路径分别相对于 base/、tuned/。用 val.json 的 source 和 image 查找真值。不要把 255 的忽略区当作目标。按同图一对一匹配的原始 tp50、tp75 计数，整图匹配率另以 55 张图为分母。
4. 对比 selection_val 四种策略，再从 selection_weights_20261217/summary.csv 绘制权重曲线。区分 V0 原始、V1 单掩膜微调、V2 三候选微调；V2 权重与候选评分策略分开标明。旧消融使用 SAM 0.6，当前代码为 0.3。当前验证集 Oxford mIoU 约 91.64%，多宠物 Recall@50 约 61.90%。分开报告各指标的最优点。
5. paired_small 仅含 Oxford 官方测试集 74 张（每品种 2 张）及 MultiPet 验证集 55 张。旧版 V2 的默认选择策略与当前不同。paired_5 未完成，不作最终成绩。两组历史记录合计已接触至少 671 张不同的官方测试图。分析阶段不要继续用测试集调参。

## B 的任务与验收

1. 先读 [交互报告](../runs/interactive_step1/REPORT.md) 和 [容忍度回放](../runs/interactive_step1/TOLERANCE.md)。以 (source, image, target) 标识目标。details.csv 每目标一行，trials.csv 每目标可有多行，按 action、mode 区分候选尝试。不可直接一对多合并后计算均值。每目标最多一次模拟操作，1687 条试验记录不能当作独立样本。base 为自动结果，fresh 为不带历史的修正，history 为允许加点反馈的修正。Oracle 使用真值，只作上界。
2. 分开报告全部 493 个目标（81.44% → 89.79%）、431 个原有匹配（93.16% → 92.42%）和 62 个新增目标。解释总体收益主要来自找回遗漏。243 个正负点目标中，history 相对 fresh 提高 6.46 个百分点。引用 paired.csv 中按图片重采样的区间，避免把同图多个实例视为独立样本。
3. 分析正点、负点、实例合并和退化案例；用 tolerance.csv 作操作次数与质量的对照。阈值回放使用真实 IoU，不能作为线上已知信息。单步模拟不能代表真实用户连续多轮编辑。历史配置未明确记录融合系数，不要把当前 0.3 设置直接套入旧报告。
4. 掩膜路径由 details.csv 的 archive 列给出，相对实验目录解析。NPZ 中是压缩的位数组，按真值尺寸用 np.unpackbits(bits, count=label.size).reshape(label.shape) 还原。对照 summary.csv 按 source、sample、method 过滤，避免合计行与子组重复。
5. 在副本复核，避免改写 Git 中的图例和统计表。以下命令从项目根目录执行，review 需要共同包、B 包和仓库文件。仅做阈值回放时有 details.csv 即可。

```powershell
$copy = "runs/review_$(Get-Date -Format yyyyMMdd_HHmmss)"
Copy-Item -LiteralPath runs/interactive_step1 -Destination $copy -Recurse
python -m petcut.evaluation.review_interactive $copy --data prepared
python -m petcut.evaluation.replay_tolerance $copy
```

预期输出 Verified 493 records, 1687 trials, 12 example panels。PNG 字体可能随电脑变化。若样本数或分数不符，先核对清单、压缩包哈希和版本。

## 交付标准与验收

只在 A 的 `analysis/model/` 或 B 的 `analysis/interaction/` 生成成品。以下内容均须落地为文件。若输入不足，明确标注未完成项，不能用示意图、空模板或合成分数代替实测结果。

### 报告与独立摘要

- 用同一组统计结果生成 `REPORT.docx`、`REPORT.md` 和 `SUMMARY.md`。Word 报告采用 A4 页面、内置标题样式和页码。正文用可编辑段落，数据表用 Word 原生表格。将高清图直接嵌入文档，不链接外部文件，不用整页截图。图题置于图下，表题置于表上，题注与对应图表同页。Markdown 使用相对路径。统一中文字体、图例与编号，白底，基线灰色、改进蓝色、退化橙色，并用标签或线型区分。
- 首页与独立摘要共用一段 250 至 350 字中文摘要，包含问题、样本、比较方法、核心数字、结论与适用范围。独立摘要限一页，再列 3 条答辩要点（每条注明对照、规模、指标变化）、1 张代表图、1 项关键局限与 1 条可执行建议。标注对应的正文图表编号，脱离正文也能读懂。
- 正文依次包含摘要、研究问题、数据划分与指标解释、实验设置、分项结果、真实案例、失败原因、局限与建议、复现信息。每个分项给出对照表、图、定量差异、合理解释和反例。把观察与推测分开，缺少统计证据时不写“显著”。每张图表注明样本量、分母、单位、来源和策略。百分比差用百分点，先算后舍入。

### 必做图表与案例

| 图号 | A 模型分析 | B 交互分析 |
|---|---|---|
| 1 | V1、V2 训练和验证损失分面图 | 全体、原已匹配、新增三组的自动与修正结果 |
| 2 | V2 五轮验证 mIoU | Oxford 与 MultiPet 分组收益 |
| 3 | Oxford 微调前后逐图散点与等值线 | 同一点击下 base、fresh、history 对比及配对区间 |
| 4 | MultiPet 两档召回率和整图匹配率 | 正点与负点改善、退化数量和比例 |
| 5 | 四种选择策略的单宠与多宠指标 | 漏检恢复和不同错误类型的结果，注明小样本 |
| 6 | 全部融合权重的性能曲线，标出当前配置和各指标最优点 | 容忍阈值、请求目标数、mIoU 与退化数的关系 |

A 另列 paired_small 三版本表，单列测试抽样与验证结果，解释旧策略的差异。B 另列全部目标中新增与已匹配两组对总变化的加权贡献，区分“带历史相对无历史”和“带历史相对自动”。两人均列改善、退化及持平计数并核对总数。

每人至少 4 个不同真实案例，按任务单选取并说明筛选规则。A 同排展示原图、真值、微调前、微调后；B 展示原图与操作位置、真值、初始、无历史、带历史。新增目标若无原预测，明确标注漏检。相同裁切和比例，标明图片编号、目标编号、分数和变化，标出关键区域。正负点使用不同形状并附图例。案例不能代替总体统计。

### 可复现材料与最终检查

- `figures/` 和 `cases/` 保存清晰 PNG，建议宽度至少 1600 像素。统计图另存 SVG。按需要裁切案例，保留足够上下文。不要提交整套原图、预测掩膜或压缩包。
- `tables/` 保存 UTF-8 CSV，保留未舍入结果、样本数和数据来源。`scripts/` 保存处理和绘图脚本。提供 `requirements.txt` 和 `README.md`，写出 Git 版本、输入材料、环境、从项目根目录一条命令重建全部成品的方法。
- 实际复跑并检查总数、分母、缺失值与参考结果。将 REPORT.docx 单独复制到新目录，用 Word 或兼容渲染工具逐页检查图片、图例、中文字体、表格宽度和分页。确认文档可编辑且无外链图片。核对 Markdown 的相对链接和摘要数字。向负责人返回三个入口文件、复核结果和剩余限制。

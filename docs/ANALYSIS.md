# PetCut 实验分析交接清单

## 先确认任务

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
3. MultiPet 用 multi_compare 的 base.csv 和 tuned.csv。按 image 对齐，Recall@50 为所有 tp50 之和除以所有 gt 之和，预期 70/126 → 74/126。masks 列为 JSON 数组，路径分别相对于 base/、tuned/。用 val.json 的 source 和 image 查找真值。
4. 对比 selection_val 四种策略，再从 selection_weights_20261217/summary.csv 绘制权重曲线。区分 V0 原始、V1 单掩膜微调、V2 三候选微调；V2 权重与候选评分策略分开标明。旧消融使用 SAM 0.6，当前代码为 0.3。当前验证集 Oxford mIoU 约 91.64%，多宠物 Recall@50 约 61.90%。分开报告各指标的最优点。
5. paired_small 仅含 Oxford 官方测试集 74 张（每品种 2 张）及 MultiPet 验证集 55 张。旧版 V2 的默认选择策略与当前不同。paired_5 未完成，不作最终成绩。两组历史记录合计已接触至少 671 张不同的官方测试图。分析阶段不要继续用测试集调参。

## B 的任务与验收

1. 先读 [交互报告](../runs/interactive_step1/REPORT.md) 和 [容忍度回放](../runs/interactive_step1/TOLERANCE.md)。按 image、target 对齐 details.csv 与 trials.csv。每目标最多一次模拟操作，1687 条试验记录不能当作独立样本。base 为自动结果，fresh 为不带历史的修正，history 为允许加点反馈的修正。Oracle 使用真值，只作上界。
2. 分开报告全部 493 个目标（81.44% → 89.79%）、431 个原有匹配（93.16% → 92.42%）和 62 个新增目标。解释总体收益主要来自找回遗漏。243 个正负点目标中，history 相对 fresh 提高 6.46 个百分点。引用 paired.csv 中按图片重采样的区间，避免把同图多个实例视为独立样本。
3. 分析正点、负点、实例合并和退化案例；用 tolerance.csv 作操作次数与质量的对照。阈值回放使用真实 IoU，不能作为线上已知信息。单步模拟不能代表真实用户连续多轮编辑。历史配置未明确记录融合系数，不要把当前 0.3 设置直接套入旧报告。
4. 在副本复核，避免改写 Git 中的图例和统计表。以下命令从项目根目录执行，review 只需要共同包和 B 包加仓库文件。仅做阈值回放时有 details.csv 即可。

```powershell
$copy = "runs/review_$(Get-Date -Format yyyyMMdd_HHmmss)"
Copy-Item -LiteralPath runs/interactive_step1 -Destination $copy -Recurse
python -m petcut.evaluation.review_interactive $copy --data prepared
python -m petcut.evaluation.replay_tolerance $copy
```

预期输出 Verified 493 records, 1687 trials, 12 example panels。PNG 字体可能随电脑变化。若样本数或分数不符，先核对清单、压缩包哈希和版本。

## 每人交回

- 可复跑的分析脚本或 Notebook、依赖版本、数据来源与 Git 版本号。
- 指标汇总 CSV、带标题和样本数的图、至少一组成功与失败案例、结论及局限说明。百分比差值用百分点，明确按图片还是实例计分。
- A 重点回答微调和候选选择分别改善了什么，B 回答交互收益来自哪里、什么情况下会退化。两人不要把不同样本、不同匹配规则的 mIoU 拼成一条提升曲线。
- 新成果放在 `analysis/model/` 或 `analysis/interaction/`，不要改原始 runs。仅提交脚本、图表和报告，原图、预测掩膜与压缩包不放入 Git。

# PetCut 单步交互验证

主问题是在每个目标最多一次人工操作的预算下，模拟用户选择修正方式能否改善抠图，以及给同一个修正点附带上轮 logits 是否更好。模型及定位器权重冻结，不运行训练，不访问测试集。接口见 [交互编辑](INTERACTION.md)，本轮结果见 [验证报告](../runs/interactive_step1/REPORT.md)。

## 复核已有结果

只核对历史记录时可跳过模型推理。仓库中的统计表不含逐目标 NPZ，需另取共同验证包和 B 交互包，按 [AI 分析指南的 B 组复核步骤](ANALYSIS_AI.md) 在副本上复核。当前代码的候选选择配置与历史实验可能不同，请将重跑结果标记为新实验。

## 重新运行模型

使用装好 requirements.txt 的环境（模拟用户另需 SciPy，已列入依赖），在 PetCut 根目录运行。输出目录必须是新目录。

```powershell
python -m unittest discover -s tests
python -u -m petcut.evaluation.eval_interactive --ox 8 --coco 4 --delete-tests 3 --oracle --out runs/check_step1
python -u -m petcut.evaluation.eval_interactive --oracle --out runs/repeat_step1
python -m petcut.evaluation.review_interactive runs/repeat_step1
```

默认读取 prepared/val.json，按清单顺序取各来源前 N 张，省略数量则全取，0 则跳过该来源。默认权重 runs/multi/best.pt，自动选设备，可用 --device cpu。省略 --oracle 可只执行主实验。每张图只编码和自动分割一次。操作通过真实 AutoSession.dispatch 发出，使用 undo 回到同一个自动初始化快照。新建宠物在每次测完后撤销，独立评分。额外推理分支只用于对照，均不占另一分支的点击预算。

## 三方职责

1. **模拟用户**（petcut/evaluation/user_simulator.py）只看初始掩膜、点和真实标注，先确定操作，不能参考修正后分数。向后端只提交坐标、点标签、操作、对象及点编号。
2. **选手**（auto_worker.py、worker.py、petcut/interaction.py、petcut/model.py）独立分割并按正式接口择优。历史输入只能来自上一次选中候选的低分辨率 logits。关闭画笔、精修和跨实例联动。
3. **裁判**（petcut/evaluation/metrics.py、petcut/evaluation/eval_interactive.py）在模型返回结果后计分，不替模型挑选 SAM 内部候选。petcut/evaluation/review_interactive.py 离线重新计算三组 IoU、检查配对以及 Oracle 分数，按图片重采样 2000 次（种子 42）输出配对差的百分位 95% 区间。

## 匹配和预先确定的决策规则

Oxford 使用默认宠物。MultiPet 用初始点命中优先、初始掩膜 IoU 破同分的全局一对一匹配。初始点未命中任何目标时，允许 IoU ≥ 0.10 的配对，以观察点位错误。重复候选不能借其他目标的重叠冒领匹配。匹配固定后不随编辑结果变更。未匹配目标记零分。标签 1 为前景、0 为背景、255 忽略，忽略带既不计分也不产生正负点。

按照以下顺序只取首个适用操作。

| 优先级 | 初始条件 | 行为 |
|---|---|---|
| 1 | miss，未匹配 | new，在完整目标的独占前景最深点新增，若无独占区用整个前景 |
| 2 | misplaced，初始点明确落在背景 | move，将点移到目标内部，位置选择同新增 |
| 3 | merge，误包含另一实例至少 75% 面积 | negative，在被误包含像素最多的那只宠物的最大误分连通域点负点 |
| 4 | small，最大错误块小于 max(9 像素, 目标面积的 0.5%) | keep，保留原结果，不解码 |
| 5 | under，最大 FN 面积不小于最大 FP | positive，在最大 FN 块加正点 |
| 6 | over，其余 | negative，在最大 FP 块加负点 |

FN 为标注前景中未覆盖部分，FP 为标注背景中被覆盖部分。采用 8 连通域和欧氏距离变换，图像外侧按背景处理。面积及距离并列时先取最上再最左。排除原有点，防止发送冲突提示。阈值是本轮预设的模拟约定，并未用真实用户行为校准。

## 分组与指标

- base 为自动结果。fresh 为一次操作、不带历史。history 与 fresh 采用完全相同的动作、坐标与标签，仅 add_point 时附加历史。按图与实例编号交替执行顺序。move、new、keep 的结果在两组共享。
- summary.csv 分来源、按目标等权报告。all 含漏检补救和未操作，matched 排除漏检，points 只含真正对照过的正负点。SR85、SR90 为达到对应 IoU 的比例，改善或退化按 IoU 严格增减计算。不能仅凭全体均值判断反馈有效性。
- history.csv 仅统计规则选中的正负点。corrected 为 FN 恢复率或 FP 消除率，lost 为原正确前景丢失比例，分母为零时跳过。satisfied 为新增点满足率。延迟为当前进程内交互请求到返回文件路径的耗时，含解码、状态更新与 PNG 写入，不含加载、选点、读回、撤销或前端传输。
- Oracle 是额外离线分析，分别对 fresh、history 从保留原结果、可用的正点、负点、移动点中取最高 IoU，未匹配目标只允许保留空结果或新增。它使用事后真值，不代表一次真实操作的可达均值。不能把两套历史策略混用后再次选优。
- recovery.csv 只评价 MultiPet，以每个漏检实例一次操作为预算。漏检恢复率按各新掩膜和指定目标计算。整图召回率用 eval_multi.match 对原全部预测、原预测加所有新增预测分别做 IoU 0.50/0.75 一对一匹配，不包含其他修正。匹配定义与点驱动的实验分配不同。
- deletion.csv 取前 20 个符合条件的 Oxford 实例，额外构造一个错误负点后删除，以同一无历史交互择优规则生成未污染参考，检查是否逐像素一致。该测试独立于单步实验。

## 输出核对

项目内新实验的 config.json 使用相对于实验目录的数据和权重路径。旧实验的绝对路径在读取时兼容处理，原始配置不会被改写。若数据集位置与原实验不同，可显式指定新的 prepared 目录，其中应包含 roots.json 和对应标签。复核会更新所选目录中的统计表和图例，保留历史结果时请在副本上运行。

```powershell
python -m petcut.evaluation.review_interactive runs/repeat_step1 --data prepared
```

config.json 记录环境、权重哈希、标注清单哈希和规则。details.csv 为逐实例动作和各组得分，trials.csv 为独立操作记录（selected=True 才属于主实验），error_types.csv 按错误类型汇总，matches.csv 为逐图匹配数。masks/ 存放压缩的三组掩膜。复核程序生成 paired.csv、examples.csv 和 examples/ 中的对照图。每类展示提升最大和正提升中位案例，移动类取最大变化和中位变化，failure 取退化最大和中位退化。示例用于排错，不据此估算总体表现。

验证使用真值模拟点击，不能替代真实用户体验测试。GT 只标注可评估区域，忽略带内的外观变化无法从分数体现。

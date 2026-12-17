# 可选边缘精细化

已集成，自动模式见 AUTO.md。以下为手动入口示例。

默认关闭。完整包在同一张图上分别测试（按实际文件修改路径和坐标），启动时可追加 --decoder runs/main/best.pt 加载已有权重。

```powershell
python examples/client_example.py "D:\photos\cat.jpg" 120 150
python examples/client_example.py "D:\photos\cat.jpg" 120 150 --refine
```

常驻 worker 通过每次 click 的 refine 布尔值切换。复用最近一次点击的原始二值掩膜，不叠加滤波。单次命令也支持 python worker.py --image cat.jpg --x 120 --y 150 --refine。输出路径每次唯一，前端可保留两版用于对照，注意清理缓存。该开关在模型输出以后生效，不改变选中哪个目标的策略。

## 算法

1. 按图像短边除以 240 取整，限制半径在 2 至 12 像素。局部窗口同时含前景与背景时才更新该像素。
2. I 为原始 RGB 转成的归一化亮度，p 为二值 Alpha。局部线性系数 a = cov(I,p)/(var(I)+0.0001)，b = mean(p) − a·mean(I)。用相邻窗口均值产生 q = mean(a)·I + mean(b)。
3. 将 q 从区间 [0.12,0.88] 映射并截断到 [0,1]，再做 smoothstep。对原始前景设置 0.28 下限，降低窄小部位被擦掉的风险。阈值为经验初值。分块时每边多读两倍半径，最终只写回中心区域。
4. 只改变 Alpha，不改变 RGB。颜色相近时可能退化为柔化，背景颜色可能残留。缺失较远的尾巴、胡须无法靠此恢复。该结果不是物理意义的真实毛发透明度。

源码在 petcut/edge.py，运行 python -m unittest discover -s tests -v 检查固定区域、分块一致性、开关和输出。真实图像验证使用官方 MobileSAM 预训练权重和 Oxford 的 Persian_1、samoyed_10、Abyssinian_1、Maine_Coon_10、pomeranian_1，在 Linux CPU 上比对原版与关闭后的 RGBA。未实测 Windows 和 GPU。示例图使用 Oxford-IIIT Pet 数据集 samoyed_10，原图版权归原作者。

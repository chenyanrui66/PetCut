# PetCut v1.1 桌面接口

多轮编辑是 protocol 1 的可选扩展。ready 中出现 can_edit=true 时按 [交互编辑接口](INTERACTION.md) 接入，原有单点调用保持兼容。

先用 mock 模式独立开发，下载图片和训练都不需要。收到完整包后以绝对路径启动后端，去掉 --mock 即可使用预训练权重。提交给用户的是前端保存的 RGBA PNG。

## 试运行

使用 Python 3.11 或 3.12。以下命令在解压目录运行，图片路径和点坐标自行替换。模拟模式只画圆形，用于检查坐标映射、进程通信及透明通道。

```powershell
python -m pip install numpy pillow
python examples/client_example.py "D:\photos\cat.jpg" 120 150 --mock
python -m unittest discover -s tests -p test_worker.py
```

## 进程

桌面程序用进程 API 启动一次 Python，参数分开传递，无需命令行字符串拼接。解释器选安装了依赖的环境中的 python.exe，脚本用绝对路径。系统必须有可用的 Python 后端环境。可搭配 C++ Qt QProcess、C# Process、Java ProcessBuilder、Electron child_process.spawn 或 Python subprocess。无需 HTTP、端口、GPU 共享或加载 Python DLL。

```powershell
python -u worker.py --mock
python -u worker.py
python -u worker.py --decoder runs/main/best.pt
```

三者任选其一。加 --out 指定可写缓存目录。默认按进程在用户缓存区创建独立目录，读取 ready.output_dir 获取实际位置。详见 [Windows 路径约定](WINDOWS.md)。--device cpu 强制 CPU，默认优先 CUDA。标准输入、输出均为 UTF-8 JSON Lines，每条消息以换行结尾并 flush。标准错误另行读取作日志，不能合并到标准输出。异步读取，遇到半行等待换行。收到 ready 后再发命令。进程退出或返回 event=error 时提示启动失败。

```json
{"ok":true,"event":"ready","protocol":1,"backend":"mock","device":"cpu","can_refine":true,"output_dir":"D:/cache/session-example"}
```

示例里的 image_id 和文件名为占位，程序使用实际返回值。请求 id 由前端指定并在响应中原样返回。使用 JSON 序列化以正确处理中文、空格和 Windows 反斜杠。

### 1. 打开图片

```json
{"id":1,"op":"load","path":"D:/photos/cat.jpg"}
{"id":1,"ok":true,"image_id":"abc","width":1280,"height":960,"preview":"D:/cache/abc_image.png"}
```

显示 preview，已纠正 EXIF 旋转并转成 RGB。输入建议 JPG/PNG，原图已有的透明通道不参与分割。每次 load 成功后旧 image_id 失效，单进程只缓存当前图像特征。当前版本需要用户点一下。

### 2. 点击宠物

```json
{"id":2,"op":"click","image_id":"abc","x":340,"y":510,"refine":false}
{"id":2,"ok":true,"image_id":"abc","width":1280,"height":960,"mask":"D:/cache/mask.png","rgba":"D:/cache/cutout.png","empty":false,"refined":false}
```

单击原图中的宠物。每次点击独立，不累积前序提示。点击背景仍可能产生分割结果，当前没有猫狗类别校验。mask 是 L 模式灰度 PNG，rgba 是标准非预乘 RGBA PNG。两者与预览同尺寸，未裁边。0 表示透明，255 表示不透明，请按连续 0～255 显示。支持 can_refine=true 时显示“边缘精细化”复选框，默认不勾选。勾选或取消时用同一个 image_id 和上次的 x、y 再发 click，新 id，refine 传 true 或 false。后台复用最近一次点击的原始掩膜。切换无需重新 load。refined 表示本次是否执行滤波。原始输出和精修输出各有独立文件名。empty=true 表示无前景。

在控件内等比缩放时，用实际图像显示矩形 left,top,drawW,drawH 计算。先忽略矩形外点击。缩放、拖动后用当前矩形，鼠标和矩形用同一种屏幕单位。
```text
x = floor((mouseX - left) * width / drawW)
y = floor((mouseY - top)  * height / drawH)
```
坐标从左上角 0 开始，x 向右，y 向下。前端在后台队列串行调用，快速换图时丢弃过期请求结果。建议用户保存时直接复制 rgba 指向的 PNG，别截取棋盘格预览。文件名逐次唯一，前端在图片解码完成或保存后清理自己不用的缓存，退出前清理本次临时目录。不要删除用户原图。

### 3. 错误与退出

```json
{"ok":false,"id":3,"error":"Expected integer pixel coordinates inside the preview"}
{"id":4,"op":"quit"}
{"ok":true,"id":4,"bye":true}
```

请求出错可以继续发送。load 失败保留上一张成功的图片。关闭标准输入也会退出。examples/client_example.py 展示完整收发流程。

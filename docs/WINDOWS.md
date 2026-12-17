# Windows 桌面后端

## 启动

在导出的后端目录中打开 PowerShell。使用安装了匹配版本 PyTorch 和 torchvision 的 Python 环境。后端包不含 Python 解释器、桌面界面或训练数据。仅测试前端时可先安装 NumPy、Pillow 并使用 `--mock`。

```powershell
python -m pip install -r requirements-runtime.txt
python -u auto_worker.py --decoder weights/decoder.pt
```

源码树中将 `weights/decoder.pt` 换成 `runs/multi/best.pt`。省略 `--decoder` 时只加载基础分割模型。可用 `--device cpu` 强制 CPU。手动模式用 `worker.py`。验证后端时也可以运行以下单张命令。

```powershell
python auto_worker.py --image "D:\照片\猫 01.jpg" --decoder weights/decoder.pt --out "$env:TEMP\PetCut Demo"
```

## 前端接入

1. 获取应用安装目录，拼出后端脚本与 Python 解释器的绝对路径。使用进程 API，分开传递 `-u`、脚本路径、`--decoder`、`weights/decoder.pt`。无需改变应用的工作目录。
2. 按 UTF-8 逐行收发 JSON。单独读取 stderr 日志。等到 `event=ready` 后再发请求。检查 `protocol`、`can_auto`、`can_edit`，记录 `output_dir`。启动失败时检查错误消息和进程退出状态。
3. 发送 `load` 时传入图片绝对路径。使用返回的预览图及宽高计算点击坐标。自动模式用 `default_id` 选中宠物，编号 0 有效。无候选时可发 `add_pet`。
4. 将示例中的 `IMAGE_ID` 换成实际返回值，按顺序逐条发送。使用 `state` 获取最新的实例列表与版本。每次修改后使用响应中的新版本号。
5. 复制 `select` 返回的 `rgba` 文件到用户指定的保存位置。退出时发 `quit`，等进程结束并确认文件已保存后，仅清理本次会话专用的缓存目录。

```json
{"id":1,"op":"load","path":"D:/照片/猫 01.jpg"}
{"id":2,"op":"state","image_id":"IMAGE_ID"}
{"id":3,"op":"select","image_id":"IMAGE_ID","pet_id":0,"refine":true}
{"id":4,"op":"quit"}
```

## 路径约定

- `weights/` 和 `runs/` 开头的相对解码器路径从后端目录查找。外部权重建议传绝对路径。其他相对解码器路径先查启动目录，再查后端目录。
- 显式指定的相对图片路径和 `--out` 按进程工作目录解析。指定的输出目录不可写时会报错，不会改写到其他地方。
- 常驻进程默认在 `%LOCALAPPDATA%\PetCut\Cache` 下为每次启动创建独立目录。无法使用时回退到系统临时目录。单张模式优先用后端的 `outputs`，不可写时使用同样的缓存策略。以响应中的绝对文件路径为准。
- 后端不会主动删除结果。若传入了自己的 `--out`，请勿递归清理共享目录。不要将用户原图或正式导出文件放进待清理目录。

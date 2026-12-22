#!/usr/bin/env python3
"""
PetCut Mock Backend - 用于测试的模拟后端
实现 Protocol 1
"""

import copy
import sys
import json
import os
import tempfile
from pathlib import Path
import cv2
import numpy as np


def imread_any(path, flags=cv2.IMREAD_COLOR):
    """cv2.imread that works with non-ASCII paths on Windows."""
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite_any(path, image):
    """cv2.imwrite that works with non-ASCII paths on Windows."""
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        return False
    buf.tofile(path)
    return True


class MockBackend:
    def __init__(self):
        self.current_image = None
        self.current_image_path = None
        self.current_pets = {}
        self.revision = 0
        self.output_dir = tempfile.mkdtemp(prefix="petcut_mock_")
        self.pet_counter = 0
        self.undo_stack = []
        self.redo_stack = []

    def push_history(self):
        """Snapshot current pets before a mutation."""
        self.undo_stack.append(copy.deepcopy(self.current_pets))
        if len(self.undo_stack) > 30:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def send_ready(self):
        """发送 ready 事件"""
        ready_msg = {
            "ok": True,
            "event": "ready",
            "protocol": 1,
            "backend": "mock",
            "device": "cpu",
            "can_refine": True,
            "can_auto": True,
            "can_edit": True,
            "edit_ops": [
                "state", "add_pet", "remove_pet", "add_point",
                "move_point", "remove_point", "brush", "reset_pet",
                "undo", "redo", "select"
            ],
            "output_dir": self.output_dir
        }
        print(json.dumps(ready_msg), flush=True)

    def create_mock_pets(self, width, height):
        """创建模拟宠物（两个圆形）"""
        pets = []

        # 左边的圆（猫）
        pet0 = {
            "pet_id": 0,
            "species": "mock",
            "confidence": None,
            "mask": "",
            "empty": False,
            "point": [width // 4, height // 2],
            "points": [
                {
                    "point_id": 0,
                    "x": width // 4,
                    "y": height // 2,
                    "label": 1,
                    "source": "auto"
                }
            ],
            "unmet_point_ids": [],
            "stroke_count": 0
        }

        # 右边的圆（狗）
        pet1 = {
            "pet_id": 1,
            "species": "mock",
            "confidence": None,
            "mask": "",
            "empty": False,
            "point": [3 * width // 4, height // 2],
            "points": [
                {
                    "point_id": 0,
                    "x": 3 * width // 4,
                    "y": height // 2,
                    "label": 1,
                    "source": "auto"
                }
            ],
            "unmet_point_ids": [],
            "stroke_count": 0
        }

        # 创建掩码
        for pet in [pet0, pet1]:
            mask = np.zeros((height, width), dtype=np.uint8)
            cx, cy = pet["point"]
            cv2.circle(mask, (cx, cy), 80, 255, -1)

            mask_path = os.path.join(self.output_dir, f"mask_{pet['pet_id']}.png")
            imwrite_any(mask_path, mask)
            pet["mask"] = mask_path

            pets.append(pet)
            self.current_pets[pet["pet_id"]] = pet

        return pets

    def load_image(self, path):
        """加载图片"""
        try:
            self.current_image = imread_any(path)
            if self.current_image is None:
                return {"ok": False, "error": f"无法读取图片: {path}"}

            self.current_image_path = path
            height, width = self.current_image.shape[:2]

            # 保存预览图
            preview_path = os.path.join(self.output_dir, "preview.png")
            imwrite_any(preview_path, self.current_image)

            # 创建模拟宠物
            self.current_pets = {}
            self.undo_stack = []
            self.redo_stack = []
            self.pet_counter = 2
            pets = self.create_mock_pets(width, height)
            self.revision = 0

            return {
                "ok": True,
                "image_id": "img_" + os.path.basename(path).replace(".", "_"),
                "width": width,
                "height": height,
                "preview": preview_path,
                "pets": pets,
                "default_id": 0
            }

        except Exception as e:
            return {"ok": False, "error": str(e)}

    def get_state(self, image_id):
        """获取当前状态"""
        return {
            "ok": True,
            "image_id": image_id,
            "revision": self.revision,
            "can_undo": bool(self.undo_stack),
            "can_redo": bool(self.redo_stack),
            "used_history": False,
            "pets": list(self.current_pets.values())
        }

    def select_pet(self, image_id, pet_id, refine=False, revision=0):
        """选择宠物并生成 RGBA"""
        if pet_id not in self.current_pets:
            return {"ok": False, "error": f"宠物 {pet_id} 不存在"}

        pet = self.current_pets[pet_id]
        mask_path = pet["mask"]

        # 读取掩码
        mask = imread_any(mask_path, cv2.IMREAD_GRAYSCALE)

        # 创建 RGBA
        rgba = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2BGRA)
        rgba[:, :, 3] = mask

        # 如果需要精细化，添加边缘模糊
        if refine:
            alpha = rgba[:, :, 3].astype(np.float32) / 255.0
            alpha = cv2.GaussianBlur(alpha, (5, 5), 0)
            rgba[:, :, 3] = (alpha * 255).astype(np.uint8)

        # 保存 RGBA
        rgba_path = os.path.join(self.output_dir, f"rgba_{pet_id}_{int(refine)}.png")
        imwrite_any(rgba_path, rgba)

        return {
            "ok": True,
            "image_id": image_id,
            "pet_id": pet_id,
            "rgba": rgba_path,
            "refined": refine
        }

    def add_point(self, image_id, pet_id, x, y, label, revision=0):
        """添加点"""
        if pet_id not in self.current_pets:
            return {"ok": False, "error": f"宠物 {pet_id} 不存在"}

        self.push_history()
        pet = self.current_pets[pet_id]
        point_id = len(pet["points"])

        pet["points"].append({
            "point_id": point_id,
            "x": x,
            "y": y,
            "label": label,
            "source": "user"
        })

        self.revision += 1

        return {
            "ok": True,
            "image_id": image_id,
            "revision": self.revision,
            "can_undo": bool(self.undo_stack),
            "can_redo": bool(self.redo_stack),
            "used_history": False,
            "point_id": point_id,
            "pets": list(self.current_pets.values())
        }

    def move_point(self, image_id, pet_id, point_id, x, y, revision=0):
        """移动点"""
        if pet_id not in self.current_pets:
            return {"ok": False, "error": f"宠物 {pet_id} 不存在"}

        self.push_history()
        pet = self.current_pets[pet_id]
        for point in pet["points"]:
            if point["point_id"] == point_id:
                point["x"] = x
                point["y"] = y
                point["source"] = "moved"
                break

        self.revision += 1

        return {
            "ok": True,
            "image_id": image_id,
            "revision": self.revision,
            "can_undo": True,
            "can_redo": False,
            "used_history": False,
            "pets": list(self.current_pets.values())
        }

    def remove_point(self, image_id, pet_id, point_id, revision=0):
        """删除点"""
        if pet_id not in self.current_pets:
            return {"ok": False, "error": f"宠物 {pet_id} 不存在"}

        self.push_history()
        pet = self.current_pets[pet_id]
        pet["points"] = [p for p in pet["points"] if p["point_id"] != point_id]

        self.revision += 1

        return {
            "ok": True,
            "image_id": image_id,
            "revision": self.revision,
            "can_undo": True,
            "can_redo": False,
            "used_history": False,
            "pets": list(self.current_pets.values())
        }

    def add_pet(self, image_id, x, y, revision=0):
        """新增宠物"""
        self.push_history()
        pet_id = self.pet_counter
        self.pet_counter += 1

        height, width = self.current_image.shape[:2]

        # 创建掩码
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.circle(mask, (x, y), 60, 255, -1)
        mask_path = os.path.join(self.output_dir, f"mask_{pet_id}.png")
        imwrite_any(mask_path, mask)

        pet = {
            "pet_id": pet_id,
            "species": "mock",
            "confidence": None,
            "mask": mask_path,
            "empty": False,
            "point": [x, y],
            "points": [
                {
                    "point_id": 0,
                    "x": x,
                    "y": y,
                    "label": 1,
                    "source": "user"
                }
            ],
            "unmet_point_ids": [],
            "stroke_count": 0
        }

        self.current_pets[pet_id] = pet
        self.revision += 1

        return {
            "ok": True,
            "image_id": image_id,
            "revision": self.revision,
            "can_undo": True,
            "can_redo": False,
            "used_history": False,
            "pet_id": pet_id,
            "point_id": 0,
            "pets": list(self.current_pets.values())
        }

    def remove_pet(self, image_id, pet_id, revision=0):
        """删除宠物"""
        self.push_history()
        if pet_id in self.current_pets:
            del self.current_pets[pet_id]

        self.revision += 1

        return {
            "ok": True,
            "image_id": image_id,
            "revision": self.revision,
            "can_undo": True,
            "can_redo": False,
            "used_history": False,
            "pets": list(self.current_pets.values())
        }

    def reset_pet(self, image_id, pet_id, revision=0):
        """重置宠物"""
        self.push_history()
        self.revision += 1

        return {
            "ok": True,
            "image_id": image_id,
            "revision": self.revision,
            "can_undo": True,
            "can_redo": False,
            "used_history": False,
            "pets": list(self.current_pets.values())
        }

    def brush(self, image_id, pet_id, label, radius, path, revision=0):
        """画笔修正"""
        if pet_id not in self.current_pets:
            return {"ok": False, "error": f"宠物 {pet_id} 不存在"}

        self.push_history()
        pet = self.current_pets[pet_id]
        mask_path = pet["mask"]
        mask = imread_any(mask_path, cv2.IMREAD_GRAYSCALE)

        # 在掩码上绘制笔画
        for i in range(len(path) - 1):
            p1 = tuple(path[i])
            p2 = tuple(path[i + 1])
            color = 255 if label == 1 else 0
            cv2.line(mask, p1, p2, color, radius * 2)

        imwrite_any(mask_path, mask)
        pet["stroke_count"] += 1

        self.revision += 1

        return {
            "ok": True,
            "image_id": image_id,
            "revision": self.revision,
            "can_undo": True,
            "can_redo": False,
            "used_history": False,
            "pets": list(self.current_pets.values())
        }

    def undo(self, image_id, revision=0):
        """撤销"""
        if not self.undo_stack:
            return self.get_state(image_id)
        self.redo_stack.append(copy.deepcopy(self.current_pets))
        self.current_pets = self.undo_stack.pop()
        self.revision += 1
        return self.get_state(image_id)

    def redo(self, image_id, revision=0):
        """重做"""
        if not self.redo_stack:
            return self.get_state(image_id)
        self.undo_stack.append(copy.deepcopy(self.current_pets))
        self.current_pets = self.redo_stack.pop()
        self.revision += 1
        return self.get_state(image_id)

    def handle_request(self, request):
        """处理请求"""
        request_id = request.get("id")
        op = request.get("op")
        image_id = request.get("image_id")

        # Stale revision guard for mutating operations
        if op in ("add_point", "move_point", "remove_point", "add_pet",
                  "remove_pet", "reset_pet", "brush", "undo", "redo"):
            rev = request.get("revision")
            if rev is not None and int(rev) != self.revision:
                print(json.dumps({
                    "ok": False, "id": request_id,
                    "error": "Stale revision, refresh state"
                }), flush=True)
                return True

        try:
            if op == "load":
                result = self.load_image(request["path"])
                result["id"] = request_id

            elif op == "state":
                result = self.get_state(image_id)
                result["id"] = request_id

            elif op == "select":
                result = self.select_pet(
                    image_id,
                    request["pet_id"],
                    request.get("refine", False),
                    request.get("revision", 0)
                )
                result["id"] = request_id

            elif op == "add_point":
                result = self.add_point(
                    image_id,
                    request["pet_id"],
                    request["x"],
                    request["y"],
                    request["label"],
                    request.get("revision", 0)
                )
                result["id"] = request_id

            elif op == "move_point":
                result = self.move_point(
                    image_id,
                    request["pet_id"],
                    request["point_id"],
                    request["x"],
                    request["y"],
                    request.get("revision", 0)
                )
                result["id"] = request_id

            elif op == "remove_point":
                result = self.remove_point(
                    image_id,
                    request["pet_id"],
                    request["point_id"],
                    request.get("revision", 0)
                )
                result["id"] = request_id

            elif op == "add_pet":
                result = self.add_pet(
                    image_id,
                    request["x"],
                    request["y"],
                    request.get("revision", 0)
                )
                result["id"] = request_id

            elif op == "remove_pet":
                result = self.remove_pet(
                    image_id,
                    request["pet_id"],
                    request.get("revision", 0)
                )
                result["id"] = request_id

            elif op == "reset_pet":
                result = self.reset_pet(
                    image_id,
                    request["pet_id"],
                    request.get("revision", 0)
                )
                result["id"] = request_id

            elif op == "brush":
                result = self.brush(
                    image_id,
                    request["pet_id"],
                    request["label"],
                    request["radius"],
                    request["path"],
                    request.get("revision", 0)
                )
                result["id"] = request_id

            elif op == "undo":
                result = self.undo(image_id, request.get("revision", 0))
                result["id"] = request_id

            elif op == "redo":
                result = self.redo(image_id, request.get("revision", 0))
                result["id"] = request_id

            elif op == "quit":
                result = {"ok": True, "bye": True, "id": request_id}
                print(json.dumps(result), flush=True)
                return False

            else:
                result = {
                    "ok": False,
                    "id": request_id,
                    "error": f"未知操作: {op}"
                }

            print(json.dumps(result), flush=True)
            return True

        except Exception as e:
            error_result = {
                "ok": False,
                "id": request_id,
                "error": str(e)
            }
            print(json.dumps(error_result), flush=True)
            return True


def main():
    backend = MockBackend()
    backend.send_ready()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            request = json.loads(line)
            should_continue = backend.handle_request(request)
            if not should_continue:
                break
        except json.JSONDecodeError as e:
            error_msg = {
                "ok": False,
                "error": f"JSON 解析错误: {str(e)}"
            }
            print(json.dumps(error_msg), flush=True)


if __name__ == "__main__":
    main()

"""Pet boxes and low-res masks are private to this locator. SAM sees one (x,y)."""

from petcut.paths import WEIGHTS
import torch
import numpy as np
from PIL import Image
from torchvision.ops import nms, box_convert


def deepest(mask):
    """Largest inscribed axis-aligned square on the coarse grid."""
    ys, xs = mask.nonzero()
    if not len(ys):
        return None
    y0, x0 = ys.min(), xs.min()
    cur = mask[y0 : ys.max() + 1, x0 : xs.max() + 1]
    r = 0
    while min(cur.shape) >= 3:
        a = cur[1:-1] & cur[:-2] & cur[2:]
        smaller = a[:, 1:-1] & a[:, 2:] & a[:, :-2]
        if not smaller.any():
            break
        cur = smaller
        r += 1
    y, x = cur.nonzero()
    x = x + x0 + r
    y = y + y0 + r
    idx = np.argmin((x - xs.mean()) ** 2 + (y - ys.mean()) ** 2)
    return int(x[idx]), int(y[idx]), r


def select(masks):
    if not len(masks):
        return []
    counts = np.sum(masks, axis=0, dtype=np.int16)
    return [deepest(m & (counts == 1)) for m in masks]


class Locator:
    def __init__(self):
        # Let Python handle Windows paths containing non-ASCII characters.
        with WEIGHTS.open("rb") as stream:
            self.net = torch.jit.load(stream, map_location="cpu").float().eval()

    @torch.inference_mode()
    def locate(self, rgb, conf=0.25, debug=False, with_masks=False):
        h, w = rgb.shape[:2]
        s = 512 / max(h, w)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        ox, oy = (512 - nw) // 2, (512 - nh) // 2
        canvas = Image.new("RGB", (512, 512), (114, 114, 114))
        canvas.paste(
            Image.fromarray(rgb).resize((nw, nh), Image.Resampling.BILINEAR), (ox, oy)
        )
        inp = (
            torch.from_numpy(np.array(canvas))
            .permute(2, 0, 1)[None]
            .contiguous()
            .float()
            / 255
        )
        det, proto = self.net(inp)
        pred = det[0].T
        scores, classes = pred[:, 4:84].max(1)
        idx = torch.where(((classes == 15) | (classes == 16)) & (scores >= conf))[0]
        if not len(idx):
            return []
        boxes = box_convert(pred[idx, :4], "cxcywh", "xyxy")
        keep = nms(boxes, scores[idx], 0.65)[:24]
        idx = idx[keep]
        boxes = boxes[keep]
        logits = (pred[idx, 84:] @ proto[0].flatten(1)).reshape(-1, 128, 128)
        z = torch.nn.functional.interpolate(
            logits[:, None], size=(256, 256), mode="bilinear", align_corners=False
        )[:, 0]
        y, x = torch.meshgrid(
            torch.arange(1, 512, 2), torch.arange(1, 512, 2), indexing="ij"
        )
        x1, y1, x2, y2 = boxes[:, :, None, None].unbind(1)
        masks = (
            (z > 0)
            & (x >= x1)
            & (x < x2)
            & (y >= y1)
            & (y < y2)
            & (x >= ox)
            & (x < ox + nw)
            & (y >= oy)
            & (y < oy + nh)
        ).numpy()
        out = []
        for i, point in enumerate(select(masks)):
            if point is None:
                continue
            u, v, r = point
            core = deepest(masks[i])
            # Reject a tiny leftover sliver rather than move the prompt onto a contour.
            if r < 2 or 3 * r < core[2]:
                continue
            px = min(w - 1, int((2 * u + 1 - ox) * w / nw))
            py = min(h - 1, int((2 * v + 1 - oy) * h / nh))
            if any(t["point"] == [px, py] for t in out):
                continue
            box = boxes[i].numpy().copy()
            box[::2] = np.clip((box[::2] - ox) * w / nw, 0, w)
            box[1::2] = np.clip((box[1::2] - oy) * h / nh, 0, h)
            rec = dict(
                point=[px, py],
                species="cat" if int(classes[idx[i]]) == 15 else "dog",
                confidence=round(float(scores[idx[i]]), 4),
                box=box.tolist(),
                margin_cells=r,
                locator_area=int(masks[i].sum()),
            )
            if with_masks:
                # Map original pixel centres to the unpadded YOLO mask grid.
                xs = ((ox + (np.arange(w) + .5) * nw / w) / 2).astype(int)
                ys = ((oy + (np.arange(h) + .5) * nh / h) / 2).astype(int)
                rec["coarse"] = masks[i][np.ix_(ys, xs)]
            if debug:
                p = core
                rec["naive"] = [
                    min(w - 1, int((2 * p[0] + 1 - ox) * w / nw)),
                    min(h - 1, int((2 * p[1] + 1 - oy) * h / nh)),
                ]
            out.append(rec)
        return out

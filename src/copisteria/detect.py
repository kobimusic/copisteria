"""The v7 detector, loaded once, run over many pages (the training tokenizer and the reader both use it).

Output is one record per detection: cls, conf, xyxy, bbox, and for notes and rests their attributes (attrs,
attr_p, attr_dist), the format the reader caches as ``<stem>.dets_v7_<imgsz>.json`` beside a page. A page is scaled
so that its staff space lands at TARGET_SP (10.6 px) at the model's input.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .paths import detector, require

TARGET_SP = 10.6
IMGSZ_MIN, IMGSZ_MAX = 640, 4096
BESIDE = {"note": "event", "rest": "event", "mRest": "event", "accid": "accid"}   # what beside_peaks looks for: family -> what it competes with
BESIDE_P = 0.5          # the class probability such a symbol needs
BESIDE_SCORE = 0.05     # and its objectness x class probability, except beside a measure's peak
BESIDE_SURE = (0.8, 0.85)   # and, except beside a measure's peak, one of the two: this objectness or this class probability
BESIDE_SIZE = (0.6, 1.6)    # and its size, over the median of its class on the page
MEASURE_LOW = 0.5       # a measure box lower than this, over the median of the page's, is no measure
SPACE_AGREE = 0.25      # the ink's staff space stands while the measure boxes' is within a quarter of it


def imgsz_for(staff_space: float, long_side: int, target: float = TARGET_SP) -> int:
    if staff_space <= 0:
        return 2048
    return int(min(IMGSZ_MAX, max(IMGSZ_MIN, round(long_side * target / staff_space / 32) * 32)))


def measure_space(dets: list[dict]) -> float:
    """The staff space the confident measure boxes give (a measure box is four staff spaces tall), 0 without any."""
    hs = sorted(d["xyxy"][3] - d["xyxy"][1] for d in dets if d["cls"] == "measure" and d["conf"] >= 0.5)
    return hs[len(hs) // 2] / 4 if hs else 0.0


def staff_space(ink: float, boxes: float) -> float:
    """The staff space a page is read at: the ink staff finder's, unless it found none or the measure boxes of a
    first read (``boxes``, measure_space) put it more than SPACE_AGREE away. On a scan the finder can lock onto half
    or twice the spacing, and the detector read at that size misses most of the page."""
    if ink <= 0 or (boxes > 0 and abs(ink / boxes - 1) > SPACE_AGREE):
        return boxes
    return ink


def _iou(a, b) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def _too_low(heights, sure):
    """Which boxes are too low for a measure: a note in the middle of its bar can take the measure's name, for that
    is where measures have their centre. ``sure``: the boxes that surely are measures."""
    return heights < MEASURE_LOW * heights[sure].median() if sure.any() else sure


def _resized(d: dict, size: list[float]) -> dict:
    """The same symbol with a box of the usual ``size`` around its centre."""
    (x, y, w, h), (w2, h2) = d["bbox"], size
    x, y = x + (w - w2) / 2, y + (h - h2) / 2
    return {**d, "bbox": [x, y, w2, h2], "xyxy": [round(v, 1) for v in (x, y, x + w2, y + h2)]}


def _held_to_page(found: list[dict], obj: list[float], pc: list[float], beside: list[bool], dets: list[dict],
                  blended: list[bool] | None = None) -> list[dict]:
    """Which symbols found beside a peak the page bears out (Detector.beside_peaks). ``obj``, ``pc``: their
    objectness and class probability; ``beside``: whether the peak is a measure's; ``dets``: the usual detections;
    ``blended``: whether the box is a mean of the symbol's and its measure's, so that only its centre counts."""
    sizes: dict = {}
    for d in dets:
        if d["conf"] >= 0.5:
            sizes.setdefault(d["cls"], []).append(d["bbox"][2:])
            if d["cls"].startswith("accid_"):
                sizes.setdefault("accid", []).append(d["bbox"][2:])
    median = {k: [float(q) for q in np.median(np.array(v), axis=0)] for k, v in sizes.items()}
    held = [(BESIDE[f], d["xyxy"]) for d in dets if (f := d["cls"].partition("_")[0]) in BESIDE and d["conf"] > 0.05]
    out: list[dict] = []
    for i in sorted(range(len(found)), key=lambda i: -obj[i] * pc[i]):
        d = found[i]
        fam = d["cls"].partition("_")[0]
        size = median.get(d["cls"]) or median.get(fam)
        if fam not in BESIDE or not size:
            continue
        if blended and blended[i]:
            d = _resized(d, size)
        sure = obj[i] >= BESIDE_SURE[0] or pc[i] >= BESIDE_SURE[1]
        if not beside[i] and not (sure and obj[i] * pc[i] >= BESIDE_SCORE):
            continue
        if not all(BESIDE_SIZE[0] <= a / b <= BESIDE_SIZE[1] for a, b in zip(d["bbox"][2:], size)):
            continue
        if any(kind == BESIDE[fam] and _iou(d["xyxy"], b) > 0.3 for kind, b in held):
            continue
        held.append((BESIDE[fam], d["xyxy"]))
        out.append(d)
    return out


class Detector:
    def __init__(self, weights: str | Path | None = None, device: str | None = None):
        """``weights``: a detector checkpoint; by default the one COPISTERIA_DETECTOR names (paths.detector)."""
        import torch
        weights = require(weights or detector()[0])

        from .detector.small import models as M
        from .detector.small.data import ATTR_OFFSETS, ATTR_SIZES
        from .detector.small.export import ATTR_VOCAB, ATTRS
        self.torch, self.M = torch, M
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(weights, map_location=self.device, weights_only=False)
        self.classes = ck["classes"]
        self.model = M.build(ck["arch"], self.classes).to(self.device).eval()
        self.model.load_state_dict(ck["ema"])
        self.attr_cls = [c.partition("_")[0] in M.ATTR_CLASS_PREFIXES for c in self.classes]
        self.slices = {a: (ATTR_OFFSETS[a], ATTR_SIZES[a]) for a in ATTRS}
        self.vocab = ATTR_VOCAB

    @staticmethod
    def prepare(img, imgsz: int):
        """PIL image -> (float array at the model's scale, scale factor). CPU work, safe in a loader process."""
        from PIL import Image
        im = img.convert("L")
        s = imgsz / max(im.width, im.height)
        w2, h2 = max(32, round(im.width * s)), max(32, round(im.height * s))
        return np.asarray(im.resize((w2, h2), Image.LANCZOS), dtype=np.float32) / 255.0, s

    def run_array(self, arr: np.ndarray, s: float, conf: float = 0.05, cand_conf: float | None = None):
        """Detections at ``conf``. With ``cand_conf`` also the detector's sub-threshold candidates (decoded
        separately at that threshold, so the detections at ``conf`` are exactly the usual ones) and the image
        features: returns (dets, cands, feats), feats = float16 [len(dets) + len(cands), FEAT_DIM], the FPN map
        at each box's centre."""
        torch = self.torch
        h2, w2 = arr.shape
        H, W = math.ceil(h2 / 32) * 32, math.ceil(w2 / 32) * 32
        x = torch.ones(1, 1, H, W, device=self.device)
        x[0, 0, :h2, :w2] = torch.from_numpy(arr).to(self.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
            o = self.model(x)
        dets = self._records(self.M.decode(self.model, o, thresh=conf)[0], s)
        dets += self.beside_peaks(o, dets, s, conf)
        if cand_conf is None:
            return dets
        cands = [r for r in self._records(self.M.decode(self.model, o, thresh=cand_conf)[0], s) if r["conf"] < conf]
        boxes = [[v * s for v in r["xyxy"]] for r in dets + cands]
        return dets, cands, self.features(o["f"], boxes, H, W)

    def beside_peaks(self, o, dets: list[dict], s: float, conf: float) -> list[dict]:
        """The notes, rests and accidentals whose centre lies next to a stronger peak. The proposal stage keeps one peak per 3x3
        cells whatever the class, so a sign beside a measure box's centre (the middle line, mid-bar) is never
        proposed (#15). Here the 8 cells around each peak go through the second stage too. What they add needs one
        stage that is really sure (a slash, a smudge or a finger number leaves both in doubt), the size its class has
        on this page (an accidental: its class, else its family), and nothing of its kind already read there. The
        usual detections are left exactly as they are."""
        from .detector.small.arch2 import PeakRelational, _peaks
        torch, m = self.torch, self.model
        if not isinstance(m, PeakRelational) or not dets:
            return []
        obj = torch.sigmoid(o["obj"].float())[0]
        W = obj.shape[2]
        score, peak = _peaks(obj, m.k_infer, conf * 0.5)
        if not len(peak):
            return []

        def second_stage(cells):
            cy, cx = cells // W, cells % W
            cls, ref, attr, reg = m._run(o, cy[None], cx[None], torch.zeros_like(cells, dtype=torch.bool)[None])
            p = torch.softmax(cls[0].float(), -1)[:, :m.n_cls]
            pc, c = p.max(-1)
            r = reg[0].float() + ref[0].float()[:, [2, 3, 0, 1]]
            w, h = torch.exp(r[:, 0]) * m.stride, torch.exp(r[:, 1]) * m.stride
            x, y = (cx.float() + r[:, 2]) * m.stride, (cy.float() + r[:, 3]) * m.stride
            return torch.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], 1), pc, c, attr[0].float(), p

        with torch.no_grad():
            first = second_stage(peak)
            _, pc, c, _, p = first
            measures = torch.tensor([k == "measure" for k in self.classes], device=peak.device)
            low = measures[c] & _too_low(first[0][:, 3] - first[0][:, 1], measures[c] & (score * pc >= 0.5))
            # what lies under a measure of the size of a note: the likeliest class but for the measure
            under, second = (p.masked_fill(measures, 0.0) / (1 - (p * measures).sum(-1, keepdim=True)).clamp(min=1e-6)).max(-1)
            hidden = (first[0], torch.where(low, under, 0.0), second, first[3])
            measure = measures[c] & (score * pc > 0.3)
            flat = obj.reshape(-1)
            by_measure = torch.zeros_like(flat, dtype=torch.bool)
            near = torch.zeros_like(flat, dtype=torch.bool)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    y, x = peak // W + dy, peak % W + dx
                    ok = (y >= 0) & (y < obj.shape[1]) & (x >= 0) & (x < W)
                    near[(y * W + x)[ok & (measure | (score >= 0.1))]] = True
                    by_measure[(y * W + x)[ok & measure]] = True
            near[peak] = False
            cells = (near & (flat > 0.02)).nonzero()[:, 0]
            beside = (v[len(peak):] for v in second_stage(torch.cat([peak, cells]))[:4])
            boxes, pc, c, attr = (torch.cat(v) for v in zip(hidden, beside))
            cells = torch.cat([peak, cells])
            keep = pc >= BESIDE_P
            blended = torch.cat([low, torch.zeros(len(cells) - len(low), dtype=torch.bool, device=low.device)])
            boxes, pc, c, attr, cells, blended = (v[keep] for v in (boxes, pc, c, attr, cells, blended))
        found = self._records({"boxes": boxes, "scores": pc, "cls": c, "attrs": attr}, s)
        return _held_to_page(found, flat[cells].tolist(), pc.tolist(), by_measure[cells].tolist(), dets,
                             blended.tolist())

    def features(self, f, boxes, H: int, W: int) -> np.ndarray:
        """The FPN map bilinearly sampled at each box's centre (model-input pixels) -> float16 [n, C]."""
        torch = self.torch
        if not boxes:
            return np.zeros((0, f.shape[1]), np.float16)
        b = torch.tensor(boxes, dtype=torch.float32, device=f.device)
        cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
        grid = torch.stack([cx / W * 2 - 1, cy / H * 2 - 1], -1)[None, None]           # 1, 1, n, 2
        v = torch.nn.functional.grid_sample(f.float(), grid, mode="bilinear", align_corners=False)
        return v[0, :, 0].T.cpu().numpy().astype(np.float16)

    def _records(self, d, s: float) -> list[dict]:
        logits = d["attrs"].float().cpu().numpy()
        dets = []
        for i, (b, sc, c) in enumerate(zip(d["boxes"].cpu().tolist(), d["scores"].cpu().tolist(),
                                           d["cls"].cpu().tolist())):
            b = [v / s for v in b]
            rec = {"cls": self.classes[c], "conf": round(sc, 3), "xyxy": [round(v, 1) for v in b],
                   "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]}
            if self.attr_cls[c]:
                attrs, attr_p, attr_dist = {}, {}, {}
                for a, (off, n) in self.slices.items():
                    lg = logits[i, off:off + n]
                    e = np.exp(lg - lg.max()); p = e / e.sum()
                    k = int(np.argmax(p)); voc = self.vocab[a]
                    attrs[a] = voc[k]; attr_p[a] = round(float(p[k]), 4)
                    if len(voc) <= 12:
                        attr_dist[a] = {voc[j]: round(float(p[j]), 4) for j in range(len(voc)) if p[j] >= 0.005}
                rec["attrs"], rec["attr_p"], rec["attr_dist"] = attrs, attr_p, attr_dist
            dets.append(rec)
        return dets

    def run(self, img_path: str | Path, staff_space: float, conf: float = 0.05) -> list[dict]:
        from PIL import Image
        im = Image.open(img_path)
        arr, s = self.prepare(im, imgsz_for(staff_space, max(im.width, im.height)))
        return self.run_array(arr, s, conf)

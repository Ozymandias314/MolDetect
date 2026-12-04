"""
OCR engines for MolDetect's label text and the label fallback (rxnscribe.label_fallback).

LABEL_OCR_ENGINE selects the reader that MolDetect.get_ocr_model() builds:
    easyocr   (default) easyocr.Reader(["en"]): CRAFT detector + CRNN recognizer on torch.
    rapidocr  RapidOCRReader: PaddleOCR PP-OCR models on onnxruntime, behind the part of easyocr.Reader's interface that MolDetect
              and label_fallback use. About 4-5x less OCR time on CPU (notebooks/Coref/run_8). label_fallback switches to its
              RapidOCR rule profile for it (see label_fallback.ocr_engine_of).
RAPIDOCR_PRESET     det + rec models, see PRESETS (default v4m: the best label F1 in notebooks/Coref/run_8).
RAPIDOCR_MODEL_DIR  folder with the model files (RapidOCR's Global.model_root_dir); empty = the package's own models/ folder, where
                    RapidOCR downloads missing models on first use. Production images should ship the files and set this.
RAPIDOCR_THREADS    onnxruntime intra-op threads per call (default: onnxruntime's choice, all cores).

Licence: RapidOCR and every model of its registry are Apache-2.0 (RapidOCR/python/MODEL_LICENSES.md). The fonts of its registry are
not: they are only downloaded by RapidOCR's visualisation (.vis()), which is never called here.
"""
import os

import numpy as np

EASYOCR, RAPIDOCR = 'easyocr', 'rapidocr'
ENGINES = (EASYOCR, RAPIDOCR)

PRESETS = {
    "v4m": dict(det=("PP-OCRv4", "mobile"), rec=("PP-OCRv4", "mobile"), rec_lang="en"),
    "v5m": dict(det=("PP-OCRv5", "mobile"), rec=("PP-OCRv5", "mobile"), rec_lang="en"),
    "v6t": dict(det=("PP-OCRv6", "tiny"), rec=("PP-OCRv6", "tiny"), rec_lang="en"),
    "v6s": dict(det=("PP-OCRv6", "small"), rec=("PP-OCRv6", "small"), rec_lang="en"),
    # more models of RapidOCR's registry, tried for the reaction conditions (notebooks/Coref/run_9)
    "v6m": dict(det=("PP-OCRv6", "medium"), rec=("PP-OCRv6", "medium"), rec_lang="en"),
    "v6ms": dict(det=("PP-OCRv6", "medium"), rec=("PP-OCRv6", "small"), rec_lang="en"),
    "v6sm": dict(det=("PP-OCRv6", "small"), rec=("PP-OCRv6", "medium"), rec_lang="en"),
    "v6st": dict(det=("PP-OCRv6", "small"), rec=("PP-OCRv6", "tiny"), rec_lang="en"),
    "v6ts": dict(det=("PP-OCRv6", "tiny"), rec=("PP-OCRv6", "small"), rec_lang="en"),
    "v5s": dict(det=("PP-OCRv5", "server"), rec=("PP-OCRv5", "server"), rec_lang="ch"),
    "v5m_latin": dict(det=("PP-OCRv5", "mobile"), rec=("PP-OCRv5", "mobile"), rec_lang="latin"),
    "v4s": dict(det=("PP-OCRv4", "server"), rec=("PP-OCRv4", "server"), rec_lang="ch"),
    "v6s_v5": dict(det=("PP-OCRv5", "mobile"), rec=("PP-OCRv6", "small"), rec_lang="en"),
    "v5_v6s": dict(det=("PP-OCRv6", "small"), rec=("PP-OCRv5", "mobile"), rec_lang="en"),
}
DEFAULT_PRESET = "v4m"


def label_ocr_engine():
    """The engine named by LABEL_OCR_ENGINE (default easyocr)."""
    engine = os.getenv("LABEL_OCR_ENGINE", EASYOCR).strip().lower() or EASYOCR
    if engine not in ENGINES:
        raise ValueError(f"LABEL_OCR_ENGINE={engine!r}: expected one of {', '.join(ENGINES)}")
    return engine


def make_ocr_reader(engine=None, device='cpu'):
    """The reader of `engine` (default: LABEL_OCR_ENGINE). device: torch device of the model; EasyOCR uses the GPU only on cuda,
    RapidOCR always runs on the CPU (onnxruntime)."""
    engine = engine or label_ocr_engine()
    if engine == RAPIDOCR:
        threads = os.getenv("RAPIDOCR_THREADS", "").strip()
        return RapidOCRReader(os.getenv("RAPIDOCR_PRESET", DEFAULT_PRESET).strip() or DEFAULT_PRESET,
                              threads=int(threads) if threads else -1, model_dir=os.getenv("RAPIDOCR_MODEL_DIR", "").strip() or None)
    import easyocr
    return easyocr.Reader(["en"], gpu=str(device).startswith("cuda"))   # CPU-only machines: no CUDA warning, no GPU attempt


def _parse_value(v):
    """'960' -> 960, '1.5' -> 1.5, 'true' -> True, anything else stays as it is."""
    if not isinstance(v, str):
        return v
    low = v.strip().lower()
    if low in ("true", "false"):
        return low == "true"
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


class RapidOCRReader:
    """
    RapidOCR with EasyOCR's call signatures:
        readtext(arr, detail=1, paragraph=False, canvas_size=None, allowlist=None) -> [(poly 4x[x, y], text, conf), ...]
        readtext(arr, detail=0)                                                   -> [text, ...]
        recognize(arr, horizontal_list=[[x1, x2, y1, y2]], free_list=[], allowlist=None) -> [(poly, text, conf), ...]
    arr: RGB (or grey) uint8, as for EasyOCR (RapidOCR itself works on BGR: converted here). All results are returned, the caller
    filters by confidence (Global.text_score = 0), like EasyOCR's readtext.

    pad: white pixels around every readtext() input. PP-OCR's detector (DBNet) breaks a TIGHT crop into pieces ("(IA)" -> "A", "→").
    labelbox_rec: readtext(detail=0) - used only for the text of MolDetect's label boxes (rxnscribe/data.py) - runs the recognizer
        alone on the whole crop: the box already IS the label. Without it PP-OCR misreads most label boxes (run_8: F1 0.08 vs 0.68).
    labelbox_min_conf: that read returns nothing below this score. The recognizer always outputs a text, also for an empty box
        ('.', '7' at 0.15-0.45), where EasyOCR returns nothing; the label fallback then re-reads the box or drops it.
    allowlist: EasyOCR restricts the recognizer's alphabet; PP-OCR cannot, so characters outside the allowlist are removed from the text.
    """
    ocr_engine = RAPIDOCR

    def __init__(self, preset=DEFAULT_PRESET, threads=-1, use_cls=False, extra_params=None, pad=32, labelbox_rec=True, model_dir=None,
                 labelbox_min_conf=0.5):
        from rapidocr import ModelType, OCRVersion, RapidOCR
        from rapidocr.ch_ppocr_rec import TextRecInput

        if preset not in PRESETS:
            raise ValueError(f"unknown RapidOCR preset {preset!r}: {', '.join(PRESETS)}")
        p = PRESETS[preset]
        params = {
            "Det.ocr_version": OCRVersion(p["det"][0]), "Det.model_type": ModelType(p["det"][1]),
            "Rec.ocr_version": OCRVersion(p["rec"][0]), "Rec.model_type": ModelType(p["rec"][1]),
            "Rec.lang_type": p["rec_lang"],
            "Global.use_cls": bool(use_cls), "Global.text_score": 0.0, "Global.log_level": "error",
            "EngineConfig.onnxruntime.intra_op_num_threads": int(threads),
        }
        if model_dir:
            params["Global.model_root_dir"] = str(model_dir)
        for k, v in (extra_params or {}).items():           # e.g. {"Det.limit_side_len": "960", "Det.box_thresh": "0.4"}
            params[k] = _parse_value(v)
        self.preset, self.params, self.pad, self.labelbox_rec = preset, params, int(pad), bool(labelbox_rec)
        self.labelbox_min_conf = float(labelbox_min_conf)
        self._engine = RapidOCR(params=params)
        self._rec = self._engine._load_rec_model()
        self._engine._load_det_model()
        self._TextRecInput = TextRecInput

    def __repr__(self):
        return f"RapidOCRReader({self.preset}, pad={self.pad}, labelbox_rec={self.labelbox_rec})"

    @staticmethod
    def _bgr(arr):
        arr = np.asarray(arr)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        elif arr.shape[2] == 4:
            arr = arr[:, :, :3]
        return np.ascontiguousarray(arr[:, :, ::-1])

    @staticmethod
    def _allow(text, allowlist):
        return text if not allowlist else ''.join(c for c in text if c in allowlist or c.isspace())

    def readtext(self, arr, detail=1, paragraph=False, canvas_size=None, allowlist=None, **_ignored):
        """canvas_size (EasyOCR's cap of the detector input) has no direct equivalent here (Det.limit_side_len is the closest)."""
        arr = np.asarray(arr)
        if arr.size == 0 or min(arr.shape[:2]) < 2:
            return []
        if detail == 0 and self.labelbox_rec:
            res = self.recognize(arr, [[0, arr.shape[1], 0, arr.shape[0]]], allowlist=allowlist)
            return [t for _, t, c in res if c >= self.labelbox_min_conf]
        bgr, p = self._bgr(arr), self.pad
        if p:
            bgr = np.pad(bgr, ((p, p), (p, p), (0, 0)), constant_values=255)
        out = self._engine(bgr)
        boxes, txts, scores = getattr(out, "boxes", None), getattr(out, "txts", None), getattr(out, "scores", None)
        if boxes is None or not txts:
            return []
        res = [([[float(x) - p, float(y) - p] for x, y in box], self._allow(str(t), allowlist), float(s))
               for box, t, s in zip(boxes, txts, scores)]
        return [t for _, t, _ in res] if detail == 0 else res

    def recognize(self, arr, horizontal_list=None, free_list=None, detail=1, allowlist=None, **_ignored):
        """The recognizer only, on the given boxes [x_min, x_max, y_min, y_max] (all boxes of the call in one batch)."""
        arr = np.asarray(arr)
        h, w = arr.shape[:2]
        boxes = [[int(max(b[0], 0)), int(min(b[1], w)), int(max(b[2], 0)), int(min(b[3], h))] for b in (horizontal_list or [])]
        boxes = [b for b in boxes if b[1] - b[0] >= 2 and b[3] - b[2] >= 2]
        if not boxes:
            return []
        bgr = self._bgr(arr)
        out = self._rec(self._TextRecInput(img=[bgr[y1:y2, x1:x2] for x1, x2, y1, y2 in boxes]))
        res = [([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], self._allow(str(t), allowlist), float(s))
               for (x1, x2, y1, y2), t, s in zip(boxes, out.txts or (), out.scores or ())]
        return [t for _, t, _ in res] if detail == 0 else res

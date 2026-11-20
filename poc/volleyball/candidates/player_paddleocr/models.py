"""Local model setup and inference adapters."""

import hashlib
import os
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / ".models"
ZOO_REV = "48b10fa505aeb51fbd127fc60a5c660040e823b7"
YOLO_SHA = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
YOLO_URL = (
    f"https://media.githubusercontent.com/media/opencv/opencv_zoo/{ZOO_REV}/"
    "models/object_detection_yolox/object_detection_yolox_2022nov.onnx"
)
OCR_MODELS = {
    "PP-OCRv5_mobile_det": "0d63e78e2b680928f6b1747d76a08db6e645efb7",
    "en_PP-OCRv5_mobile_rec": "267c36e24c331595590fe7bd72bde2436fd286f2",
}


def fetch(url, path):
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".part")
        try:
            urlretrieve(url, temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def prepare_models():
    detector = MODEL_DIR / "yolox_s.onnx"
    fetch(YOLO_URL, detector)
    with detector.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != YOLO_SHA:
            raise ValueError(f"YOLOX checksum mismatch; remove and refetch {detector}")
    for model, revision in OCR_MODELS.items():
        for filename in ("inference.json", "inference.pdiparams", "inference.yml"):
            fetch(
                f"https://huggingface.co/PaddlePaddle/{model}/resolve/{revision}/{filename}",
                MODEL_DIR / model / filename,
            )


class PersonDetector:
    def __init__(self):
        self.net = cv2.dnn.readNetFromONNX(str(MODEL_DIR / "yolox_s.onnx"))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.grid = np.concatenate([
            np.stack(np.meshgrid(np.arange(640 // s), np.arange(640 // s)), axis=-1)
            .reshape(-1, 2) for s in (8, 16, 32)
        ])
        self.stride = np.repeat([8, 16, 32], [(640 // s) ** 2 for s in (8, 16, 32)])[:, None]

    def predict(self, image):
        height, width = image.shape[:2]
        scale = 640 / max(height, width)
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        canvas = np.full((640, 640, 3), 114, np.uint8)
        canvas[:h, :w] = cv2.resize(image, (w, h))
        self.net.setInput(cv2.dnn.blobFromImage(canvas))
        rows = self.net.forward()[0]
        scores = rows[:, 4] * rows[:, 5]
        keep = (scores > 0.35) & (rows[:, 5:].argmax(axis=1) == 0)
        rows, scores, strides = rows[keep], scores[keep], self.stride[keep]
        centers = (rows[:, :2] + self.grid[keep]) * strides
        sizes = np.exp(rows[:, 2:4]) * strides
        boxes = np.column_stack((centers - sizes / 2, sizes))
        for idx in cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), 0.35, 0.50):
            x, y, bw, bh = boxes[idx]
            lo = max(0, round(x * width / w)), max(0, round(y * height / h))
            hi = min(width, round((x + bw) * width / w)), min(height, round((y + bh) * height / h))
            if hi[0] > lo[0] and hi[1] > lo[1]:
                yield (*lo, *hi), float(scores[idx])


class JerseyOCR:
    def __init__(self):
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from paddleocr import TextDetection, TextRecognition

        det, rec = OCR_MODELS
        options = dict(device="cpu", enable_mkldnn=False, cpu_threads=2)
        self.det = TextDetection(model_name=det, model_dir=str(MODEL_DIR / det), **options)
        self.rec = TextRecognition(model_name=rec, model_dir=str(MODEL_DIR / rec), **options)

    def predict(self, torso):
        # A text detector first avoids forcing the recognizer to hallucinate on blank shirts.
        height, width = torso.shape[:2]
        scale = min(3, 384 / max(height, width))
        scaled = cv2.resize(
            torso, None, fx=scale, fy=scale,
            interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
        )
        patches, regions = [], []
        result = self.det.predict(scaled, limit_side_len=384, limit_type="max")[0]
        for points, score in zip(result["dt_polys"], result["dt_scores"], strict=True):
            x, y, w, h = cv2.boundingRect(points.astype(np.float32))
            cx, cy = (x + w / 2) / scaled.shape[1], (y + h / 2) / scaled.shape[0]
            if not (w / scale >= 5 and h / scale >= 8 and 0.15 <= cx <= 0.85 and 0.10 <= cy <= 0.90):
                continue
            x0, y0 = max(0, x - 2), max(0, y - 2)
            patch = scaled[y0:y + h + 2, x0:x + w + 2]
            if patch.size:
                patches.append(patch)
                regions.append((float(score), [float(v) for v in (x / scale, y / scale, w / scale, h / scale)]))
        if not patches:
            return []
        return [
            {"text": r["rec_text"], "score": float(r["rec_score"]), "text_detection_score": ds,
             "bbox_torso_xywh": box}
            for r, (ds, box) in zip(self.rec.predict(patches, batch_size=8), regions, strict=True)
        ]

"""
YOLO12 ONNX Detector — base class con soporte AMD (DirectML) + CPU fallback.

AMD Radeon RX 9070 XT en Windows:
  - ROCm no soporta RDNA3 oficialmente en Windows (solo WSL2)
  - onnxruntime-directml es la posta: explota la GPU via DirectX 12
  - CPU queda como fallback automático si DML no está

Uso:
    from src.detector import YOLODetector
    det = YOLODetector("weights/yolo12n.onnx", providers=["DmlExecutionProvider", "CPUExecutionProvider"])
    detections = det.predict(frame, conf=0.35, iou=0.45)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort


# COCO 80 clases (YOLO12 default) — las que nos importan
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


def load_class_names_from_yaml(data_yaml: str | Path) -> list:
    """Lee `names` desde un data.yaml (formato YOLO)."""
    import yaml
    p = Path(data_yaml)
    if not p.exists():
        return []
    try:
        d = yaml.safe_load(p.read_text(encoding="utf-8"))
        names = d.get("names")
        if isinstance(names, list):
            return names
        if isinstance(names, dict):
            return [names[i] for i in sorted(names.keys())]
    except Exception:
        pass
    return []

# IDs relevantes para nuestros casos de uso
VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck", "bicycle"}  # para placas
PERSON_CLASS_ID = 0


@dataclass
class Detection:
    """Una detección individual."""
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    class_name: str

    def area(self) -> float:
        return max(0.0, (self.bbox[2] - self.bbox[0]) * (self.bbox[3] - self.bbox[1]))

    def width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])

    def to_dict(self) -> dict:
        return {
            "bbox": list(self.bbox),
            "confidence": round(self.confidence, 4),
            "class_id": self.class_id,
            "class_name": self.class_name,
        }


@dataclass
class PredictResult:
    detections: List[Detection] = field(default_factory=list)
    elapsed_ms: float = 0.0
    fps: float = 0.0
    image_shape: Tuple[int, int] = (0, 0)  # (h, w)
    provider: str = ""

    def filter(self, classes: Optional[Sequence[str]] = None,
               min_conf: float = 0.0) -> "PredictResult":
        out = []
        cls_set = set(c.lower() for c in classes) if classes else None
        for d in self.detections:
            if d.confidence < min_conf:
                continue
            if cls_set is not None and d.class_name.lower() not in cls_set:
                continue
            out.append(d)
        return PredictResult(
            detections=out,
            elapsed_ms=self.elapsed_ms,
            fps=self.fps,
            image_shape=self.image_shape,
            provider=self.provider,
        )


class YOLODetector:
    """
    YOLO12 inference con ONNX Runtime.
    Auto-selecciona DmlExecutionProvider si está disponible (AMD/NVIDIA/Intel en Windows).
    """

    def __init__(
        self,
        model_path: str | Path,
        providers: Optional[Sequence[str]] = None,
        input_size: int = 640,
        class_names: Optional[Sequence[str]] = None,
        warmup: bool = True,
    ):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Modelo no encontrado: {self.model_path}")

        # Selección de providers — DirectML primero, CPU fallback
        if providers is None:
            available = ort.get_available_providers()
            preferred = []
            if "DmlExecutionProvider" in available:
                preferred.append("DmlExecutionProvider")
            if "CUDAExecutionProvider" in available:
                preferred.append("CUDAExecutionProvider")
            preferred.append("CPUExecutionProvider")
            providers = preferred

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = 0  # auto

        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=sess_opts, providers=list(providers)
        )
        self.providers = self.session.get_providers()
        self.input_size = input_size
        # Si el ONNX tiene una sola clase y no se pasaron class_names,
        # default sensato a ['plate'] o ['object'] según contexto
        if class_names is not None:
            self.class_names = list(class_names)
        else:
            # intentar inferir nc desde el output shape: (1, 4+nc, anchors)
            try:
                out_shape = self.session.get_outputs()[0].shape
                # out_shape puede ser [1, 4+nc, anchors] o [1, anchors, 4+nc]
                # El nuestro es [1, 5, 8400] = 1 clase
                if isinstance(out_shape, (list, tuple)) and len(out_shape) >= 2:
                    dim = out_shape[1] if isinstance(out_shape[1], int) else (
                        out_shape[2] if len(out_shape) > 2 and isinstance(out_shape[2], int) else 0
                    )
                    if dim and dim > 0 and dim != 85:
                        # modelo custom: nc = dim - 4
                        nc = max(1, dim - 4)
                        self.class_names = [f"class_{i}" for i in range(nc)]
                    else:
                        self.class_names = COCO_CLASSES
                else:
                    self.class_names = COCO_CLASSES
            except Exception:
                self.class_names = COCO_CLASSES

        in_meta = self.session.get_inputs()[0]
        out_meta = self.session.get_outputs()[0]
        self.input_name = in_meta.name
        self.output_name = out_meta.name
        self.input_shape = in_meta.shape  # ej: [1, 3, 640, 640]

        # Warmup — la primera inferencia siempre es lenta
        if warmup:
            try:
                dummy = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
                self._infer_raw(dummy)
            except Exception:
                pass

    @property
    def provider(self) -> str:
        return self.providers[0] if self.providers else "unknown"

    @property
    def is_amd_gpu(self) -> bool:
        return "Dml" in self.provider

    def predict(
        self,
        image: np.ndarray,
        conf: float = 0.35,
        iou: float = 0.45,
        classes: Optional[Sequence[int]] = None,
        max_det: int = 300,
    ) -> PredictResult:
        """
        image: BGR (OpenCV) o RGB uint8.
        returns: PredictResult con detections + métricas.
        """
        if image is None or image.size == 0:
            return PredictResult(image_shape=(0, 0), provider=self.provider)

        h, w = image.shape[:2]
        t0 = time.perf_counter()
        outputs = self._infer_raw(image, conf=conf, iou=iou, max_det=max_det)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # YOLOv8/12 export produce (1, 84, 8400) o ya post-procesado (1, 300, 6)
        out = outputs[0]
        if out.ndim == 3 and out.shape[-1] == 6:
            # Ya post-procesado: [x1, y1, x2, y2, conf, class_id]
            detections = self._parse_nms_output(out, w, h, classes)
        else:
            detections = self._parse_yolo_output(out, w, h, conf, iou, classes, max_det)

        return PredictResult(
            detections=detections,
            elapsed_ms=elapsed_ms,
            fps=1000.0 / elapsed_ms if elapsed_ms > 0 else 0.0,
            image_shape=(h, w),
            provider=self.provider,
        )

    def _infer_raw(
        self,
        image: np.ndarray,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        max_det: Optional[int] = None,
    ) -> List[np.ndarray]:
        blob, ratio, pad = self._preprocess(image)
        feeds = {self.input_name: blob}
        # Algunos exporters aceptan conf/iou como entradas iobinding-style
        # pero el flujo estándar solo recibe la imagen.
        return self.session.run(None, feeds)

    def _preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        """Letterbox a input_size, normalizar a [0,1] float32, NCHW."""
        h, w = image.shape[:2]
        size = self.input_size
        r = min(size / h, size / w)
        new_w, new_h = int(round(w * r)), int(round(h * r))
        pad_w, pad_h = size - new_w, size - new_h
        pad_l, pad_t = pad_w // 2, pad_h // 2

        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        canvas[pad_t:pad_t + new_h, pad_l:pad_l + new_w] = resized

        # BGR -> RGB, /255, HWC -> CHW
        blob = canvas[:, :, ::-1].astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None]  # (1, 3, H, W)
        return blob, r, (pad_l, pad_t)

    def _parse_yolo_output(
        self, out: np.ndarray, img_w: int, img_h: int,
        conf: float, iou: float, classes: Optional[Sequence[int]], max_det: int,
    ) -> List[Detection]:
        """Parse output (1, 84, 8400) o (1, num_classes+4, anchors)."""
        # (1, 84, 8400) -> (8400, 84)
        if out.ndim == 3:
            out = np.squeeze(out, axis=0).T
        # out: (N, 4 + num_classes) — formato YOLOv8/12
        if out.shape[1] < 5:
            return []
        boxes = out[:, :4]  # cx, cy, w, h
        scores = out[:, 4:]
        class_ids = np.argmax(scores, axis=1)
        confs = np.take_along_axis(scores, class_ids[:, None], axis=1).squeeze(1)

        mask = confs >= conf
        if classes is not None:
            mask &= np.isin(class_ids, list(classes))
        boxes, confs, class_ids = boxes[mask], confs[mask], class_ids[mask]
        if len(boxes) == 0:
            return []

        # cxcywh -> xyxy
        x1 = boxes[:, 0] - boxes[:, 2] / 2
        y1 = boxes[:, 1] - boxes[:, 3] / 2
        x2 = boxes[:, 0] + boxes[:, 2] / 2
        y2 = boxes[:, 1] + boxes[:, 3] / 2
        xyxy = np.stack([x1, y1, x2, y2], axis=1)

        # NMS por clase
        keep = _nms(xyxy, confs, class_ids, iou)
        xyxy, confs, class_ids = xyxy[keep], confs[keep], class_ids[keep]
        if len(xyxy) > max_det:
            top = np.argsort(-confs)[:max_det]
            xyxy, confs, class_ids = xyxy[top], confs[top], class_ids[top]

        # Mapear coords al espacio de la imagen original
        # (asumimos mismo ratio; para letterbox preciso, multiplicar por ratio y restar pad)
        # Aquí devolvemos coords normalizadas a [0, input_size]; el caller puede mapear.
        # Para mantener simple y útil, devolvemos coords en píxeles de la imagen.
        xyxy[:, [0, 2]] *= img_w / self.input_size
        xyxy[:, [1, 3]] *= img_h / self.input_size

        return [
            Detection(
                bbox=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                confidence=float(c),
                class_id=int(cid),
                class_name=self.class_names[int(cid)] if int(cid) < len(self.class_names) else str(cid),
            )
            for b, c, cid in zip(xyxy, confs, class_ids)
        ]

    def _parse_nms_output(
        self, out: np.ndarray, img_w: int, img_h: int, classes: Optional[Sequence[int]]
    ) -> List[Detection]:
        """Output ya post-procesado (1, N, 6) = [x1,y1,x2,y2,conf,class_id]."""
        arr = np.squeeze(out, axis=0)
        if arr.shape[0] == 0:
            return []
        x1, y1, x2, y2, conf, cls = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5]
        # Normalizar a píxeles de la imagen (asumimos input_size coords)
        x1 = x1 * img_w / self.input_size
        x2 = x2 * img_w / self.input_size
        y1 = y1 * img_h / self.input_size
        y2 = y2 * img_h / self.input_size

        dets = []
        for xi1, yi1, xi2, yi2, c, cl in zip(x1, y1, x2, y2, conf, cls):
            cid = int(cl)
            if classes is not None and cid not in classes:
                continue
            dets.append(Detection(
                bbox=(float(xi1), float(yi1), float(xi2), float(yi2)),
                confidence=float(c),
                class_id=cid,
                class_name=self.class_names[cid] if cid < len(self.class_names) else str(cid),
            ))
        return dets


def adaptive_threshold(
    detections: list,
    factor: float = 0.5,
    min_thr: float = 0.05,
    max_thr: float = 0.50,
    use_elbow: bool = True,
) -> tuple:
    """
    Elige un umbral de confianza adaptativo basandose en la distribucion.

    Estrategia:
      1. Si no hay detecciones, devuelve ([], 0.0).
      2. Ordena por confianza descendente.
      3. Si use_elbow=True: busca el "codo" (mayor gap entre confianzas
         consecutivas) y pone el threshold en el medio del gap. Esto
         separa detecciones reales de ruido.
      4. Si no hay codo claro, usa threshold = max(min_thr, min(top*factor, max_thr)).

    Retorna (detections_filtradas, threshold_usado).

    Para una sola deteccion, devuelve la deteccion y su propia confianza.
    Para closeups extremos (conf < 0.15), el factor da un threshold bajo
    automaticamente.
    """
    if not detections:
        return ([], 0.0)

    sorted_dets = sorted(detections, key=lambda d: -d.confidence)
    top = sorted_dets[0].confidence

    if len(sorted_dets) == 1:
        return (sorted_dets, top)

    thr = None
    if use_elbow and len(sorted_dets) >= 3:
        confs = [d.confidence for d in sorted_dets]
        # gaps entre confianzas consecutivas (ordenadas)
        gaps = [confs[i] - confs[i + 1] for i in range(len(confs) - 1)]
        # ignorar el primer gap si es muy grande (probable: solo el top es real)
        max_gap = max(gaps)
        if max_gap > 0.15:  # gap significativo
            elbow_idx = gaps.index(max_gap)
            # threshold: entre la conf del top y la del siguiente
            thr = (confs[elbow_idx] + confs[elbow_idx + 1]) / 2.0

    if thr is None:
        # Fallback: threshold basado en la mejor deteccion
        thr = max(min_thr, min(top * factor, max_thr))

    filtered = [d for d in sorted_dets if d.confidence >= thr]
    return (filtered, thr)


def _nms(boxes: np.ndarray, scores: np.ndarray,
         classes: np.ndarray, iou_thr: float) -> np.ndarray:
    """NMS per-class."""
    if len(boxes) == 0:
        return np.array([], dtype=np.int64)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = np.argsort(-scores)
    keep = []
    while len(order) > 0:
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        same_class = classes[order[1:]] == classes[i]
        mask = (iou <= iou_thr) | (~same_class)
        order = order[1:][mask]
    return np.array(keep, dtype=np.int64)

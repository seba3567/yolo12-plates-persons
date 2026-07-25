"""
Lector de patentes con modelo FINE-TUNEADO.

Si pasás --plate-model (modelo entrenado en datasets/plates_unified/),
se salta la detección de vehículos y va directo a la patente.
Eso es ~2x más rápido que el pipeline clásico (vehículo -> crop -> OCR).

Uso:
  python -m src.infer_image -i foto.jpg -o out.jpg \\
    --task plates \\
    --plate-model runs/detect/runs/train/yolo12n_plates/weights/best.pt
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

import cv2
import numpy as np

from .detector import COCO_CLASSES, VEHICLE_CLASSES, Detection, YOLODetector
from .plate_reader import PlateReader, PlateResult, PLATE_PATTERNS


class PlateReaderFine(PlateReader):
    """
    Variante que usa SOLO el modelo fine-tuneado de placas (1 clase).
    Más rápido y preciso para el caso chileno cuando ya tenemos el modelo entrenado.
    """

    def __init__(
        self,
        plate_model: str | Path,
        ocr_langs: Sequence[str] = ("en", "es"),
        ocr_gpu: bool = False,
        plate_conf: float = 0.40,
        use_pattern: str = "auto",
        class_names: Optional[Sequence[str]] = None,
    ):
        # No llamamos super().__init__() — instanciamos solo el detector de placas
        if class_names is None:
            # Default razonable para fine-tune de placas
            class_names = ["plate"]
        self.plate_det = YOLODetector(plate_model, input_size=640, class_names=class_names)
        self.vehicle_det = None  # explícito: no se usa
        self.vehicle_classes = []
        self.vehicle_conf = 0.0
        self.plate_conf = plate_conf
        self.ocr_langs = list(ocr_langs)
        self.ocr_gpu = ocr_gpu
        self._reader = None
        self._reader_lock_init = False
        self.use_pattern = use_pattern
        self._patterns = self._select_patterns(use_pattern)

    def read_frame(self, frame: np.ndarray) -> List[PlateResult]:
        if frame is None or frame.size == 0:
            return []
        # Detectar placas directo (sin paso de vehículo)
        plate_result = self.plate_det.predict(frame, conf=self.plate_conf)
        if not plate_result.detections:
            return []

        results: List[PlateResult] = []
        for d in plate_result.detections:
            x1, y1, x2, y2 = [int(v) for v in d.bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 16:
                continue

            text, conf, raw = self._ocr(crop)
            normalized, pattern = self._normalize_and_match(text)

            results.append(PlateResult(
                text=normalized or text,
                confidence=conf * d.confidence,
                vehicle_bbox=None,  # no se detectó vehículo explícitamente
                vehicle_class="",
                plate_bbox=d.bbox,
                crop=crop,
                ocr_engine="easyocr",
                raw_text=raw,
                pattern_matched=pattern,
            ))
        return results

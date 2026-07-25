"""
Lector de patentes/placas — combina detección (YOLO) + OCR (EasyOCR).

Para AMD: usa ONNX Runtime DirectML para detección, EasyOCR corre en CPU/GPU
según disponibilidad. Si querés EasyOCR en GPU AMD, instalá `easyocr[gpu]` y
torch-directml (experimental).

Uso:
    from src.plate_reader import PlateReader
    pr = PlateReader("weights/yolo12n.onnx", ocr_langs=["en", "es"])
    for plate in pr.read_frame(frame):
        print(plate.text, plate.confidence, plate.vehicle_class)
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


# Patrones de patentes por país (case-insensitive)
PLATE_PATTERNS = {
    # Chile: 4 letras + 2 números (formato antiguo) o BBBB·99 / BB·9999 / nuevo BBRR99
    "chile": [
        re.compile(r"^[A-Z]{2,4}[\s\-]?[0-9]{2,4}$"),
        re.compile(r"^[A-Z]{4}[\s\-]?[0-9]{2}$"),
    ],
    # Argentina: AA999AA o AB123CD (Mercosur) o viejo formats
    "argentina": [
        re.compile(r"^[A-Z]{2,3}[\s\-]?[0-9]{3}[\s\-]?[A-Z]{0,2}$"),
    ],
    # Brasil (Mercosur): AAA9A99
    "brasil": [
        re.compile(r"^[A-Z]{3}[\s\-]?[0-9][A-Z][0-9]{2}$"),
    ],
    # Genérico: 1+ letras, 1+ números, 0+ letras
    "generico": [
        re.compile(r"^[A-Z0-9][A-Z0-9\-\s]{3,8}[A-Z0-9]$", re.IGNORECASE),
    ],
}


@dataclass
class PlateResult:
    """Una patente leída."""
    text: str = ""
    confidence: float = 0.0
    vehicle_bbox: Optional[tuple] = None  # (x1,y1,x2,y2) del vehículo
    vehicle_class: str = ""
    plate_bbox: Optional[tuple] = None  # bbox de la patente dentro del recorte del vehículo
    crop: Optional[np.ndarray] = None  # recorte de la patente (debug/visualización)
    ocr_engine: str = "easyocr"
    raw_text: str = ""  # texto sin normalizar
    pattern_matched: str = ""  # país/patrón que matcheó

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "confidence": round(self.confidence, 3),
            "vehicle_class": self.vehicle_class,
            "vehicle_bbox": list(self.vehicle_bbox) if self.vehicle_bbox else None,
            "plate_bbox": list(self.plate_bbox) if self.plate_bbox else None,
            "ocr_engine": self.ocr_engine,
            "pattern_matched": self.pattern_matched,
        }


class PlateReader:
    """
    Pipeline: YOLO12 detecta vehículos -> crop -> EasyOCR lee la patente.
    También puede usar un modelo YOLO fine-tuneado específicamente para placas.
    """

    def __init__(
        self,
        vehicle_model: str | Path,
        plate_model: Optional[str | Path] = None,
        ocr_langs: Sequence[str] = ("en", "es"),
        ocr_gpu: bool = False,  # EasyOCR GPU en AMD no es trivial, default CPU
        vehicle_conf: float = 0.35,
        plate_conf: float = 0.45,
        use_pattern: str = "auto",  # "auto" | "chile" | "generico" | "off"
    ):
        # Modelo de vehículos (YOLO12 COCO) — clases car/truck/motorcycle/bus
        self.vehicle_det = YOLODetector(vehicle_model, input_size=640)
        self.vehicle_classes = [i for i, n in enumerate(self.vehicle_det.class_names)
                                if n in VEHICLE_CLASSES]
        self.vehicle_conf = vehicle_conf

        # Modelo opcional fine-tuneado de placas
        self.plate_det: Optional[YOLODetector] = None
        if plate_model and Path(plate_model).exists():
            self.plate_det = YOLODetector(plate_model, input_size=640)
            # Para modelos custom, las clases son ['plate'] típicamente
        self.plate_conf = plate_conf

        # OCR — EasyOCR
        self.ocr_langs = list(ocr_langs)
        self.ocr_gpu = ocr_gpu
        self._reader = None  # lazy init
        self._reader_lock_init = False

        self.use_pattern = use_pattern
        self._patterns = self._select_patterns(use_pattern)

    @staticmethod
    def _select_patterns(mode: str) -> list:
        if mode == "off":
            return []
        if mode == "auto":
            # Combinar chile + generico
            return PLATE_PATTERNS["chile"] + PLATE_PATTERNS["generico"]
        if mode in PLATE_PATTERNS:
            return PLATE_PATTERNS[mode]
        return PLATE_PATTERNS["generico"]

    def _ensure_ocr(self):
        if self._reader is not None or self._reader_lock_init:
            return
        self._reader_lock_init = True
        try:
            import easyocr  # type: ignore
            self._reader = easyocr.Reader(self.ocr_langs, gpu=self.ocr_gpu, verbose=False)
        except Exception as e:
            print(f"[PlateReader] EasyOCR no se pudo cargar ({e}); OCR deshabilitado.")
            self._reader = None

    def read_frame(self, frame: np.ndarray) -> List[PlateResult]:
        """Detecta vehículos + lee patentes en un frame."""
        if frame is None or frame.size == 0:
            return []

        # 1) Detectar vehículos
        veh_result = self.vehicle_det.predict(
            frame, conf=self.vehicle_conf, classes=self.vehicle_classes
        )
        if not veh_result.detections:
            return []

        # 2) Por cada vehículo -> crop -> detectar placa (modelo fino o fallback) -> OCR
        results: List[PlateResult] = []
        for veh in veh_result.detections:
            plate_res = self._read_from_vehicle(frame, veh)
            if plate_res is not None:
                results.append(plate_res)
        return results

    def _read_from_vehicle(self, frame: np.ndarray, veh: Detection) -> Optional[PlateResult]:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = veh.bbox
        # Expandir un poco el crop (10%) para no perder la patente en el borde
        ex, ey = (x2 - x1) * 0.10, (y2 - y1) * 0.10
        cx1, cy1 = max(0, int(x1 - ex)), max(0, int(y1 - ey))
        cx2, cy2 = min(w, int(x2 + ex)), min(h, int(y2 + ey))
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 32:
            return None

        plate_bbox_in_crop: Optional[tuple] = None
        plate_crop: Optional[np.ndarray] = None

        if self.plate_det is not None:
            plate_result = self.plate_det.predict(crop, conf=self.plate_conf)
            if plate_result.detections:
                pb = plate_result.detections[0].bbox
                plate_bbox_in_crop = pb
                px1, py1, px2, py2 = [int(v) for v in pb]
                plate_crop = crop[max(0, py1):max(0, py2), max(0, px1):max(0, px2)]
        if plate_crop is None or plate_crop.size == 0:
            # Fallback: usar crop entero (asumimos vehículo = patente visible)
            plate_crop = crop

        if plate_crop.shape[0] < 8 or plate_crop.shape[1] < 16:
            return None

        # 3) OCR
        text, conf, raw = self._ocr(plate_crop)
        if not text:
            return PlateResult(
                confidence=0.0, vehicle_bbox=veh.bbox, vehicle_class=veh.class_name,
                plate_bbox=plate_bbox_in_crop, crop=plate_crop, ocr_engine="easyocr",
            )

        # 4) Normalizar y validar por patrón
        normalized, pattern = self._normalize_and_match(text)

        return PlateResult(
            text=normalized or text,
            confidence=conf * veh.confidence,  # combinado
            vehicle_bbox=veh.bbox,
            vehicle_class=veh.class_name,
            plate_bbox=plate_bbox_in_crop,
            crop=plate_crop,
            ocr_engine="easyocr",
            raw_text=raw,
            pattern_matched=pattern,
        )

    def _ocr(self, plate_crop: np.ndarray) -> tuple:
        self._ensure_ocr()
        if self._reader is None:
            return ("", 0.0, "")
        try:
            # EasyOCR espera BGR
            res = self._reader.readtext(plate_crop, detail=1, paragraph=False)
            if not res:
                return ("", 0.0, "")
            # Tomar el mejor candidato (mayor confianza)
            best = max(res, key=lambda r: r[2])
            bbox, text, conf = best
            cleaned = self._strip_noise(text)
            return (cleaned, float(conf), text)
        except Exception as e:
            print(f"[PlateReader] OCR error: {e}")
            return ("", 0.0, "")

    @staticmethod
    def _strip_noise(text: str) -> str:
        """Limpia caracteres comunes que el OCR confunde."""
        t = text.upper()
        # O <-> 0, I <-> 1, etc — los dejamos; el patrón ya filtra
        return re.sub(r"[^A-Z0-9\-\s]", "", t).strip()

    def _normalize_and_match(self, text: str) -> tuple:
        """Normaliza espacios/guiones y prueba patrones."""
        if not text:
            return ("", "")
        t = re.sub(r"\s+", " ", text).strip()
        # Quitar guiones y espacios para probar, pero conservar el original con guion
        t_compact = re.sub(r"[\s\-]", "", t)
        for i, pat in enumerate(self._patterns):
            if pat.match(t) or pat.match(t_compact):
                # Detectar el país del patrón (heurística simple)
                country = self._pattern_country(i)
                return (t, country)
        return ("", "")  # no matchea patrón

    def _pattern_country(self, idx: int) -> str:
        if not self._patterns:
            return ""
        if self.use_pattern == "auto":
            # self._patterns = chile + generico, primeros 2 son chile
            if idx < len(PLATE_PATTERNS["chile"]):
                return "chile"
            return "generico"
        return self.use_pattern

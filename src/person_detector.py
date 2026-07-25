"""
Detector de personas — YOLO12 (clase 'person' de COCO, id=0) + tracking opcional.

Para conteo, tracking, análisis de flujo, etc. trae ByteTrack integrado vía
`filterpy` o la implementación propia. Si no querés tracking, solo instanciá
YOLODetector directo.

Uso:
    from src.person_detector import PersonDetector
    pd = PersonDetector("weights/yolo12n.onnx", track=True)
    for res in pd.stream(0):  # webcam
        cv2.imshow("persons", res.frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .detector import PERSON_CLASS_ID, Detection, PredictResult, YOLODetector


@dataclass
class TrackedPerson:
    """Persona trackeada con ID persistente."""
    track_id: int
    bbox: Tuple[float, float, float, float]
    confidence: float
    age: int = 0
    hits: int = 1
    history: List[Tuple[int, int]] = field(default_factory=list)  # centroides

    @property
    def centroid(self) -> Tuple[int, int]:
        cx = int((self.bbox[0] + self.bbox[2]) / 2)
        cy = int((self.bbox[1] + self.bbox[3]) / 2)
        return (cx, cy)


@dataclass
class PersonFrame:
    """Frame procesado con detecciones/tracks de personas."""
    frame: np.ndarray  # frame con anotaciones (si draw=True)
    raw_frame: np.ndarray
    detections: List[Detection] = field(default_factory=list)
    tracks: List[TrackedPerson] = field(default_factory=list)
    count: int = 0
    elapsed_ms: float = 0.0
    fps: float = 0.0


class PersonDetector:
    """Detector de personas con IoU-tracker liviano (sin dependencias externas)."""

    def __init__(
        self,
        model_path: str | Path,
        track: bool = True,
        conf: float = 0.4,
        iou: float = 0.45,
        max_age: int = 30,  # frames sin match antes de borrar
        min_hits: int = 3,  # hits mínimos para confirmar track
        input_size: int = 640,
    ):
        self.det = YOLODetector(model_path, input_size=input_size)
        self.track = track
        self.conf = conf
        self.iou = iou
        self.max_age = max_age
        self.min_hits = min_hits
        self._next_id = 1
        self._tracks: List[TrackedPerson] = []

    def detect(self, frame: np.ndarray) -> PredictResult:
        return self.det.predict(frame, conf=self.conf, classes=[PERSON_CLASS_ID])

    def track_frame(self, frame: np.ndarray) -> Tuple[PredictResult, List[TrackedPerson]]:
        result = self.detect(frame)
        if not self.track:
            return result, []
        tracks = self._update_tracks(result.detections)
        return result, tracks

    def _update_tracks(self, detections: List[Detection]) -> List[TrackedPerson]:
        # Aumentar age de tracks existentes
        for t in self._tracks:
            t.age += 1

        if not detections:
            # Limpiar viejos
            self._tracks = [t for t in self._tracks if t.age <= self.max_age]
            return [t for t in self._tracks if t.hits >= self.min_hits]

        if not self._tracks:
            for d in detections:
                self._add_track(d)
            return [t for t in self._tracks if t.hits >= self.min_hits]

        # IoU matching
        track_boxes = np.array([t.bbox for t in self._tracks], dtype=np.float32)
        det_boxes = np.array([d.bbox for d in detections], dtype=np.float32)
        iou_matrix = self._iou_matrix(track_boxes, det_boxes)

        # Hungarian greedy: asignar mejor match por track
        matched_t, matched_d = set(), set()
        pairs = []
        for t_idx in range(len(self._tracks)):
            for d_idx in range(len(detections)):
                if iou_matrix[t_idx, d_idx] > 0.3:
                    pairs.append((iou_matrix[t_idx, d_idx], t_idx, d_idx))
        pairs.sort(reverse=True)

        for iou_val, t_idx, d_idx in pairs:
            if t_idx in matched_t or d_idx in matched_d:
                continue
            self._tracks[t_idx].bbox = detections[d_idx].bbox
            self._tracks[t_idx].confidence = detections[d_idx].confidence
            self._tracks[t_idx].age = 0
            self._tracks[t_idx].hits += 1
            cx, cy = self._tracks[t_idx].centroid
            self._tracks[t_idx].history.append((cx, cy))
            if len(self._tracks[t_idx].history) > 30:
                self._tracks[t_idx].history = self._tracks[t_idx].history[-30:]
            matched_t.add(t_idx)
            matched_d.add(d_idx)

        # Tracks sin match -> envejecer
        for t_idx in range(len(self._tracks)):
            if t_idx not in matched_t:
                # ya envejecido arriba
                pass

        # Detecciones sin match -> nuevos tracks
        for d_idx, d in enumerate(detections):
            if d_idx not in matched_d:
                self._add_track(d)

        # Filtrar viejos
        self._tracks = [t for t in self._tracks if t.age <= self.max_age]
        return [t for t in self._tracks if t.hits >= self.min_hits]

    def _add_track(self, d: Detection):
        t = TrackedPerson(
            track_id=self._next_id,
            bbox=d.bbox,
            confidence=d.confidence,
            hits=1,
        )
        cx, cy = t.centroid
        t.history.append((cx, cy))
        self._tracks.append(t)
        self._next_id += 1

    @staticmethod
    def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
        if len(boxes_a) == 0 or len(boxes_b) == 0:
            return np.zeros((len(boxes_a), len(boxes_b)))
        a_area = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
        b_area = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
        out = np.zeros((len(boxes_a), len(boxes_b)))
        for i in range(len(boxes_a)):
            xx1 = np.maximum(boxes_a[i, 0], boxes_b[:, 0])
            yy1 = np.maximum(boxes_a[i, 1], boxes_b[:, 1])
            xx2 = np.minimum(boxes_a[i, 2], boxes_b[:, 2])
            yy2 = np.minimum(boxes_a[i, 3], boxes_b[:, 3])
            w = np.maximum(0, xx2 - xx1)
            h = np.maximum(0, yy2 - yy1)
            inter = w * h
            union = a_area[i] + b_area - inter
            out[i] = inter / (union + 1e-9)
        return out

    def stream(
        self, source: int | str = 0, draw: bool = True, max_frames: Optional[int] = None,
    ) -> Iterator[PersonFrame]:
        """Stream desde webcam (int) o archivo/RTSP (str)."""
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"No se pudo abrir fuente: {source}")
        try:
            n = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t0 = time.perf_counter()
                res, tracks = self.track_frame(frame)
                elapsed = (time.perf_counter() - t0) * 1000.0

                out_frame = frame
                if draw:
                    out_frame = self._draw(frame, res.detections, tracks)
                    cv2.putText(out_frame, f"Personas: {len(tracks)} | {1000.0/elapsed:.1f} FPS",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    provider = self.det.provider
                    color = (0, 200, 255) if "Dml" in provider else (200, 200, 200)
                    cv2.putText(out_frame, f"Provider: {provider}",
                                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                yield PersonFrame(
                    frame=out_frame, raw_frame=frame,
                    detections=res.detections, tracks=tracks,
                    count=len(tracks), elapsed_ms=elapsed,
                    fps=1000.0 / elapsed if elapsed > 0 else 0.0,
                )
                n += 1
                if max_frames and n >= max_frames:
                    break
        finally:
            cap.release()

    @staticmethod
    def _draw(frame: np.ndarray, dets: List[Detection], tracks: List[TrackedPerson]) -> np.ndarray:
        out = frame.copy()
        for d in dets:
            x1, y1, x2, y2 = [int(v) for v in d.bbox]
            cv2.rectangle(out, (x1, y1), (x2, y2), (255, 200, 0), 2)
            cv2.putText(out, f"person {d.confidence:.2f}", (x1, max(0, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)
        for t in tracks:
            x1, y1, x2, y2 = [int(v) for v in t.bbox]
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(out, f"#{t.track_id}", (x1, max(0, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            # Trayectoria
            for i in range(1, len(t.history)):
                cv2.line(out, t.history[i - 1], t.history[i], (0, 200, 255), 2)
        return out

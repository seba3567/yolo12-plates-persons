"""
Demo en vivo: webcam con deteccion de placas + personas lado a lado.

Uso:
  python -m src.webcam --camera 0
  python -m src.webcam --camera 0 --task plates
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import PersonDetector, PlateReader


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--camera", "-c", default="0", help="Índice webcam o ruta video")
    p.add_argument("--task", choices=["plates", "persons", "all"], default="all")
    p.add_argument("--vehicle-model", default="weights/yolo12n.onnx")
    p.add_argument("--plate-model", default=None)
    p.add_argument("--person-model", default="weights/yolo12n.onnx")
    p.add_argument("--pattern", default="auto")
    p.add_argument("--input-size", type=int, default=640)
    return p.parse_args()


def main():
    args = parse_args()
    src = int(args.camera) if args.camera.isdigit() else args.camera

    plate_reader, person_det = None, None
    if args.task in ("plates", "all"):
        plate_reader = PlateReader(
            vehicle_model=args.vehicle_model,
            plate_model=args.plate_model,
            ocr_langs=["en", "es"],
            use_pattern=args.pattern,
        )
    if args.task in ("persons", "all"):
        person_det = PersonDetector(args.person_model, track=True, input_size=args.input_size)

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"No se pudo abrir: {src}")
        sys.exit(1)

    print("Presioná 'q' para salir, 'p' para pausar, 's' para screenshot")
    paused = False
    n = 0
    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break

            t0 = time.perf_counter()
            plates = plate_reader.read_frame(frame) if plate_reader else []
            p_res, tracks = person_det.track_frame(frame) if person_det else (None, [])

            dt = (time.perf_counter() - t0) * 1000.0
            n += 1

            vis = frame.copy()
            # Placas
            for p in plates:
                vx1, vy1, vx2, vy2 = [int(v) for v in p.vehicle_bbox]
                cv2.rectangle(vis, (vx1, vy1), (vx2, vy2), (255, 100, 0), 2)
                label = f"{p.vehicle_class} | {p.text or '?'} ({p.confidence:.2f})"
                cv2.putText(vis, label, (vx1, max(0, vy1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 100, 0), 2, cv2.LINE_AA)
            # Personas
            if p_res is not None:
                for d in p_res.detections:
                    x1, y1, x2, y2 = [int(v) for v in d.bbox]
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            for t in tracks:
                x1, y1, x2, y2 = [int(v) for v in t.bbox]
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 255), 2)
                cv2.putText(vis, f"#{t.track_id}", (x1, max(0, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2, cv2.LINE_AA)
                for i in range(1, len(t.history)):
                    cv2.line(vis, t.history[i - 1], t.history[i], (0, 200, 255), 2)

            # HUD
            provider = ""
            if plate_reader:
                provider = plate_reader.vehicle_det.provider
            elif person_det:
                provider = person_det.det.provider
            color = (0, 200, 255) if "Dml" in provider else (200, 200, 200)
            cv2.putText(vis, f"FPS: {1000.0/dt:.1f}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(vis, f"Plates: {len(plates)} | Persons: {len(tracks)}", (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(vis, f"Provider: {provider}", (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        cv2.imshow("YOLO12 live (q=quit, p=pause, s=shot)", vis)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("p"):
            paused = not paused
        elif key == ord("s"):
            cv2.imwrite(f"shot_{n}.jpg", vis)
            print(f"[shot] shot_{n}.jpg")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

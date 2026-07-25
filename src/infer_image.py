"""
Inferencia batch sobre imagen o video. Soporta:
  --task plates    -> lector de patentes
  --task persons   -> detector de personas (con tracking opcional)
  --task all       -> ambos

Ejemplos:
  python -m src.infer_image --input foto.jpg --task plates --output out.jpg
  python -m src.infer_image --input video.mp4 --task persons --output out.mp4
  python -m src.infer_image --input 0 --task all            # webcam
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# Permitir `python src/infer_image.py ...`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]

from src import PersonDetector, PlateReader, YOLODetector
from src.detector import COCO_CLASSES, load_class_names_from_yaml


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLO12 inference — plates + persons")
    p.add_argument("--input", "-i", required=True, help="Imagen/video/ruta o índice webcam (ej: 0)")
    p.add_argument("--output", "-o", default=None, help="Salida (imagen o .mp4). Si se omite, solo muestra.")
    p.add_argument("--task", choices=["plates", "persons", "all"], default="all")
    p.add_argument("--vehicle-model", default="weights/yolo12n_fp16.onnx")
    p.add_argument("--plate-model", default=None, help="Modelo YOLO fine-tuneado para placas. Si se pasa, se usa SOLO este (sin paso de vehículo).")
    p.add_argument("--person-model", default="weights/yolo12n_fp16.onnx")
    p.add_argument("--input-size", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--pattern", default="auto", choices=["auto", "chile", "argentina", "brasil", "generico", "off"])
    p.add_argument("--no-show", action="store_true", help="No abrir ventana (headless)")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--save-json", default=None, help="Si se da, vuelca resultados a JSON")
    return p.parse_args()


def draw_text(img, text, org, color=(0, 255, 0), scale=0.5, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def process_image(args, plate_reader: Optional[PlateReader],
                  person_det: Optional[PersonDetector]) -> np.ndarray:
    img = cv2.imread(args.input)
    if img is None:
        raise FileNotFoundError(f"No se pudo abrir: {args.input}")

    annotated = img.copy()
    if plate_reader is not None:
        plates = plate_reader.read_frame(img)
        for p in plates:
            vx1, vy1, vx2, vy2 = [int(v) for v in p.vehicle_bbox]
            cv2.rectangle(annotated, (vx1, vy1), (vx2, vy2), (255, 100, 0), 2)
            label = f"{p.vehicle_class}"
            if p.text:
                label = f"{p.vehicle_class} | {p.text} ({p.confidence:.2f})"
            draw_text(annotated, label, (vx1, max(0, vy1 - 8)), (255, 100, 0), 0.6, 2)
            if p.plate_bbox is not None:
                # Mapear bbox de patente al espacio del frame
                x1, y1, x2, y2 = [int(v) for v in p.plate_bbox]
                # Sumar el offset del crop (no guardado — simplificamos)
        print(f"[plates] {len(plates)} detecciones")

    if person_det is not None:
        res, tracks = person_det.track_frame(img)
        for d in res.detections:
            x1, y1, x2, y2 = [int(v) for v in d.bbox]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        for t in tracks:
            x1, y1, x2, y2 = [int(v) for v in t.bbox]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 255), 2)
            draw_text(annotated, f"#{t.track_id}", (x1, max(0, y1 - 6)), (0, 200, 255), 0.6, 2)
        print(f"[persons] {len(res.detections)} detecciones, {len(tracks)} tracks")

    return annotated


def process_video(args, plate_reader: Optional[PlateReader],
                  person_det: Optional[PersonDetector]) -> None:
    cap = cv2.VideoCapture(int(args.input) if args.input.isdigit() else args.input)
    if not cap.isOpened():
        raise FileNotFoundError(f"No se pudo abrir fuente: {args.input}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.output, fourcc, fps_in, (w, h))

    t_total, n_frames = 0.0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        annotated = frame.copy()
        t0 = time.perf_counter()
        if plate_reader is not None:
            plates = plate_reader.read_frame(frame)
            for p in plates:
                vx1, vy1, vx2, vy2 = [int(v) for v in p.vehicle_bbox]
                cv2.rectangle(annotated, (vx1, vy1), (vx2, vy2), (255, 100, 0), 2)
                label = f"{p.vehicle_class} | {p.text or '?'} {p.confidence:.2f}"
                draw_text(annotated, label, (vx1, max(0, vy1 - 8)), (255, 100, 0), 0.6, 2)
        if person_det is not None:
            res, tracks = person_det.track_frame(frame)
            for d in res.detections:
                x1, y1, x2, y2 = [int(v) for v in d.bbox]
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            for t in tracks:
                x1, y1, x2, y2 = [int(v) for v in t.bbox]
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 255), 2)
                draw_text(annotated, f"#{t.track_id}", (x1, max(0, y1 - 6)), (0, 200, 255), 0.6, 2)

        dt = (time.perf_counter() - t0) * 1000.0
        t_total += dt
        n_frames += 1
        draw_text(annotated, f"FPS: {1000.0/dt:.1f}  Frame: {n_frames}",
                  (10, 30), (0, 255, 0), 0.7, 2)
        provider = ""
        if plate_reader:
            provider = plate_reader.vehicle_det.provider
        elif person_det:
            provider = person_det.det.provider
        if provider:
            color = (0, 200, 255) if "Dml" in provider else (200, 200, 200)
            draw_text(annotated, f"Provider: {provider}", (10, 60), color, 0.5, 1)

        if writer:
            writer.write(annotated)
        if not args.no_show:
            cv2.imshow("YOLO12 inference", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if args.max_frames and n_frames >= args.max_frames:
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    if n_frames:
        print(f"[video] {n_frames} frames, avg {1000.0/(t_total/n_frames):.1f} FPS, {t_total:.0f} ms total")


def main():
    args = parse_args()
    is_image = Path(args.input).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    plate_reader = None
    person_det = None

    if args.task in ("plates", "all"):
        if args.plate_model and Path(args.plate_model).exists():
            # Modelo fine-tuneado -> pipeline rápido, sin detectar vehículo
            from src import PlateReaderFine
            # Intentar leer nombres de clase del data.yaml
            class_names = None
            yaml_path = ROOT / "datasets" / "plates_unified" / "data.yaml"
            if yaml_path.exists():
                class_names = load_class_names_from_yaml(yaml_path) or None
            plate_reader = PlateReaderFine(
                plate_model=args.plate_model,
                ocr_langs=["en", "es"],
                use_pattern=args.pattern,
                class_names=class_names,
            )
        elif Path(args.vehicle_model).exists():
            # Pipeline clásico: vehículo -> crop -> OCR
            plate_reader = PlateReader(
                vehicle_model=args.vehicle_model,
                plate_model=args.plate_model,
                ocr_langs=["en", "es"],
                use_pattern=args.pattern,
            )
        else:
            print(f"ERROR: ni --plate-model ni --vehicle-model disponibles.")
            print("  Entrená un modelo: python tools/train.py --task plates")
            print("  O exportá uno base:  python tools/export_onnx.py")
            sys.exit(1)

    if args.task in ("persons", "all"):
        if not Path(args.person_model).exists():
            print(f"ERROR: modelo no encontrado: {args.person_model}")
            sys.exit(1)
        person_det = PersonDetector(
            args.person_model, track=True, conf=args.conf, iou=args.iou,
            input_size=args.input_size,
        )

    if is_image:
        out = process_image(args, plate_reader, person_det)
        if args.output:
            cv2.imwrite(args.output, out)
            print(f"[ok] guardado en {args.output}")
        if not args.no_show:
            cv2.imshow("YOLO12 inference", out)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    else:
        process_video(args, plate_reader, person_det)


if __name__ == "__main__":
    main()

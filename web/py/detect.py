"""
Detector de patentes para el demo web.

Uso:
  python detect.py <imagen> <output_json> [--model PATH] [--conf 0.3] [--ocr] [--pattern chile]

Salida (JSON a stdout):
{
  "image": {"path": "...", "width": 1280, "height": 720},
  "provider": "DmlExecutionProvider",
  "elapsed_ms": 12.3,
  "fps": 81.3,
  "plates": [
    {
      "bbox": [x1, y1, x2, y2],
      "confidence": 0.87,
      "text": "BJFR22",
      "raw_text": "BJFR22",
      "ocr_conf": 0.92,
      "pattern_matched": "chile"
    }
  ]
}

Si la confianza del OCR es < umbral o no matchea patron, `text` queda vacio.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Permitir imports del proyecto
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import YOLODetector
from src.detector import adaptive_threshold
from src.ocr import ocr_plate, ocr_plate_ensemble, is_tesseract_available


# Pesos por default (cambiar si querés otro)
DEFAULT_MODEL = ROOT / "weights" / "plates_v1" / "best_e04_mAP50_0.864.onnx"
DEFAULT_CLASSES = ["plate"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("image", help="Ruta a la imagen")
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--conf", type=float, default=0.30)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--ocr", action="store_true", default=True,
                   help="Aplicar EasyOCR a cada crop (default: True)")
    p.add_argument("--no-ocr", dest="ocr", action="store_false")
    p.add_argument("--pattern", default="chile",
                   choices=["chile", "argentina", "brasil", "generico", "auto", "off"])
    p.add_argument("--ocr-langs", nargs="+", default=["en", "es"])
    p.add_argument("--save-annotated", default=None,
                   help="Si se da, guarda la imagen anotada con bboxes en este path")
    p.add_argument("--auto-conf", action="store_true",
                   help="Threshold adaptativo (ignora --conf)")
    p.add_argument("--ocr-engine", default="easyocr",
                   choices=["easyocr", "tesseract", "both", "none", "ensemble"],
                   help="Engine OCR: easyocr (default), tesseract, both (compara), ensemble (multi-scale), none")
    p.add_argument("--no-preprocess", dest="preprocess", action="store_false",
                   help="Saltar el preprocesamiento del crop antes de OCR")
    p.set_defaults(preprocess=True)
    return p.parse_args()


def draw_annotated(image_path: Path, plates: list, out_path: Path):
    """Dibuja los bboxes en una copia y guarda."""
    import cv2
    img = cv2.imread(str(image_path))
    if img is None:
        return
    for i, p in enumerate(plates):
        x1, y1, x2, y2 = [int(v) for v in p["bbox"]]
        # color verde
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
        label = p.get("text") or f"#{i+1}"
        if p.get("confidence"):
            label = f"{label}  {p['confidence']:.2f}"
        # texto con fondo
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        ty = max(0, y1 - 8)
        cv2.rectangle(img, (x1, ty - th - 6), (x1 + tw + 6, ty + 4), (0, 255, 0), -1)
        cv2.putText(img, label, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 0), 2, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def main():
    args = parse_args()
    image_path = Path(args.image)
    if not image_path.exists():
        print(json.dumps({"error": f"Imagen no encontrada: {image_path}"}))
        sys.exit(1)

    model_path = Path(args.model)
    if not model_path.exists():
        print(json.dumps({"error": f"Modelo no encontrado: {model_path}"}))
        sys.exit(1)

    # Importar cv2 lazy
    import cv2
    img = cv2.imread(str(image_path))
    if img is None:
        print(json.dumps({"error": f"No se pudo leer la imagen: {image_path}"}))
        sys.exit(1)

    h, w = img.shape[:2]

    # Detector
    det = YOLODetector(str(model_path), input_size=args.imgsz, class_names=DEFAULT_CLASSES)
    t0 = time.perf_counter()
    # Inferencia a conf muy bajo para capturar todo, threshold se aplica despues
    infer_conf = 0.05 if args.auto_conf else args.conf
    result = det.predict(img, conf=infer_conf, iou=args.iou)
    elapsed = (time.perf_counter() - t0) * 1000.0

    # Threshold adaptativo si se pidio
    used_threshold = args.conf
    if args.auto_conf:
        filtered, used_threshold = adaptive_threshold(result.detections)
        result.detections = filtered

    plates = []
    for d in result.detections:
        plate = {
            "bbox": list(d.bbox),
            "confidence": float(d.confidence),
            "class_id": d.class_id,
            "class_name": d.class_name,
            "text": "",
            "raw_text": "",
            "ocr_conf": 0.0,
            "pattern_matched": "",
        }

        if args.ocr:
            x1, y1, x2, y2 = [int(v) for v in d.bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 > x1 + 8 and y2 > y1 + 8:
                crop = img[y1:y2, x1:x2]
                # OCR pipeline con preprocessing
                engines_map = {
                    "easyocr": ["easyocr"],
                    "tesseract": ["tesseract"],
                    "both": ["easyocr", "tesseract"],
                    "none": [],
                    "ensemble": ["easyocr", "tesseract"],
                }
                engines = engines_map.get(args.ocr_engine, ["easyocr"])
                if engines:
                    try:
                        if args.ocr_engine == "ensemble":
                            result = ocr_plate_ensemble(
                                crop,
                                engines=engines,
                                scales=(1.0, 2.0, 3.0),
                                use_preprocess=args.preprocess,
                            )
                        else:
                            result = ocr_plate(
                                crop,
                                engines=engines,
                                use_preprocess=args.preprocess,
                            )
                        plate["raw_text"] = result["text"]
                        plate["ocr_conf"] = result["confidence"]
                        plate["ocr_engine"] = result["engine"]
                        plate["ocr_raw"] = result.get("raw", [])
                        # Validar patron
                        plate["text"], plate["pattern_matched"] = _match_pattern(
                            result["text"], args.pattern
                        )
                    except Exception as e:
                        plate["ocr_error"] = str(e)

        plates.append(plate)

    out = {
        "image": {
            "path": str(image_path),
            "width": w,
            "height": h,
        },
        "model": str(model_path),
        "provider": det.provider,
        "elapsed_ms": round(elapsed, 2),
        "fps": round(1000.0 / elapsed, 1) if elapsed > 0 else 0.0,
        "conf_threshold": round(used_threshold, 3),
        "conf_requested": args.conf,
        "auto_conf": args.auto_conf,
        "ocr_engine": args.ocr_engine,
        "preprocess": args.preprocess,
        "tesseract_available": is_tesseract_available(),
        "plates_count": len(plates),
        "plates": plates,
    }

    if args.save_annotated:
        draw_annotated(image_path, plates, Path(args.save_annotated))
        out["annotated_path"] = str(args.save_annotated)

    # Output: JSON a stdout (unica linea, para parseo facil desde el server)
    sys.stdout.write(json.dumps(out, ensure_ascii=False))
    sys.stdout.flush()


_PATTERNS = {
    "chile": [
        ("^[A-Z]{2,4}[\\s\\-]?[0-9]{2,4}$", "chile"),
        ("^[A-Z]{4}[\\s\\-]?[0-9]{2}$", "chile"),
    ],
    "argentina": [
        ("^[A-Z]{2,3}[\\s\\-]?[0-9]{3}[\\s\\-]?[A-Z]{0,2}$", "argentina"),
    ],
    "brasil": [
        ("^[A-Z]{3}[\\s\\-]?[0-9][A-Z][0-9]{2}$", "brasil"),
    ],
    "generico": [
        ("^[A-Z0-9][A-Z0-9\\-\\s]{3,8}[A-Z0-9]$", "generico"),
    ],
}


def _match_pattern(text: str, mode: str) -> tuple:
    """Devuelve (text_matched, country) si matchea patron, sino devuelve el texto raw sin match.

    Esto permite mostrar el texto OCR siempre (incluso si no matchea un pais especifico)
    y marcar aparte si fue validado.
    """
    if not text or mode == "off":
        return ("", "")
    import re
    t = re.sub(r"\s+", " ", text).strip()
    t_compact = re.sub(r"[\s\-]", "", t)
    if mode == "auto":
        modes = ["chile", "generico"]
    else:
        modes = [mode]
    for m in modes:
        for pat, country in _PATTERNS.get(m, []):
            if re.match(pat, t) or re.match(pat, t_compact):
                return (t, country)
    # No matcheo patron, pero devolvemos el texto raw igual
    return (t, "")


if __name__ == "__main__":
    main()

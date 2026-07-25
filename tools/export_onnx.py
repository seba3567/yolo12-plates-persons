"""
Export YOLO12 (.pt) a ONNX optimizado para inferencia en AMD/Windows.

Genera variantes:
  - yolo12n.onnx          (FP32, default)
  - yolo12n_fp16.onnx     (FP16 si el modelo y la GPU lo soportan)

Recomendado para AMD Radeon RX 9070 XT:
  - DirectML corre FP32 y FP16 — FP16 ~1.5x más rápido en GPU
  - imgsz=640 es el default; 1280 si querés más precisión a costa de FPS

Uso:
  python tools/export_onnx.py --weights weights/yolo12n.pt --imgsz 640
  python tools/export_onnx.py --weights weights/yolo12n.pt --half --dynamic
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Repo root
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", "-w", required=True, help="Ruta al .pt")
    p.add_argument("--imgsz", type=int, default=640, help="Tamaño de entrada (cuadrado)")
    p.add_argument("--half", action="store_true", help="Exportar FP16 (mitad de VRAM, ~1.5x más rápido en GPU)")
    p.add_argument("--dynamic", action="store_true", help="Shapes dinámicos (batch variable)")
    p.add_argument("--simplify", action="store_true", help="Aplicar onnx-simplifier")
    p.add_argument("--opset", type=int, default=12, help="ONNX opset (12 funciona bien con DML)")
    p.add_argument("--name", default=None, help="Nombre de salida (sin extensión)")
    args = p.parse_args()

    weights = Path(args.weights)
    if not weights.exists():
        print(f"ERROR: no existe {weights}")
        sys.exit(1)

    from ultralytics import YOLO
    print(f"[export] Cargando {weights} ...")
    model = YOLO(str(weights))

    name = args.name or weights.stem
    print(f"[export] Exportando {name}.onnx  imgsz={args.imgsz}  half={args.half}  dynamic={args.dynamic}")
    out_path = model.export(
        format="onnx",
        imgsz=args.imgsz,
        half=args.half,
        dynamic=args.dynamic,
        simplify=args.simplify,
        opset=args.opset,
        name=name,
    )
    print(f"[export] OK -> {out_path}")
    print(f"[export] Para inferencia:")
    print(f"          python -m src.infer_image -i foto.jpg -o out.jpg --vehicle-model {out_path}")


if __name__ == "__main__":
    main()

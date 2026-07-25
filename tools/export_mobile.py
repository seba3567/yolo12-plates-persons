"""
Export YOLO fine-tuneado a formatos para movil.

Genera:
  - yolo12n_plates.onnx       ONNX estandar (PC / servidores)
  - yolo12n_plates_fp16.onnx  ONNX FP16 (~1.5x speedup en GPU)
  - yolo12n_plates.tflite     TFLite FP32 (movil cross-platform)
  - yolo12n_plates_fp16.tflite TFLite FP16 (recomendado para Android)
  - yolo12n_plates_int8.tflite TFLite INT8 (CUANTIZADO - mas chico, ideal moviles)
  - yolo12n_plates.mlpackage  CoreML (iOS nativo, Apple Neural Engine)
  - yolo12n_plates_ncnn_model NCNN (Android CPU, super rapido)

Uso:
  python tools/export_mobile.py --weights runs/detect/runs/train/yolo12n_plates/weights/best.pt
  python tools/export_mobile.py --weights runs/detect/runs/train/yolo12n_plates/weights/best.pt --formats tflite,onnx
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


FORMATS = ["onnx", "onnx_fp16", "coreml", "ncnn", "openvino", "saved_model"]
# NOTA: tflite/litert solo funciona en Linux x86 y macOS (limitación de Ultralytics).
# Para TFLite en Windows, exportá primero ONNX y convertílo en una máquina Linux:
#   pip install onnx-tf tensorflow
#   python -c "import onnx; from onnx_tf.backend import prepare; m=prepare(onnx.load('best.onnx')); m.export('./saved_model')"
#   # Después, en Linux:
#   tflite_convert --saved_model=./saved_model --output_file=best.tflite
# O usar el archivo saved_model que sí generamos acá.


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", "-w", required=True, help="Modelo .pt fine-tuneado")
    p.add_argument("--imgsz", type=int, default=640, help="Resolucion de entrada (cuadrada)")
    p.add_argument("--formats", default=",".join(FORMATS),
                   help=f"Lista separada por coma. Disponibles: {','.join(FORMATS)}")
    p.add_argument("--int8-data", default=None, help="Carpeta con imagenes de calibracion para INT8 (recomendado 100+ imgs)")
    p.add_argument("--device", default="cpu", help="device para export (cpu es lo unico en AMD Windows)")
    p.add_argument("--simplify", action="store_true", help="Aplicar onnx-simplifier (solo onnx)")
    return p.parse_args()


def kb_mb(size_bytes: int) -> str:
    mb = size_bytes / 1024 / 1024
    if mb < 1:
        return f"{mb * 1024:.0f} KB"
    return f"{mb:.1f} MB"


def export_one(model, fmt: str, args, out_dir: Path) -> Path | None:
    """Exporta un formato individual y devuelve la ruta."""
    print(f"\n>> Exportando formato: {fmt}")
    t0 = time.perf_counter()

    kw = dict(format=fmt, imgsz=args.imgsz, device=args.device)

    if fmt == "onnx":
        kw.update(half=False, simplify=args.simplify, opset=12)
    elif fmt == "onnx_fp16":
        kw.update(half=True, simplify=args.simplify, opset=12)
    elif fmt == "coreml":
        kw.update(half=False)
    elif fmt == "ncnn":
        kw.update(half=False)
    elif fmt == "openvino":
        kw.update(half=False)
    elif fmt == "saved_model":
        kw.update(half=False)
    else:
        print(f"  [skip] formato desconocido: {fmt}")
        return None

    try:
        out_path = model.export(**kw)
    except Exception as e:
        print(f"  [ERROR] {fmt}: {e}")
        return None

    out_path = Path(out_path)
    elapsed = time.perf_counter() - t0
    if out_path.exists():
        size = kb_mb(out_path.stat().st_size)
        print(f"  [ok] {out_path.name}  ({size})  en {elapsed:.1f}s")
    else:
        # Ultralytics a veces exporta en directorio (ncnn, coreml)
        candidates = list(out_dir.parent.glob(f"{out_path.stem}*"))
        if candidates:
            for c in candidates:
                if c.is_dir():
                    print(f"  [ok] dir: {c.name}/")
                else:
                    print(f"  [ok] {c.name}  ({kb_mb(c.stat().st_size)})")
        else:
            print(f"  [warn] no se encontró el archivo esperado: {out_path}")
    return out_path


def main():
    args = parse_args()
    weights = Path(args.weights)
    if not weights.exists():
        print(f"ERROR: no existe {weights}")
        sys.exit(1)

    from ultralytics import YOLO
    print(f"[export] Cargando {weights} ...")
    model = YOLO(str(weights))

    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    print(f"[export] Formatos a generar: {formats}")
    print(f"[export] imgsz={args.imgsz}, device={args.device}")
    if "tflite_int8" in formats and not args.int8_data:
        print("[export] tflite_int8 sin --int8-data, usando 10% aleatorio del train (menos preciso)")

    out_dir = weights.parent
    results = {}
    for fmt in formats:
        path = export_one(model, fmt, args, out_dir)
        results[fmt] = path

    # Resumen
    print("\n" + "=" * 60)
    print(f"RESUMEN EXPORT — {weights.name}")
    print("=" * 60)
    for fmt, path in results.items():
        if path is None:
            print(f"  {fmt:<14} FALLO")
        else:
            size = kb_mb(path.stat().st_size) if path.exists() else "?"
            print(f"  {fmt:<14} {path.name:<40} {size}")
    print("=" * 60)

    # Recomendaciones mobile
    print("\nRECOMENDACIONES MOVIL:")
    print("  - Android (alto perf): ncnn              (~5MB, NDK nativo CPU/GPU)")
    print("  - iOS nativo:          coreml            (~5MB, Apple Neural Engine)")
    print("  - Android cross:       ONNX Runtime      (~5MB, NNAPI / GPU)")
    print("  - Intel CPU/GPU:       openvino         (VPU NCS2 / iGPU)")
    print("  - TFLite (Linux/Mac):  convertir saved_model -> TFLite aparte")
    print("  - Server/Cross:        onnx_fp16        (DirectML/CUDA/CPU universal)")


if __name__ == "__main__":
    main()

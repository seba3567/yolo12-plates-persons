"""
Benchmark CPU vs DirectML (AMD) sobre el mismo modelo/imagen.

Mide FPS, latencia media/p95/p99, memoria.
Sirve para verificar que DirectML realmente está usando la GPU.

Uso:
  python tools/benchmark.py --model weights/yolo12n.onnx --frames 200
  python tools/benchmark.py --model weights/yolo12n.onnx --compare --frames 100
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import YOLODetector


def synth_frame(w: int = 1280, h: int = 720) -> np.ndarray:
    """Genera un frame sintético para benchmark (sin dependencia de archivos)."""
    img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    # Dibujar "objetos" simulados
    for _ in range(8):
        x1, y1 = np.random.randint(0, w - 200), np.random.randint(0, h - 200)
        cv2.rectangle(img, (x1, y1), (x1 + 200, y1 + 200), (0, 255, 0), -1)
    return img


def run_benchmark(model_path: Path, providers: list, frames: int, imgsz: int) -> dict:
    print(f"\n[bench] providers={providers}")
    try:
        det = YOLODetector(str(model_path), providers=providers, input_size=imgsz, warmup=True)
    except Exception as e:
        return {"ok": False, "error": str(e), "providers": providers}

    print(f"[bench] provider activo: {det.provider}")
    frame = synth_frame()
    latencies = []
    t_start = time.perf_counter()
    for i in range(frames):
        t0 = time.perf_counter()
        _ = det.predict(frame, conf=0.25, iou=0.45)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    total = (time.perf_counter() - t_start) * 1000.0

    latencies = np.array(latencies)
    return {
        "ok": True,
        "provider": det.provider,
        "frames": frames,
        "total_ms": total,
        "fps_avg": 1000.0 / latencies.mean(),
        "lat_ms_mean": float(latencies.mean()),
        "lat_ms_p50": float(np.percentile(latencies, 50)),
        "lat_ms_p95": float(np.percentile(latencies, 95)),
        "lat_ms_p99": float(np.percentile(latencies, 99)),
        "lat_ms_min": float(latencies.min()),
        "lat_ms_max": float(latencies.max()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", "-m", required=True, help="Ruta al .onnx")
    p.add_argument("--frames", "-f", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--compare", action="store_true", help="Comparar CPU vs DirectML")
    args = p.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"ERROR: no existe {model_path}. Exportá primero con tools/export_onnx.py")
        sys.exit(1)

    import onnxruntime as ort
    available = ort.get_available_providers()
    print(f"== Benchmark {model_path.name} ==")
    print(f"Frames: {args.frames}, imgsz: {args.imgsz}")
    print(f"Providers disponibles: {available}")

    results = []
    if args.compare or "DmlExecutionProvider" not in available:
        results.append(run_benchmark(model_path, ["CPUExecutionProvider"], args.frames, args.imgsz))
    if "DmlExecutionProvider" in available:
        results.append(run_benchmark(
            model_path, ["DmlExecutionProvider", "CPUExecutionProvider"], args.frames, args.imgsz
        ))

    print("\n" + "=" * 60)
    print(f"{'Provider':<28} {'FPS':>8} {'mean ms':>10} {'p95':>10} {'p99':>10}")
    print("=" * 60)
    for r in results:
        if not r["ok"]:
            print(f"{','.join(r['providers']):<28} ERROR: {r['error']}")
            continue
        print(f"{r['provider']:<28} {r['fps_avg']:>8.1f} {r['lat_ms_mean']:>10.2f} "
              f"{r['lat_ms_p95']:>10.2f} {r['lat_ms_p99']:>10.2f}")
    print("=" * 60)

    if len(results) == 2 and results[0]["ok"] and results[1]["ok"]:
        speedup = results[1]["fps_avg"] / max(0.1, results[0]["fps_avg"])
        print(f"\n[DirectML] vs [CPU]  speedup = {speedup:.2f}x")


if __name__ == "__main__":
    main()

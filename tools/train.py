"""
Fine-tuning de YOLO12 sobre datasets custom (placas, personas, etc.).

Hardware:
  - AMD Radeon RX 9070 XT en Windows: ROCm NO oficial -> PyTorch CPU
  - Por eso: `device=cpu` o `device=0` con torch-directml (experimental)
  - Para fine-tuning serio, idealmente WSL2 + ROCm o Linux nativo

Uso:
  python tools/train.py --data datasets/prepared/plates.yaml --model weights/yolo12n.pt --epochs 50
  python tools/train.py --task plates --epochs 100 --batch 8 --imgsz 640

Por qué Ultralytics y no custom loop:
  - Ya tiene augmentations, EMA, AMP, early stopping, lr-scheduling
  - Compatible con YOLOv8/9/10/11/12 sin cambios
  - Export final a ONNX incluido en el mismo flujo
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=None, help="Ruta al data.yaml. Si se omite y --task, se infiere.")
    p.add_argument("--task", choices=["plates", "persons"], default=None)
    p.add_argument("--model", default="weights/yolo12n.pt", help="Modelo base (.pt)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="cpu", help="cpu, 0 (GPU via directml), o id cuda")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--project", default="runs/train")
    p.add_argument("--name", default=None)
    p.add_argument("--patience", type=int, default=20, help="Early stopping patience")
    p.add_argument("--lr0", type=float, default=1e-3)
    p.add_argument("--lrf", type=float, default=1e-4)
    p.add_argument("--optimizer", default="auto", choices=["SGD", "Adam", "AdamW", "auto"])
    p.add_argument("--cos-lr", action="store_true", help="Cosine LR scheduler")
    p.add_argument("--close-mosaic", type=int, default=10, help="Desactivar mosaic N últimas epochs")
    p.add_argument("--amp", action="store_true", help="AMP mixed precision (solo en GPU)")
    p.add_argument("--resume", action="store_true", help="Resumir último training")
    p.add_argument("--export-onnx", action="store_true", help="Exportar ONNX al final")
    return p.parse_args()


def resolve_data_path(args) -> Path:
    if args.data:
        return Path(args.data)
    if args.task:
        candidate = ROOT / "datasets" / "prepared" / f"{args.task}.yaml"
        if not candidate.exists():
            print(f"ERROR: {candidate} no existe. Corré primero: python tools/prepare_data.py --task {args.task}")
            sys.exit(1)
        return candidate
    print("ERROR: pasá --data o --task")
    sys.exit(1)


def main():
    args = parse_args()
    data_path = resolve_data_path(args)
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"ERROR: modelo no encontrado: {model_path}")
        sys.exit(1)

    from ultralytics import YOLO
    print(f"[train] Modelo: {model_path}")
    print(f"[train] Data:   {data_path}")
    print(f"[train] Device: {args.device}  (AMD Windows sin ROCm -> CPU es lo normal)")

    model = YOLO(str(model_path))

    name = args.name or f"{model_path.stem}_{data_path.stem}_e{args.epochs}"
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=name,
        patience=args.patience,
        lr0=args.lr0,
        lrf=args.lrf,
        optimizer=args.optimizer,
        cos_lr=args.cos_lr,
        close_mosaic=args.close_mosaic,
        amp=args.amp,
        resume=args.resume,
        exist_ok=True,
        seed=42,
        verbose=True,
    )

    print(f"\n[train] Listo. Mejor modelo: runs/train/{name}/weights/best.pt")

    if args.export_onnx:
        print("[train] Exportando ONNX...")
        best = Path("runs/train") / name / "weights" / "best.pt"
        if best.exists():
            out = model.export(format="onnx", imgsz=args.imgsz, half=False, simplify=True,
                               opset=12)
            print(f"[train] ONNX: {out}")


if __name__ == "__main__":
    main()

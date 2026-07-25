"""
Muestra info del sistema relevante para inferencia YOLO:
  - GPU detectada por ORT (DirectML) y torch
  - Providers ONNX disponibles
  - Versiones de paquetes clave

Uso: python tools/info.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import platform
    print("=" * 60)
    print("Sistema")
    print("=" * 60)
    print(f"  OS:                {platform.platform()}")
    print(f"  Python:            {platform.python_version()}")
    print(f"  Processor:         {platform.processor() or 'N/A'}")

    try:
        import onnxruntime as ort
        print(f"\n  onnxruntime:       {ort.__version__}")
        print(f"  providers ORT:     {ort.get_available_providers()}")
    except Exception as e:
        print(f"  onnxruntime:       ERROR {e}")

    try:
        import torch
        print(f"\n  torch:             {torch.__version__}")
        print(f"    cuda available:  {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"    cuda version:    {torch.version.cuda}")
            print(f"    device count:    {torch.cuda.device_count()}")
            print(f"    device name:     {torch.cuda.get_device_name(0)}")
        if hasattr(torch.version, "hip") and torch.version.hip:
            print(f"    HIP version:     {torch.version.hip} (ROCm)")
    except Exception as e:
        print(f"  torch:             ERROR {e}")

    try:
        import ultralytics
        print(f"\n  ultralytics:       {ultralytics.__version__}")
    except Exception as e:
        print(f"  ultralytics:       ERROR {e}")

    try:
        import easyocr
        print(f"  easyocr:           {easyocr.__version__}")
    except Exception as e:
        print(f"  easyocr:           ERROR {e}")

    try:
        import cv2
        print(f"  opencv:            {cv2.__version__}")
    except Exception as e:
        print(f"  opencv:            ERROR {e}")

    # GPU física por WMI
    try:
        import subprocess
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion | Format-Table -AutoSize | Out-String"],
            text=True, timeout=10,
        )
        print("\nGPU(s) (WMI):")
        print(out)
    except Exception:
        pass

    # Modelos
    weights_dir = ROOT / "weights"
    print(f"\nModelos en {weights_dir}:")
    for f in sorted(weights_dir.iterdir()):
        if f.is_file():
            print(f"  {f.name}  ({f.stat().st_size / 1024 / 1024:.1f} MB)")

    print()


if __name__ == "__main__":
    main()

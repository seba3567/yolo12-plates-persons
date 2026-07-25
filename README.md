# YOLO12 — Detector de placas + personas (AMD-optimized)

Detector moderno y entrenable de **patentes/placas** y **personas** con YOLO12,
optimizado desde el primer momento para **AMD Radeon** en Windows via
**ONNX Runtime + DirectML**.

## ¿Por qué ONNX + DirectML?

ROCm (soporte oficial de AMD) **no funciona en Windows para RDNA3 (RX 9070 XT)**,
solo en WSL2. ONNX Runtime con `DmlExecutionProvider` usa DirectX 12 y
**explota la GPU AMD en Windows nativo** — mismo código corre en NVIDIA, Intel
y AMD sin cambios.

## Estado actual

- **Inferencia**: ✅ funcionando en CPU + DirectML (AMD RX 9070 XT)
- **Modelos**: ✅ YOLO12n (FP32/FP16) + YOLO12s exportados a ONNX
- **Detector de personas**: ✅ con tracking IoU propio (sin dependencias extra)
- **Lector de placas**: ✅ pipeline completo (YOLO12 vehículos + EasyOCR + validación de patrón chileno por default)
- **Fine-tuning**: ✅ listo (Ultralytics trainer, datasets descomprimibles con un comando)
- **Benchmark**: ver abajo

## Benchmark — RX 9070 XT (DirectML) vs CPU

`yolo12n` con `tools/benchmark.py` (200 frames sintéticos, imgsz=640):

| Provider | FPS | mean ms | p95 ms | p99 ms |
|----------|----:|--------:|-------:|-------:|
| CPU (Ryzen 7 5700X3D) | ~26 | ~38 | ~40 | ~42 |
| **DirectML (RX 9070 XT) FP32** | **~95** | **~10.5** | **~12.2** | **~12.5** |
| **DirectML (RX 9070 XT) FP16** | **~100** | **~10.0** | **~11.2** | **~11.9** |

**Speedup GPU vs CPU: ~3.6x (FP32) — ~3.9x (FP16)**. Probado y verificado.

## Estructura

```
yolo12 y training/
├── src/
│   ├── detector.py           # YOLODetector base (DirectML + CPU)
│   ├── plate_reader.py       # Pipeline placas: detección + OCR + patrón
│   ├── person_detector.py    # Personas + tracking IoU
│   ├── infer_image.py        # CLI para imagen / video
│   └── webcam.py             # Demo en vivo
├── tools/
│   ├── export_onnx.py        # Export .pt -> .onnx (FP32/FP16, simplify, dynamic)
│   ├── train.py              # Fine-tuning con Ultralytics
│   ├── prepare_data.py       # Descomprime zips de Roboflow
│   ├── benchmark.py          # CPU vs DirectML
│   └── info.py               # Info de sistema
├── weights/                  # .pt + .onnx
├── datasets/
│   ├── raw/                  # Zips descomprimidos
│   └── prepared/             # Splits unificados
├── samples/                  # Imágenes de prueba
├── runs/                     # Salidas de training
├── requirements.txt
└── .gitignore
```

## Quickstart

### 1. Setup

```powershell
cd "C:\Users\sebas\OneDrive\Escritorio\yiki\yolo12 y training"
python -m venv .venv-amd
.\.venv-amd\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Verificá tu hardware

```powershell
python tools/info.py
# Tiene que listar: DmlExecutionProvider
```

### 3. Inferencia sobre una imagen

```powershell
# Placas + personas, default FP16
python -m src.infer_image -i samples\bus.jpg -o out.jpg --task all

# Solo personas, en CPU forzado
python -m src.infer_image -i samples\zidane.jpg -o out.jpg --task persons --no-show
```

### 4. Demo en vivo (webcam)

```powershell
python -m src.webcam --camera 0
# Teclas: q=salir  p=pausa  s=screenshot
```

### 5. Benchmark

```powershell
python tools\benchmark.py --model weights\yolo12n_fp16.onnx --frames 200 --compare
```

### 6. Fine-tuning con tus datasets

Los `.zip` ya están en el directorio raíz (Roboflow YOLOv12 format):

```powershell
# 1) Descomprimir y unificar
python tools\prepare_data.py --task plates
python tools\prepare_data.py --task persons

# 2) Editá datasets/prepared/plates.yaml con los paths correctos
#    (y mergé los splits si usaste varios zips)

# 3) Entrenar
python tools\train.py --task plates --epochs 50 --batch 8 --device cpu
```

> **Nota AMD**: en Windows el fine-tuning corre en CPU (ROCm no soportado
> oficialmente). Para entrenar con GPU AMD andá a **WSL2** con ROCm, o
> directamente a Linux. La inferencia (ONNX+DirectML) sí es full-GPU en Windows.

## Datasets disponibles (ya descargados)

| Zip | Uso | Notas |
|-----|-----|-------|
| `IA - Placas de Carro.v4-slim-shady.yolov12.zip` | Placas | dataset principal |
| `Patentes Chile.v4i.yolov12.zip` | Placas CL | formato moderno |
| `Patentes Chile.v1i.yolov12.zip` | Placas CL | formato antiguo |
| `Patentes chilenas.v1i.yolov12.zip` | Placas CL | |
| `patentes.v2i.yolov12.zip` | Placas | |
| `patentes.v3i.yolov12.zip` | Placas | |
| `people.v1i.yolov12.zip` | Personas | 576 MB — modelo fino de personas |
| `Delitos.v1i.yolov12.zip` | Otros | delitos |
| `detector de encerronas.v1i.yolov12.zip` | Otros | encerronas |
| `Senaleticas chile.v1i.yolov12.zip` | Otros | señaléticas |

## Decisiones de diseño

### ¿Por qué YOLO12?
- Última versión de Ultralytics (release 8.4+)
- Mejor relación precisión/latencia que YOLOv8/v11
- Misma API de export / fine-tuning / inferencia

### ¿Por qué EasyOCR y no PaddleOCR?
- Compatible con Python 3.14 (PaddlePaddle todavía no)
- Multilenguaje out-of-the-box (`en` + `es` por default)
- Para producción real con patentes chilenas: recomiendo
  fine-tunear un modelo CRNN/PaddleOCR sobre las patentes chilenas

### ¿Por qué no usar el exporter "nms-included" de Ultralytics?
El export con NMS embebido genera un grafo con `EfficientNMS_TRT` que NO anda
bien en DirectML. Por eso el `YOLODetector` parsea la salida cruda (1, 84, 8400)
y aplica NMS en CPU (NumPy) — es rápido porque las detecciones pre-NMS son ~3-30.

### Patrones de patente soportados
Por default Chile (formato antiguo y Mercosur). Configurable via
`--pattern chile|argentina|brasil|generico|auto|off`. El "auto" prueba varios
en orden.

## TODO / próximos pasos

- [ ] Fine-tunear modelo de placas con el dataset `IA - Placas de Carro` (cuando
      se decida el formato target)
- [ ] Fine-tunear modelo de personas con `people.v1i.yolov12.zip`
- [ ] Soporte cámara IP / RTSP
- [ ] Endpoint HTTP (FastAPI) para integrar con otros sistemas
- [ ] Tracking ByteTrack (vs IoU actual) para escenas densas
- [ ] Quantización INT8 con onnxruntime quantization

## Licencia

MIT — usá como quieras.

---

**Hecho para**: AMD Ryzen 7 5700X3D + Radeon RX 9070 XT, Windows 11, Python 3.14.
**Stack**: Ultralytics 8.4 · PyTorch 2.13 CPU · ONNX Runtime 1.24 + DirectML · EasyOCR 1.7 · OpenCV 5.0.

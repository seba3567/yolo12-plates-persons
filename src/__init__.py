"""src package — YOLO12 detector de placas + personas, optimizado para AMD."""
from .detector import COCO_CLASSES, VEHICLE_CLASSES, Detection, PredictResult, YOLODetector
from .person_detector import PersonDetector, PersonFrame, TrackedPerson
from .plate_reader import PlateReader, PlateResult
from .plate_reader_fine import PlateReaderFine

__all__ = [
    "YOLODetector",
    "Detection",
    "PredictResult",
    "COCO_CLASSES",
    "VEHICLE_CLASSES",
    "PlateReader",
    "PlateResult",
    "PlateReaderFine",
    "PersonDetector",
    "PersonFrame",
    "TrackedPerson",
]

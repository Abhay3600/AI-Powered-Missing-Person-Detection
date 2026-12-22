"""Factory functions producing detector and face engine instances."""

from app.config import Settings
from app.services.detector import YoloDetector
from app.services.face_engine import InsightFaceEngine
from app.services.interfaces import Detector, FaceEngine


def build_detector(settings: Settings) -> Detector:
    """Build an unloaded YoloDetector instance."""
    return YoloDetector(settings)


def build_face_engine(settings: Settings) -> FaceEngine:
    """Build an unloaded InsightFaceEngine instance."""
    return InsightFaceEngine(settings)

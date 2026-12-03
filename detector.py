"""Object detection and per-frame proctoring rule evaluation using local YOLO."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

import config


@dataclass(frozen=True)
class Detection:
    """Single filtered object detection on a video frame."""

    class_id: int
    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    area_ratio: float


@dataclass
class FrameDetectionResult:
    """Detection outputs, trigger evaluation, and optional annotated frame."""

    detections: List[Detection] = field(default_factory=list)
    triggers: List[str] = field(default_factory=list)
    counts: Dict[str, int] = field(default_factory=dict)
    max_confidence_by_trigger: Dict[str, Optional[float]] = field(default_factory=dict)
    annotated_frame: Optional[np.ndarray] = None


class ProctorDetector:
    """Wraps YOLO inference, class/area filtering, trigger checks, and bounding-box drawing."""

    def __init__(
        self,
        model_path: str = config.MODEL_PATH,
        imgsz: int = config.INFERENCE_IMGSZ,
        device: Optional[str] = None,
    ) -> None:
        self.model_path = model_path
        self.imgsz = imgsz
        self.device = device
        self.target_class_ids: List[int] = list(config.TARGET_CLASSES.keys())
        self.model = YOLO(self.model_path)

    def infer(
        self,
        frame: np.ndarray,
        confidence_overrides: Optional[Dict[int, float]] = None,
    ) -> FrameDetectionResult:
        """Run YOLO inference only (without drawing) and return filtered detections + triggers."""
        if frame is None or frame.size == 0:
            raise ValueError("Input frame must be a non-empty numpy ndarray.")

        frame_height, frame_width = frame.shape[:2]
        frame_area = float(frame_height * frame_width)

        # Gabungkan threshold default dengan override slider dari UI
        thresholds = dict(config.CLASS_CONFIDENCE_THRESHOLDS)
        if confidence_overrides:
            thresholds.update(confidence_overrides)
        min_yolo_conf = min(thresholds.values())

        # Inferensi YOLO pada resolusi INFERENCE_IMGSZ khusus target class COCO
        predict_kwargs = {
            "source": frame,
            "conf": min_yolo_conf,
            "imgsz": self.imgsz,
            "classes": self.target_class_ids,
            "verbose": False,
        }
        if self.device is not None:
            predict_kwargs["device"] = self.device

        results = self.model.predict(**predict_kwargs)
        detections = self._filter_results(
            results, frame_width, frame_height, frame_area, thresholds
        )
        triggers, counts, max_conf = self.evaluate_triggers(detections)

        return FrameDetectionResult(
            detections=detections,
            triggers=triggers,
            counts=counts,
            max_confidence_by_trigger=max_conf,
        )

    def detect(
        self,
        frame: np.ndarray,
        draw: bool = True,
        confidence_overrides: Optional[Dict[int, float]] = None,
    ) -> FrameDetectionResult:
        """Convenience helper: run inference and optionally return annotated frame."""
        result = self.infer(frame, confidence_overrides=confidence_overrides)
        if draw:
            result.annotated_frame = self.draw_annotations(frame, result.detections)
        return result

    def _filter_results(
        self,
        results,
        frame_width: int,
        frame_height: int,
        frame_area: float,
        thresholds: Optional[Dict[int, float]] = None,
    ) -> List[Detection]:
        """Apply class whitelist, per-class confidence thresholds, and person area filter."""
        filtered: List[Detection] = []
        if not results or frame_area <= 0.0:
            return filtered

        active_thresholds = thresholds or config.CLASS_CONFIDENCE_THRESHOLDS
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return filtered

        xyxy_list = boxes.xyxy.cpu().numpy()
        cls_list = boxes.cls.cpu().numpy().astype(int)
        conf_list = boxes.conf.cpu().numpy().astype(float)

        # Filter class target, confidence per class, dan luas area person >= 5%
        for coords, class_id, confidence in zip(xyxy_list, cls_list, conf_list):
            if class_id not in config.TARGET_CLASSES:
                continue

            min_conf = active_thresholds.get(class_id, 1.0)
            if confidence < min_conf:
                continue

            x1 = int(max(0, min(frame_width, round(float(coords[0])))))
            y1 = int(max(0, min(frame_height, round(float(coords[1])))))
            x2 = int(max(0, min(frame_width, round(float(coords[2])))))
            y2 = int(max(0, min(frame_height, round(float(coords[3])))))

            bbox_area = float(max(0, x2 - x1) * max(0, y2 - y1))
            area_ratio = bbox_area / frame_area

            # Abaikan deteksi person terlalu kecil (misalnya foto/poster di tembok)
            if class_id == config.CLASS_ID_PERSON and area_ratio < config.PERSON_MIN_AREA_RATIO:
                continue

            filtered.append(
                Detection(
                    class_id=int(class_id),
                    label=config.TARGET_CLASSES[int(class_id)],
                    confidence=float(confidence),
                    bbox=(x1, y1, x2, y2),
                    area_ratio=area_ratio,
                )
            )

        return filtered

    @staticmethod
    def evaluate_triggers(
        detections: Sequence[Detection],
    ) -> Tuple[List[str], Dict[str, int], Dict[str, Optional[float]]]:
        """Evaluate per-frame proctoring violation triggers from filtered detections."""
        counts: Dict[str, int] = {label: 0 for label in config.TARGET_CLASSES.values()}
        confs_by_class: Dict[int, List[float]] = {cid: [] for cid in config.TARGET_CLASSES}

        for det in detections:
            if det.class_id in confs_by_class:
                counts[det.label] = counts.get(det.label, 0) + 1
                confs_by_class[det.class_id].append(det.confidence)

        triggers: List[str] = []
        max_conf: Dict[str, Optional[float]] = {}

        # Cek pelanggaran cell_phone dan book
        if confs_by_class[config.CLASS_ID_CELL_PHONE]:
            triggers.append(config.VIOLATION_CELL_PHONE)
            max_conf[config.VIOLATION_CELL_PHONE] = max(
                confs_by_class[config.CLASS_ID_CELL_PHONE]
            )

        if confs_by_class[config.CLASS_ID_BOOK]:
            triggers.append(config.VIOLATION_BOOK)
            max_conf[config.VIOLATION_BOOK] = max(confs_by_class[config.CLASS_ID_BOOK])

        # Cek jumlah peserta: > 1 (multiple_persons) atau 0 (no_person)
        person_count = len(confs_by_class[config.CLASS_ID_PERSON])
        if person_count > 1:
            triggers.append(config.VIOLATION_MULTIPLE_PERSONS)
            max_conf[config.VIOLATION_MULTIPLE_PERSONS] = max(
                confs_by_class[config.CLASS_ID_PERSON]
            )
        elif person_count == 0:
            triggers.append(config.VIOLATION_NO_PERSON)
            max_conf[config.VIOLATION_NO_PERSON] = None

        # Cek layar tambahan: gabungan tv + laptop > 1
        screen_confs = (
            confs_by_class[config.CLASS_ID_TV] + confs_by_class[config.CLASS_ID_LAPTOP]
        )
        if len(screen_confs) > 1:
            triggers.append(config.VIOLATION_EXTRA_SCREEN)
            max_conf[config.VIOLATION_EXTRA_SCREEN] = max(screen_confs)

        return triggers, counts, max_conf

    @staticmethod
    def draw_annotations(frame: np.ndarray, detections: Sequence[Detection]) -> np.ndarray:
        """Draw bounding boxes and confidence labels on a copy of the frame and return it."""
        annotated = frame.copy()
        if not detections:
            return annotated

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        thickness = 2

        # Gambar kotak dan label confidence untuk setiap objek terdeteksi
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = config.CLASS_COLORS_BGR.get(det.class_id, (255, 255, 255))

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            label_text = f"{det.label} {det.confidence:.2f}"
            (text_w, text_h), baseline = cv2.getTextSize(
                label_text, font, font_scale, thickness
            )
            bg_y1 = max(0, y1 - text_h - baseline - 6)
            bg_y2 = max(text_h + baseline + 6, y1)
            bg_x2 = min(annotated.shape[1], x1 + text_w + 8)

            cv2.rectangle(annotated, (x1, bg_y1), (bg_x2, bg_y2), color, -1)
            cv2.putText(
                annotated,
                label_text,
                (x1 + 4, bg_y2 - baseline - 3),
                font,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA,
            )

        return annotated

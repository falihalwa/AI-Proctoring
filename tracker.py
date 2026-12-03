"""Temporal violation tracking, cooldown handling, evidence capture, and JSON logging."""

from collections import deque
from datetime import datetime
import json
from pathlib import Path
import threading
import time
from typing import Any, Deque, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

import config


class ViolationTracker:
    """Tracks per-frame violation triggers over a sliding window and records confirmed events."""

    def __init__(
        self,
        window_size: int = config.SLIDING_WINDOW_FRAMES,
        window_seconds: float = config.SLIDING_WINDOW_SECONDS,
        min_occurrences: int = config.MIN_VIOLATION_OCCURRENCES,
        min_occurrences_by_violation: Optional[Dict[str, int]] = None,
        instant_confidence_by_violation: Optional[Dict[str, float]] = None,
        cooldown_seconds: float = config.COOLDOWN_SECONDS,
        evidence_dir: Path = config.EVIDENCE_DIR,
        log_path: Path = config.VIOLATIONS_LOG_PATH,
        violation_types: Iterable[str] = config.VIOLATION_TYPES,
    ) -> None:
        self.window_size = window_size
        self.window_seconds = window_seconds
        self.min_occurrences = min_occurrences
        self.min_occurrences_by_violation = (
            dict(config.MIN_OCCURRENCES_BY_VIOLATION)
            if min_occurrences_by_violation is None
            else dict(min_occurrences_by_violation)
        )
        self.instant_confidence_by_violation = (
            dict(config.INSTANT_CONFIDENCE_BY_VIOLATION)
            if instant_confidence_by_violation is None
            else dict(instant_confidence_by_violation)
        )
        self.cooldown_seconds = cooldown_seconds
        self.evidence_dir = Path(evidence_dir)
        self.log_path = Path(log_path)
        self.violation_types: Tuple[str, ...] = tuple(violation_types)
        self._lock = threading.RLock()

        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

        # Sliding window per jenis pelanggaran: menyimpan (timestamp, triggered_bool)
        self.windows: Dict[str, Deque[Tuple[float, bool]]] = {
            v_type: deque(maxlen=self.window_size) for v_type in self.violation_types
        }
        self.last_logged_time: Dict[str, float] = {}

    def update(
        self,
        triggers: Iterable[str],
        frame: np.ndarray,
        timestamp: Optional[float] = None,
        details: Optional[Dict[str, Any]] = None,
        confidences: Optional[Dict[str, Optional[float]]] = None,
    ) -> List[Dict[str, Any]]:
        """Update sliding windows with current frame triggers and log confirmed violations."""
        with self._lock:
            now = time.time() if timestamp is None else float(timestamp)
            active_triggers = set(triggers)
            conf_map = confidences or {}

            # Pastikan setiap jenis trigger memiliki deque sliding window
            for v_type in active_triggers:
                if v_type not in self.windows:
                    self.windows[v_type] = deque(maxlen=self.window_size)

            confirmed_events: List[Dict[str, Any]] = []

            # Evaluasi sliding window, syarat khusus cell_phone, dan cek cooldown
            for v_type, window in self.windows.items():
                is_triggered = v_type in active_triggers
                window.append((now, is_triggered))

                # Buang sampel yang sudah lewat dari rentang waktu sliding window
                while window and (now - window[0][0]) > self.window_seconds:
                    window.popleft()

                occurrences = sum(1 for _, hit in window if hit)
                if not is_triggered:
                    continue

                raw_conf = conf_map.get(v_type)
                conf_float = float(raw_conf) if raw_conf is not None else None

                # Cek apakah memenuhi jumlah kemunculan minimum atau valid instan (conf tinggi)
                required_occurrences = self.min_occurrences_by_violation.get(
                    v_type, self.min_occurrences
                )
                instant_conf = self.instant_confidence_by_violation.get(v_type)
                is_instant_valid = (
                    conf_float is not None
                    and instant_conf is not None
                    and conf_float >= instant_conf
                )

                if occurrences < required_occurrences and not is_instant_valid:
                    continue

                # Cek cooldown 10 detik sebelum menyimpan screenshot & log
                if not self._is_cooldown_elapsed(v_type, now):
                    continue

                conf_value = round(conf_float, 4) if conf_float is not None else None
                evidence_file = self._save_evidence(frame, v_type, now)
                event_record = {
                    "timestamp": datetime.fromtimestamp(now).isoformat(timespec="seconds"),
                    "epoch": round(now, 3),
                    "violation_type": v_type,
                    "confidence": conf_value,
                    "occurrences_in_window": occurrences,
                    "window_size": self.window_size,
                    "evidence_path": self._format_evidence_path(evidence_file),
                    "details": details or {},
                }

                self._append_log(event_record)
                self.last_logged_time[v_type] = now
                confirmed_events.append(event_record)

            return confirmed_events

    def _is_cooldown_elapsed(self, violation_type: str, now: float) -> bool:
        """Return True if cooldown has expired or this violation has never been logged."""
        last_ts = self.last_logged_time.get(violation_type)
        if last_ts is None:
            return True
        return (now - last_ts) >= self.cooldown_seconds

    def _save_evidence(
        self,
        frame: np.ndarray,
        violation_type: str,
        timestamp: float,
    ) -> Path:
        """Save annotated evidence frame to the evidence directory."""
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        dt_str = datetime.fromtimestamp(timestamp).strftime("%Y%m%d_%H%M%S_%f")
        filename = f"{dt_str}_{violation_type}.jpg"
        output_path = self.evidence_dir / filename

        success = cv2.imwrite(str(output_path), frame)
        if not success:
            raise RuntimeError(f"Failed to save evidence screenshot to {output_path}")
        return output_path

    def _format_evidence_path(self, evidence_file: Path) -> str:
        """Return project-relative path when inside BASE_DIR, otherwise absolute string."""
        try:
            return evidence_file.resolve().relative_to(config.BASE_DIR.resolve()).as_posix()
        except ValueError:
            return evidence_file.as_posix()

    def _append_log(self, event_record: Dict[str, Any]) -> None:
        """Append a confirmed violation record to the JSON log file."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        logs = self.get_violation_logs()
        logs.append(event_record)

        temp_path = self.log_path.with_suffix(".json.tmp")
        with temp_path.open("w", encoding="utf-8") as fh:
            json.dump(logs, fh, indent=2, ensure_ascii=False)
        temp_path.replace(self.log_path)

    def get_violation_logs(self) -> List[Dict[str, Any]]:
        """Read existing violation logs from disk safely."""
        with self._lock:
            if not self.log_path.exists():
                return []

            raw = self.log_path.read_text(encoding="utf-8").strip()
            if not raw:
                return []

            data = json.loads(raw)
            if not isinstance(data, list):
                raise ValueError(
                    f"Expected JSON array in {self.log_path}, got {type(data).__name__}"
                )
            return data

    def get_window_counts(self) -> Dict[str, int]:
        """Return current positive occurrence count inside each violation's sliding window."""
        with self._lock:
            return {
                v_type: sum(1 for _, hit in window if hit)
                for v_type, window in self.windows.items()
            }

    def reset(self) -> None:
        """Clear all sliding windows and cooldown timers (does not delete saved files)."""
        with self._lock:
            for window in self.windows.values():
                window.clear()
            self.last_logged_time.clear()

    def clear_all(self) -> None:
        """Reset state, delete saved evidence images, and clear violations log file."""
        with self._lock:
            # Reset sliding window & cooldown di memori
            self.reset()

            # Hapus seluruh file gambar bukti di folder evidence/
            if self.evidence_dir.exists():
                for item in self.evidence_dir.iterdir():
                    if item.is_file():
                        item.unlink(missing_ok=True)

            # Kosongkan file log pelanggaran
            if self.log_path.exists():
                self.log_path.write_text("[]", encoding="utf-8")

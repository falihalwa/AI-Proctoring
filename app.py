"""Streamlit Proctor Dashboard for the 100% local AI Proctoring MVP."""

from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional

import cv2
import streamlit as st

import config
from detector import ProctorDetector
from tracker import ViolationTracker

# Label tampilan untuk setiap jenis pelanggaran
VIOLATION_LABELS: Dict[str, str] = {
    config.VIOLATION_CELL_PHONE: "HP Terdeteksi (cell_phone)",
    config.VIOLATION_BOOK: "Buku / Catatan (book)",
    config.VIOLATION_MULTIPLE_PERSONS: "Lebih dari 1 Orang (multiple_persons)",
    config.VIOLATION_NO_PERSON: "Peserta Tidak Terlihat (no_person)",
    config.VIOLATION_EXTRA_SCREEN: "Layar Tambahan (extra_screen)",
}

st.set_page_config(page_title="AI Proctoring Dashboard", layout="wide")


# Cache model YOLO agar hanya diload sekali selama aplikasi berjalan
@st.cache_resource
def load_detector() -> ProctorDetector:
    return ProctorDetector()


# Inisialisasi seluruh state aplikasi di session_state
def init_session_state() -> None:
    defaults = {
        "is_monitoring": False,
        "prev_mode": "Live Webcam",
        "prev_camera_index": 0,
        "video_cap": None,
        "worker_thread": None,
        "worker_stop_event": None,
        "uploaded_video_path": None,
        "uploaded_video_sig": None,
        "video_frame_pos": 0,
        "actual_fps": 0.0,
        "active_triggers": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if "tracker" not in st.session_state:
        st.session_state["tracker"] = ViolationTracker()


# Hentikan background thread inferensi dengan bersih
def stop_worker() -> None:
    stop_event = st.session_state.get("worker_stop_event")
    worker = st.session_state.get("worker_thread")

    if stop_event is not None:
        stop_event.set()
    if worker is not None and worker.is_alive():
        worker.join(timeout=3.0)

    st.session_state["worker_stop_event"] = None
    st.session_state["worker_thread"] = None


# Lepas resource cv2.VideoCapture dengan aman
def release_capture() -> None:
    cap = st.session_state.get("video_cap")
    if cap is not None:
        if cap.isOpened():
            cap.release()
        st.session_state["video_cap"] = None


# Simpan file video yang diupload ke file temporer lokal untuk dibaca OpenCV
def save_uploaded_video(uploaded_file) -> Optional[str]:
    if uploaded_file is None:
        return None

    file_sig = (uploaded_file.name, uploaded_file.size)
    if st.session_state["uploaded_video_sig"] == file_sig and st.session_state["uploaded_video_path"]:
        if Path(st.session_state["uploaded_video_path"]).exists():
            return st.session_state["uploaded_video_path"]

    # Hapus file temporer lama sebelum membuat yang baru
    old_path = st.session_state.get("uploaded_video_path")
    if old_path and Path(old_path).exists():
        Path(old_path).unlink(missing_ok=True)

    suffix = Path(uploaded_file.name).suffix or ".mp4"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(uploaded_file.getbuffer())
    tmp.close()

    st.session_state["uploaded_video_path"] = tmp.name
    st.session_state["uploaded_video_sig"] = file_sig
    st.session_state["video_frame_pos"] = 0
    return tmp.name


# Background worker: jalankan inferensi YOLO & update tracker tepat pada 2 FPS
def run_inference_worker(
    detector: ProctorDetector,
    tracker: ViolationTracker,
    shared: Dict[str, Any],
    lock: threading.Lock,
    stop_event: threading.Event,
    confidence_overrides: Dict[int, float],
) -> None:
    interval = config.INFERENCE_INTERVAL_SECONDS  # 0.5 detik (2 FPS)
    last_processed_seq = -1

    while not stop_event.is_set():
        cycle_start = time.perf_counter()

        # Ambil salinan frame terbaru dari main loop secara thread-safe
        frame_to_infer = None
        with lock:
            if shared["latest_frame"] is not None and shared["frame_seq"] != last_processed_seq:
                frame_to_infer = shared["latest_frame"].copy()
                last_processed_seq = shared["frame_seq"]

        if frame_to_infer is not None:
            try:
                # Jalankan inferensi YOLO pada resolusi INFERENCE_IMGSZ (960)
                infer_start = time.perf_counter()
                result = detector.infer(
                    frame_to_infer,
                    confidence_overrides=confidence_overrides,
                )
                infer_ms = (time.perf_counter() - infer_start) * 1000.0

                # Gambar bounding box pada frame inferensi untuk bukti pelanggaran
                evidence_frame = detector.draw_annotations(frame_to_infer, result.detections)

                # Evaluasi sliding window, aturan instan cell_phone, dan cooldown
                new_events = tracker.update(
                    triggers=result.triggers,
                    frame=evidence_frame,
                    details={"counts": result.counts},
                    confidences=result.max_confidence_by_trigger,
                )

                # Simpan hasil deteksi terbaru agar main loop langsung menggambar ulang
                with lock:
                    shared["last_result"] = result
                    shared["inference_ms"] = infer_ms
                    if new_events:
                        shared["evidence_version"] += 1
            except Exception as exc:
                with lock:
                    shared["error"] = str(exc)

        # Tunggu sisa interval 0.5 detik; langsung bangun jika tombol Stop ditekan
        elapsed = time.perf_counter() - cycle_start
        remaining = interval - elapsed
        if remaining > 0:
            stop_event.wait(timeout=remaining)


# Render banner indikator status besar (AMAN hijau / MENCURIGAKAN merah)
def render_status_banner(placeholder, active_triggers: List[str], is_monitoring: bool) -> None:
    if not is_monitoring:
        placeholder.markdown(
            """
            <div style="background-color:#334155; color:#ffffff; padding:16px 20px;
                        border-radius:10px; text-align:center; margin-bottom:12px;">
                <div style="font-size:24px; font-weight:700; letter-spacing:1px;">STANDBY</div>
                <div style="font-size:14px; opacity:0.9;">Klik Start Monitoring untuk memulai pengawasan</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    if active_triggers:
        trigger_text = ", ".join(VIOLATION_LABELS.get(t, t) for t in active_triggers)
        placeholder.markdown(
            f"""
            <div style="background-color:#dc2626; color:#ffffff; padding:16px 20px;
                        border-radius:10px; text-align:center; margin-bottom:12px;">
                <div style="font-size:28px; font-weight:800; letter-spacing:1px;">MENCURIGAKAN</div>
                <div style="font-size:15px; font-weight:500; margin-top:4px;">
                    Pelanggaran aktif: {trigger_text}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        placeholder.markdown(
            """
            <div style="background-color:#16a34a; color:#ffffff; padding:16px 20px;
                        border-radius:10px; text-align:center; margin-bottom:12px;">
                <div style="font-size:28px; font-weight:800; letter-spacing:1px;">AMAN</div>
                <div style="font-size:15px; font-weight:500; margin-top:4px;">
                    Tidak ada pelanggaran aktif terdeteksi
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# Render daftar bukti pelanggaran terbaru di kolom kanan
def render_evidence_feed(placeholder, logs: List[dict]) -> None:
    with placeholder.container():
        if not logs:
            st.info("Belum ada pelanggaran tercatat.")
            return

        # Tampilkan pelanggaran terbaru di posisi paling atas
        for entry in reversed(logs):
            v_type = entry.get("violation_type", "unknown")
            label = VIOLATION_LABELS.get(v_type, v_type)
            timestamp = entry.get("timestamp", "-")
            conf = entry.get("confidence")
            conf_text = f"{conf:.2f}" if isinstance(conf, (int, float)) else "N/A"

            with st.container(border=True):
                st.markdown(f"**{label}**")
                st.caption(f"Waktu: {timestamp} | Confidence: {conf_text}")

                raw_path = entry.get("evidence_path", "")
                if raw_path:
                    img_path = Path(raw_path)
                    if not img_path.is_absolute():
                        img_path = config.BASE_DIR / img_path
                    if img_path.exists():
                        st.image(str(img_path), width="stretch")
                    else:
                        st.caption("File gambar bukti tidak ditemukan.")


# ==================== Setup State & Komponen Inti ====================
init_session_state()
detector = load_detector()
tracker: ViolationTracker = st.session_state["tracker"]

st.title("AI Proctoring Dashboard")

# ==================== Sidebar: Mode, Slider, dan Kontrol ====================
with st.sidebar:
    st.header("Pengaturan Monitor")

    # Pilihan mode input
    input_mode = st.radio(
        "Mode Input",
        options=["Live Webcam", "Upload Video"],
        index=0,
    )

    # Hentikan thread dan lepas kamera saat pengguna berpindah mode
    if input_mode != st.session_state["prev_mode"]:
        stop_worker()
        release_capture()
        st.session_state["is_monitoring"] = False
        st.session_state["active_triggers"] = []
        st.session_state["actual_fps"] = 0.0
        st.session_state["video_frame_pos"] = 0
        st.session_state["prev_mode"] = input_mode

    # Pilih sumber kamera (Live Webcam) atau upload file video (Upload Video)
    camera_index: int = 0
    uploaded_video_path: Optional[str] = None
    if input_mode == "Live Webcam":
        camera_index = st.selectbox(
            "Sumber Kamera",
            options=[0, 1, 2, 3],
            index=0,
            format_func=lambda idx: (
                "Kamera 0 (Default / Laptop)"
                if idx == 0
                else "Kamera 1 (Phone Link / Eksternal)"
                if idx == 1
                else f"Kamera {idx}"
            ),
        )

        # Hentikan thread dan lepas kamera lama saat pengguna mengganti index kamera
        if camera_index != st.session_state["prev_camera_index"]:
            stop_worker()
            release_capture()
            st.session_state["is_monitoring"] = False
            st.session_state["active_triggers"] = []
            st.session_state["actual_fps"] = 0.0
            st.session_state["prev_camera_index"] = camera_index
    else:
        uploaded_file = st.file_uploader(
            "Upload Video (.mp4, .avi)",
            type=["mp4", "avi"],
        )
        uploaded_video_path = save_uploaded_video(uploaded_file)

    st.divider()
    st.subheader("Confidence Threshold (Real-time)")

    # Slider dinamis untuk mengubah threshold per class secara real-time
    cell_phone_conf = st.slider(
        "Cell Phone (ID 67)",
        min_value=0.10,
        max_value=0.95,
        value=float(config.CLASS_CONFIDENCE_THRESHOLDS[config.CLASS_ID_CELL_PHONE]),
        step=0.05,
    )
    book_conf = st.slider(
        "Book (ID 73)",
        min_value=0.10,
        max_value=0.95,
        value=float(config.CLASS_CONFIDENCE_THRESHOLDS[config.CLASS_ID_BOOK]),
        step=0.05,
    )
    person_conf = st.slider(
        "Person (ID 0)",
        min_value=0.10,
        max_value=0.95,
        value=float(config.CLASS_CONFIDENCE_THRESHOLDS[config.CLASS_ID_PERSON]),
        step=0.05,
    )

    confidence_overrides: Dict[int, float] = {
        config.CLASS_ID_CELL_PHONE: cell_phone_conf,
        config.CLASS_ID_BOOK: book_conf,
        config.CLASS_ID_PERSON: person_conf,
    }

    st.divider()

    # Tombol Start / Stop Monitoring
    btn_col1, btn_col2 = st.columns(2)
    start_clicked = btn_col1.button(
        "Start Monitoring",
        type="primary",
        width="stretch",
        disabled=st.session_state["is_monitoring"],
    )
    stop_clicked = btn_col2.button(
        "Stop Monitoring",
        width="stretch",
        disabled=not st.session_state["is_monitoring"],
    )

    # Tombol Clear Logs & Evidence
    clear_clicked = st.button("Clear Logs & Evidence", width="stretch")

    if start_clicked:
        if input_mode == "Upload Video" and not uploaded_video_path:
            st.warning("Silakan upload file video (.mp4 / .avi) terlebih dahulu.")
        else:
            st.session_state["is_monitoring"] = True
            st.rerun()

    if stop_clicked:
        stop_worker()
        release_capture()
        st.session_state["is_monitoring"] = False
        st.session_state["active_triggers"] = []
        st.session_state["actual_fps"] = 0.0
        st.rerun()

    if clear_clicked:
        tracker.clear_all()
        st.session_state["active_triggers"] = []
        st.success("Log pelanggaran dan folder evidence berhasil dibersihkan.")


# ==================== Layout Utama 2 Kolom ====================
col_monitor, col_evidence = st.columns([2, 1], gap="large")

with col_monitor:
    st.subheader("Monitor")
    status_placeholder = st.empty()
    video_placeholder = st.empty()

    metric_col1, metric_col2 = st.columns(2)
    fps_placeholder = metric_col1.empty()
    total_placeholder = metric_col2.empty()

with col_evidence:
    st.subheader("Evidence Feed")
    evidence_placeholder = st.empty()

# Render tampilan awal sebelum loop monitoring berjalan
current_logs = tracker.get_violation_logs()
render_status_banner(
    status_placeholder,
    st.session_state["active_triggers"],
    st.session_state["is_monitoring"],
)
fps_placeholder.metric("FPS Aktual", f"{st.session_state['actual_fps']:.1f} FPS")
total_placeholder.metric("Total Pelanggaran", len(current_logs))
render_evidence_feed(evidence_placeholder, current_logs)

if not st.session_state["is_monitoring"]:
    video_placeholder.info(
        f"Feed video akan muncul di sini saat monitoring aktif "
        f"(preview ~{config.DISPLAY_FPS} FPS, background YOLO {config.MODEL_NAME} "
        f"imgsz={config.INFERENCE_IMGSZ} pada {config.INFERENCE_FPS} FPS)."
    )


# ==================== Main Loop Preview + Background Thread Inferensi ====================
if st.session_state["is_monitoring"]:
    # Pastikan tidak ada worker lama yang masih aktif sebelum mulai baru
    stop_worker()

    # Buka sumber video sesuai mode dan kamera yang dipilih
    source = camera_index if input_mode == "Live Webcam" else uploaded_video_path
    cap = cv2.VideoCapture(source)
    st.session_state["video_cap"] = cap

    if not cap.isOpened():
        release_capture()
        st.session_state["is_monitoring"] = False
        render_status_banner(status_placeholder, [], False)
        video_placeholder.error(
            "Gagal membuka sumber video. Pastikan webcam tersedia atau file video valid."
        )
    else:
        # Atur target interval preview (~30 FPS untuk webcam, atau FPS asli video)
        if input_mode == "Live Webcam":
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            preview_interval = config.DISPLAY_INTERVAL_SECONDS
        else:
            video_fps = cap.get(cv2.CAP_PROP_FPS) or float(config.DISPLAY_FPS)
            preview_interval = 1.0 / min(video_fps, float(config.DISPLAY_FPS))
            if st.session_state["video_frame_pos"] > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, st.session_state["video_frame_pos"])

        # Siapkan state bersama + Lock + Event untuk background thread YOLO 2 FPS
        shared_lock = threading.Lock()
        stop_event = threading.Event()
        shared_state: Dict[str, Any] = {
            "latest_frame": None,
            "frame_seq": 0,
            "last_result": None,
            "evidence_version": 0,
            "inference_ms": 0.0,
            "error": None,
        }

        worker = threading.Thread(
            target=run_inference_worker,
            args=(
                detector,
                tracker,
                shared_state,
                shared_lock,
                stop_event,
                confidence_overrides,
            ),
            daemon=True,
        )
        st.session_state["worker_stop_event"] = stop_event
        st.session_state["worker_thread"] = worker
        worker.start()

        last_rendered_triggers: Optional[List[str]] = None
        last_rendered_ev_version = 0
        last_fps_ui_time = time.perf_counter()
        fps_frame_count = 0

        try:
            while st.session_state["is_monitoring"]:
                cycle_start = time.perf_counter()

                # Baca frame terbaru untuk preview halus (~25-30 FPS)
                ret, frame = cap.read()
                if not ret or frame is None:
                    st.session_state["is_monitoring"] = False
                    st.session_state["video_frame_pos"] = 0
                    st.session_state["active_triggers"] = []
                    video_placeholder.info("Pemutaran video selesai.")
                    render_status_banner(status_placeholder, [], False)
                    break

                if input_mode == "Upload Video":
                    st.session_state["video_frame_pos"] = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

                # Kirim frame terbaru ke worker & baca cache deteksi terakhir secara thread-safe
                with shared_lock:
                    shared_state["latest_frame"] = frame
                    shared_state["frame_seq"] += 1
                    cached_result = shared_state["last_result"]
                    ev_version = shared_state["evidence_version"]
                    infer_ms = shared_state["inference_ms"]
                    worker_error = shared_state["error"]

                if worker_error:
                    video_placeholder.error(f"Error pada thread inferensi: {worker_error}")
                    break

                # Gambar ulang bounding box cache terakhir di atas frame preview terbaru
                if cached_result is not None:
                    display_frame = detector.draw_annotations(frame, cached_result.detections)
                    active_triggers = cached_result.triggers
                else:
                    display_frame = frame
                    active_triggers = []

                # Kirim frame JPEG ke Streamlit untuk preview ringan & responsif
                rgb_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                video_placeholder.image(
                    rgb_frame,
                    channels="RGB",
                    output_format="JPEG",
                    width="stretch",
                )

                # Perbarui banner status hanya saat daftar trigger aktif berubah
                if active_triggers != last_rendered_triggers:
                    st.session_state["active_triggers"] = active_triggers
                    render_status_banner(status_placeholder, active_triggers, True)
                    last_rendered_triggers = list(active_triggers)

                # Perbarui Evidence Feed dan total pelanggaran hanya saat ada event baru
                if ev_version != last_rendered_ev_version:
                    current_logs = tracker.get_violation_logs()
                    total_placeholder.metric("Total Pelanggaran", len(current_logs))
                    render_evidence_feed(evidence_placeholder, current_logs)
                    last_rendered_ev_version = ev_version

                # Hitung rata-rata FPS preview aktual tiap 0.5 detik
                fps_frame_count += 1
                now = time.perf_counter()
                if (now - last_fps_ui_time) >= 0.5:
                    actual_fps = fps_frame_count / (now - last_fps_ui_time)
                    st.session_state["actual_fps"] = actual_fps
                    label_delta = f"YOLO: {infer_ms:.0f} ms" if infer_ms > 0 else None
                    fps_placeholder.metric(
                        "FPS Aktual",
                        f"{actual_fps:.1f} FPS",
                        delta=label_delta,
                        delta_color="off",
                    )
                    last_fps_ui_time = now
                    fps_frame_count = 0

                # Jaga laju preview tidak melebihi target (~30 FPS)
                elapsed = time.perf_counter() - cycle_start
                if elapsed < preview_interval:
                    time.sleep(preview_interval - elapsed)
        finally:
            # Pastikan background thread berhenti bersih dan kamera selalu dilepas
            stop_worker()
            release_capture()

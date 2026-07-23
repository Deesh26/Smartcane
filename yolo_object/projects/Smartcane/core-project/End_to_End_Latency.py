# Import Libraries
import argparse
import csv
import cv2
import numpy as np
from pathlib import Path

from picamera2 import MappedArray, Picamera2, Preview

import time
from time import perf_counter
import random
import threading
import queue

from multiprocessing import Event, Process, Queue

import json

import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image

from collections import Counter

import subprocess
import os
from datetime import datetime

# Import Classes from Helper Files
from camera_system import CameraSystem
from text_to_speech import TTS
from depth_camera_system import DepthCameraSystem
from ocr_pipeline_v1 import run_ocr_subscript

# Import STT pipeline and command handle 
from vosk_pipelineINT_ocr2 import run_stt_process, handle_command

AIRPODS_MAC_ADDRESS = "88:08:94:F7:7B:38"

## ArcFace-on-Hailo face recognition
ARCFACE_HEF_PATH = "/home/smartcane/smartcane_face/models/arcface_mobilefacenet.hef"
ARCFACE_DB_PATH  = "/home/smartcane/smartcane_face/face_db/embeddings.json"
ARCFACE_THRESHOLD = 0.25
ARCFACE_RECOGNITION_INTERVAL = 3   # run ArcFace every N person detections




# ---------------------------------------------------------------------------
class SharedHailo:
    """Wraps a single HailoRT VDevice that runs YOLO and ArcFace in turn."""

    ARCFACE_INPUT_H = 112
    ARCFACE_INPUT_W = 112

    def __init__(self, yolo_hef_path: str, arcface_hef_path: str, face_recognition_enabled: bool = True):
        from hailo_platform import (
            HEF, VDevice, HailoStreamInterface,
            InferVStreams, ConfigureParams, InputVStreamParams,
            OutputVStreamParams, FormatType,
        )
        self._hp = {
            "InferVStreams": InferVStreams,
        }

        print("[SharedHailo] Initializing a single VDevice handle...")
        self._vdevice = VDevice()

        # ── YOLO network ────────────────────────────────────────────────────
        yolo_hef  = HEF(yolo_hef_path)
        yolo_cfg  = ConfigureParams.create_from_hef(yolo_hef, interface=HailoStreamInterface.PCIe)
        self._yolo_net = self._vdevice.configure(yolo_hef, yolo_cfg)[0]

        yolo_in_info  = self._yolo_net.get_input_vstream_infos()[0]
        shape = yolo_in_info.shape          # (H, W, C)
        self._yolo_h = shape[0]
        self._yolo_w = shape[1]
        self._yolo_c = shape[2]

        self._yolo_in_params  = InputVStreamParams.make(self._yolo_net, format_type=FormatType.UINT8)
        self._yolo_out_params = OutputVStreamParams.make(self._yolo_net, format_type=FormatType.FLOAT32)

        # ── ArcFace network ──────────────────────────────────────────────────
        self._arcface_enabled = False
        if face_recognition_enabled and arcface_hef_path and Path(arcface_hef_path).exists():
            try:
                af_hef  = HEF(arcface_hef_path)
                af_cfg  = ConfigureParams.create_from_hef(af_hef, interface=HailoStreamInterface.PCIe)
                self._af_net = self._vdevice.configure(af_hef, af_cfg)[0]

                af_in_info = self._af_net.get_input_vstream_infos()[0]
                af_shape   = af_in_info.shape
                self.ARCFACE_INPUT_H = af_shape[0]
                self.ARCFACE_INPUT_W = af_shape[1]

                self._af_in_params  = InputVStreamParams.make(self._af_net, format_type=FormatType.UINT8)
                self._af_out_params = OutputVStreamParams.make(self._af_net, format_type=FormatType.FLOAT32)
                self._arcface_enabled = True
                #print(f"[SharedHailo] ArcFace successfully loaded onto shared VDevice ({af_shape[0]}x{af_shape[1]})")
            except Exception as exc:
                print(f"[SharedHailo] ArcFace load failed: {exc} — continuing YOLO-only mode")

        # Serialize chip access
        self._lock = threading.Lock()
        #print(f"[SharedHailo] YOLO ready on shared VDevice ({self._yolo_h}x{self._yolo_w})")

    def get_input_shape(self):
        return self._yolo_h, self._yolo_w, self._yolo_c

    def run_yolo(self, frame: np.ndarray):
        """Run YOLO inference safely inside an activated network group context."""
        InferVStreams = self._hp["InferVStreams"]
        with self._lock:
            # 1. Activate the specific network group on the physical chip
            with self._yolo_net.activate():
                # 2. Build inference pipelines around the activated target group
                with InferVStreams(self._yolo_net, self._yolo_in_params, self._yolo_out_params) as pipeline:
                    in_name  = list(self._yolo_in_params.keys())[0]
                    out_name = list(self._yolo_out_params.keys())[0]
                    
                    input_data = {in_name: frame[np.newaxis]}
                    raw = pipeline.infer(input_data)
                    
                return raw[out_name][0]

    def run_arcface(self, face_bgr: np.ndarray):
        """Run ArcFace inference safely inside an activated network group context."""
        if not self._arcface_enabled:
            return None
        InferVStreams = self._hp["InferVStreams"]
        
        face = cv2.resize(face_bgr, (self.ARCFACE_INPUT_W, self.ARCFACE_INPUT_H))
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = face.astype(np.uint8)
        
        with self._lock:
            # 1. Activate the face tracking network group on the physical chip
            with self._af_net.activate():
                # 2. Build inference pipelines around the activated target group
                with InferVStreams(self._af_net, self._af_in_params, self._af_out_params) as pipeline:
                    in_name  = list(self._af_in_params.keys())[0]
                    out_name = list(self._af_out_params.keys())[0]
                    
                    input_data = {in_name: face[np.newaxis]}
                    raw = pipeline.infer(input_data)
                    
            emb = raw[out_name][0].flatten().astype(np.float32)
            
        norm = np.linalg.norm(emb)
        return emb / norm if norm > 1e-6 else emb

    def get_embedding(self, face_bgr: np.ndarray):
        return self.run_arcface(face_bgr)

    def close(self):
        try:
            self._vdevice.release()
            #print("[SharedHailo] Released single shared VDevice resources successfully.")
        except Exception:
            pass



def load_face_database(db_path=ARCFACE_DB_PATH):
    """Load pre-computed ArcFace embeddings from a JSON file.
    """
    with open(db_path, "r") as f:
        database = json.load(f)

    return {
        name: np.array(embedding, dtype=np.float32)
        for name, embedding in database.items()
    }


def match_arcface(query_embedding, database, threshold=ARCFACE_THRESHOLD):

    best_name  = "Unknown"
    best_score = -1.0

    for name, saved_embedding in database.items():
        score = float(np.dot(query_embedding, saved_embedding))
        if score > best_score:
            best_score = score
            best_name  = name

    if best_score < threshold:
        best_name = "Unknown"

    return best_name, best_score

def connect_airpods(mac_address):
    try:
        subprocess.run(
            ['bluetoothctl', 'connect', mac_address],
            capture_output=True,
            text=True,
            check=True
        )
    except Exception:
        pass


def append_simple_detection_log(filepath, text):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(filepath, "a") as f:
        f.write(f"[{timestamp}] {text}\n")


# ---------------------------------------------------------------------------
# Latency logging helpers
# ---------------------------------------------------------------------------
def _ms(start_perf, end_perf=None):
    """Return elapsed milliseconds from perf_counter timestamps."""
    if start_perf is None:
        return None
    if end_perf is None:
        end_perf = perf_counter()
    return (end_perf - start_perf) * 1000.0


def log_latency(latency_q, **kwargs):
    """
    Send one latency row to the logger process.
    Uses put_nowait() so the real-time pipeline does not block if logging is slow.
    """
    if latency_q is None:
        return

    try:
        kwargs.setdefault("timestamp_iso", datetime.now().isoformat(timespec="milliseconds"))
        kwargs.setdefault("pid", os.getpid())
        latency_q.put_nowait(kwargs)
    except Exception:
        pass


def latency_logger_process(latency_q, out_csv):
    """
    Dedicated CSV writer for latency results.
    This avoids multiple processes writing to one file at the same time.
    """
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "timestamp_iso",
        "pid",
        "type",
        "frame_id",
        "text",
        "frame_capture_ms",
        "depth_capture_ms",
        "preprocess_ms",
        "yolo_inference_ms",
        "postprocess_ms",
        "distance_estimation_ms",
        "face_recognition_ms",
        "detections_count",
        "speech_candidates_count",
        "frame_to_detection_ready_ms",
        "frame_to_speech_queue_ms",
        "speech_queue_put_ms",
        "queue_wait_ms",
        "detection_ready_to_terminal_print_ms",
        "frame_to_terminal_print_ms",
        "terminal_print_duration_ms",
        "terminal_print_to_tts_done_ms",
        "tts_process_ms",
        "detection_ready_to_tts_done_ms",
        "end_to_end_to_tts_done_ms",
        "ocr_result_to_tts_done_ms",
        "extra_json",
    ]

    with open(out_path, "w", newline="", buffering=1) as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        while True:
            row = latency_q.get()
            if row is None or row.get("type") == "stop":
                break

            output = {key: row.get(key, "") for key in fieldnames}
            extras = {
                key: value
                for key, value in row.items()
                if key not in fieldnames
            }
            output["extra_json"] = json.dumps(extras, default=str)
            writer.writerow(output)
            f.flush()


def extract_detections(hailo_output, w, h, class_names, threshold=0.5):
    global DETECTIONS, MODEL_W, MODEL_H, AVG_FRAME_RATE, OBJ_TO_DETECT, OBJ_DET_FILTERING

    results = []

    for class_id, detections in enumerate(hailo_output):
        if OBJ_DET_FILTERING:
            if class_names[class_id] in OBJ_TO_DETECT:
                for detection in detections:
                    score = detection[4]
                    if score >= threshold:
                        y0, x0, y1, x1 = detection[:4]
                        bbox = (
                            int(x0 * w),
                            int(y0 * h),
                            int(x1 * w),
                            int(y1 * h)
                        )
                        results.append([class_names[class_id], bbox, score])
        else:
            for detection in detections:
                score = detection[4]
                if score >= threshold:
                    y0, x0, y1, x1 = detection[:4]
                    bbox = (
                        int(x0 * w),
                        int(y0 * h),
                        int(x1 * w),
                        int(y1 * h)
                    )
                    results.append([class_names[class_id], bbox, score])

    return results


def draw_objects(request):
    global DETECTIONS, MODEL_W, MODEL_H, AVG_FRAME_RATE
    global OBJ_TO_DETECT, OBJ_DET_FILTERING

    current_detections = DETECTIONS

    if current_detections:
        with MappedArray(request, "lores") as m:
            if OBJ_DET_FILTERING:
                for class_name, bbox, score in current_detections:
                    if class_name in OBJ_TO_DETECT:
                        x0, y0, x1, y1 = bbox
                        label = f"{class_name} %{int(score * 100)}"

                        cv2.rectangle(
                            m.array,
                            (x0, y0),
                            (x1, y1),
                            (0, 255, 0, 0),
                            2
                        )

                        cv2.putText(
                            m.array,
                            label,
                            (x0 + 5, y0 + 15),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 255, 0, 0),
                            1,
                            cv2.LINE_AA
                        )

    with MappedArray(request, "lores") as m:
        text = f'FPS: {AVG_FRAME_RATE:.1f}'
        font = cv2.FONT_HERSHEY_SIMPLEX

        text_size = cv2.getTextSize(text, font, 1, 2)[0]
        text_x = MODEL_W - text_size[0] - 10
        text_y = text_size[1] + 10

        cv2.putText(
            m.array,
            str(text),
            (text_x, text_y),
            font,
            1,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )


def apply_depth_colormap(depth_map, image=None, alpha=0.6, cmap_name='plasma'):
    norm_depth = (depth_map - np.min(depth_map)) / (np.ptp(depth_map) + 1e-8)
    norm_depth = 1 - norm_depth

    cmap = cm.get_cmap(cmap_name)
    depth_color = cmap(norm_depth)[:, :, :3]
    depth_color = (depth_color * 255).astype(np.uint8)

    if image is None:
        return depth_color

    if image.shape[:2] != depth_color.shape[:2]:
        image = cv2.resize(image, (depth_color.shape[1], depth_color.shape[0]))

    if image.shape[2] == 3 and np.mean(image[:, :, 0]) > np.mean(image[:, :, 2]):
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(image, 1 - alpha, depth_color, alpha, 0)

    return overlay

def scale_camera_matrix(mtx, from_w, from_h, to_w, to_h):
    scaled = mtx.copy().astype(np.float32)

    scaled[0, 0] *= to_w / from_w
    scaled[1, 1] *= to_h / from_h
    scaled[0, 2] *= to_w / from_w
    scaled[1, 2] *= to_h / from_h

    return scaled


def align_depth_to_rgb(depth_map, calib, target_w, target_h):
    if depth_map is None:
        return None

    rgb_mtx = calib["rgb_mtx_scaled"]
    depth_mtx = calib["depth_mtx"]
    R_inv = calib["R_inv"]
    T_inv = calib["T_inv"]

    depth_h, depth_w = depth_map.shape[:2]

    u_coords, v_coords = np.meshgrid(
        np.arange(depth_w),
        np.arange(depth_h)
    )

    u = u_coords.flatten()
    v = v_coords.flatten()
    z = depth_map.flatten()

    valid = np.isfinite(z) & (z > 300) & (z < 4000)

    u = u[valid]
    v = v[valid]
    z = z[valid]

    if z.size == 0:
        return np.zeros((target_h, target_w), dtype=np.float32)

    fx_d = depth_mtx[0, 0]
    fy_d = depth_mtx[1, 1]
    cx_d = depth_mtx[0, 2]
    cy_d = depth_mtx[1, 2]

    X_d = (u - cx_d) * z / fx_d
    Y_d = (v - cy_d) * z / fy_d
    Z_d = z

    points_depth = np.vstack((X_d, Y_d, Z_d))

    points_rgb = (R_inv @ points_depth) + T_inv

    X_r = points_rgb[0]
    Y_r = points_rgb[1]
    Z_r = points_rgb[2]

    valid_rgb = Z_r > 0

    X_r = X_r[valid_rgb]
    Y_r = Y_r[valid_rgb]
    Z_r = Z_r[valid_rgb]

    if Z_r.size == 0:
        return np.zeros((target_h, target_w), dtype=np.float32)

    fx_r = rgb_mtx[0, 0]
    fy_r = rgb_mtx[1, 1]
    cx_r = rgb_mtx[0, 2]
    cy_r = rgb_mtx[1, 2]

    u_rgb = (X_r * fx_r / Z_r + cx_r).astype(np.int32)
    v_rgb = (Y_r * fy_r / Z_r + cy_r).astype(np.int32)

    valid_proj = (
        (u_rgb >= 0) &
        (u_rgb < target_w) &
        (v_rgb >= 0) &
        (v_rgb < target_h)
    )

    u_rgb = u_rgb[valid_proj]
    v_rgb = v_rgb[valid_proj]
    Z_proj = Z_r[valid_proj]

    aligned_depth = np.zeros((target_h, target_w), dtype=np.float32)

    for i in range(len(u_rgb)):
        x = u_rgb[i]
        y = v_rgb[i]
        depth_val = Z_proj[i]

        if aligned_depth[y, x] == 0 or depth_val < aligned_depth[y, x]:
            aligned_depth[y, x] = depth_val

    filled = cv2.dilate(
        aligned_depth,
        np.ones((3, 3), np.uint8),
        iterations=1
    )

    aligned_depth[aligned_depth == 0] = filled[aligned_depth == 0]

    return aligned_depth


def get_object_distance_from_aligned_depth(aligned_depth, bbox):
    if aligned_depth is None:
        return None, {}

    x0, y0, x1, y1 = bbox

    h, w = aligned_depth.shape[:2]

    x0 = max(0, min(int(x0), w - 1))
    x1 = max(0, min(int(x1), w))
    y0 = max(0, min(int(y0), h - 1))
    y1 = max(0, min(int(y1), h))

    if x1 <= x0 or y1 <= y0:
        return None, {}

    roi = aligned_depth[y0:y1, x0:x1]

    valid = roi[
        np.isfinite(roi) &
        (roi > 300) &
        (roi < 4000)
    ]

    if valid.size == 0:
        return None, {
            "valid_pixels": 0
        }

    debug_info = {
        "median_mm": float(np.median(valid)),
        "min_mm": float(np.min(valid)),
        "max_mm": float(np.max(valid)),
        "valid_pixels": int(valid.size)
    }

    return np.median(valid) / 1000.0, debug_info


def get_object_distance_from_projected_depth_roi(
    depth_map,
    bbox,
    calib,
    target_w,
    target_h,
    stride=3,
    expand_ratio=0.15
):

    if depth_map is None or calib is None:
        return None, {}

    x0, y0, x1, y1 = bbox

    box_w = x1 - x0
    box_h = y1 - y0

    x0 = int(max(0, x0 - box_w * expand_ratio))
    x1 = int(min(target_w - 1, x1 + box_w * expand_ratio))
    y0 = int(max(0, y0 - box_h * expand_ratio))
    y1 = int(min(target_h - 1, y1 + box_h * expand_ratio))

    rgb_mtx = calib["rgb_mtx_scaled"]
    depth_mtx = calib["depth_mtx"]
    R_inv = calib["R_inv"]
    T_inv = calib["T_inv"]

    depth_h, depth_w = depth_map.shape[:2]

    v_coords, u_coords = np.mgrid[
        0:depth_h:stride,
        0:depth_w:stride
    ]

    u = u_coords.reshape(-1)
    v = v_coords.reshape(-1)

    z = depth_map[
        0:depth_h:stride,
        0:depth_w:stride
    ].reshape(-1)

    valid = np.isfinite(z) & (z > 300) & (z < 4000)

    if not np.any(valid):
        return None, {}

    u = u[valid]
    v = v[valid]
    z = z[valid]

    fx_d = depth_mtx[0, 0]
    fy_d = depth_mtx[1, 1]
    cx_d = depth_mtx[0, 2]
    cy_d = depth_mtx[1, 2]

    X_d = (u - cx_d) * z / fx_d
    Y_d = (v - cy_d) * z / fy_d
    Z_d = z

    points_depth = np.vstack((X_d, Y_d, Z_d))

    points_rgb = (R_inv @ points_depth) + T_inv

    X_r = points_rgb[0]
    Y_r = points_rgb[1]
    Z_r = points_rgb[2]

    valid_z = Z_r > 0

    X_r = X_r[valid_z]
    Y_r = Y_r[valid_z]
    Z_r = Z_r[valid_z]

    if Z_r.size == 0:
        return None, {}

    fx_r = rgb_mtx[0, 0]
    fy_r = rgb_mtx[1, 1]
    cx_r = rgb_mtx[0, 2]
    cy_r = rgb_mtx[1, 2]

    u_rgb = (X_r * fx_r / Z_r + cx_r).astype(np.int32)
    v_rgb = (Y_r * fy_r / Z_r + cy_r).astype(np.int32)

    inside_bbox = (
        (u_rgb >= x0) &
        (u_rgb <= x1) &
        (v_rgb >= y0) &
        (v_rgb <= y1)
    )

    roi_depth_values = Z_r[inside_bbox]

    if roi_depth_values.size == 0:
        return None, {}

    distance_m = float(np.median(roi_depth_values) / 1000.0)

    debug_info = {
        "median_mm": float(np.median(roi_depth_values)),
        "min_mm": float(np.min(roi_depth_values)),
        "max_mm": float(np.max(roi_depth_values)),
        "valid_pixels": int(roi_depth_values.size),
    }

    return distance_m, debug_info


def show_aligned_depth_debug(aligned_depth, bbox=None):
    if aligned_depth is None:
        return

    debug_depth = cv2.normalize(
        aligned_depth,
        None,
        0,
        255,
        cv2.NORM_MINMAX,
        cv2.CV_8U
    )

    debug_depth = cv2.applyColorMap(debug_depth, cv2.COLORMAP_JET)

    if bbox is not None:
        x0, y0, x1, y1 = bbox

        cv2.rectangle(
            debug_depth,
            (int(x0), int(y0)),
            (int(x1), int(y1)),
            (0, 255, 0),
            2
        )

    cv2.imshow("Aligned Depth ROI Debug", debug_depth)
    cv2.waitKey(1)


def get_object_direction(bbox, image_width):
    x0, y0, x1, y1 = bbox
    center_x = (x0 + x1) / 2

    if center_x < image_width * 0.33:
        return "left"
    elif center_x > image_width * 0.66:
        return "right"
    else:
        return "ahead"


def _detect_faces_haar(frame_bgr, detector, min_size=(60, 60)):
    """Run Haar-cascade face detection on a BGR crop.

    Returns a list of (x, y, w, h) boxes, largest first.
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=min_size
    )
    if len(faces) == 0:
        return []
    # Sort largest area first
    return sorted(faces, key=lambda b: b[2] * b[3], reverse=True)


def recognize_face_from_person_bbox(
    frame,
    bbox,
    face_database,
    arcface_model,
    haar_detector,
    cfg
):
    """Crop the upper portion of a detected person bounding box, detect a face
    with Haar cascade, then embed it with ArcFace running on the Hailo chip.

    Parameters
    ----------
    frame           : BGR numpy array (full camera frame)
    bbox            : (x0, y0, x1, y1) pixel coords of the YOLO person detection
    face_database   : dict returned by load_face_database()
    arcface_model   : HailoArcFace instance (already initialised)
    haar_detector   : cv2.CascadeClassifier instance
    cfg             : dict with optional keys:
                        person_crop_top_ratio  (default 0.65)
                        arcface_threshold      (default ARCFACE_THRESHOLD)
                        max_faces_per_frame    (default 1)

    Returns
    -------
    dict with keys: status, name, score
        status : "known" | "unknown" | "no_face" | "disabled" | "error"
        name   : str or None
        score  : float (cosine similarity, higher = more confident) or None
    """
    if not face_database:
        return {"status": "disabled", "name": None, "score": None}

    try:
        x0, y0, x1, y1 = bbox
        h, w = frame.shape[:2]

        x0 = max(0, min(int(x0), w - 1))
        x1 = max(0, min(int(x1), w))
        y0 = max(0, min(int(y0), h - 1))
        y1 = max(0, min(int(y1), h))

        if x1 <= x0 or y1 <= y0:
            return {"status": "no_face", "name": None, "score": None}

        # Search only the upper portion of the person box.
        person_h = y1 - y0
        y1_face_search = int(y0 + person_h * cfg.get("person_crop_top_ratio", 0.65))
        y1_face_search = max(y0 + 1, min(y1_face_search, y1))

        person_crop = frame[y0:y1_face_search, x0:x1]
        if person_crop.size == 0:
            return {"status": "no_face", "name": None, "score": None}

        # Haar cascade to localise the face within the person crop.
        haar_boxes = _detect_faces_haar(person_crop, haar_detector)
        if not haar_boxes:
            return {"status": "no_face", "name": None, "score": None}

        fx, fy, fw, fh = haar_boxes[0]
        pad = int(0.15 * max(fw, fh))
        fx1 = max(0, fx - pad)
        fy1 = max(0, fy - pad)
        fx2 = min(person_crop.shape[1], fx + fw + pad)
        fy2 = min(person_crop.shape[0], fy + fh + pad)

        face_crop = person_crop[fy1:fy2, fx1:fx2]
        if face_crop.size == 0:
            return {"status": "no_face", "name": None, "score": None}

        # ArcFace inference runs on the Hailo NPU.
        embedding = arcface_model.get_embedding(face_crop)

        threshold = cfg.get("arcface_threshold", ARCFACE_THRESHOLD)
        name, score = match_arcface(embedding, face_database, threshold)

        status = "known" if name != "Unknown" else "unknown"
        return {"status": status, "name": name, "score": score}

    except Exception as exc:
        print(f"[ArcFace] Recognition error: {exc}")
        return {"status": "error", "name": None, "score": None}


###helper function for advanced objetc filtering###############
def load_object_priorities(priority_json_path):
    try:
        with open(priority_json_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

###helper function for advanced objetc filtering###############
def compute_active_filter_score(
    class_name,
    score,
    distance_m,
    priority_dict,
    json_data
):
    distance_cfg = json_data.get("distance_filtering", {})

    priority_weight = distance_cfg.get("priority_weight", 100.0)
    distance_weight = distance_cfg.get("distance_weight", 10.0)
    confidence_weight = distance_cfg.get("confidence_weight", 5.0)

    priority = priority_dict.get(class_name, 80)

    # Lower priority number should rank higher, so convert it.
    priority_score = (81 - priority) * priority_weight

    if distance_m is not None:
        distance_score = max(0.0, 4.0 - distance_m) * distance_weight
    else:
        distance_score = 0.0

    confidence_score = float(score) * confidence_weight

    final_score = distance_score + priority_score + confidence_score
    print(final_score)

    return final_score, priority

###helper function for advanced objetc filtering###############
def filter_and_rank_detections(detection_items, priority_dict, json_data):
    """
    detection_items format:
    {
        "class_name": class_name,
        "bbox": bbox,
        "score": score,
        "direction": direction,
        "distance_m": distance_m,
        "text": text,
        "depth_debug_info": depth_debug_info
    }
    """

    if not json_data.get("active_object_filtering_enabled", False):
        return detection_items

    distance_cfg = json_data.get("distance_filtering", {})
    distance_enabled = distance_cfg.get("enabled", True)
    max_distance_m = distance_cfg.get("max_distance_m", 3.0)

    ranked = []

    for item in detection_items:
        distance_m = item["distance_m"]

        if distance_enabled:
            if distance_m is not None and distance_m > max_distance_m:
                continue

        active_score, priority = compute_active_filter_score(
            item["class_name"],
            item["score"],
            distance_m,
            priority_dict,
            json_data
        )

        print(active_score)



        item["active_score"] = active_score
        item["priority"] = priority
        ranked.append(item)

    for item in detection_items:

        priority = item["priority"]

        distance_m = item["distance_m"]
        if distance_m is None:
            distance_m = 4.0

        confidence = float(item["score"])

    # Higher score = more dangerous / important
        final_score = (
            ((81 - priority) * 40)
            +
            ((4.0 - distance_m) * 60)
            #+
            #(confidence * 10)
        )

        item["final_score"] = final_score

# Sort by highest final score
    detection_items.sort(
        key=lambda item: item["final_score"],
        reverse=True
    )

    max_candidates = json_data.get("max_speech_candidates", 2)

    return ranked[:max_candidates]

####### New OBject detect function to include advanced object filtering######################
# ────── Integrated Main Object Detection Loop ─────────────────────────────
def detect_objects(
    json_data,
    q,
    start_flag,
    det_snapshot_queue,
    face_database,
    ocr_frame_queue=None,
    ocr_enabled_event=None,
    latency_q=None,
):
    """
    Detection process with consolidated Single-Device active filtering architecture:
    - Employs a unique SharedHailo class instance avoiding chip collisions.
    - Runs YOLO detection & estimates distance using depth metrics.
    - Evaluates localized ArcFace embeddings sequentially through the shared chip thread locker.
    """
    global DETECTIONS, MODEL_W, MODEL_H, AVG_FRAME_RATE
    global OBJ_TO_DETECT, OBJ_DET_FILTERING

    latest_depth = None
    latest_aligned_depth = None
    calib = None
    frame_sequence_counter = 0
    # During testing, send a frame to OCR frequently enough to verify that it works.
    # This counts YOLO-processed frames, not every camera frame.
    ocr_every_n_frames = max(
        1, int(json_data.get("ocr_every_n_processed_frames", 5))
    )

    simple_log_path = "spoken_detections.txt"
    full_debug_log_path = "full_detection_debug.txt"

    open(simple_log_path, "w").close()
    open(full_debug_log_path, "w").close()

    res = []
    while 'Start' not in res:
        res = start_flag.get()

    model_path = json_data['obj_det_model_path']
    model_name = json_data['obj_det_model_name']
    yolo_hef_file = model_path + model_name

    thresh = json_data['obj_det_model_thresh']
    OBJ_DET_FILTERING = json_data['obj_det_catalog_filtering']
    OBJ_TO_DETECT = set(json_data['obj_det_classes'])

    ACTIVE_OBJECT_FILTERING = json_data.get("active_object_filtering_enabled", True)
    MAX_SPEECH_CANDIDATES = json_data.get("max_speech_candidates", 1)

    distance_cfg = json_data.get("distance_filtering", {})
    DISTANCE_FILTERING_ENABLED = distance_cfg.get("enabled", True)
    MAX_DISTANCE_M = distance_cfg.get("max_distance_m", 3.0)

    priority_json_path = json_data.get("object_priority_json_path", "coco_object_priorities.json")
    try:
        with open(priority_json_path, "r", encoding="utf-8") as f:
            OBJECT_PRIORITIES = json.load(f)
    except Exception:
        OBJECT_PRIORITIES = {}

    FACE_RECOGNITION_ENABLED = json_data.get("face_recognition_enabled", True)
    arcface_hef_file = json_data.get("arcface_hef_path", ARCFACE_HEF_PATH)

    # ── FIXED: Single Unified Driver Instantiation ─────────────────────────
    # Initialize the single engine container context instead of individual calls
    shared_hailo_engine = SharedHailo(
        yolo_hef_path=yolo_hef_file, 
        arcface_hef_path=arcface_hef_file,
        face_recognition_enabled=FACE_RECOGNITION_ENABLED
    )

    MODEL_H, MODEL_W, _ = shared_hailo_engine.get_input_shape()
    assert MODEL_W is not None

    # Sync availability with whatever parameters worked out during runtime assignment
    FACE_RECOGNITION_ENABLED = shared_hailo_engine._arcface_enabled

    haar_detector = None
    if FACE_RECOGNITION_ENABLED:
        cascade_path = json_data.get("haar_cascade_path", "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml")
        haar_detector = cv2.CascadeClassifier(cascade_path)
        if haar_detector.empty():
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            haar_detector = cv2.CascadeClassifier(cascade_path)
        if haar_detector.empty():
            print("[ArcFace] WARNING: Could not find Haar Cascade tracking file; face recognition features dropping off.")
            FACE_RECOGNITION_ENABLED = False
            shared_hailo_engine._arcface_enabled = False

    if USE_DEPTH_CAMERA:
        rgb_mtx = np.load("rgb_camera_matrix.npy")
        depth_mtx = np.load("depth_camera_matrix.npy")
        R = np.load("stereo_R.npy")
        T = np.load("stereo_T.npy")

        rgb_mtx_scaled = scale_camera_matrix(rgb_mtx, from_w=640, from_h=480, to_w=MODEL_W, to_h=MODEL_H)
        calib = {
            "rgb_mtx_scaled": rgb_mtx_scaled,
            "depth_mtx": depth_mtx,
            "R_inv": R.T,
            "T_inv": -R.T @ T
        }

    labels_path = json_data['labels_path']
    with open(labels_path, 'r', encoding="utf-8") as f:
        class_names = f.read().splitlines()

    inference_time_list = []

    cam = CameraSystem(
        desired_objdet_framerate=json_data['desired_objdet_framerate'],
        input_image_shape=(MODEL_H, MODEL_W),
        max_recordings=json_data['max_recordings'],
        max_recording_duration=json_data['max_recording_duration'],
        max_interval_between_recordings=json_data['max_interval_between_recordings'],
        sensor_mode=json_data['sensor_mode'],
        record_framerate=json_data['recording_framerate'],
        frame_stabilization=json_data['frame_stabilization'],
        show_preview=json_data['show_preview']
    )

    cam_start_time = perf_counter()
    cam.start_camera(cam_start_time)

    if USE_DEPTH_CAMERA:
        depth_cam = DepthCameraSystem()

    if json_data["autofocus_continuous_enabled"]:
        cam.set_autofocus_cts()
    else:
        cam.set_autofocus_manual(json_data['manual_lens_position'])

    cam.assign_pre_callback(draw_objects)

    frame_num = 0
    process_frame_modulo_value = json_data['process_frame_modulo_value']
    program_duration_limit = json_data['program_duration_limit']
    curr_time = perf_counter()
    person_detection_counter = 0
    latency_frame_id = 0

    while cam.get_program_duration(perf_counter()) < program_duration_limit:
        frame_start_perf = perf_counter()

        t0 = perf_counter()
        frame, metadata, hstacked_frames = cam.capture_request()
        frame_capture_ms = _ms(t0)

        depth_capture_ms = None
        if USE_DEPTH_CAMERA and (frame_num % process_frame_modulo_value == 0):
            t0 = perf_counter()
            latest_depth = depth_cam.capture_and_release_frame()
            depth_capture_ms = _ms(t0)

        frame_num += 1

        if frame_num % process_frame_modulo_value == 0:
            latency_frame_id += 1
            current_frame_id = latency_frame_id

            t0 = perf_counter()
            frame = np.ascontiguousarray(frame[..., :3])
            preprocess_ms = _ms(t0)

            # YOLO object detection on the shared Hailo device.
            t0 = perf_counter()
            results = shared_hailo_engine.run_yolo(frame)
            yolo_inference_ms = _ms(t0)

            # Convert raw model output into class labels and bounding boxes.
            t0 = perf_counter()
            DETECTIONS = extract_detections(results, MODEL_H, MODEL_W, class_names, thresh)
            postprocess_ms = _ms(t0)
            detection_ready_perf = perf_counter()

            while not det_snapshot_queue.empty():
                try:
                    det_snapshot_queue.get_nowait()
                except Exception:
                    break
            det_snapshot_queue.put(list(DETECTIONS) if DETECTIONS else [])

            # OCR starts disabled. Frames are submitted only after the STT
            # command handler sets the shared multiprocessing Event.
            ocr_is_enabled = (
                ocr_enabled_event is not None
                and ocr_enabled_event.is_set()
            )

            if frame is not None and ocr_is_enabled:
                frame_sequence_counter += 1

                if (
                    ocr_frame_queue is not None
                    and frame_sequence_counter >= ocr_every_n_frames
                ):
                    frame_sequence_counter = 0

                    try:
                        while True:
                            ocr_frame_queue.get_nowait()
                    except queue.Empty:
                        pass

                    try:
                        ocr_frame_queue.put_nowait(frame.copy())
                        print(
                            f"[OCR] Queued enabled frame: {frame.shape}",
                            flush=True,
                        )
                    except queue.Full:
                        print(
                            "[OCR] Frame queue is full; skipped this frame",
                            flush=True,
                        )
            else:
                frame_sequence_counter = 0

            distance_estimation_ms = 0.0
            face_recognition_ms = 0.0
            detection_items = []

            if DETECTIONS and len(DETECTIONS) > 0:
                face_recognitions_this_frame = 0

                for class_name, bbox, score in DETECTIONS:
                    if OBJ_DET_FILTERING and class_name not in OBJ_TO_DETECT:
                        continue

                    direction = get_object_direction(bbox, MODEL_W)
                    distance_m = None
                    depth_debug_info = {}

                    if USE_DEPTH_CAMERA and latest_depth is not None and calib is not None:
                        t0 = perf_counter()
                        distance_m, depth_debug_info = get_object_distance_from_projected_depth_roi(
                            latest_depth, bbox, calib, MODEL_W, MODEL_H, stride=3
                        )
                        distance_estimation_ms += _ms(t0)

                    if (ACTIVE_OBJECT_FILTERING and DISTANCE_FILTERING_ENABLED and
                        distance_m is not None and distance_m > MAX_DISTANCE_M):
                        continue

                    face_info = {"status": "not_person", "name": None, "label_id": None, "confidence": None}
                    spoken_object_name = class_name

                    face_cfg = {
                        "person_crop_top_ratio": json_data.get("face_person_crop_top_ratio", 0.65),
                        "arcface_threshold": json_data.get("arcface_threshold", ARCFACE_THRESHOLD),
                        "max_faces_per_frame": json_data.get("face_max_per_frame", 1),
                    }

                    if (
                            FACE_RECOGNITION_ENABLED
                            and class_name.lower() == "person"
                        ):
                            person_detection_counter += 1

                            # Only execute ArcFace every Nth time.
                            if (person_detection_counter % json_data.get("arcface_recognition_interval", ARCFACE_RECOGNITION_INTERVAL) == 0) \
                               and face_recognitions_this_frame < face_cfg.get("max_faces_per_frame", 2):

                                t0 = perf_counter()
                                face_info = recognize_face_from_person_bbox(
                                    frame,
                                    bbox,
                                    face_database,
                                    shared_hailo_engine,
                                    haar_detector,
                                    face_cfg
                                )
                                face_recognition_ms += _ms(t0)
                                face_recognitions_this_frame += 1

                                if face_info["status"] == "known":
                                    spoken_object_name = face_info["name"]
                                elif face_info["status"] == "unknown":
                                    spoken_object_name = "unknown person"
                                else:
                                    spoken_object_name = "person"
                            else:
                                # Skip NPU inference this time; fall back to general label.
                                spoken_object_name = "person"
                                face_info = {"status": "skipped_interval", "name": None, "label_id": None, "confidence": None}

                    if distance_m is not None:
                        text = f"{spoken_object_name} {direction} at {distance_m:.1f} meters"
                    else:
                        text = f"{spoken_object_name} {direction}"

                    priority = OBJECT_PRIORITIES.get(class_name, 80)
                    distance_rank = distance_m if distance_m is not None else 999.0

                    detection_items.append({
                        "class_name": class_name,
                        "bbox": bbox,
                        "score": score,
                        "direction": direction,
                        "distance_m": distance_m,
                        "distance_rank": distance_rank,
                        "priority": priority,
                        "text": text,
                        "depth_debug_info": depth_debug_info,
                        "face_info": face_info
                    })

                if ACTIVE_OBJECT_FILTERING:
                    for item in detection_items:
                        priority = item["priority"]
                        distance_m = item["distance_m"] if item["distance_m"] is not None else 4.0

                        final_score = (((81 - priority) * 40) + ((4.0 - distance_m) * 60))
                        item["final_score"] = final_score

                    detection_items.sort(key=lambda item: item["final_score"], reverse=True)

            objclass_dict = {}

            for item in detection_items:
                text = item["text"]
                append_simple_detection_log(simple_log_path, text)

                debug_text = (
                    f"Statement={text}, Detected={item['class_name']}, BBox={item['bbox']}, "
                    f"Direction={item['direction']}, Distance_m={item['distance_m']}, "
                    f"Priority={item['priority']}, Score={float(item['score']):.3f}, "
                    f"ModelFrameSize=({MODEL_W},{MODEL_H}), "
                    f"DepthDebug={item['depth_debug_info']}, FaceInfo={item.get('face_info')}"
                )
                append_simple_detection_log(full_debug_log_path, debug_text)

                # Extra tuple fields are used by output_speech() for end-to-end latency.
                # Format: (count, detection_ready_perf, frame_id, frame_start_perf)
                objclass_dict[text] = (1, detection_ready_perf, current_frame_id, frame_start_perf)

            speech_queue_put_ms = None
            if len(objclass_dict) > 0:
                t0 = perf_counter()
                q.put(objclass_dict)
                speech_queue_put_ms = _ms(t0)

            log_latency(
                latency_q,
                type="frame",
                frame_id=current_frame_id,
                frame_capture_ms=frame_capture_ms,
                depth_capture_ms=depth_capture_ms,
                preprocess_ms=preprocess_ms,
                yolo_inference_ms=yolo_inference_ms,
                postprocess_ms=postprocess_ms,
                distance_estimation_ms=distance_estimation_ms,
                face_recognition_ms=face_recognition_ms,
                detections_count=len(DETECTIONS) if DETECTIONS else 0,
                speech_candidates_count=len(objclass_dict),
                frame_to_detection_ready_ms=_ms(frame_start_perf, detection_ready_perf),
                frame_to_speech_queue_ms=_ms(frame_start_perf),
                speech_queue_put_ms=speech_queue_put_ms,
            )

        new_time = perf_counter()
        inference_time_list.append((new_time - curr_time))
        curr_time = new_time

        if len(inference_time_list) > json_data['fps_calculator_buffer_size']:
            inference_time_list.pop(0)

        AVG_FRAME_RATE = len(inference_time_list) / sum(inference_time_list)
        cam.manage_recording(perf_counter())

    q.put({None: None})
    cam.stop_camera()

    if USE_DEPTH_CAMERA:
        depth_cam.stop_camera()

    # ── FIXED: Clean up engine handle resource hooks safely ──────────────────
    shared_hailo_engine.close()
    cv2.destroyAllWindows()

def output_speech(
    json_data,
    q,
    start_flag,
    cmd_queue,
    ocr_enabled_event,
    ocr_frame_queue,
    latency_q=None,
):
    """
    Central speech process for:
    - object/depth alerts,
    - STT command responses,
    - OCR recognition results.

    OCR workers should send:
        {
            "type": "ocr_result",
            "text": "recognized text",
            "timestamp": perf_counter(),
        }

    Legacy OCR messages in the form:
        {"Read text: EXIT": (1, timestamp)}
    are also supported.
    """
    last_global_speech_time = 0.0
    MIN_GLOBAL_SPEECH_GAP = 1.5
    SAME_OBJECT_COOLDOWN = 6.0
    MAX_WORDS_PER_WARNING = 5
    last_ocr_speech_time = 0.0
    OCR_COOLDOWN_SECONDS = 1.0

    tts = TTS(json_data['tts_model_path'])
    tts.start_stream()

    def vocalize_duration(time_rem):
        if time_rem >= 60:
            return time_rem % 60 == 0
        if 5 < time_rem < 60:
            return time_rem % 10 == 0
        return True

    def shorten_warning(text):
        # OCR text should be spoken exactly as received.
        if text.lower().startswith('read text:'):
            return text

        words = text.split()
        if 'at' in words:
            try:
                at_idx = words.index('at')
                before_at = words[:at_idx]
                direction = (
                    before_at[-1]
                    if before_at and before_at[-1] in {'left', 'right', 'ahead'}
                    else ''
                )
                obj_words = before_at[:-1] if direction else before_at
                distance = words[at_idx + 1]

                output = f'{" ".join(obj_words)} {distance} meters'
                if direction:
                    output += f' {direction}'
                return output
            except Exception:
                pass

        return ' '.join(words[:MAX_WORDS_PER_WARNING])

    def speak_ocr_result(message):
        nonlocal last_global_speech_time, last_ocr_speech_time

        if not isinstance(message, dict):
            return False

        if message.get('type') != 'ocr_result':
            return False

        # An inference may finish just after the user says "turn off OCR".
        if not ocr_enabled_event.is_set():
            print(
                '[OCR Speech] Ignoring late OCR result because OCR is OFF.',
                flush=True,
            )
            return True

        recognized_text = str(message.get('text', '')).strip()
        if not recognized_text:
            print('[OCR Speech] Ignoring empty OCR result.', flush=True)
            return True

        current_time = perf_counter()
        if current_time - last_ocr_speech_time < OCR_COOLDOWN_SECONDS:
            # Drop the frame because it came in too quickly
            return True

        speech_text = f'Read text: {recognized_text}'
        print(f'[OCR Speech] {speech_text}', flush=True)

        # This is the actual text-to-audio conversion.
        ocr_ready_perf = message.get('timestamp')
        t0 = perf_counter()
        tts.process_text(speech_text)
        tts_done_perf = perf_counter()

        log_latency(
            latency_q,
            type="ocr_speech",
            text=speech_text,
            tts_process_ms=_ms(t0, tts_done_perf),
            ocr_result_to_tts_done_ms=(
                _ms(ocr_ready_perf, tts_done_perf)
                if isinstance(ocr_ready_perf, (int, float))
                else None
            ),
        )

        last_global_speech_time = tts_done_perf
        last_ocr_speech_time = current_time
        return True

    countdown_duration = json_data['init_countdown']
    time_remaining = countdown_duration

    while time_remaining >= 0:
        time.sleep(1)

        if vocalize_duration(time_remaining):
            text = (
                f'{time_remaining} seconds'
                if time_remaining > 5
                else str(time_remaining)
            )
            tts.process_text(text)

        time_remaining -= 1

    # detect_objects() consumes one start token. Keep the second token for
    # compatibility with OCR workers that still wait on start_flag.
    start_flag.put(['Start'])
    start_flag.put(['Start'])

    unique_objects_dict = {}

    try:
        while True:
            # Handle voice commands independently from detection messages.
            while True:
                try:
                    cmd_msg = cmd_queue.get_nowait()
                except queue.Empty:
                    break
                except Exception as exc:
                    print(f'[CMD] Queue error: {exc}', flush=True)
                    break

                should_exit = handle_command(
                    cmd_msg,
                    tts,
                    ocr_enabled_event=ocr_enabled_event,
                    ocr_frame_queue=ocr_frame_queue,
                )

                if should_exit:
                    return

            try:
                message = q.get(timeout=0.10)
                message_received_perf = perf_counter()
            except queue.Empty:
                continue
            except (EOFError, BrokenPipeError):
                print('[Speech] Queue connection closed.', flush=True)
                break

            # Preferred structured OCR format.
            if speak_ocr_result(message):
                continue

            if not isinstance(message, dict):
                print(
                    f'[Speech] Ignoring invalid queue item: {message!r}',
                    flush=True,
                )
                continue

            # End-of-stream sentinel from the detection process.
            if None in message:
                break

            objclass_dict = message

            # Backward compatibility for the old OCR queue format:
            # {"Read text: ...": (1, timestamp)}
            if not ocr_enabled_event.is_set():
                objclass_dict = {
                    key: value
                    for key, value in objclass_dict.items()
                    if not str(key).lower().startswith('read text:')
                }
                if not objclass_dict:
                    continue

            candidate_key = None

            for key, value in objclass_dict.items():
                # Ignore malformed entries instead of crashing the TTS process.
                if not isinstance(value, (tuple, list)) or len(value) < 2:
                    print(
                        f'[Speech] Ignoring malformed message entry: '
                        f'{key!r}: {value!r}',
                        flush=True,
                    )
                    continue

                curr_timer = value[1]

                if key not in unique_objects_dict:
                    candidate_key = key
                    break

                prev_timer = unique_objects_dict[key][1]
                if curr_timer - prev_timer > SAME_OBJECT_COOLDOWN:
                    candidate_key = key
                    break

            if candidate_key is None:
                continue

            # OCR should be spoken without being shortened. Legacy OCR messages
            # still share the global speech gap to avoid talking over audio.
            is_legacy_ocr = str(candidate_key).lower().startswith('read text:')

            now = perf_counter()
            if (
                not is_legacy_ocr
                and now - last_global_speech_time < MIN_GLOBAL_SPEECH_GAP
            ):
                continue

            text = shorten_warning(str(candidate_key))

            # Metadata carried from detect_objects():
            # value = (count, detection_ready_perf, frame_id, frame_start_perf)
            value = objclass_dict[candidate_key]
            det_ready_perf = value[1] if isinstance(value, (tuple, list)) and len(value) > 1 else None
            frame_id = value[2] if isinstance(value, (tuple, list)) and len(value) > 2 else None
            frame_start_perf = value[3] if isinstance(value, (tuple, list)) and len(value) > 3 else None

            queue_wait_ms = (
                _ms(det_ready_perf, message_received_perf)
                if isinstance(det_ready_perf, (int, float))
                else None
            )

            # ------------------------------------------------------------
            # Terminal print latency:
            # This is the exact point where the selected object warning
            # becomes visible in the terminal.
            # ------------------------------------------------------------
            terminal_print_start_perf = perf_counter()
            print(text, flush=True)
            terminal_print_done_perf = perf_counter()

            terminal_print_duration_ms = _ms(terminal_print_start_perf, terminal_print_done_perf)

            detection_ready_to_terminal_print_ms = (
                _ms(det_ready_perf, terminal_print_done_perf)
                if isinstance(det_ready_perf, (int, float))
                else None
            )

            frame_to_terminal_print_ms = (
                _ms(frame_start_perf, terminal_print_done_perf)
                if isinstance(frame_start_perf, (int, float))
                else None
            )

            # ------------------------------------------------------------
            # TTS processing latency:
            # This measures time from just after terminal print until
            # tts.process_text(text) returns.
            # ------------------------------------------------------------
            tts_start_perf = perf_counter()
            tts.process_text(text)
            tts_done_perf = perf_counter()

            tts_process_ms = _ms(tts_start_perf, tts_done_perf)
            terminal_print_to_tts_done_ms = _ms(terminal_print_done_perf, tts_done_perf)

            log_latency(
                latency_q,
                type="speech",
                frame_id=frame_id,
                text=text,
                queue_wait_ms=queue_wait_ms,
                detection_ready_to_terminal_print_ms=detection_ready_to_terminal_print_ms,
                frame_to_terminal_print_ms=frame_to_terminal_print_ms,
                terminal_print_duration_ms=terminal_print_duration_ms,
                terminal_print_to_tts_done_ms=terminal_print_to_tts_done_ms,
                tts_process_ms=tts_process_ms,
                detection_ready_to_tts_done_ms=(
                    _ms(det_ready_perf, tts_done_perf)
                    if isinstance(det_ready_perf, (int, float))
                    else None
                ),
                end_to_end_to_tts_done_ms=(
                    _ms(frame_start_perf, tts_done_perf)
                    if isinstance(frame_start_perf, (int, float))
                    else None
                ),
            )

            unique_objects_dict[candidate_key] = objclass_dict[candidate_key]
            last_global_speech_time = tts_done_perf
            time.sleep(0.05)

    finally:
        tts.stop_stream()

def read_json(fname):
    f = open(fname, 'r')
    data = json.load(f)
    return data

def _load_coco_objects(labels_path: str) -> set:
    """Load COCO class names from the labels file for voice command validation."""
    try:
        with open(labels_path, 'r', encoding='utf-8') as f:
            return set(line.strip().lower() for line in f if line.strip())
    except Exception:
        return set()

# Globals
DETECTIONS = None
AVG_FRAME_RATE = 0.0
MODEL_H = None
MODEL_W = None
OBJ_TO_DETECT = None
OBJ_DET_FILTERING = False

USE_DEPTH_CAMERA = True


if __name__ == "__main__":

    json_data = read_json(
        '/home/smartcane/Documents/yolo_object/projects/Smartcane/core-project/config1.json'
    )

    print("[INFO] Loading ArcFace face database...")
    face_database = load_face_database(
        json_data.get("arcface_db_path", ARCFACE_DB_PATH)
    )
    print("[INFO] Loaded people:", list(face_database.keys()))

    connect_airpods(AIRPODS_MAC_ADDRESS)

    q                  = Queue()   # detection → speech  (existing)
    start_flag         = Queue()   # speech → detection  (existing countdown gate)
    cmd_queue          = Queue()   # STT → speech        (voice commands)
    det_snapshot_queue = Queue()   # detection → STT     (live detection snapshots)
    latency_q          = Queue()   # all modules → latency CSV logger

    latency_log_path = f"latency_logs/latency_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    p_latency = Process(
        target=latency_logger_process,
        args=(latency_q, latency_log_path)
    )

    coco_objects = _load_coco_objects(json_data['labels_path'])

    stt_model           = json_data.get('stt_model',            'tiny.en')
    stt_device          = json_data.get('stt_audio_device',     None)
    stt_log             = json_data.get('stt_log_path',         None)
    stt_silence_thresh  = json_data.get('stt_silence_threshold', 8)
    stt_q_thresh        = json_data.get('stt_q_threshold',      16)
    stt_vad_aggr        = json_data.get('stt_vad_aggressiveness', 1)

    ocr_queue = Queue(maxsize=2)

    # OCR starts disabled and is enabled only by the STT command.
    ocr_enabled_event = Event()
    ocr_enabled_event.clear()
    #print('[OCR] Text recognition is OFF. Say "turn on OCR" after the wake word.')
    
    p_obj_det = Process(
        target=detect_objects,
        args=(json_data, q, start_flag, det_snapshot_queue, face_database),
        kwargs={
            'ocr_frame_queue': ocr_queue,
            'ocr_enabled_event': ocr_enabled_event,
            'latency_q': latency_q,
        },
    )

    p_tts = Process(
        target=output_speech,
        args=(
            json_data,
            q,
            start_flag,
            cmd_queue,
            ocr_enabled_event,
            ocr_queue,
            latency_q,
        )
    )

    p_ocr = Process(
    target=run_ocr_subscript,
    kwargs={
        "frame_queue": ocr_queue,
        "tts_speech_queue": q,
        "start_flag": start_flag
    }
)

    p_stt = Process(
        target=run_stt_process,
        args=(json_data, cmd_queue, det_snapshot_queue, coco_objects),
        kwargs=dict(
            model=stt_model,
            device=stt_device,
            log_path=stt_log,
            silence_threshold=stt_silence_thresh,
            q_threshold=stt_q_thresh,
            vad_aggressiveness=stt_vad_aggr,
        )
    )

    p_latency.start()
    p_obj_det.start()
    p_ocr.start() # Fire up OCR subscript loop
    p_tts.start()
    p_stt.start()

    p_obj_det.join()
    p_tts.join()
    p_stt.terminate()
    p_ocr.terminate()
    p_ocr.join()
    p_stt.join()

    latency_q.put({"type": "stop"})
    p_latency.join(timeout=5)
    print(f"[LATENCY] Saved latency log to: {latency_log_path}")





    

    


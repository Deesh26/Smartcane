# Import Libraries
import os

# ---------------------------------------------------------------------------
# Clean terminal mode
# ---------------------------------------------------------------------------
# Keep this True for demo/final runs. Set DEBUG_TERMINAL=True only when you are
# actively debugging OCR/STT/camera internals.
CLEAN_TERMINAL = True
DEBUG_TERMINAL = False

# Suppress noisy native-library logs before importing camera/OCR/STT libraries.
os.environ.setdefault("LIBCAMERA_LOG_LEVELS", "*:FATAL")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("ORT_LOG_SEVERITY_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("FLAGS_minloglevel", "3")

import argparse
import contextlib
import sys
import warnings

warnings.filterwarnings("ignore", message="Unable to import Axes3D.*")
warnings.filterwarnings("ignore", message="No ccache found.*")
warnings.filterwarnings("ignore", category=UserWarning, module="paddle.*")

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
from datetime import datetime


def debug_print(*args, **kwargs):
    """Print only when terminal debugging is enabled."""
    if DEBUG_TERMINAL:
        print(*args, **kwargs)


@contextlib.contextmanager
def suppress_native_output(suppress_stdout=False, suppress_stderr=True):
    """Suppress noisy C/C++ library output inside a specific block.

    This is stronger than contextlib.redirect_stderr because libcamera, Vosk,
    Paddle, and other native libraries can write directly to file descriptors.
    """
    if not CLEAN_TERMINAL:
        yield
        return

    devnull_fd = None
    saved_stdout_fd = None
    saved_stderr_fd = None

    try:
        sys.stdout.flush()
        sys.stderr.flush()
        devnull_fd = os.open(os.devnull, os.O_WRONLY)

        if suppress_stdout:
            saved_stdout_fd = os.dup(1)
            os.dup2(devnull_fd, 1)

        if suppress_stderr:
            saved_stderr_fd = os.dup(2)
            os.dup2(devnull_fd, 2)

        yield

    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass

        if saved_stdout_fd is not None:
            os.dup2(saved_stdout_fd, 1)
            os.close(saved_stdout_fd)

        if saved_stderr_fd is not None:
            os.dup2(saved_stderr_fd, 2)
            os.close(saved_stderr_fd)

        if devnull_fd is not None:
            os.close(devnull_fd)

# Import Classes from Helper Files
from camera_system import CameraSystem
from text_to_speech import TTS
from depth_camera_system import DepthCameraSystem
from ocr_pipeline_latest import run_ocr_subscript

# Import STT pipeline and command handle 
from vosk_pipelineINT_ocr2_copy import run_stt_process, handle_command

AIRPODS_MAC_ADDRESS = "80:99:E7:47:B4:F9"  # Sony WH-1000XM5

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

        debug_print("[SharedHailo] Initializing a single VDevice handle...")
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
                debug_print(f"[SharedHailo] ArcFace load failed: {exc} — continuing YOLO-only mode")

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



class InterruptibleOCRSpeaker:
    """Nonblocking eSpeak-ng controller used only during OCR mode.

    Every new OCR result replaces the sentence that is currently being spoken.
    This keeps the output aligned with the newest recognized camera frame and
    avoids blocking the main speech/command loop inside TTS.process_text().
    """

    def __init__(self, json_data):
        self.voice = str(json_data.get("ocr_espeak_voice", "en"))
        self.rate = int(json_data.get("ocr_espeak_rate", 185))
        self.pitch = int(json_data.get("ocr_espeak_pitch", 50))
        self.amplitude = int(json_data.get("ocr_espeak_amplitude", 100))
        self._process = None
        self._lock = threading.Lock()

    def stop(self):
        """Stop the OCR sentence currently being spoken, if any."""
        with self._lock:
            process = self._process
            self._process = None

        if process is None or process.poll() is not None:
            return

        try:
            process.terminate()
            process.wait(timeout=0.20)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
                process.wait(timeout=0.20)
            except Exception:
                pass
        except Exception:
            pass

    def speak(self, text):
        """Immediately replace the current OCR speech with ``text``."""
        clean_text = " ".join(str(text).split()).strip()
        if not clean_text:
            return

        self.stop()

        command = [
            "espeak-ng",
            "-v", self.voice,
            "-s", str(self.rate),
            "-p", str(self.pitch),
            "-a", str(self.amplitude),
            clean_text,
        ]

        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except FileNotFoundError:
            print(
                "[OCR SPEECH] espeak-ng was not found. Install it with: "
                "sudo apt install espeak-ng",
                flush=True,
            )
            return
        except Exception as exc:
            print(
                f"[OCR SPEECH] Failed to start eSpeak-ng: {exc}",
                flush=True,
            )
            return

        with self._lock:
            self._process = process


def append_simple_detection_log(filepath, text):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(filepath, "a") as f:
        f.write(f"[{timestamp}] {text}\n")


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
        debug_print(f"[ArcFace] Recognition error: {exc}")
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
    debug_print(final_score)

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

        debug_print(active_score)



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
    face_recognition_event=None,
    face_result_queue=None,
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
    ocr_frame_id = 0

    # OCR uses a latest-frame policy. By default, submit every YOLO-processed
    # frame while OCR mode is enabled. Set this to 2 in config if CPU usage is
    # too high.
    ocr_every_n_frames = max(
        1, int(json_data.get("ocr_every_n_processed_frames", 1))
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

    FACE_RECOGNITION_AVAILABLE = json_data.get("face_recognition_enabled", True)
    arcface_hef_file = json_data.get("arcface_hef_path", ARCFACE_HEF_PATH)

    # ── FIXED: Single Unified Driver Instantiation ─────────────────────────
    # Initialize the single engine container context instead of individual calls
    with suppress_native_output(suppress_stdout=False, suppress_stderr=True):
        shared_hailo_engine = SharedHailo(
            yolo_hef_path=yolo_hef_file,
            arcface_hef_path=arcface_hef_file,
            face_recognition_enabled=FACE_RECOGNITION_AVAILABLE
        )

    MODEL_H, MODEL_W, _ = shared_hailo_engine.get_input_shape()
    assert MODEL_W is not None

    # Sync availability with whatever parameters worked out during runtime assignment
    FACE_RECOGNITION_AVAILABLE = shared_hailo_engine._arcface_enabled

    haar_detector = None
    if FACE_RECOGNITION_AVAILABLE:
        cascade_path = json_data.get("haar_cascade_path", "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml")
        haar_detector = cv2.CascadeClassifier(cascade_path)
        if haar_detector.empty():
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            haar_detector = cv2.CascadeClassifier(cascade_path)
        if haar_detector.empty():
            debug_print("[ArcFace] WARNING: Could not find Haar Cascade tracking file; face recognition features dropping off.")
            FACE_RECOGNITION_AVAILABLE = False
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

    with suppress_native_output(suppress_stdout=True, suppress_stderr=True):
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

    while cam.get_program_duration(perf_counter()) < program_duration_limit:
        frame, metadata, hstacked_frames = cam.capture_request()

        if USE_DEPTH_CAMERA and (frame_num % process_frame_modulo_value == 0):
            latest_depth = depth_cam.capture_and_release_frame()

        frame_num += 1

        if frame_num % process_frame_modulo_value == 0:
            frame = np.ascontiguousarray(frame[..., :3])

            # ── FIXED: Run YOLO on unified wrapper framework ────────────────
            results = shared_hailo_engine.run_yolo(frame)
            curr_timestamp = perf_counter()

            DETECTIONS = extract_detections(results, MODEL_H, MODEL_W, class_names, thresh)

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
            face_mode_enabled = (
                FACE_RECOGNITION_AVAILABLE
                and face_recognition_event is not None
                and face_recognition_event.is_set()
            )

            if frame is not None and ocr_is_enabled:
                frame_sequence_counter += 1

                if (
                    ocr_frame_queue is not None
                    and frame_sequence_counter >= ocr_every_n_frames
                ):
                    frame_sequence_counter = 0

                    ocr_frame_id += 1
                    captured_at = perf_counter()
                    ocr_packet = {
                        "frame": frame.copy(),
                        "frame_id": ocr_frame_id,
                        "captured_at": captured_at,
                    }

                    # Remove any waiting frame before adding this one. PaddleOCR
                    # therefore works on the newest available image instead of
                    # processing an old backlog.
                    try:
                        while True:
                            ocr_frame_queue.get_nowait()
                    except queue.Empty:
                        pass

                    try:
                        ocr_frame_queue.put_nowait(ocr_packet)
                        debug_print(
                            f"[OCR] Queued latest frame {ocr_frame_id}: "
                            f"{frame.shape}",
                            flush=True,
                        )
                    except queue.Full:
                        debug_print(
                            "[OCR] Frame queue stayed full; skipped frame "
                            f"{ocr_frame_id}",
                            flush=True,
                        )
            else:
                frame_sequence_counter = 0

            face_results = []
            person_detected_in_frame = False

            if len(DETECTIONS) > 0:
                detection_items = []
                face_recognitions_this_frame = 0

                for class_name, bbox, score in DETECTIONS:
                    is_person = class_name.lower() == "person"
                    if OBJ_DET_FILTERING and class_name not in OBJ_TO_DETECT:
                        if not (face_mode_enabled and is_person):
                            continue

                    direction = get_object_direction(bbox, MODEL_W)
                    distance_m = None
                    depth_debug_info = {}

                    if USE_DEPTH_CAMERA and latest_depth is not None and calib is not None:
                        distance_m, depth_debug_info = get_object_distance_from_projected_depth_roi(
                            latest_depth, bbox, calib, MODEL_W, MODEL_H, stride=3
                        )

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

                    if is_person and face_mode_enabled:
                        person_detected_in_frame = True
                        person_detection_counter += 1

                        recognition_interval = max(
                            1,
                            int(json_data.get(
                                "arcface_recognition_interval",
                                ARCFACE_RECOGNITION_INTERVAL,
                            )),
                        )

                        # ArcFace is executed only while the user has enabled
                        # dedicated face-recognition mode.
                        if (
                            person_detection_counter % recognition_interval == 0
                            and face_recognitions_this_frame
                            < face_cfg.get("max_faces_per_frame", 1)
                        ):
                            face_info = recognize_face_from_person_bbox(
                                frame,
                                bbox,
                                face_database,
                                shared_hailo_engine,
                                haar_detector,
                                face_cfg,
                            )
                            face_recognitions_this_frame += 1

                            if face_info["status"] in {"known", "unknown"}:
                                face_results.append({
                                    "status": face_info["status"],
                                    "name": face_info.get("name"),
                                    "score": face_info.get("score"),
                                    "direction": direction,
                                    "distance_m": distance_m,
                                    "bbox": bbox,
                                })

                            # Normal object speech is suppressed in this mode,
                            # but keeping the label generic prevents names from
                            # leaking into the default object-detection mode.
                            spoken_object_name = "person"
                        else:
                            face_info = {
                                "status": "skipped_interval",
                                "name": None,
                                "score": None,
                            }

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
                    objclass_dict[text] = (1, curr_timestamp)

                if len(objclass_dict) > 0:
                    q.put(objclass_dict)

            if face_mode_enabled and face_results and face_result_queue is not None:
                face_packet = {
                    "type": "face_result",
                    "faces": face_results,
                    "person_detected": person_detected_in_frame,
                    "captured_at": curr_timestamp,
                }

                # Latest-result policy: do not let old identities queue up.
                try:
                    while True:
                        face_result_queue.get_nowait()
                except queue.Empty:
                    pass
                except (EOFError, BrokenPipeError):
                    pass

                try:
                    face_result_queue.put_nowait(face_packet)
                except queue.Full:
                    pass

        new_time = perf_counter()
        inference_time_list.append((new_time - curr_time))
        curr_time = new_time

        if len(inference_time_list) > json_data['fps_calculator_buffer_size']:
            inference_time_list.pop(0)

        AVG_FRAME_RATE = len(inference_time_list) / sum(inference_time_list)
        with suppress_native_output(suppress_stdout=True, suppress_stderr=False):
            cam.manage_recording(perf_counter())

    q.put({None: None})
    cam.stop_camera()

    if USE_DEPTH_CAMERA:
        depth_cam.stop_camera()

    # ── FIXED: Clean up engine handle resource hooks safely ──────────────────
    shared_hailo_engine.close()
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Scene-description mode helpers
# ---------------------------------------------------------------------------
SCENE_ENABLE_PHRASES = (
    "enable scene",
    "enable scene description",
    "enable scene detection",
    "scene description on",
    "scene detection on",
    "scene mode on",
    "start scene",
    "start scene description",
    "start scene detection",
    "turn on scene",
    "turn on scene description",
    "turn on scene detection",
    "describe scene",
    "describe the scene",
    "analyze scene",
    "analyse scene",
    "analyze the scene",
    "analyse the scene",
    "scan scene",
    "scan the scene",
)

SCENE_DISABLE_PHRASES = (
    "disable scene",
    "disable scene description",
    "disable scene detection",
    "scene description off",
    "scene detection off",
    "scene mode off",
    "stop scene",
    "stop scene description",
    "stop scene detection",
    "turn off scene",
    "turn off scene description",
    "turn off scene detection",
)

FACE_ENABLE_PHRASES = (
    "enable face recognition",
    "enable facial recognition",
    "face recognition on",
    "facial recognition on",
    "start face recognition",
    "start facial recognition",
    "turn on face recognition",
    "turn on facial recognition",
    "identify faces",
    "recognize faces",
    "recognise faces",
)

FACE_DISABLE_PHRASES = (
    "disable face recognition",
    "disable facial recognition",
    "face recognition off",
    "facial recognition off",
    "stop face recognition",
    "stop facial recognition",
    "turn off face recognition",
    "turn off facial recognition",
)

# The system now waits for this voice command before starting the existing
# initialization countdown and releasing the detection/OCR processes.
INITIALIZATION_START_PHRASES = (
    "start",
    "begin",
)

# Use a specific phrase in normal operation to reduce accidental shutdowns.
PROGRAM_STOP_PHRASES = (
    "stop program",
    "stop the program",
    "kill program",
    "kill the program",
    "stop smart cane program",
    "stop the smart cane program",
    "kill smart cane program",
    "kill the smart cane program",
    "terminate smart cane program",
    "shut down smart cane program",
    "shutdown smart cane program",
)

_DIRECTION_WORDS = {"left", "right", "ahead"}


def clear_queue_safely(q_obj):
    """Remove queued items without blocking."""
    if q_obj is None:
        return
    try:
        while True:
            q_obj.get_nowait()
    except Exception:
        pass


def extract_command_text(cmd_msg):
    """Return a lower-case command string from common STT message formats."""
    if cmd_msg is None:
        return ""

    if isinstance(cmd_msg, str):
        return cmd_msg.strip().lower()

    if isinstance(cmd_msg, dict):
        for key in ("text", "command", "transcript", "utterance", "recognized_text"):
            value = cmd_msg.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip().lower()

        # Fallback for unusual command dictionaries.
        text_parts = []
        for value in cmd_msg.values():
            if isinstance(value, str):
                text_parts.append(value)
        return " ".join(text_parts).strip().lower()

    if isinstance(cmd_msg, (tuple, list)):
        return " ".join(str(part) for part in cmd_msg).strip().lower()

    return str(cmd_msg).strip().lower()


def command_matches_any(command_text, phrases):
    command_text = " ".join(command_text.lower().split())
    return any(phrase in command_text for phrase in phrases)


def is_scene_enable_command(cmd_msg):
    return command_matches_any(extract_command_text(cmd_msg), SCENE_ENABLE_PHRASES)


def is_scene_disable_command(cmd_msg):
    return command_matches_any(extract_command_text(cmd_msg), SCENE_DISABLE_PHRASES)


def is_face_enable_command(cmd_msg):
    return command_matches_any(extract_command_text(cmd_msg), FACE_ENABLE_PHRASES)


def is_face_disable_command(cmd_msg):
    return command_matches_any(extract_command_text(cmd_msg), FACE_DISABLE_PHRASES)


def is_initialization_start_command(cmd_msg):
    # Match these short commands exactly. Using substring matching here would
    # incorrectly treat commands such as "start face recognition" as the
    # initialization command.
    command_text = " ".join(extract_command_text(cmd_msg).split())
    return command_text in INITIALIZATION_START_PHRASES


def is_program_stop_command(cmd_msg):
    return command_matches_any(
        extract_command_text(cmd_msg),
        PROGRAM_STOP_PHRASES,
    )


def parse_detection_phrase(phrase):
    """Parse strings such as 'chair ahead at 1.2 meters'.

    The current detection process sends text keys instead of structured objects,
    so scene mode builds summaries from those keys.
    """
    raw = str(phrase).strip()
    if not raw or raw.startswith("__"):
        return None

    # Preserve decimal points in distances such as 1.2 meters.
    words = raw.replace(",", " ").split()
    if not words:
        return None

    direction_index = None
    direction = None
    for idx, word in enumerate(words):
        cleaned = word.lower().strip().strip(".:")
        if cleaned in _DIRECTION_WORDS:
            direction_index = idx
            direction = cleaned
            break

    if direction_index is None:
        return None

    name_words = words[:direction_index]
    name = " ".join(name_words).strip()
    if not name:
        name = "object"

    distance_m = None
    lowered = [w.lower().strip().strip(".:") for w in words]
    if "at" in lowered:
        at_idx = lowered.index("at")
        if at_idx + 1 < len(words):
            try:
                distance_m = float(words[at_idx + 1])
            except Exception:
                distance_m = None

    return {
        "name": name,
        "direction": direction,
        "distance_m": distance_m,
        "raw": raw,
    }


def format_about_distance(distance_m):
    if distance_m is None:
        return ""

    if distance_m < 1.25:
        return "about 1 meter"

    rounded = round(distance_m * 2.0) / 2.0
    if abs(rounded - 1.0) < 0.01:
        return "about 1 meter"

    return f"about {rounded:g} meters"


def _item_sort_key(item):
    direction = item.get("direction")
    distance = item.get("distance_m")
    if distance is None:
        distance = 99.0

    direction_weight = {
        "ahead": 0,
        "left": 1,
        "right": 1,
    }.get(direction, 2)

    return (direction_weight, distance)


def build_minimal_scene_description(objclass_dict):
    """Build a short scene summary from the current object-detection message."""
    parsed_items = []

    for key in objclass_dict.keys():
        key_text = str(key)
        if key_text.lower().startswith("read text:"):
            continue

        item = parse_detection_phrase(key_text)
        if item is not None:
            parsed_items.append(item)

    if not parsed_items:
        return ""

    parsed_items.sort(key=_item_sort_key)

    ahead_items = [item for item in parsed_items if item["direction"] == "ahead"]
    left_items = [item for item in parsed_items if item["direction"] == "left"]
    right_items = [item for item in parsed_items if item["direction"] == "right"]

    parts = []

    if ahead_items:
        main = ahead_items[0]
        name = main["name"]
        distance = main.get("distance_m")

        if distance is not None and distance <= 1.2:
            parts.append(f"Stop. {name} ahead.")
        else:
            distance_text = format_about_distance(distance)
            if distance_text:
                parts.append(f"{name} ahead, {distance_text}.")
            else:
                parts.append(f"{name} ahead.")

    if left_items:
        parts.append(f"{left_items[0]['name']} on left.")

    if right_items:
        parts.append(f"{right_items[0]['name']} on right.")

    if not parts and parsed_items:
        item = parsed_items[0]
        parts.append(f"{item['name']} {item['direction']}.")

    # Keep it minimal so it does not become distracting while walking.
    return " ".join(parts[:3])



def build_detailed_scene_description_from_samples(scene_samples):
    """Build a 2-5 sentence scene description from detections collected over time.

    Each sample is the current objclass_dict format used by this pipeline:
        {"person ahead at 1.2 meters": (1, timestamp), ...}

    The function counts repeated detections across the 10-second window so the
    spoken description is based on stable objects rather than a single noisy
    frame.
    """
    object_stats = {}
    total_samples = 0

    for sample in scene_samples:
        if not isinstance(sample, dict):
            continue

        total_samples += 1
        seen_this_sample = set()

        for key in sample.keys():
            key_text = str(key)
            if key_text.lower().startswith("read text:"):
                continue

            item = parse_detection_phrase(key_text)
            if item is None:
                continue

            name = item.get("name", "object").strip()
            direction = item.get("direction", "ahead")
            distance_m = item.get("distance_m")
            stable_key = (name.lower(), direction)

            # Count each object/direction only once per sample so a frame with
            # duplicate detections does not dominate the scene description.
            if stable_key in seen_this_sample:
                continue
            seen_this_sample.add(stable_key)

            if stable_key not in object_stats:
                object_stats[stable_key] = {
                    "name": name,
                    "direction": direction,
                    "count": 0,
                    "distances": [],
                }

            object_stats[stable_key]["count"] += 1
            if distance_m is not None:
                object_stats[stable_key]["distances"].append(distance_m)

    if not object_stats:
        return (
            "I analyzed the scene for ten seconds. "
            "I do not see any important nearby objects. "
            "The area in front appears clear based on the current camera view."
        )

    items = []
    for stats in object_stats.values():
        distances = stats["distances"]
        stable_distance = min(distances) if distances else None
        items.append({
            "name": stats["name"],
            "direction": stats["direction"],
            "count": stats["count"],
            "distance_m": stable_distance,
        })

    def sort_key(item):
        direction_rank = {"ahead": 0, "left": 1, "right": 1}.get(item["direction"], 2)
        distance = item["distance_m"] if item["distance_m"] is not None else 99.0
        # More repeated detections should rank higher, so use negative count.
        return (direction_rank, distance, -item["count"])

    items.sort(key=sort_key)
    ahead_items = [item for item in items if item["direction"] == "ahead"]
    left_items = [item for item in items if item["direction"] == "left"]
    right_items = [item for item in items if item["direction"] == "right"]

    sentences = ["I analyzed the scene for ten seconds."]

    if ahead_items:
        main = ahead_items[0]
        dist_text = format_about_distance(main.get("distance_m"))
        if dist_text:
            sentences.append(f"The main object ahead is {main['name']}, {dist_text} away.")
        else:
            sentences.append(f"The main object ahead is {main['name']}.")
    else:
        sentences.append("I do not see a major object directly ahead.")

    side_parts = []
    if left_items:
        side_parts.append(f"on the left, I see {left_items[0]['name']}")
    if right_items:
        side_parts.append(f"on the right, I see {right_items[0]['name']}")
    if side_parts:
        sentences.append("Around you, " + "; and ".join(side_parts) + ".")

    closest = min(
        [item for item in items if item.get("distance_m") is not None],
        key=lambda item: item["distance_m"],
        default=None,
    )
    if closest is not None:
        closest_distance = format_about_distance(closest["distance_m"])
        sentences.append(
            f"The closest detected object is {closest['name']} {closest['direction']}, {closest_distance} away."
        )

    blocked_ahead = any(
        item.get("distance_m") is not None and item["distance_m"] <= 1.2
        for item in ahead_items
    )
    if blocked_ahead:
        sentences.append("The path ahead appears blocked, so slow down or stop before moving forward.")
    elif ahead_items:
        sentences.append("The path ahead has objects present, so proceed carefully.")
    else:
        sentences.append("The path ahead appears relatively clear from the current view.")

    # Keep the response in the requested 2-5 sentence range.
    return " ".join(sentences[:5])

def output_speech(
    json_data,
    q,
    start_flag,
    cmd_queue,
    ocr_enabled_event,
    ocr_frame_queue,
    ocr_result_queue,
    face_recognition_event,
    face_result_queue,
    shutdown_event,
):
    """Central speech process.

    Normal object/scene/command responses continue to use the existing TTS
    class. OCR uses InterruptibleOCRSpeaker so a newer OCR result can stop and
    replace an older sentence immediately.
    """
    last_global_speech_time = 0.0
    MIN_GLOBAL_SPEECH_GAP = 1.5
    SAME_OBJECT_COOLDOWN = 6.0
    MAX_WORDS_PER_WARNING = 5

    last_ocr_text = ""
    last_ocr_speech_time = 0.0
    OCR_SAME_TEXT_COOLDOWN_SECONDS = float(
        json_data.get("ocr_same_text_repeat_seconds", 2.0)
    )

    SUPPRESS_OBJECT_FEEDBACK_DURING_OCR = True
    SUPPRESS_OBJECT_FEEDBACK_DURING_FACE_RECOGNITION = True

    last_face_signature = None
    last_face_speech_time = 0.0
    FACE_SAME_RESULT_COOLDOWN_SECONDS = float(
        json_data.get("face_same_result_repeat_seconds", 5.0)
    )
    FACE_MAX_ANNOUNCED_PER_RESULT = max(
        1, int(json_data.get("face_max_announced_per_result", 2))
    )
    FACE_SPEAK_DISTANCE = bool(json_data.get("face_speak_distance", True))

    scene_description_enabled = False
    scene_collecting = False
    scene_analysis_start_time = 0.0
    scene_samples = []
    SCENE_ANALYSIS_SECONDS = float(json_data.get("scene_analysis_seconds", 10.0))
    SCENE_MAX_SAMPLES = int(json_data.get("scene_max_samples", 120))
    last_scene_disable_time = 0.0

    tts = TTS(json_data['tts_model_path'])
    tts.start_stream()
    ocr_speaker = InterruptibleOCRSpeaker(json_data)

    def vocalize_duration(time_rem):
        if time_rem >= 60:
            return time_rem % 60 == 0
        if 5 < time_rem < 60:
            return time_rem % 10 == 0
        return True

    countdown_duration = max(0, int(json_data.get('init_countdown', 5)))
    system_started = False
    countdown_in_progress = False

    def run_initialization_countdown():
        """Speak the configured countdown and release waiting workers."""
        nonlocal system_started, countdown_in_progress

        if system_started:
            print('[COMMAND] Smart Cane is already running.', flush=True)
            tts.process_text('Smart cane is already running.')
            return

        if countdown_in_progress:
            print('[COMMAND] Initialization countdown is already running.', flush=True)
            tts.process_text('Initialization countdown is already running.')
            return

        countdown_in_progress = True
        print('[COMMAND] Starting initialization countdown.', flush=True)
        tts.process_text('Starting initialization countdown.')

        try:
            for time_remaining in range(countdown_duration, -1, -1):
                time.sleep(1)
                if vocalize_duration(time_remaining):
                    text = (
                        f'{time_remaining} seconds'
                        if time_remaining > 5
                        else str(time_remaining)
                    )
                    tts.process_text(text)

            # Two workers consume this queue: object detection and OCR.
            start_flag.put(['Start'])
            start_flag.put(['Start'])
            system_started = True
            print('[SYSTEM] Initialization complete. Smart Cane started.', flush=True)
            tts.process_text('Initialization complete. Smart cane started.')
        finally:
            countdown_in_progress = False

    def request_program_stop():
        """Stop this run and explicitly stop the systemd user service.

        An explicit systemctl stop prevents Restart=always from launching the
        pipeline again. The shared event also makes manual terminal runs exit.
        """
        print('[COMMAND] Program stop requested.', flush=True)
        ocr_speaker.stop()
        tts.process_text('Stopping smart cane program.')
        shutdown_event.set()

        try:
            subprocess.Popen(
                [
                    'systemctl',
                    '--user',
                    'stop',
                    '--no-block',
                    'smartcane.service',
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except Exception as exc:
            debug_print(f'[COMMAND] Could not stop systemd service: {exc}', flush=True)

    def shorten_warning(text):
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

    def is_legacy_ocr_key(key):
        return str(key).lower().startswith('read text:')

    def remove_stale_object_messages_after_ocr(objclass_dict, min_timestamp):
        """Drop object messages that were queued during OCR or scene mode."""
        if min_timestamp <= 0.0:
            return objclass_dict

        filtered = {}
        for key, value in objclass_dict.items():
            if is_legacy_ocr_key(key):
                filtered[key] = value
                continue

            if not isinstance(value, (tuple, list)) or len(value) < 2:
                continue

            try:
                message_timestamp = float(value[1])
            except Exception:
                continue

            if message_timestamp >= min_timestamp:
                filtered[key] = value

        return filtered

    def drain_latest_ocr_result():
        """Return only the newest waiting OCR result."""
        latest = None
        while True:
            try:
                latest = ocr_result_queue.get_nowait()
            except queue.Empty:
                break
            except (EOFError, BrokenPipeError):
                break
        return latest

    def speak_ocr_result(message):
        nonlocal last_global_speech_time
        nonlocal last_ocr_speech_time
        nonlocal last_ocr_text

        if not isinstance(message, dict):
            return False
        if message.get('type') != 'ocr_result':
            return False

        if scene_description_enabled:
            return True

        # Inference can finish after OCR has been switched off.
        if not ocr_enabled_event.is_set():
            debug_print(
                '[OCR SPEECH] Late result ignored because OCR is OFF.',
                flush=True,
            )
            return True

        recognized_text = ' '.join(
            str(message.get('text', '')).split()
        ).strip()
        if not recognized_text:
            return True

        current_time = perf_counter()
        is_same_text = recognized_text == last_ocr_text

        # Only quick repeats of the same text are suppressed. A changed text
        # string always interrupts the previous sentence immediately.
        if (
            is_same_text
            and current_time - last_ocr_speech_time
            < OCR_SAME_TEXT_COOLDOWN_SECONDS
        ):
            return True

        frame_id = message.get('frame_id', '?')
        captured_at = message.get('captured_at')
        result_age = None
        try:
            result_age = current_time - float(captured_at)
        except (TypeError, ValueError):
            pass

        age_text = (
            f' | result_age={result_age:.3f}s'
            if result_age is not None
            else ''
        )

        print(
            f'[OCR SPEECH][frame={frame_id}] Read text: '
            f'{recognized_text}{age_text}',
            flush=True,
        )

        # Nonblocking and interruptible: a later message can replace this one.
        ocr_speaker.speak(recognized_text)

        last_ocr_text = recognized_text
        last_ocr_speech_time = current_time
        last_global_speech_time = current_time
        return True

    def drain_latest_face_result():
        """Return only the newest waiting face-recognition result."""
        latest = None
        while True:
            try:
                latest = face_result_queue.get_nowait()
            except queue.Empty:
                break
            except (EOFError, BrokenPipeError):
                break
        return latest

    def speak_face_result(message):
        nonlocal last_global_speech_time
        nonlocal last_face_signature
        nonlocal last_face_speech_time

        if not isinstance(message, dict):
            return False
        if message.get("type") != "face_result":
            return False

        # A late ArcFace result may arrive immediately after the mode is off.
        if not face_recognition_event.is_set():
            return False

        raw_faces = message.get("faces", [])
        if not isinstance(raw_faces, list):
            return False

        faces = []
        seen = set()
        for item in raw_faces:
            if not isinstance(item, dict):
                continue
            status = item.get("status")
            if status not in {"known", "unknown"}:
                continue

            name = str(item.get("name") or "Unknown").strip()
            direction = str(item.get("direction") or "ahead").strip().lower()
            dedupe_key = (status, name.lower(), direction)
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            faces.append(item)

        if not faces:
            return False

        def face_sort_key(item):
            known_rank = 0 if item.get("status") == "known" else 1
            distance = item.get("distance_m")
            if distance is None:
                distance = 99.0
            return (known_rank, float(distance))

        faces.sort(key=face_sort_key)
        faces = faces[:FACE_MAX_ANNOUNCED_PER_RESULT]

        signature = tuple(
            (
                item.get("status"),
                str(item.get("name") or "Unknown").lower(),
                str(item.get("direction") or "ahead").lower(),
            )
            for item in faces
        )

        current_time = perf_counter()
        if (
            signature == last_face_signature
            and current_time - last_face_speech_time
            < FACE_SAME_RESULT_COOLDOWN_SECONDS
        ):
            return False

        phrases = []
        for item in faces:
            status = item.get("status")
            name = str(item.get("name") or "Unknown").strip()
            direction = str(item.get("direction") or "ahead").strip().lower()
            distance_m = item.get("distance_m")

            spoken_name = name if status == "known" else "Unknown person"
            if direction == "left":
                phrase = f"{spoken_name} on the left"
            elif direction == "right":
                phrase = f"{spoken_name} on the right"
            else:
                phrase = f"{spoken_name} ahead"

            if FACE_SPEAK_DISTANCE and distance_m is not None:
                try:
                    phrase += f" at {float(distance_m):.1f} meters"
                except (TypeError, ValueError):
                    pass

            phrases.append(phrase)

        face_text = ". ".join(phrases) + "."
        print(f"[FACE] {face_text}", flush=True)
        ocr_speaker.stop()
        tts.process_text(face_text)

        last_face_signature = signature
        last_face_speech_time = perf_counter()
        last_global_speech_time = last_face_speech_time
        return True

    print(
        '[SYSTEM] Waiting for voice command: start or begin',
        flush=True,
    )
    tts.process_text(
        'Smart cane is ready. Say start or begin after the wake word.'
    )

    unique_objects_dict = {}
    last_ocr_enabled_state = ocr_enabled_event.is_set()
    last_ocr_disable_time = 0.0
    last_face_enabled_state = face_recognition_event.is_set()
    last_face_disable_time = 0.0

    try:
        while True:
            # Voice commands have priority over OCR speech.
            while True:
                try:
                    cmd_msg = cmd_queue.get_nowait()
                except queue.Empty:
                    break
                except Exception as exc:
                    debug_print(f'[CMD] Queue error: {exc}', flush=True)
                    break

                ocr_speaker.stop()
                cmd_type = cmd_msg.get('type') if isinstance(cmd_msg, dict) else None

                if (
                    cmd_type in {'start_initialization', 'start_countdown'}
                    or is_initialization_start_command(cmd_msg)
                ):
                    run_initialization_countdown()
                    last_global_speech_time = perf_counter()
                    continue

                if (
                    cmd_type in {'stop_program', 'kill_program', 'shutdown_program'}
                    or is_program_stop_command(cmd_msg)
                ):
                    request_program_stop()
                    return

                # Wake-word acknowledgement and other simple TTS messages must
                # still be allowed before initialization. Otherwise the wake
                # message "Yes?" is incorrectly replaced by the initialization
                # warning.
                if cmd_type == 'tts':
                    handle_command(
                        cmd_msg,
                        tts,
                        ocr_enabled_event=ocr_enabled_event,
                        ocr_frame_queue=ocr_frame_queue,
                    )
                    last_global_speech_time = perf_counter()
                    continue

                # All feature-mode commands require the main system to have
                # completed its initialization countdown first.
                if not system_started:
                    print('[COMMAND] System has not been initialized yet.', flush=True)
                    tts.process_text('Say start or begin first.')
                    last_global_speech_time = perf_counter()
                    continue

                if cmd_type in {'scene_on', 'scene_describe'} or is_scene_enable_command(cmd_msg):
                    scene_description_enabled = True
                    scene_collecting = True
                    scene_analysis_start_time = perf_counter()
                    scene_samples = []
                    unique_objects_dict.clear()
                    clear_queue_safely(ocr_frame_queue)
                    clear_queue_safely(ocr_result_queue)
                    clear_queue_safely(face_result_queue)
                    ocr_enabled_event.clear()
                    face_recognition_event.clear()
                    print('[MODE] Scene analysis started.', flush=True)
                    tts.process_text('Analyzing scene.')
                    last_global_speech_time = perf_counter()
                    continue

                if cmd_type == 'scene_off' or is_scene_disable_command(cmd_msg):
                    scene_description_enabled = False
                    scene_collecting = False
                    scene_samples = []
                    unique_objects_dict.clear()
                    last_scene_disable_time = perf_counter()
                    print('[MODE] Scene description disabled.', flush=True)
                    tts.process_text('Scene description off.')
                    last_global_speech_time = perf_counter()
                    continue

                if (
                    cmd_type in {'face_on', 'face_recognition_on'}
                    or is_face_enable_command(cmd_msg)
                ):
                    scene_description_enabled = False
                    scene_collecting = False
                    scene_samples = []
                    last_scene_disable_time = perf_counter()

                    ocr_enabled_event.clear()
                    clear_queue_safely(ocr_frame_queue)
                    clear_queue_safely(ocr_result_queue)
                    clear_queue_safely(face_result_queue)

                    face_recognition_event.set()
                    unique_objects_dict.clear()
                    last_face_signature = None
                    last_face_speech_time = 0.0
                    print('[MODE] Face recognition enabled.', flush=True)
                    tts.process_text('Face recognition on. Looking for faces.')
                    last_global_speech_time = perf_counter()
                    continue

                if (
                    cmd_type in {'face_off', 'face_recognition_off'}
                    or is_face_disable_command(cmd_msg)
                ):
                    face_recognition_event.clear()
                    clear_queue_safely(face_result_queue)
                    unique_objects_dict.clear()
                    last_face_disable_time = perf_counter()
                    last_face_signature = None
                    print('[MODE] Face recognition disabled.', flush=True)
                    tts.process_text('Face recognition off.')
                    last_global_speech_time = perf_counter()
                    continue

                should_exit = handle_command(
                    cmd_msg,
                    tts,
                    ocr_enabled_event=ocr_enabled_event,
                    ocr_frame_queue=ocr_frame_queue,
                )

                if ocr_enabled_event.is_set() and scene_description_enabled:
                    scene_description_enabled = False
                    scene_collecting = False
                    scene_samples = []
                    unique_objects_dict.clear()
                    last_scene_disable_time = perf_counter()
                    debug_print(
                        '[MODE] Scene description disabled because OCR is active.',
                        flush=True,
                    )

                if ocr_enabled_event.is_set() and face_recognition_event.is_set():
                    face_recognition_event.clear()
                    clear_queue_safely(face_result_queue)
                    last_face_disable_time = perf_counter()
                    last_face_signature = None
                    debug_print(
                        '[MODE] Face recognition disabled because OCR is active.',
                        flush=True,
                    )

                if should_exit:
                    return

            current_ocr_enabled_state = ocr_enabled_event.is_set()
            if current_ocr_enabled_state != last_ocr_enabled_state:
                unique_objects_dict.clear()

                if current_ocr_enabled_state:
                    clear_queue_safely(ocr_result_queue)
                    last_ocr_text = ''
                    last_ocr_speech_time = 0.0
                else:
                    last_ocr_disable_time = perf_counter()
                    ocr_speaker.stop()
                    clear_queue_safely(ocr_frame_queue)
                    clear_queue_safely(ocr_result_queue)

                last_ocr_enabled_state = current_ocr_enabled_state

            current_face_enabled_state = face_recognition_event.is_set()
            if current_face_enabled_state != last_face_enabled_state:
                unique_objects_dict.clear()
                clear_queue_safely(face_result_queue)

                if current_face_enabled_state:
                    last_face_signature = None
                    last_face_speech_time = 0.0
                else:
                    last_face_disable_time = perf_counter()
                    last_face_signature = None

                last_face_enabled_state = current_face_enabled_state

            # OCR results are checked before object messages. Drain the queue so
            # only the most recent recognized frame is considered.
            latest_ocr_message = drain_latest_ocr_result()
            if latest_ocr_message is not None:
                speak_ocr_result(latest_ocr_message)
                continue

            latest_face_message = drain_latest_face_result()
            if (
                latest_face_message is not None
                and speak_face_result(latest_face_message)
            ):
                continue

            if scene_description_enabled and scene_collecting:
                if perf_counter() - scene_analysis_start_time >= SCENE_ANALYSIS_SECONDS:
                    scene_text = build_detailed_scene_description_from_samples(scene_samples)
                    print(f'[SCENE] {scene_text}', flush=True)
                    ocr_speaker.stop()
                    tts.process_text(scene_text)
                    scene_collecting = False
                    last_global_speech_time = perf_counter()
                    continue

            try:
                message = q.get(timeout=0.05)
            except queue.Empty:
                continue
            except (EOFError, BrokenPipeError):
                debug_print('[Speech] Queue connection closed.', flush=True)
                break

            # Backward compatibility if an older OCR worker still sends its
            # result through the shared detection queue.
            if speak_ocr_result(message):
                continue

            if not isinstance(message, dict):
                debug_print(
                    f'[Speech] Ignoring invalid queue item: {message!r}',
                    flush=True,
                )
                continue

            if None in message:
                break

            objclass_dict = message

            if scene_description_enabled:
                objclass_dict = {
                    key: value
                    for key, value in objclass_dict.items()
                    if not is_legacy_ocr_key(key)
                }

                if scene_collecting and objclass_dict:
                    scene_samples.append(dict(objclass_dict))
                    if len(scene_samples) > SCENE_MAX_SAMPLES:
                        scene_samples = scene_samples[-SCENE_MAX_SAMPLES:]

                if (
                    scene_collecting
                    and perf_counter() - scene_analysis_start_time
                    >= SCENE_ANALYSIS_SECONDS
                ):
                    scene_text = build_detailed_scene_description_from_samples(
                        scene_samples
                    )
                    print(f'[SCENE] {scene_text}', flush=True)
                    ocr_speaker.stop()
                    tts.process_text(scene_text)
                    scene_collecting = False
                    last_global_speech_time = perf_counter()

                continue

            if ocr_enabled_event.is_set() and SUPPRESS_OBJECT_FEEDBACK_DURING_OCR:
                # Object detection continues internally, but its speech is
                # suppressed while dedicated text-reading mode is active.
                continue

            if (
                face_recognition_event.is_set()
                and SUPPRESS_OBJECT_FEEDBACK_DURING_FACE_RECOGNITION
            ):
                # YOLO still finds people for ArcFace, but object warnings are
                # silent until dedicated face-recognition mode is disabled.
                continue

            objclass_dict = remove_stale_object_messages_after_ocr(
                objclass_dict,
                max(
                    last_ocr_disable_time,
                    last_scene_disable_time,
                    last_face_disable_time,
                ),
            )
            objclass_dict = {
                key: value
                for key, value in objclass_dict.items()
                if not is_legacy_ocr_key(key)
            }
            if not objclass_dict:
                continue

            candidate_key = None
            for key, value in objclass_dict.items():
                if not isinstance(value, (tuple, list)) or len(value) < 2:
                    debug_print(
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

            now = perf_counter()
            if now - last_global_speech_time < MIN_GLOBAL_SPEECH_GAP:
                continue

            text = shorten_warning(str(candidate_key))
            print(f'[SPEECH] {text}', flush=True)
            ocr_speaker.stop()
            tts.process_text(text)

            unique_objects_dict[candidate_key] = objclass_dict[candidate_key]
            last_global_speech_time = perf_counter()
            time.sleep(0.05)

    finally:
        ocr_speaker.stop()
        tts.stop_stream()

def run_ocr_subscript_clean(*args, **kwargs):
    """Hide Paddle/native stderr while keeping OCR result prints visible."""
    if not CLEAN_TERMINAL:
        return run_ocr_subscript(*args, **kwargs)

    try:
        with suppress_native_output(suppress_stdout=False, suppress_stderr=True):
            return run_ocr_subscript(*args, **kwargs)
    except Exception as exc:
        print(f"[OCR] Worker stopped with error: {exc}", flush=True)
        raise


def run_stt_process_clean(*args, **kwargs):
    """Run STT with Vosk/Kaldi logs disabled and add start/stop commands.

    The existing Vosk helper only forwards commands that match its internal
    command table. Therefore, merely adding "start" to this main pipeline is
    not enough—the helper must also recognize it and place a structured
    message on ``cmd_queue``. The patch is applied inside the STT child process
    so no separate helper-file edit is required.
    """
    try:
        import vosk
        vosk.SetLogLevel(-1)
    except Exception:
        pass

    import json as _json
    import vosk_pipelineINT_ocr2_copy as _stt_module

    processor_cls = _stt_module.VoiceCommandProcessor
    pipeline_cls = _stt_module.VoskPipeline

    if not getattr(processor_cls, '_smartcane_start_stop_patched', False):
        def _handle_start_initialization(self, match):
            _stt_module.log('[CMD] Initialization start requested.')
            self._cmd_queue.put({'type': 'start_initialization'})

        def _handle_stop_program(self, match):
            _stt_module.log('[CMD] Program stop requested.')
            self._cmd_queue.put({'type': 'stop_program'})

        processor_cls._handle_start_initialization = _handle_start_initialization
        processor_cls._handle_stop_program = _handle_stop_program

        original_processor_init = processor_cls.__init__

        def patched_processor_init(self, *init_args, **init_kwargs):
            original_processor_init(self, *init_args, **init_kwargs)

            # Insert these first so exact "start"/"begin" commands are handled
            # before broader feature commands such as "start OCR".
            self._commands.insert(0, {
                'name': 'start_initialization',
                'patterns': [r'^\s*(?:start|begin)\s*$'],
                'handler': self._handle_start_initialization,
            })
            self._commands.insert(1, {
                'name': 'stop_program',
                'patterns': [
                    r'^\s*(?:stop|kill)\s+(?:the\s+)?program\s*$',
                    r'^\s*(?:stop|kill)\s+(?:the\s+)?smart\s*cane(?:\s+program)?\s*$',
                    r'^\s*terminate\s+(?:the\s+)?smart\s*cane(?:\s+program)?\s*$',
                ],
                'handler': self._handle_stop_program,
            })

        processor_cls.__init__ = patched_processor_init

        original_build_grammar = pipeline_cls._build_grammar

        def patched_build_grammar(self):
            try:
                grammar_items = set(_json.loads(original_build_grammar(self)))
            except Exception:
                grammar_items = set()

            grammar_items.update({
                'start',
                'begin',
                'stop program',
                'stop the program',
                'kill program',
                'kill the program',
                'stop smart cane',
                'stop smart cane program',
                'kill smart cane',
                'kill smart cane program',
                'terminate smart cane program',
            })
            return _json.dumps(sorted(grammar_items))

        pipeline_cls._build_grammar = patched_build_grammar
        processor_cls._smartcane_start_stop_patched = True

    return _stt_module.run_stt_process(*args, **kwargs)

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

    print("[SYSTEM] Loading face database...", flush=True)
    face_database = load_face_database(
        json_data.get("arcface_db_path", ARCFACE_DB_PATH)
    )
    print("[SYSTEM] Loaded people:", ", ".join(list(face_database.keys())), flush=True)

    connect_airpods(AIRPODS_MAC_ADDRESS)

    q                  = Queue()   # detection → speech  (existing)
    start_flag         = Queue()   # speech → detection/OCR countdown gate
    cmd_queue          = Queue()   # STT → speech        (voice commands)
    det_snapshot_queue = Queue()   # detection → STT     (live detection snapshots)
    shutdown_event     = Event()   # speech → parent     (stop entire program)
    shutdown_event.clear()

    coco_objects = _load_coco_objects(json_data['labels_path'])

    stt_model           = json_data.get('stt_model',            'tiny.en')
    stt_device          = json_data.get('stt_audio_device',     None)
    stt_log             = json_data.get('stt_log_path',         None)
    stt_silence_thresh  = json_data.get('stt_silence_threshold', 8)
    stt_q_thresh        = json_data.get('stt_q_threshold',      16)
    stt_vad_aggr        = json_data.get('stt_vad_aggressiveness', 1)

    # Queue size one enforces a latest-frame/latest-result policy.
    ocr_frame_queue = Queue(maxsize=1)
    ocr_result_queue = Queue(maxsize=1)
    face_result_queue = Queue(maxsize=1)

    # Dedicated recognition modes start disabled and are voice-controlled.
    ocr_enabled_event = Event()
    ocr_enabled_event.clear()
    face_recognition_event = Event()
    face_recognition_event.clear()
    #print('[OCR] Text recognition is OFF. Say "turn on OCR" after the wake word.')
    
    p_obj_det = Process(
        target=detect_objects,
        args=(json_data, q, start_flag, det_snapshot_queue, face_database),
        kwargs={
            'ocr_frame_queue': ocr_frame_queue,
            'ocr_enabled_event': ocr_enabled_event,
            'face_recognition_event': face_recognition_event,
            'face_result_queue': face_result_queue,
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
            ocr_frame_queue,
            ocr_result_queue,
            face_recognition_event,
            face_result_queue,
            shutdown_event,
        )
    )

    p_ocr = Process(
        target=run_ocr_subscript_clean,
        kwargs={
            "frame_queue": ocr_frame_queue,
            "tts_speech_queue": ocr_result_queue,
            "start_flag": start_flag,
            "ocr_enabled_event": ocr_enabled_event,
        },
    )

    p_stt = Process(
        target=run_stt_process_clean,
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

    p_obj_det.start()
    p_ocr.start() # Fire up OCR subscript loop
    p_tts.start()
    p_stt.start()

    child_processes = [p_obj_det, p_ocr, p_tts, p_stt]

    try:
        while True:
            if shutdown_event.is_set():
                print('[SYSTEM] Shutdown event received.', flush=True)
                break

            # If the central speech process exits, stop the remaining workers
            # instead of leaving the parent blocked forever.
            if not p_tts.is_alive():
                print('[SYSTEM] Speech process exited.', flush=True)
                break

            # Normal completion of the detector eventually causes speech to
            # receive the queue sentinel and exit.
            if not p_obj_det.is_alive() and not p_tts.is_alive():
                break

            time.sleep(0.20)

    except KeyboardInterrupt:
        print('[SYSTEM] Keyboard interrupt received.', flush=True)
        shutdown_event.set()

    finally:
        shutdown_event.set()

        clear_queue_safely(ocr_frame_queue)
        try:
            ocr_frame_queue.put_nowait(None)
        except queue.Full:
            pass
        except Exception:
            pass

        for process in child_processes:
            if process.is_alive():
                process.terminate()

        for process in child_processes:
            process.join(timeout=3.0)
            if process.is_alive():
                process.kill()
                process.join(timeout=1.0)

        print('[SYSTEM] Smart Cane program stopped.', flush=True)





    

    


# Import Libraries
import argparse
import cv2
import numpy as np
from pathlib import Path

from picamera2 import MappedArray, Picamera2, Preview

import time
from time import perf_counter
import random
import threading
import queue

from multiprocessing import Event, Process, Queue, Manager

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
                print(f"[SharedHailo] ArcFace successfully loaded onto shared VDevice ({af_shape[0]}x{af_shape[1]})")
            except Exception as exc:
                print(f"[SharedHailo] ArcFace load failed: {exc} — continuing YOLO-only mode")

        # Serialize chip access
        self._lock = threading.Lock()
        print(f"[SharedHailo] YOLO ready on shared VDevice ({self._yolo_h}x{self._yolo_w})")

    def get_input_shape(self):
        return self._yolo_h, self._yolo_w, self._yolo_c

    def run_yolo(self, frame: np.ndarray):
        InferVStreams = self._hp["InferVStreams"]
        with self._lock:
            with self._yolo_net.activate():
                with InferVStreams(self._yolo_net, self._yolo_in_params, self._yolo_out_params) as pipeline:
                    in_name  = list(self._yolo_in_params.keys())[0]
                    out_name = list(self._yolo_out_params.keys())[0]
                    input_data = {in_name: frame[np.newaxis]}
                    raw = pipeline.infer(input_data)
                return raw[out_name][0]

    def run_arcface(self, face_bgr: np.ndarray):
        if not self._arcface_enabled:
            return None
        InferVStreams = self._hp["InferVStreams"]
        face = cv2.resize(face_bgr, (self.ARCFACE_INPUT_W, self.ARCFACE_INPUT_H))
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = face.astype(np.uint8)
        with self._lock:
            with self._af_net.activate():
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
            print("[SharedHailo] Released single shared VDevice resources successfully.")
        except Exception:
            pass


def load_face_database(db_path=ARCFACE_DB_PATH):
    with open(db_path, "r") as f:
        database = json.load(f)
    return {name: np.array(embedding, dtype=np.float32) for name, embedding in database.items()}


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
        subprocess.run(['bluetoothctl', 'connect', mac_address], capture_output=True, text=True, check=True)
    except Exception:
        pass


def append_simple_detection_log(filepath, text):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(filepath, "a") as f:
        f.write(f"[{timestamp}] {text}\n")


def extract_detections(hailo_output, w, h, class_names, threshold=0.5):
    global DETECTIONS, OBJ_TO_DETECT, OBJ_DET_FILTERING
    results = []
    for class_id, detections in enumerate(hailo_output):
        if OBJ_DET_FILTERING:
            if class_names[class_id] in OBJ_TO_DETECT:
                for detection in detections:
                    score = detection[4]
                    if score >= threshold:
                        y0, x0, y1, x1 = detection[:4]
                        bbox = (int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))
                        results.append([class_names[class_id], bbox, score])
        else:
            for detection in detections:
                score = detection[4]
                if score >= threshold:
                    y0, x0, y1, x1 = detection[:4]
                    bbox = (int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))
                    results.append([class_names[class_id], bbox, score])
    return results


def draw_objects(request):
    global DETECTIONS, MODEL_W, MODEL_H, AVG_FRAME_RATE, OBJ_TO_DETECT, OBJ_DET_FILTERING
    current_detections = DETECTIONS
    if current_detections:
        with MappedArray(request, "lores") as m:
            if OBJ_DET_FILTERING:
                for class_name, bbox, score in current_detections:
                    if class_name in OBJ_TO_DETECT:
                        x0, y0, x1, y1 = bbox
                        label = f"{class_name} %{int(score * 100)}"
                        cv2.rectangle(m.array, (x0, y0), (x1, y1), (0, 255, 0, 0), 2)
                        cv2.putText(m.array, label, (x0 + 5, y0 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0, 0), 1, cv2.LINE_AA)
    with MappedArray(request, "lores") as m:
        text = f'FPS: {AVG_FRAME_RATE:.1f}'
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_size = cv2.getTextSize(text, font, 1, 2)[0]
        text_x = MODEL_W - text_size[0] - 10
        text_y = text_size[1] + 10
        cv2.putText(m.array, str(text), (text_x, text_y), font, 1, (255, 255, 255), 2, cv2.LINE_AA)


def scale_camera_matrix(mtx, from_w, from_h, to_w, to_h):
    scaled = mtx.copy().astype(np.float32)
    scaled[0, 0] *= to_w / from_w
    scaled[1, 1] *= to_h / from_h
    scaled[0, 2] *= to_w / from_w
    scaled[1, 2] *= to_h / from_h
    return scaled


def get_object_distance_from_projected_depth_roi(depth_map, bbox, calib, target_w, target_h, stride=3, expand_ratio=0.15):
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
    v_coords, u_coords = np.mgrid[0:depth_h:stride, 0:depth_w:stride]
    u = u_coords.reshape(-1)
    v = v_coords.reshape(-1)
    z = depth_map[0:depth_h:stride, 0:depth_w:stride].reshape(-1)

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
    points_depth = np.vstack((X_d, Y_d, z))
    points_rgb = (R_inv @ points_depth) + T_inv

    X_r, Y_r, Z_r = points_rgb[0], points_rgb[1], points_rgb[2]
    valid_z = Z_r > 0
    X_r, Y_r, Z_r = X_r[valid_z], Y_r[valid_z], Z_r[valid_z]

    if Z_r.size == 0:
        return None, {}

    fx_r, fy_r, cx_r, cy_r = rgb_mtx[0, 0], rgb_mtx[1, 1], rgb_mtx[0, 2], rgb_mtx[1, 2]
    u_rgb = (X_r * fx_r / Z_r + cx_r).astype(np.int32)
    v_rgb = (Y_r * fy_r / Z_r + cy_r).astype(np.int32)

    inside_bbox = (u_rgb >= x0) & (u_rgb <= x1) & (v_rgb >= y0) & (v_rgb <= y1)
    roi_depth_values = Z_r[inside_bbox]

    if roi_depth_values.size == 0:
        return None, {}

    distance_m = float(np.median(roi_depth_values) / 1000.0)
    return distance_m, {"median_mm": float(np.median(roi_depth_values)), "valid_pixels": int(roi_depth_values.size)}


def get_object_direction(bbox, image_width):
    x0, y0, x1, y1 = bbox
    center_x = (x0 + x1) / 2
    if center_x < image_width * 0.33: return "left"
    elif center_x > image_width * 0.66: return "right"
    else: return "ahead"


def _detect_faces_haar(frame_bgr, detector, min_size=(60, 60)):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=min_size)
    if len(faces) == 0: return []
    return sorted(faces, key=lambda b: b[2] * b[3], reverse=True)


def recognize_face_from_person_bbox(frame, bbox, face_database, arcface_model, haar_detector, cfg):
    if not face_database:
        return {"status": "disabled", "name": None, "score": None}
    try:
        x0, y0, x1, y1 = bbox
        h, w = frame.shape[:2]
        x0, x1 = max(0, min(int(x0), w - 1)), max(0, min(int(x1), w))
        y0, y1 = max(0, min(int(y0), h - 1)), max(0, min(int(y1), h))

        if x1 <= x0 or y1 <= y0:
            return {"status": "no_face", "name": None, "score": None}

        person_h = y1 - y0
        y1_face_search = max(y0 + 1, min(int(y0 + person_h * cfg.get("person_crop_top_ratio", 0.65)), y1))
        person_crop = frame[y0:y1_face_search, x0:x1]
        if person_crop.size == 0:
            return {"status": "no_face", "name": None, "score": None}

        haar_boxes = _detect_faces_haar(person_crop, haar_detector)
        if not haar_boxes:
            return {"status": "no_face", "name": None, "score": None}

        fx, fy, fw, fh = haar_boxes[0]
        pad = int(0.15 * max(fw, fh))
        fx1, fy1 = max(0, fx - pad), max(0, fy - pad)
        fx2, fy2 = min(person_crop.shape[1], fx + fw + pad), min(person_crop.shape[0], fy + fh + pad)

        face_crop = person_crop[fy1:fy2, fx1:fx2]
        if face_crop.size == 0:
            return {"status": "no_face", "name": None, "score": None}

        embedding = arcface_model.get_embedding(face_crop)
        name, score = match_arcface(embedding, face_database, cfg.get("arcface_threshold", ARCFACE_THRESHOLD))
        return {"status": "known" if name != "Unknown" else "unknown", "name": name, "score": score}
    except Exception as exc:
        print(f"[ArcFace] Recognition error: {exc}")
        return {"status": "error", "name": None, "score": None}


def detect_objects(
    json_data,
    q,
    start_flag,
    det_snapshot_queue,
    face_database,
    ocr_frame_queue=None,
    ocr_enabled_event=None,
    runtime_filter_list=None,  # <-- Added cross-process shared filter tracking
):
    global DETECTIONS, MODEL_W, MODEL_H, AVG_FRAME_RATE, OBJ_TO_DETECT, OBJ_DET_FILTERING

    latest_depth = None
    calib = None
    frame_sequence_counter = 0
    ocr_every_n_frames = max(1, int(json_data.get("ocr_every_n_processed_frames", 5)))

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
    DISTANCE_FILTERING_ENABLED = json_data.get("distance_filtering", {}).get("enabled", True)
    MAX_DISTANCE_M = json_data.get("distance_filtering", {}).get("max_distance_m", 3.0)

    priority_json_path = json_data.get("object_priority_json_path", "coco_object_priorities.json")
    try:
        with open(priority_json_path, "r", encoding="utf-8") as f:
            OBJECT_PRIORITIES = json.load(f)
    except Exception:
        OBJECT_PRIORITIES = {}

    FACE_RECOGNITION_ENABLED = json_data.get("face_recognition_enabled", True)
    arcface_hef_file = json_data.get("arcface_hef_path", ARCFACE_HEF_PATH)

    shared_hailo_engine = SharedHailo(
        yolo_hef_path=yolo_hef_file, 
        arcface_hef_path=arcface_hef_file,
        face_recognition_enabled=FACE_RECOGNITION_ENABLED
    )

    MODEL_H, MODEL_W, _ = shared_hailo_engine.get_input_shape()
    FACE_RECOGNITION_ENABLED = shared_hailo_engine._arcface_enabled

    haar_detector = None
    if FACE_RECOGNITION_ENABLED:
        cascade_path = json_data.get("haar_cascade_path", "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml")
        haar_detector = cv2.CascadeClassifier(cascade_path)
        if haar_detector.empty():
            FACE_RECOGNITION_ENABLED = False

    if USE_DEPTH_CAMERA:
        rgb_mtx, depth_mtx, R, T = np.load("rgb_camera_matrix.npy"), np.load("depth_camera_matrix.npy"), np.load("stereo_R.npy"), np.load("stereo_T.npy")
        calib = {"rgb_mtx_scaled": scale_camera_matrix(rgb_mtx, 640, 480, MODEL_W, MODEL_H), "depth_mtx": depth_mtx, "R_inv": R.T, "T_inv": -R.T @ T}

    with open(json_data['labels_path'], 'r', encoding="utf-8") as f:
        class_names = f.read().splitlines()

    inference_time_list = []
    cam = CameraSystem(
        desired_objdet_framerate=json_data['desired_objdet_framerate'], input_image_shape=(MODEL_H, MODEL_W),
        max_recordings=json_data['max_recordings'], max_recording_duration=json_data['max_recording_duration'],
        max_interval_between_recordings=json_data['max_interval_between_recordings'], sensor_mode=json_data['sensor_mode'],
        record_framerate=json_data['recording_framerate'], frame_stabilization=json_data['frame_stabilization'], show_preview=json_data['show_preview']
    )
    cam.start_camera(perf_counter())
    if USE_DEPTH_CAMERA:
        depth_cam = DepthCameraSystem()

    if json_data["autofocus_continuous_enabled"]: cam.set_autofocus_cts()
    else: cam.set_autofocus_manual(json_data['manual_lens_position'])

    cam.assign_pre_callback(draw_objects)
    frame_num, curr_time, person_detection_counter = 0, perf_counter(), 0

    while cam.get_program_duration(perf_counter()) < json_data['program_duration_limit']:
        frame, metadata, hstacked_frames = cam.capture_request()
        if USE_DEPTH_CAMERA and (frame_num % json_data['process_frame_modulo_value'] == 0):
            latest_depth = depth_cam.capture_and_release_frame()

        frame_num += 1
        if frame_num % json_data['process_frame_modulo_value'] == 0:
            frame = np.ascontiguousarray(frame[..., :3])
            results = shared_hailo_engine.run_yolo(frame)
            curr_timestamp = perf_counter()

            DETECTIONS = extract_detections(results, MODEL_H, MODEL_W, class_names, thresh)

            ocr_is_enabled = (ocr_enabled_event is not None and ocr_enabled_event.is_set())
            if frame is not None and ocr_is_enabled:
                frame_sequence_counter += 1
                if ocr_frame_queue is not None and frame_sequence_counter >= ocr_every_n_frames:
                    frame_sequence_counter = 0
                    try: ocr_frame_queue.get_nowait()
                    except queue.Empty: pass
                    try: ocr_frame_queue.put_nowait(frame.copy())
                    except queue.Full: pass
            else:
                frame_sequence_counter = 0

            if len(DETECTIONS) > 0:
                detection_items = []
                snapshot_items = []  # To feed voice query snap snapshots
                face_recognitions_this_frame = 0

                for class_name, bbox, score in DETECTIONS:
                    if OBJ_DET_FILTERING and class_name not in OBJ_TO_DETECT:
                        continue

                    # Runtime list command block drop guard
                    if runtime_filter_list is not None and class_name.lower() in runtime_filter_list:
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

                    if FACE_RECOGNITION_ENABLED and class_name.lower() == "person":
                        person_detection_counter += 1
                        if (person_detection_counter % json_data.get("arcface_recognition_interval", ARCFACE_RECOGNITION_INTERVAL) == 0) \
                           and face_recognitions_this_frame < face_cfg.get("max_faces_per_frame", 2):
                            
                            face_info = recognize_face_from_person_bbox(
                                frame, bbox, face_database, shared_hailo_engine, haar_detector, face_cfg
                            )
                            face_recognitions_this_frame += 1

                            if face_info["status"] == "known":
                                spoken_object_name = face_info["name"]
                            elif face_info["status"] == "unknown":
                                spoken_object_name = "unknown person"
                        else:
                            spoken_object_name = "person"

                    # Custom Face Name drop guard tracking logic
                    if runtime_filter_list is not None and spoken_object_name.lower() in runtime_filter_list:
                        continue

                    if distance_m is not None:
                        text = f"{spoken_object_name} {direction} at {distance_m:.1f} meters"
                    else:
                        text = f"{spoken_object_name} {direction}"

                    priority = OBJECT_PRIORITIES.get(class_name, 80)
                    distance_rank = distance_m if distance_m is not None else 999.0

                    detection_items.append({
                        "class_name": class_name, "bbox": bbox, "score": score, "direction": direction,
                        "distance_m": distance_m, "distance_rank": distance_rank, "priority": priority,
                        "text": text, "depth_debug_info": depth_debug_info, "face_info": face_info
                    })
                    
                    # Store tracking labels (such as names) into the snapshot queue
                    snapshot_items.append([spoken_object_name, bbox, score])

                # Push fully evaluated labels (including face names) to the snapshot queue
                while not det_snapshot_queue.empty():
                    try: det_snapshot_queue.get_nowait()
                    except Exception: break
                det_snapshot_queue.put(snapshot_items)

                if ACTIVE_OBJECT_FILTERING:
                    for item in detection_items:
                        priority = item["priority"]
                        distance_m = item["distance_m"] if item["distance_m"] is not None else 4.0
                        item["final_score"] = (((81 - priority) * 40) + ((4.0 - distance_m) * 60))
                    detection_items.sort(key=lambda item: item["final_score"], reverse=True)

                objclass_dict = {}
                for item in detection_items:
                    text = item["text"]
                    append_simple_detection_log(simple_log_path, text)
                    objclass_dict[text] = (1, curr_timestamp)

                if len(objclass_dict) > 0:
                    q.put(objclass_dict)

        new_time = perf_counter()
        inference_time_list.append((new_time - curr_time))
        curr_time = new_time
        if len(inference_time_list) > json_data['fps_calculator_buffer_size']:
            inference_time_list.pop(0)

        AVG_FRAME_RATE = len(inference_time_list) / sum(inference_time_list)
        cam.manage_recording(perf_counter())

    q.put({None: None})
    cam.stop_camera()
    if USE_DEPTH_CAMERA: depth_cam.stop_camera()
    shared_hailo_engine.close()
    cv2.destroyAllWindows()


def output_speech(
    json_data, q, start_flag, cmd_queue, ocr_enabled_event, ocr_frame_queue,
    runtime_filter_list=None, # <-- Passed filter down to command worker handler
):
    last_global_speech_time = 0.0
    MIN_GLOBAL_SPEECH_GAP = 1.5
    SAME_OBJECT_COOLDOWN = 6.0
    MAX_WORDS_PER_WARNING = 5

    tts = TTS(json_data['tts_model_path'])
    tts.start_stream()

    def vocalize_duration(time_rem):
        if time_rem >= 60: return time_rem % 60 == 0
        if 5 < time_rem < 60: return time_rem % 10 == 0
        return True

    def shorten_warning(text):
        if text.lower().startswith('read text:'): return text
        words = text.split()
        if 'at' in words:
            try:
                at_idx = words.index('at')
                before_at = words[:at_idx]
                direction = before_at[-1] if before_at and before_at[-1] in {'left', 'right', 'ahead'} else ''
                obj_words = before_at[:-1] if direction else before_at
                output = f'{" ".join(obj_words)} {words[at_idx + 1]} meters'
                if direction: output += f' {direction}'
                return output
            except Exception: pass
        return ' '.join(words[:MAX_WORDS_PER_WARNING])

    def speak_ocr_result(message):
        nonlocal last_global_speech_time
        if not isinstance(message, dict) or message.get('type') != 'ocr_result': return False
        if not ocr_enabled_event.is_set(): return True
        recognized_text = str(message.get('text', '')).strip()
        if not recognized_text: return True
        tts.process_text(f'Read text: {recognized_text}')
        last_global_speech_time = perf_counter()
        return True

    time_remaining = json_data['init_countdown']
    while time_remaining >= 0:
        time.sleep(1)
        if vocalize_duration(time_remaining):
            tts.process_text(f'{time_remaining} seconds' if time_remaining > 5 else str(time_remaining))
        time_remaining -= 1

    start_flag.put(['Start'])
    start_flag.put(['Start'])
    unique_objects_dict = {}

    try:
        while True:
            while True:
                try: cmd_msg = cmd_queue.get_nowait()
                except queue.Empty: break
                
                should_exit = handle_command(
                    cmd_msg, tts, 
                    ocr_enabled_event=ocr_enabled_event, 
                    ocr_frame_queue=ocr_frame_queue,
                    runtime_filter_list=runtime_filter_list # <-- Dispatched reference link
                )
                if should_exit: return

            try: message = q.get(timeout=0.10)
            except queue.Empty: continue
            except (EOFError, BrokenPipeError): break

            if speak_ocr_result(message): continue
            if not isinstance(message, dict) or None in message: break

            objclass_dict = message
            if not ocr_enabled_event.is_set():
                objclass_dict = {k: v for k, v in objclass_dict.items() if not str(k).lower().startswith('read text:')}
                if not objclass_dict: continue

            candidate_key = None
            for key, value in objclass_dict.items():
                if not isinstance(value, (tuple, list)) or len(value) < 2: continue
                curr_timer = value[1]
                if key not in unique_objects_dict:
                    candidate_key = key
                    break
                if curr_timer - unique_objects_dict[key][1] > SAME_OBJECT_COOLDOWN:
                    candidate_key = key
                    break

            if candidate_key is None: continue
            is_legacy_ocr = str(candidate_key).lower().startswith('read text:')
            if not is_legacy_ocr and perf_counter() - last_global_speech_time < MIN_GLOBAL_SPEECH_GAP:
                continue

            text = shorten_warning(str(candidate_key))
            print(text, flush=True)
            tts.process_text(text)
            unique_objects_dict[candidate_key] = objclass_dict[candidate_key]
            last_global_speech_time = perf_counter()
            time.sleep(0.05)
    finally:
        tts.stop_stream()

def read_json(fname):
    with open(fname, 'r') as f: return json.load(f)

def _load_coco_objects(labels_path: str) -> set:
    try:
        with open(labels_path, 'r', encoding='utf-8') as f:
            return set(line.strip().lower() for line in f if line.strip())
    except Exception: return set()


DETECTIONS, AVG_FRAME_RATE, MODEL_H, MODEL_W, OBJ_TO_DETECT, OBJ_DET_FILTERING = None, 0.0, None, None, None, False
USE_DEPTH_CAMERA = True

if __name__ == "__main__":
    json_data = read_json('/home/smartcane/Documents/yolo_object/projects/Smartcane/core-project/config.json')
    face_database = load_face_database(json_data.get("arcface_db_path", ARCFACE_DB_PATH))
    connect_airpods(AIRPODS_MAC_ADDRESS)

    # Initialize cross-process synchronized infrastructure
    manager = Manager()
    runtime_filter_list = manager.list()

    q, start_flag, cmd_queue, det_snapshot_queue = Queue(), Queue(), Queue(), Queue()
    coco_objects = _load_coco_objects(json_data['labels_path'])
    ocr_queue = Queue(maxsize=2)
    ocr_enabled_event = Event()
    ocr_enabled_event.clear()
    
    p_obj_det = Process(
        target=detect_objects,
        args=(json_data, q, start_flag, det_snapshot_queue, face_database),
        kwargs={'ocr_frame_queue': ocr_queue, 'ocr_enabled_event': ocr_enabled_event, 'runtime_filter_list': runtime_filter_list},
    )
    p_tts = Process(
        target=output_speech,
        args=(json_data, q, start_flag, cmd_queue, ocr_enabled_event, ocr_queue),
        kwargs={'runtime_filter_list': runtime_filter_list}
    )
    p_ocr = Process(target=run_ocr_subscript, kwargs={"frame_queue": ocr_queue, "tts_speech_queue": q, "start_flag": start_flag})
    p_stt = Process(
        target=run_stt_process,
        args=(json_data, cmd_queue, det_snapshot_queue, coco_objects),
        kwargs=dict(
            model=json_data.get('stt_model', 'tiny.en'), device=json_data.get('stt_audio_device'), log_path=json_data.get('stt_log_path'),
            silence_threshold=json_data.get('stt_silence_threshold', 8), q_threshold=json_data.get('stt_q_threshold', 16), vad_aggressiveness=json_data.get('stt_vad_aggressiveness', 1),
        )
    )

    p_obj_det.start()
    p_ocr.start()
    p_tts.start()
    p_stt.start()

    p_obj_det.join()
    p_tts.join()
    p_stt.terminate()
    p_ocr.terminate()
    p_ocr.join()
    p_stt.join()
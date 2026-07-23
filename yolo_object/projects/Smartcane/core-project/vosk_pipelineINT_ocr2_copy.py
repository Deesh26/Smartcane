#!/usr/bin/env python3
"""
Vosk + OpenWakeWord STT Pipeline for Raspberry Pi Smart Cane

Purpose:
- Keep the same wake-word architecture as the Whisper pipeline.
- Use Vosk instead of Whisper for command recognition.
- Keep the same public interface expected by the main pipeline:
    from vosk_pipelineINT import run_stt_process, handle_command

Required model path example:
    vosk_models/vosk-model-small-en-in-0.4
"""

import argparse
import json
import queue
import re
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

# sounddevice and openwakeword are imported lazily inside functions/classes
# so PortAudio is not touched in the parent process before multiprocessing fork.

def read_json(fname):
    with open(fname, 'r') as f:
        data = json.load(f)
    return data

try:
    from rich.console import Console
    console = Console()

    def log(msg):
        console.print(f"[dim]{datetime.now().strftime('%H:%M:%S')}[/dim] {msg}")
except ImportError:
    def log(msg):
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

config_path = "/home/smartcane/Documents/yolo_object/projects/Smartcane/core-project/config1.json"
try:
    json_data = read_json(config_path)
    OBJ_TO_DETECT = set(json_data.get('obj_det_classes', []))
except Exception:
    OBJ_TO_DETECT = set()


# ══════════════════════════════════════════════════════════════════════════════
#  Listeners
# ══════════════════════════════════════════════════════════════════════════════

class TerminalListener:
    def on_transcript(self, text: str):
        print(f"\r[{datetime.now().strftime('%H:%M:%S')}] {text}", flush=True)


class FileListener:
    def __init__(self, log_path: Path):
        self._f = open(log_path, "a", encoding="utf-8")

    def on_transcript(self, text: str):
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {text}"
        self._f.write(line + "\n")
        self._f.flush()
        print(line, flush=True)

    def close(self):
        self._f.close()


class ComboListener:
    def __init__(self, log_path: Path):
        self._term = TerminalListener()
        self._file = FileListener(log_path)

    def on_transcript(self, text: str):
        self._term.on_transcript(text)
        self._file.on_transcript(text)

    def close(self):
        self._file.close()


# ══════════════════════════════════════════════════════════════════════════════
#  Voice Command Processor
# ══════════════════════════════════════════════════════════════════════════════

class VoiceCommandProcessor:
    """
    Matches transcripts to command patterns and puts structured dicts on
    cmd_queue for output_speech to handle.
    """

    SLEEP_PATTERNS = [
        r'\bsleep\b',
        r'\bstop\s+listening\b',
        r'\bcancel\b',
        r'\bnever\s+mind\b',
    ]

    def __init__(self, cmd_queue, detections_getter, coco_objects: set):
        self._cmd_queue = cmd_queue
        self._detections_getter = detections_getter
        self._coco_objects = coco_objects
        self._pending_confirm = None

        self._commands = [
            {
                'name': 'shutdown',
                'patterns': [
                    r'^shut\s*down',
                    r'^power\s*off',
                    r'^turn\s*off\s+(?:the\s+)?(?:pi|system|device)\s*$',
                    r'shutdown\s*pi',
                    r'\bhalt\b',
                ],
                'handler': self._handle_shutdown,
            },
            {
                'name': 'detect_all_people',
                'patterns': [
                    r'detect\s*all\s*people',
                    r'find\s*all\s*people',
                    r'show\s*all\s*people',
                    r'\ball\s*people\b',
                    r'\bevery\s*person\b',
                    r'where\s*are\s*(?:the\s*)?people',
                ],
                'handler': self._handle_detect_all_people,
            },
            {
                'name': 'count_object',
                'patterns': [
                    r'how\s*many\s+(\w+(?:\s+\w+)?)\s+(?:are\s+there|did\s+you\s+see|have\s+you\s+seen)',
                    r'count\s+(?:the\s+)?(\w+(?:\s+\w+)?)',
                    r'number\s+of\s+(\w+(?:\s+\w+)?)',
                    r'total\s+(\w+(?:\s+\w+)?)',
                    r'(\w+(?:\s+\w+)?)\s+count',
                ],
                'handler': self._handle_count_object,
            },
            {
                'name': 'filter_object',
                'patterns': [
                    r'remove\s+(\w+(?:\s+\w+)?)',
                    r'filter\s+(\w+(?:\s+\w+)?)',
                    r'ignore\s+(\w+(?:\s+\w+)?)',
                    r'stop\s+detecting\s+(\w+(?:\s+\w+)?)',
                ],
                'handler': self._handle_filter_object,
            },
            {
                'name': 'clear_filters',
                'patterns': [
                    r'clear\s+filters',
                    r'reset\s+filters',
                    r'show\s+everything',
                ],
                'handler': self._handle_clear_filters,
            },
            {
                'name': 'find_object',
                'patterns': [
                    r'(?:find|locate|where\s+is|where\s+are|look\s+for|search\s+for)\s+(?:the\s+|a\s+)?(\w+(?:\s+\w+)?)',
                    r'(?:can\s+you\s+)?(?:see|spot)\s+(?:a\s+|the\s+)?(\w+(?:\s+\w+)?)',
                    r'is\s+there\s+a\s+(\w+(?:\s+\w+)?)',
                ],
                'handler': self._handle_find_object,
            },
            {
                'name': 'ocr_on',
                'patterns': [
                    r'^(?:turn|switch)\s+on\s+(?:the\s+)?(?:ocr|o\s+c\s+r|text\s+recognition)\s*$',
                    r'^(?:enable|start)\s+(?:the\s+)?(?:ocr|o\s+c\s+r|text\s+recognition)\s*$',
                    r'^(?:read|scan)\s+(?:the\s+)?text\s*$',
                ],
                'handler': self._handle_ocr_on,
            },
            {
                'name': 'ocr_off',
                'patterns': [
                    r'^(?:turn|switch)\s+off\s+(?:the\s+)?(?:ocr|o\s+c\s+r|text\s+recognition)\s*$',
                    r'^(?:disable|stop)\s+(?:the\s+)?(?:ocr|o\s+c\s+r|text\s+recognition)\s*$',
                ],
                'handler': self._handle_ocr_off,
            },
            {
                'name': 'scene_on',
                'patterns': [
                    r'^(?:turn|switch)\s+on\s+(?:the\s+)?(?:scene|scene\s+description|scene\s+detection|scene\s+mode)\s*$',
                    r'^(?:enable|start)\s+(?:the\s+)?(?:scene|scene\s+description|scene\s+detection|scene\s+mode)\s*$',
                    r'^(?:describe|analyze|analyse|scan)\s+(?:the\s+)?scene\s*$',
                ],
                'handler': self._handle_scene_on,
            },
            {
                'name': 'scene_off',
                'patterns': [
                    r'^(?:turn|switch)\s+off\s+(?:the\s+)?(?:scene|scene\s+description|scene\s+detection|scene\s+mode)\s*$',
                    r'^(?:disable|stop)\s+(?:the\s+)?(?:scene|scene\s+description|scene\s+detection|scene\s+mode)\s*$',
                ],
                'handler': self._handle_scene_off,
            },
            {
                'name': '_confirm_yes',
                'patterns': [r'^\s*(?:yes|yeah|yep|confirm|go\s+ahead|do\s+it)\s*$'],
                'handler': self._handle_confirm_yes,
            },
            {
                'name': '_confirm_no',
                'patterns': [r'^\s*(?:no|nope|cancel|abort)\s*$'],
                'handler': self._handle_confirm_no,
            },
        ]

    def process_transcript(self, text: str) -> str | None:
        text_lower = text.strip().lower()
        log(f"[STT] {text_lower!r}")

        for pat in self.SLEEP_PATTERNS:
            if re.search(pat, text_lower):
                log("[CMD] Sleep command — returning to idle.")
                self._cmd_queue.put({'type': 'tts', 'text': 'Going to sleep.'})
                return '_sleep'

        for cmd in self._commands:
            for pattern in cmd['patterns']:
                m = re.search(pattern, text_lower)
                if m:
                    cmd['handler'](m)
                    return None

        log("[CMD] No command matched.")
        return None

    def _handle_shutdown(self, match):
        log("[CMD] Shutdown requested — awaiting confirmation.")
        self._pending_confirm = {'name': 'shutdown', 'payload': {'type': 'shutdown'}}
        self._cmd_queue.put({'type': 'tts', 'text': 'Shutdown requested. Say yes to confirm or no to cancel.'})

    def _handle_confirm_yes(self, match):
        if self._pending_confirm:
            log(f"[CMD] Confirmed: {self._pending_confirm['name']}")
            self._cmd_queue.put(self._pending_confirm['payload'])
            self._pending_confirm = None
        else:
            log("[CMD] 'Yes' received but nothing pending.")

    def _handle_confirm_no(self, match):
        if self._pending_confirm:
            log(f"[CMD] Cancelled: {self._pending_confirm['name']}")
            self._cmd_queue.put({'type': 'tts', 'text': 'Cancelled.'})
            self._pending_confirm = None

    def _handle_ocr_on(self, match):
        log("[CMD] OCR enable requested.")
        self._cmd_queue.put({'type': 'ocr_on'})

    def _handle_ocr_off(self, match):
        log("[CMD] OCR disable requested.")
        self._cmd_queue.put({'type': 'ocr_off'})

    def _handle_scene_on(self, match):
        log("[CMD] Scene analysis requested.")
        self._cmd_queue.put({'type': 'scene_on'})

    def _handle_scene_off(self, match):
        log("[CMD] Scene description disable requested.")
        self._cmd_queue.put({'type': 'scene_off'})

    def _handle_detect_all_people(self, match):
        self._cmd_queue.put({
            'type': 'detect_all_people',
            'detections': self._detections_getter() or [],
        })

    def _handle_count_object(self, match):
        raw_obj = match.group(1).strip() if match.lastindex else ''
        obj, is_face = self._resolve_target(raw_obj)
        
        self._cmd_queue.put({
            'type': 'count_object',
            'object': obj,
            'is_face': is_face,
            'detections': self._detections_getter() or [],
        })

    def _handle_filter_object(self, match):
        raw_obj = match.group(1).strip() if match.lastindex else ''
        obj, is_face = self._resolve_target(raw_obj)
        
        self._cmd_queue.put({
            'type': 'filter_object',
            'object': obj,
            'is_face': is_face
        })
        
    def _handle_clear_filters(self, match):
        log("[CMD] Clear all runtime filters requested.")
        self._cmd_queue.put({'type': 'clear_filters'})

    def _handle_find_object(self, match):
        raw_obj = match.group(1).strip() if match.lastindex else ''
        obj, is_face = self._resolve_target(raw_obj)
        
        self._cmd_queue.put({
            'type': 'find_object',
            'object': obj,
            'is_face': is_face,
            'detections': self._detections_getter() or [],
        })

    def _resolve_target(self, raw: str) -> tuple[str, bool]:
        """
        Resolves whether a string is a standard object class or a face name.
        Returns: (resolved_string, is_face)
        """
        raw_clean = raw.lower().strip().rstrip('s')
        
        # 1. Check if it fits the object detection vocabulary config
        if raw_clean in OBJ_TO_DETECT:
            return raw_clean, False
            
        for obj in OBJ_TO_DETECT:
            if obj.startswith(raw_clean) or raw_clean.startswith(obj):
                return obj, False
                
        # 2. Check general COCO vocabulary fallback
        if raw_clean in self._coco_objects:
            return raw_clean, False

        # 3. If it matches nothing in standard object list classes, parse as a face/name
        return raw.strip(), True


# ══════════════════════════════════════════════════════════════════════════════
#  Command response handler  (runs inside output_speech process)
# ══════════════════════════════════════════════════════════════════════════════

def _get_object_direction_safe(bbox, image_width):
    try:
        import __main__
        func = getattr(__main__, 'get_object_direction', None)
        if callable(func):
            return func(bbox, image_width)
    except Exception:
        pass

    x0, y0, x1, y1 = bbox
    center_x = (x0 + x1) / 2
    if center_x < image_width * 0.33:
        return 'left'
    if center_x > image_width * 0.66:
        return 'right'
    return 'ahead'


def handle_command(
    msg: dict,
    tts,
    ocr_enabled_event=None,
    ocr_frame_queue=None,
    runtime_filter_list=None,
) -> bool:
    if not isinstance(msg, dict):
        log(f"[CMD] Ignoring invalid command message: {msg!r}")
        return False

    cmd_type = msg.get('type')

    if cmd_type == 'ocr_on':
        if ocr_enabled_event is None:
            log("[CMD] OCR event was not supplied to handle_command.")
            tts.process_text('Text recognition is unavailable.')
        elif ocr_enabled_event.is_set():
            tts.process_text('Text recognition is already on.')
        else:
            if ocr_frame_queue is not None:
                try:
                    while True:
                        ocr_frame_queue.get_nowait()
                except queue.Empty:
                    pass
            ocr_enabled_event.set()
            log("[CMD] OCR enabled.")
            tts.process_text('Text recognition turned on.')
        return False

    if cmd_type == 'ocr_off':
        was_enabled = (ocr_enabled_event is not None and ocr_enabled_event.is_set())
        if ocr_enabled_event is not None:
            ocr_enabled_event.clear()
        if ocr_frame_queue is not None:
            try:
                while True:
                    ocr_frame_queue.get_nowait()
            except queue.Empty:
                pass
        log("[CMD] OCR disabled.")
        if was_enabled:
            tts.process_text('Text recognition turned off.')
        else:
            tts.process_text('Text recognition is already off.')
        return False

    if cmd_type == 'tts':
        tts.process_text(msg.get('text', ''))

    elif cmd_type == 'shutdown':
        tts.process_text('Shutting down. Goodbye.')
        time.sleep(2)
        subprocess.run(['sudo', 'shutdown', '-h', 'now'])
        return True

    elif cmd_type == 'detect_all_people':
        # Grab regular people class + any structural name labels
        people = [
            d for d in (msg.get('detections') or []) 
            if d[0] == 'person' or d[0] not in OBJ_TO_DETECT
        ]
        if not people:
            tts.process_text('No people detected right now.')
        else:
            count = len(people)
            tts.process_text(f'I can see {count} {"person" if count == 1 else "people"}.')
            for label, bbox, _ in people:
                direction = _get_object_direction_safe(bbox, bbox[2])
                if label != 'person' and label not in OBJ_TO_DETECT:
                    tts.process_text(f'{label} is to your {direction}.')
                else:
                    tts.process_text(f'One person to your {direction}.')

    elif cmd_type == 'count_object':
        obj = msg.get('object', '')
        is_face = msg.get('is_face', False)
        detections = msg.get('detections') or []

        if is_face:
            count = sum(1 for d in detections if d[0].lower() == obj.lower())
            label_text = obj
        else:
            count = sum(1 for d in detections if d[0] == obj)
            label_text = f"{obj}s" if count > 1 else obj

        if count == 0:
            tts.process_text(f'I do not see {obj} right now.')
        else:
            tts.process_text(f'I see {count} {label_text}.')

    elif cmd_type == 'filter_object':
        obj = msg.get('object', '')
        log(f"[CMD] Added target runtime filter for: {obj}")
        tts.process_text(f'Filtering out notifications for {obj}.')
        if runtime_filter_list is not None:
            # Add to shared list if it's not already tracked
            if obj not in runtime_filter_list:
                runtime_filter_list.append(obj)
        return False

    elif cmd_type == 'clear_filters':
        tts.process_text('Cleared all object exclusions.')
        if runtime_filter_list is not None:
            while len(runtime_filter_list) > 0:
                runtime_filter_list.pop()
        return False

    elif cmd_type == 'find_object':
        obj = msg.get('object', '')
        is_face = msg.get('is_face', False)
        detections = msg.get('detections') or []

        if is_face:
            hits = [d for d in detections if d[0].lower() == obj.lower()]
        else:
            hits = [d for d in detections if d[0] == obj]

        if not hits:
            tts.process_text(f'I cannot find any {obj} right now.')
        else:
            for _, bbox, _ in hits:
                direction = _get_object_direction_safe(bbox, bbox[2])
                tts.process_text(f'{obj} to your {direction}.')

    else:
        log(f"[CMD] Unhandled command type: {cmd_type!r}")

    return False


# ══════════════════════════════════════════════════════════════════════════════
#  Vosk Pipeline (Remaining classes and CLI tests remain unchanged)
# ══════════════════════════════════════════════════════════════════════════════

class VoskPipeline:
    def __init__(
        self,
        model_path: str = 'vosk_models/vosk-model-small-en-in-0.4',
        device: int | None = None,
        block_duration_ms: int = 30,
        listener=None,
        command_processor=None,
        coco_objects: set | None = None,
        extra_grammar: list[str] | None = None,
    ):
        self.model_path = model_path
        self.device = device
        self.block_duration_ms = block_duration_ms
        self.listener = listener
        self.command_processor = command_processor
        self.coco_objects = coco_objects or set()
        self.extra_grammar = extra_grammar or []

        self.sample_rate = 16000
        self.block_size = int(self.sample_rate * block_duration_ms / 1000)

        self._stream = None
        self._stream_open = False
        self._model = None
        self._recognizer = None

        import threading
        self._sleep_event = threading.Event()
        self._heard_audio_event = threading.Event()

    def _build_grammar(self) -> str:
        base_commands = {
            'sleep',
            'stop listening',
            'cancel',
            'never mind',
            'yes',
            'yeah',
            'yep',
            'confirm',
            'no',
            'nope',
            'abort',
            'shut down',
            'shutdown pi',
            'power off',
            'turn off',
            'halt',
            'detect all people',
            'find all people',
            'show all people',
            'all people',
            'every person',
            'where are people',
            'remove chair',
            'filter',
            'remove',
            'turn on ocr',
            'turn on o c r',
            'enable ocr',
            'start ocr',
            'turn on text recognition',
            'read text',
            'read the text',
            'scan text',
            'turn off ocr',
            'turn off o c r',
            'disable ocr',
            'stop ocr',
            'turn off text recognition',
            'ocr',
            'turn on scene',
            'turn on scene description',
            'turn on scene detection',
            'enable scene',
            'enable scene description',
            'enable scene detection',
            'start scene',
            'start scene description',
            'start scene detection',
            'scene mode on',
            'describe scene',
            'describe the scene',
            'analyze scene',
            'analyze the scene',
            'analyse scene',
            'analyse the scene',
            'scan scene',
            'scan the scene',
            'turn off scene',
            'turn off scene description',
            'turn off scene detection',
            'disable scene',
            'disable scene description',
            'disable scene detection',
            'stop scene',
            'stop scene description',
            'stop scene detection',
            'scene mode off',
        }

        # Generate grammar phrases for all COCO labels so commands like
        # "find cell phone" or "count chair" are recognized by Vosk.
        for obj in sorted(self.coco_objects):
            obj = obj.strip().lower()
            if not obj:
                continue
            base_commands.update({
                f'find {obj}',
                f'locate {obj}',
                f'where is {obj}',
                f'where are {obj}',
                f'look for {obj}',
                f'search for {obj}',
                f'see {obj}',
                f'spot {obj}',
                f'is there a {obj}',
                f'count {obj}',
                f'number of {obj}',
                f'total {obj}',
                f'{obj} count',
                f'how many {obj} are there',
                f'how many {obj} did you see',
                f'filter {obj}',
            })

        base_commands.update(x.strip().lower() for x in self.extra_grammar if x.strip())
        return json.dumps(sorted(base_commands))

    def load_model(self):
        from vosk import Model, KaldiRecognizer

        if self._model is not None:
            return

        model_dir = Path(self.model_path)
        if not model_dir.exists():
            raise FileNotFoundError(
                f"Vosk model path does not exist: {self.model_path}. "
                "Check config.json -> vosk_model_path."
            )

        log(f"Loading Vosk model '{self.model_path}' …")
        t0 = time.perf_counter()

        self._model = Model(self.model_path)
        self._recognizer = KaldiRecognizer(self._model, self.sample_rate, self._build_grammar())

        log(f"Vosk ready ✓ ({time.perf_counter() - t0:.1f}s)")

    def open_stream(self):
        import sounddevice as sd

        self._sleep_event.clear()
        self._heard_audio_event.clear()

        if self._recognizer:
            self._recognizer.Reset()

        self._stream = sd.RawInputStream(
            device=self.device,
            channels=1,
            samplerate=self.sample_rate,
            blocksize=self.block_size,
            dtype='int16',
            callback=self._audio_callback,
        )

        self._stream.start()
        self._stream_open = True
        log('[Vosk] Listening …')

    def close_stream(self):
        if self._stream_open and self._stream:
            self._stream.stop()
            self._stream.close()
        self._stream = None
        self._stream_open = False
        log('[Vosk] Stream closed — returning to idle.')

    def signal_sleep(self):
        self._sleep_event.set()

    def _audio_callback(self, indata, frames, t, status):
        if status:
            log(f'[vosk audio] {status}')

        self._heard_audio_event.set()

        if self._recognizer and self._recognizer.AcceptWaveform(bytes(indata)):
            result = json.loads(self._recognizer.Result())
            text = result.get('text', '').strip()
            if text:
                self._on_transcript(text)

    def _on_transcript(self, text: str):
        if self.listener:
            self.listener.on_transcript(text)

        if self.command_processor:
            result = self.command_processor.process_transcript(text)
            if result == '_sleep':
                self.signal_sleep()


# ══════════════════════════════════════════════════════════════════════════════
#  Wake word loop  (OpenWakeWord)
# ══════════════════════════════════════════════════════════════════════════════

def _openwakeword_loop(
    pipeline: VoskPipeline,
    wakeword_model: str,
    inactivity_timeout: float = 30.0,
    audio_device: int | None = None,
    threshold: float = 0.5,
):
    import sounddevice as sd
    from openwakeword.model import Model
    from openwakeword.utils import download_models

    # Downloads official models if missing. For built-in model, use "hey_jarvis"
    # not "hey_jarvis.onnx" unless you are giving a real file path.
    download_models()

    oww_model = Model(wakeword_models=[wakeword_model])

    sample_rate = 16000
    frame_length = 1280  # 80 ms chunks at 16 kHz

    log('[Wake] OpenWakeWord ready')
    log('[Wake] Waiting for wake word …')

    wake_q: queue.Queue[np.ndarray] = queue.Queue()

    def _wake_callback(indata, frames, t, status):
        if status:
            log(f'[wake audio] {status}')
        pcm = (indata[:, 0] * 32768).astype(np.int16)
        wake_q.put(pcm.copy())

    wake_stream = sd.InputStream(
        device=audio_device,
        channels=1,
        samplerate=sample_rate,
        blocksize=frame_length,
        dtype='float32',
        callback=_wake_callback,
    )

    wake_stream.start()

    try:
        while True:
            pcm = wake_q.get()
            prediction = oww_model.predict(pcm)

            detected = False
            for model_name, score in prediction.items():
                if score >= threshold:
                    log(f"[Wake] Detected '{model_name}' ({score:.2f})")
                    detected = True
                    break

            if not detected:
                continue

            # Wake word detected
            pipeline._cmd_queue.put({'type': 'tts', 'text': 'Yes?'})

            pipeline.load_model()
            pipeline.open_stream()

            last_audio_time = time.perf_counter()

            while True:
                time.sleep(0.05)

                if pipeline._sleep_event.is_set():
                    break

                if pipeline._heard_audio_event.is_set():
                    last_audio_time = time.perf_counter()
                    pipeline._heard_audio_event.clear()

                if time.perf_counter() - last_audio_time > inactivity_timeout:
                    log(f'[Wake] Timeout ({inactivity_timeout}s)')
                    break

            pipeline.close_stream()
            log('[Wake] Waiting for wake word …')

    finally:
        wake_stream.stop()
        wake_stream.close()


# ══════════════════════════════════════════════════════════════════════════════
#  Process entry point  (called from main pipeline)
# ══════════════════════════════════════════════════════════════════════════════

def run_stt_process(
    json_data: dict,
    cmd_queue,
    det_queue,
    coco_objects: set,
    model: str = 'unused_for_vosk',
    device: int | None = None,
    log_path: Path | None = None,
    silence_threshold: int = 8,
    q_threshold: int = 16,
    vad_aggressiveness: int = 1,
    inactivity_timeout: float = 30.0,
):
    """
    Entry point for the STT subprocess.

    The signature intentionally matches the old Whisper version, so your main
    pipeline does not need to change except the import line.
    """

    latest_detections = []

    def get_detections():
        nonlocal latest_detections
        while True:
            try:
                d = det_queue.get_nowait()
                if d is not None:
                    latest_detections = d
            except Exception:
                break
        return latest_detections

    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        listener = ComboListener(Path(log_path)) if sys.stdout.isatty() else FileListener(Path(log_path))
    else:
        listener = TerminalListener() if sys.stdout.isatty() else type(
            'Plain', (), {'on_transcript': staticmethod(lambda t: print(t, flush=True))}
        )()

    cmd_proc = VoiceCommandProcessor(
        cmd_queue=cmd_queue,
        detections_getter=get_detections,
        coco_objects=coco_objects,
    )

    vosk_model_path = json_data.get('vosk_model_path', 'vosk_models/vosk-model-small-en-in-0.4')
    extra_grammar = json_data.get('vosk_extra_grammar', [])

    pipeline = VoskPipeline(
        model_path=vosk_model_path,
        device=device,
        listener=listener,
        command_processor=cmd_proc,
        coco_objects=coco_objects,
        extra_grammar=extra_grammar,
    )

    pipeline._cmd_queue = cmd_queue

    def _shutdown(sig, frame):
        log('STT process stopping …')
        pipeline.close_stream()
        if hasattr(listener, 'close'):
            listener.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    wakeword_model = json_data.get('wakeword_model', 'hey_jarvis')
    wakeword_threshold = float(json_data.get('wakeword_threshold', 0.5))
    inactivity_timeout = float(json_data.get('stt_inactivity_timeout', inactivity_timeout))

    _openwakeword_loop(
        pipeline=pipeline,
        wakeword_model=wakeword_model,
        inactivity_timeout=inactivity_timeout,
        audio_device=device,
        threshold=wakeword_threshold,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  Standalone CLI for testing only
# ══════════════════════════════════════════════════════════════════════════════

def list_devices():
    import sounddevice as sd
    print('\n── Audio input devices ───────────────────────────────────────')
    for i, dev in enumerate(sd.query_devices()):
        if dev['max_input_channels'] < 1:
            continue
        bt = any(k in dev['name'].lower() for k in ('bluetooth', 'bt', 'a2dp', 'hsp', 'hfp', 'bluez'))
        tag = '🎧 ' if bt else '   '
        print(f"  [{i:2d}] {tag}{dev['name']}")
    print('──────────────────────────────────────────────────────────────\n')


def _load_labels(labels_path: str | None) -> set:
    if not labels_path:
        return set()
    try:
        with open(labels_path, 'r', encoding='utf-8') as f:
            return set(line.strip().lower() for line in f if line.strip())
    except Exception:
        return set()


def main():
    parser = argparse.ArgumentParser(description='Vosk STT + OpenWakeWord — Raspberry Pi Smart Cane')
    parser.add_argument('--device', '-d', type=int, default=None)
    parser.add_argument('--log', type=Path, default=None)
    parser.add_argument('--list-devices', '-l', action='store_true')
    parser.add_argument('--config', type=Path, default=Path('config1.json'))
    parser.add_argument('--vosk-model-path', default=None)
    parser.add_argument('--wakeword-model', default=None)
    parser.add_argument('--inactivity-timeout', type=float, default=10.0)
    args = parser.parse_args()

    if args.list_devices:
        list_devices()
        return

    json_data = {}
    if args.config.exists():
        with open(args.config, 'r', encoding='utf-8') as f:
            json_data = json.load(f)

    if args.vosk_model_path:
        json_data['vosk_model_path'] = args.vosk_model_path
    if args.wakeword_model:
        json_data['wakeword_model'] = args.wakeword_model

    # Minimal queues for standalone testing.
    import multiprocessing as mp
    cmd_q = mp.Queue()
    det_q = mp.Queue()
    labels_path = json_data.get('labels_path')
    coco_objects = _load_labels(labels_path)

    run_stt_process(
        json_data=json_data,
        cmd_queue=cmd_q,
        det_queue=det_q,
        coco_objects=coco_objects,
        device=args.device,
        log_path=args.log,
        inactivity_timeout=args.inactivity_timeout,
    )


if __name__ == '__main__':
    main()

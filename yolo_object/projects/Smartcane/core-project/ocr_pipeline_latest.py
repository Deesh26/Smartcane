#!/usr/bin/env python3
import queue
import time

import paddleocr
from paddleocr import PaddleOCR


MIN_CONFIDENCE = 0.40
MIN_TEXT_LENGTH = 1

# Speak the same text again only after this interval.
# A different text string is sent immediately.
SAME_TEXT_REPEAT_SECONDS = 2.0


def _extract_legacy_results(result):
    """
    Parse PaddleOCR 2.x output:
    [
        [
            [box_points, ("detected text", confidence)],
            ...
        ]
    ]
    """
    detected = []

    if not result:
        return detected

    lines = result[0] if isinstance(result, list) and result else result
    if not lines:
        return detected

    for line in lines:
        try:
            text = str(line[1][0]).strip()
            confidence = float(line[1][1])
        except (IndexError, TypeError, ValueError):
            continue

        if confidence >= MIN_CONFIDENCE and len(text) >= MIN_TEXT_LENGTH:
            detected.append((text, confidence))

    return detected


def _drain_to_latest(queue_obj, first_item):
    """
    Discard older queued frames and return the newest currently available frame.
    This prevents OCR from processing a backlog.
    """
    latest_item = first_item
    dropped = 0

    while True:
        try:
            latest_item = queue_obj.get_nowait()
            dropped += 1
        except queue.Empty:
            break

    return latest_item, dropped


def _unpack_frame_item(item, fallback_frame_id):
    """
    Supports both:
        raw numpy frame
    and:
        {
            "frame": numpy_frame,
            "frame_id": int,
            "captured_at": perf_counter timestamp,
        }
    """
    if isinstance(item, dict) and "frame" in item:
        return (
            item["frame"],
            int(item.get("frame_id", fallback_frame_id)),
            float(item.get("captured_at", time.perf_counter())),
        )

    return item, fallback_frame_id, time.perf_counter()


def _put_latest_result(result_queue, message):
    """
    Keep at most one waiting OCR result.

    IMPORTANT:
    result_queue should be a dedicated OCR result queue with maxsize=1.
    Do not use this helper on the mixed object-detection queue.
    """
    while True:
        try:
            result_queue.get_nowait()
        except queue.Empty:
            break

    try:
        result_queue.put_nowait(message)
    except queue.Full:
        # A multiprocessing queue can briefly report Full because of its feeder
        # thread. Retry once after removing the pending item.
        try:
            result_queue.get_nowait()
        except queue.Empty:
            pass

        try:
            result_queue.put_nowait(message)
        except queue.Full:
            print(
                f"[OCR] Result queue remained full; skipped result: "
                f"{message.get('text', '')}",
                flush=True,
            )


def run_ocr_subscript(
    frame_queue,
    tts_speech_queue,
    start_flag=None,
    ocr_enabled_event=None,
):
    """
    PaddleOCR 2.8 worker using a latest-frame/latest-result policy.

    frame_queue:
        Dedicated OCR frame queue, preferably Queue(maxsize=1).

    tts_speech_queue:
        Dedicated OCR result queue, preferably Queue(maxsize=1).

    ocr_enabled_event:
        Optional multiprocessing Event. Late results are discarded if OCR has
        been disabled while inference was running.
    """
    print("[OCR] Worker process started.", flush=True)
    print(
        f"[OCR] Installed PaddleOCR version: "
        f"{getattr(paddleocr, '__version__', 'unknown')}",
        flush=True,
    )
    print("[OCR] Initializing compatible PP-OCRv4 models...", flush=True)

    try:
        ocr_engine = PaddleOCR(
            use_angle_cls=False,
            lang="en",
            ocr_version="PP-OCRv4",
            use_gpu=False,
            show_log=False,
            enable_mkldnn=False,
            cpu_threads=4,
        )
    except Exception as exc:
        print(
            f"[OCR] Initialization failed: {type(exc).__name__}: {exc}",
            flush=True,
        )
        return

    print("[OCR] PaddleOCR initialized successfully.", flush=True)

    last_sent_text = ""
    last_sent_time = 0.0
    local_frame_counter = 0

    while True:
        try:
            # Timeout lets the worker regularly check the enabled event.
            first_item = frame_queue.get(timeout=0.25)

            if first_item is None:
                print("[OCR] Stop sentinel received.", flush=True)
                break

            # Process the newest queued frame rather than an old backlog frame.
            latest_item, dropped_frames = _drain_to_latest(
                frame_queue,
                first_item,
            )

            if latest_item is None:
                print("[OCR] Stop sentinel received.", flush=True)
                break

            local_frame_counter += 1
            frame, frame_id, captured_at = _unpack_frame_item(
                latest_item,
                local_frame_counter,
            )

            if ocr_enabled_event is not None and not ocr_enabled_event.is_set():
                continue

            if dropped_frames:
                print(
                    f"[OCR] Dropped {dropped_frames} stale queued frame(s); "
                    f"processing frame {frame_id}.",
                    flush=True,
                )

            inference_started = time.perf_counter()
            result = ocr_engine.ocr(frame, cls=False)
            inference_finished = time.perf_counter()

            detected = _extract_legacy_results(result)

            if not detected:
                print(
                    f"[OCR][frame={frame_id}] No text passed the confidence "
                    f"filter. OCR={inference_finished - inference_started:.3f}s",
                    flush=True,
                )
                continue

            unique_texts = list(dict.fromkeys(text for text, _ in detected))
            combined_text = ", ".join(unique_texts)

            # Print immediately when this processed frame has been recognized.
            debug_text = ", ".join(
                f"{text} ({confidence:.2f})"
                for text, confidence in detected
            )
            total_age = inference_finished - captured_at
            print(
                f"[OCR][frame={frame_id}] Detected now: {debug_text} | "
                f"OCR={inference_finished - inference_started:.3f}s | "
                f"frame_age={total_age:.3f}s",
                flush=True,
            )

            # OCR may have been disabled while PaddleOCR was processing.
            if ocr_enabled_event is not None and not ocr_enabled_event.is_set():
                print(
                    f"[OCR][frame={frame_id}] Late result discarded because "
                    f"OCR is OFF: {combined_text}",
                    flush=True,
                )
                continue

            now = time.perf_counter()
            text_changed = combined_text != last_sent_text

            # Suppress only a quick repeat of the SAME text.
            # New/different text is sent immediately.
            if (
                not text_changed
                and now - last_sent_time < SAME_TEXT_REPEAT_SECONDS
            ):
                print(
                    f"[OCR][frame={frame_id}] Same-text repeat suppressed: "
                    f"{combined_text}",
                    flush=True,
                )
                continue

            message = {
                "type": "ocr_result",
                "text": combined_text,
                "timestamp": now,
                "frame_id": frame_id,
                "captured_at": captured_at,
                "ocr_finished_at": inference_finished,
                "interrupt_previous": text_changed,
            }

            _put_latest_result(tts_speech_queue, message)

            print(
                f"[OCR][frame={frame_id}] Latest speech result queued: "
                f"{combined_text}",
                flush=True,
            )

            last_sent_text = combined_text
            last_sent_time = now

        except KeyboardInterrupt:
            break
        except queue.Empty:
            continue
        except (EOFError, BrokenPipeError):
            print("[OCR] Queue connection closed.", flush=True)
            break
        except Exception as exc:
            print(
                f"[OCR] Operational error: {type(exc).__name__}: {exc}",
                flush=True,
            )
            time.sleep(0.05)

    print("[OCR] Worker stopped.", flush=True)

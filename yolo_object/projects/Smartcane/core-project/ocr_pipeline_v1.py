#!/usr/bin/env python3
import queue
import time

import paddleocr
from paddleocr import PaddleOCR


MIN_CONFIDENCE = 0.40
MIN_TEXT_LENGTH = 1
REPEAT_COOLDOWN_SECONDS = 0.1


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


def run_ocr_subscript(frame_queue, tts_speech_queue, start_flag=None):
    """
    PaddleOCR 2.8 worker.

    Recognized text is sent to the main output_speech process. The OCR worker
    does not create its own TTS engine, which prevents multiple processes from
    competing for the Bluetooth audio device.
    """
    print('[OCR] Worker process started.', flush=True)
    print(
        f"[OCR] Installed PaddleOCR version: "
        f"{getattr(paddleocr, '__version__', 'unknown')}",
        flush=True,
    )
    print('[OCR] Initializing compatible PP-OCRv4 models...', flush=True)

    try:
        ocr_engine = PaddleOCR(
            use_angle_cls=False,
            lang='en',
            ocr_version='PP-OCRv4',
            use_gpu=False,
            show_log=False,
            enable_mkldnn=False,
            cpu_threads=4,
        )
    except Exception as exc:
        print(
            f'[OCR] Initialization failed: {type(exc).__name__}: {exc}',
            flush=True,
        )
        return

    print('[OCR] PaddleOCR initialized successfully.', flush=True)

    last_spoken_text = ''
    last_spoken_time = 0.0
    frame_counter = 0

    while True:
        try:
            frame = frame_queue.get()

            if frame is None:
                print('[OCR] Stop sentinel received.', flush=True)
                break

            frame_counter += 1
            print(
                f'[OCR] Received frame {frame_counter}: '
                f"shape={getattr(frame, 'shape', None)}, "
                f"dtype={getattr(frame, 'dtype', None)}",
                flush=True,
            )

            result = ocr_engine.ocr(frame, cls=False)
            detected = _extract_legacy_results(result)

            if not detected:
                print('[OCR] No text passed the confidence filter.', flush=True)
                continue

            unique_texts = list(dict.fromkeys(text for text, _ in detected))
            combined_text = ', '.join(unique_texts)
            now = time.perf_counter()

            if (
                #combined_text == last_spoken_text and 
                now - last_spoken_time < REPEAT_COOLDOWN_SECONDS
            ):
                print(
                    f'[OCR] Duplicate suppressed: {combined_text}',
                    flush=True,
                )
                continue

            debug_text = ', '.join(
                f'{text} ({confidence:.2f})'
                for text, confidence in detected
            )
            print(f'[OCR] Detected: {debug_text}', flush=True)

            message = {
                'type': 'ocr_result',
                'text': combined_text,
                'timestamp': now,
            }

            print(
                f'[OCR] Sending recognized text to speech: {combined_text}',
                flush=True,
            )
            tts_speech_queue.put(message)

            last_spoken_text = combined_text
            last_spoken_time = now

        except KeyboardInterrupt:
            break
        except (EOFError, BrokenPipeError):
            print('[OCR] Queue connection closed.', flush=True)
            break
        except queue.Empty:
            continue
        except Exception as exc:
            print(
                f'[OCR] Operational error: {type(exc).__name__}: {exc}',
                flush=True,
            )
            time.sleep(0.05)

    print('[OCR] Worker stopped.', flush=True)

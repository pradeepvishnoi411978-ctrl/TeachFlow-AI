import concurrent.futures
import gc
import os
import re
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from typing import List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from app.config import settings
from app.models.schemas import (
    AudioTranscriptResult,
    PauseInterval,
    TranscriptSegment,
    WordTimestamp,
)
from app.utils.media import extract_waveform_peaks, get_ffmpeg_bin, probe_audio_file

_WHISPER_MODEL = None
_WHISPER_MODEL_NAME = None


def _get_whisper_model():
    global _WHISPER_MODEL, _WHISPER_MODEL_NAME
    model_name = settings.WHISPER_MODEL
    if _WHISPER_MODEL is None or _WHISPER_MODEL_NAME != model_name:
        from faster_whisper import WhisperModel

        cpu_threads = min(4, max(2, os.cpu_count() or 4)) if settings.WHISPER_DEVICE == "cpu" else 0
        _WHISPER_MODEL = WhisperModel(
            model_name,
            device=settings.WHISPER_DEVICE,
            compute_type=settings.WHISPER_COMPUTE_TYPE,
            cpu_threads=cpu_threads,
        )
        _WHISPER_MODEL_NAME = model_name
    return _WHISPER_MODEL


def _decode_to_wav_16k(audio_path: Path) -> Path:
    """Decode any audio container (MP3/M4A/OGG/WAV) to 16kHz mono PCM WAV to prevent VBR seek truncation."""
    ffmpeg = get_ffmpeg_bin()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    tmp.close()
    wav_path = Path(tmp.name)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(audio_path),
        "-ar",
        "16000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(wav_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not wav_path.exists() or wav_path.stat().st_size < 1000:
        wav_path.unlink(missing_ok=True)
        raise RuntimeError(f"FFmpeg WAV decode failed: {proc.stderr[-300:]}")
    return wav_path


_MATH_HINGLISH_PROMPT = (
    "Physics, Chemistry, and Mathematics lecture (English / Hinglish): "
    "dx, dy, dt, dtheta, dy/dx, e^x, e^-x, integral, log, sin, cos, tan, theta, "
    "alpha, beta, root, square, divided by, equal to, constant C, answer, option a, b, c, d."
)


def _has_garbled_multilingual_noise(text: str) -> bool:
    """Detect Whisper CJK/Cyrillic/Greek/mixed-script hallucinations common on Hinglish math audio."""
    if not text.strip():
        return True
    bad_chars = len(re.findall(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0400-\u04ff\u0370-\u03ff]", text))
    return bad_chars >= 2


def _decode_chunk_with_settings(
    model,
    clip_path: Path,
    language: str,
    beam_size: int,
    initial_prompt: str,
):
    """Execute one faster-whisper chunk decode using safe VAD and threshold defaults."""
    raw_segments, info = model.transcribe(
        str(clip_path),
        language=language,
        beam_size=beam_size,
        best_of=1,
        repetition_penalty=1.15,
        no_repeat_ngram_size=3,
        word_timestamps=True,
        vad_filter=True,
        condition_on_previous_text=False,
        no_speech_threshold=0.6,
        log_prob_threshold=-1.0,
        compression_ratio_threshold=2.4,
        initial_prompt=initial_prompt,
    )
    # Consume generator inside the worker thread so any stall is bounded by chunk timeout.
    return list(raw_segments), info


def _run_chunk_guarded(
    model,
    clip_path: Path,
    language: str,
    beam_size: int,
    initial_prompt: str,
    timeout_sec: float = 60.0,
):
    """Run a chunk decode with a strict per-chunk wall-clock guard; retry once with language='en' on timeout."""
    for attempt, (lang_arg, beam_arg) in enumerate(
        [(language, beam_size), ("en", 1)]
    ):
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        fut = pool.submit(
            _decode_chunk_with_settings,
            model,
            clip_path,
            lang_arg,
            beam_arg,
            initial_prompt,
        )
        try:
            res = fut.result(timeout=timeout_sec)
            pool.shutdown(wait=False, cancel_futures=True)
            return res
        except concurrent.futures.TimeoutError:
            pool.shutdown(wait=False, cancel_futures=True)
            if attempt == 0:
                continue
            return None, None
        except Exception:
            pool.shutdown(wait=False, cancel_futures=True)
            if attempt == 0 and lang_arg != "en":
                continue
            raise
    return None, None


def _transcribe_wav_chunked(
    model,
    wav_path: Path,
    duration: float,
    language: str,
    win_sec: float = 28.0,
    overlap: float = 3.0,
) -> Tuple[List[TranscriptSegment], bool]:
    """Run sliding-window Whisper decoding with per-chunk time guards and word timestamps."""
    if duration <= win_sec + 1.0:
        windows = [(0.0, duration)]
    else:
        windows = []
        t0 = 0.0
        step = win_sec - overlap
        while t0 < duration - 0.35:
            windows.append((t0, min(duration, t0 + win_sec)))
            t0 += step

    segments: List[TranscriptSegment] = []
    has_word_timestamps = False
    cpu_beam = 1 if settings.WHISPER_DEVICE == "cpu" else 3

    for w_idx, (w_start, w_end) in enumerate(windows):
        if len(windows) == 1:
            clip_path = wav_path
            cleanup_clip = False
        else:
            tmp_c = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
            tmp_c.close()
            clip_path = Path(tmp_c.name)
            cleanup_clip = True
            ffmpeg = get_ffmpeg_bin()
            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-ss",
                    f"{w_start:.3f}",
                    "-t",
                    f"{max(0.5, w_end - w_start):.3f}",
                    "-i",
                    str(wav_path),
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    str(clip_path),
                    "-loglevel",
                    "error",
                ],
                check=True,
            )

        try:
            raw_segments, _info = _run_chunk_guarded(
                model,
                clip_path,
                language=language,
                beam_size=cpu_beam,
                initial_prompt=_MATH_HINGLISH_PROMPT,
                timeout_sec=180.0 if os.getenv("RENDER") else 60.0,
            )
            if raw_segments is None:
                # Chunk stalled on both primary decode and language="en" retry; skip chunk safely.
                continue

            keep_from = (w_start + overlap * 0.5) if w_idx > 0 else 0.0
            keep_to = (w_end - overlap * 0.5) if w_idx < len(windows) - 1 else (duration + 0.5)

            for seg in raw_segments:
                seg_text = (seg.text or "").strip()
                if not seg_text:
                    continue
                abs_s = round(max(0.0, w_start + float(seg.start)), 3)
                abs_e = round(min(duration, max(abs_s + 0.05, w_start + float(seg.end))), 3)
                mid = 0.5 * (abs_s + abs_e)
                if len(windows) > 1 and not (keep_from <= mid <= keep_to):
                    continue

                # Clamp overlapping boundary against previous accepted segment
                if segments and abs_s < segments[-1].end - 0.05:
                    if abs_e <= segments[-1].end + 0.15:
                        continue
                    abs_s = round(segments[-1].end, 3)

                words: List[WordTimestamp] = []
                if getattr(seg, "words", None):
                    has_word_timestamps = True
                    for w in seg.words:
                        w_text = (w.word or "").strip()
                        if not w_text:
                            continue
                        ws = round(max(abs_s, w_start + float(w.start)), 3)
                        we = round(min(duration, max(ws + 0.02, w_start + float(w.end))), 3)
                        words.append(
                            WordTimestamp(
                                word=w_text,
                                start=ws,
                                end=we,
                                probability=round(float(getattr(w, "probability", 1.0)), 3),
                            )
                        )

                segments.append(
                    TranscriptSegment(
                        id=len(segments) + 1,
                        start=abs_s,
                        end=max(abs_s + 0.05, abs_e),
                        text=seg_text,
                        words=words,
                    )
                )
        finally:
            if cleanup_clip:
                clip_path.unlink(missing_ok=True)

    return segments, has_word_timestamps


def _max_transcript_gap(segments: List[TranscriptSegment], duration: float) -> float:
    if not segments:
        return duration
    max_gap = segments[0].start
    for i in range(len(segments) - 1):
        max_gap = max(max_gap, segments[i + 1].start - segments[i].end)
    max_gap = max(max_gap, max(0.0, duration - segments[-1].end))
    return max_gap


def transcribe_audio(
    audio_path: Path,
    language: Optional[str] = None,
) -> AudioTranscriptResult:
    """Detect language once on first ~30s, then run ONE safe VAD-filtered Whisper pass."""
    audio_meta = probe_audio_file(audio_path)
    waveform = extract_waveform_peaks(audio_path, num_bars=360)

    model = _get_whisper_model()
    wav_path = _decode_to_wav_16k(audio_path)
    try:
        with wave.open(str(wav_path), "rb") as w:
            wav_dur = w.getnframes() / float(w.getframerate() or 16000)
        duration = max(float(audio_meta["duration"]), wav_dur)

        if language:
            det_lang = language
            decode_lang = "en" if language in ("hi", "ur", "ne", "pa", "mr", "hinglish") else language
            lang_prob = 1.0
        else:
            from faster_whisper import decode_audio

            audio_arr = decode_audio(str(wav_path), sampling_rate=16000)
            sample_30s = audio_arr[: 30 * 16000]
            try:
                det_lang, lang_prob, all_probs = model.detect_language(
                    sample_30s,
                    vad_filter=True,
                )
                det_lang = det_lang or "en"
                lang_prob = float(lang_prob or 0.9)
                top_langs = {l: p for l, p in (all_probs or [])[:3]}
                if det_lang in ("hi", "ur", "ne", "pa", "mr") or top_langs.get("hi", 0.0) >= 0.25:
                    # Treat Hindi/mixed Indian lectures via Latin Hinglish/math decoding with _MATH_HINGLISH_PROMPT
                    # so Whisper preserves Romanized equations (dy/dx, e^x, sin, cos) without Devanagari loops.
                    det_lang = "hi-en" if det_lang != "hi" else "hi"
                    decode_lang = "en"
                else:
                    decode_lang = det_lang
            except Exception:
                det_lang = "en"
                decode_lang = "en"
                lang_prob = 0.85

        win_sec = 120.0 if os.getenv("RENDER") else 28.0
        segments, has_word_timestamps = _transcribe_wav_chunked(
            model, wav_path, duration, language=decode_lang, win_sec=win_sec
        )
    finally:
        wav_path.unlink(missing_ok=True)

    pauses: List[PauseInterval] = []
    if len(segments) > 1:
        for i in range(len(segments) - 1):
            gap_start = segments[i].end
            gap_end = segments[i + 1].start
            gap = gap_end - gap_start
            if gap >= 0.45:
                pauses.append(
                    PauseInterval(
                        start=round(gap_start, 3),
                        end=round(gap_end, 3),
                        duration=round(gap, 3),
                    )
                )

    if os.getenv("RENDER"):
        global _WHISPER_MODEL, _WHISPER_MODEL_NAME
        _WHISPER_MODEL = None
        _WHISPER_MODEL_NAME = None
        gc.collect()
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass

    return AudioTranscriptResult(
        language=det_lang or "en",
        language_probability=round(lang_prob, 3),
        duration=audio_meta["duration"],
        sample_rate=audio_meta["sample_rate"],
        channels=audio_meta["channels"],
        alignment_mode="word" if has_word_timestamps else "segment",
        full_text=" ".join(s.text for s in segments),
        segments=segments,
        pauses=pauses,
        waveform=waveform,
    )

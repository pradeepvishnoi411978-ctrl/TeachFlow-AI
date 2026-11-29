import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import httpx
from PIL import Image, ImageOps


SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SUPPORTED_MATERIAL_EXTENSIONS = SUPPORTED_IMAGE_EXTENSIONS | {".pdf"}
SUPPORTED_AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".aac", ".flac", ".webm"}


def convert_pdf_to_png(pdf_path: Path, dest_png: Path) -> Path:
    """Convert first page of a PDF teaching slide/notes to high-res PNG using macOS sips with PyMuPDF fallback."""
    sips_bin = shutil.which("sips")
    if sips_bin:
        res = subprocess.run(
            [sips_bin, "-s", "format", "png", "-Z", "1920", str(pdf_path), "--out", str(dest_png)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and dest_png.exists():
            return dest_png

    try:
        try:
            import pymupdf as fitz  # PyMuPDF >= 1.24
        except ImportError:
            import fitz  # fallback for older PyMuPDF
    except ImportError as exc:
        raise ValueError(
            "PDF rendering requires macOS sips or PyMuPDF (fitz)."
        ) from exc

    doc = fitz.open(str(pdf_path))
    try:
        if len(doc) == 0:
            raise ValueError("Uploaded PDF has no pages.")
        page = doc[0]
        rect = page.rect
        max_dim = max(rect.width, rect.height, 1.0)
        scale = max(1.5, min(4.0, 1920.0 / max_dim))
        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        pix.save(str(dest_png))
    finally:
        doc.close()

    if not dest_png.exists():
        raise ValueError("Failed to convert PDF slide to PNG.")
    return dest_png


def get_ffmpeg_bin() -> str:
    path = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    if not Path(path).exists():
        raise RuntimeError("FFmpeg binary not found. Please install FFmpeg (e.g., `brew install ffmpeg`).")
    return path


def get_ffprobe_bin() -> str:
    path = shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe"
    if not Path(path).exists():
        raise RuntimeError("FFprobe binary not found. Please install FFmpeg (`brew install ffmpeg`).")
    return path


def validate_image_file(file_path: Path) -> Dict[str, Any]:
    if not file_path.exists():
        raise ValueError(f"Image file does not exist: {file_path}")
    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(
            f"Unsupported image format '{ext}'. Supported: {', '.join(sorted(SUPPORTED_IMAGE_EXTENSIONS))}"
        )
    size = file_path.stat().st_size
    if size == 0:
        raise ValueError("Uploaded image file is empty.")
    if size > 50 * 1024 * 1024:
        raise ValueError("Image file exceeds 50 MB limit.")
    try:
        with Image.open(file_path) as img:
            img.verify()
        with Image.open(file_path) as img:
            exif = img.getexif()
            orient = exif.get(274, 1) if exif else 1
            if orient != 1:
                transposed = ImageOps.exif_transpose(img)
                if transposed.mode in ("RGBA", "P") and file_path.suffix.lower() in (".jpg", ".jpeg"):
                    transposed = transposed.convert("RGB")
                transposed.save(file_path)
                width, height = transposed.size
            else:
                width, height = img.size
            fmt = img.format
            size = file_path.stat().st_size
    except Exception as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc

    return {
        "width": width,
        "height": height,
        "size_bytes": size,
        "format": fmt,
    }


def probe_audio_file(file_path: Path) -> Dict[str, Any]:
    if not file_path.exists():
        raise ValueError(f"Audio file does not exist: {file_path}")
    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_AUDIO_EXTENSIONS:
        raise ValueError(
            f"Unsupported audio format '{ext}'. Supported: {', '.join(sorted(SUPPORTED_AUDIO_EXTENSIONS))}"
        )
    size = file_path.stat().st_size
    if size == 0:
        raise ValueError("Uploaded audio file is empty.")
    if size > 200 * 1024 * 1024:
        raise ValueError("Audio file exceeds 200 MB limit.")

    ffprobe = get_ffprobe_bin()
    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(file_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise ValueError(f"Failed to probe audio file: {res.stderr.strip()}")
    data = json.loads(res.stdout or "{}")
    audio_stream = next(
        (s for s in data.get("streams", []) if s.get("codec_type") == "audio"),
        None,
    )
    if not audio_stream:
        raise ValueError("No valid audio stream found in the uploaded file.")

    duration = float(audio_stream.get("duration") or data.get("format", {}).get("duration") or 0.0)
    if duration <= 0.1:
        raise ValueError("Audio duration is too short or unreadable.")
    if duration > 3600:
        raise ValueError("Audio duration exceeds 60 minutes limit.")

    return {
        "duration": round(duration, 3),
        "sample_rate": int(audio_stream.get("sample_rate") or 48000),
        "channels": int(audio_stream.get("channels") or 2),
        "size_bytes": size,
        "codec": audio_stream.get("codec_name", "unknown"),
    }


def extract_waveform_peaks(file_path: Path, num_bars: int = 360) -> List[float]:
    """Decode audio to 8kHz mono PCM via FFmpeg and compute normalized amplitude peaks."""
    import numpy as np

    ffmpeg = get_ffmpeg_bin()
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(file_path),
        "-ac",
        "1",
        "-ar",
        "8000",
        "-f",
        "s16le",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0 or not res.stdout:
        return [0.25] * num_bars

    samples = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32)
    if samples.size == 0:
        return [0.25] * num_bars

    samples = np.abs(samples) / 32768.0
    chunk_size = max(1, samples.size // num_bars)
    usable = samples[: chunk_size * num_bars]
    if usable.size < chunk_size * num_bars:
        usable = np.pad(samples, (0, chunk_size * num_bars - samples.size))
    reshaped = usable.reshape(num_bars, chunk_size)
    peaks = reshaped.max(axis=1)
    max_peak = float(peaks.max()) if peaks.size else 1.0
    if max_peak > 1e-6:
        peaks = peaks / max_peak
    return [round(float(p), 3) for p in peaks]


def parse_google_drive_url(url: str) -> Tuple[str, str]:
    """Return (kind, direct_download_url) for Google Slides or Google Drive URLs."""
    slides_match = re.search(r"docs\.google\.com/presentation/d/([a-zA-Z0-9_-]+)", url)
    if slides_match:
        doc_id = slides_match.group(1)
        return ("image", f"https://docs.google.com/presentation/d/{doc_id}/export/png")

    drive_match = re.search(r"drive\.google\.com/file/d/([a-zA-Z0-9_-]+)", url)
    if drive_match:
        file_id = drive_match.group(1)
        return ("file", f"https://drive.google.com/uc?export=download&id={file_id}")

    open_match = re.search(r"drive\.google\.com/open\?id=([a-zA-Z0-9_-]+)", url)
    if open_match:
        file_id = open_match.group(1)
        return ("file", f"https://drive.google.com/uc?export=download&id={file_id}")

    raise ValueError("Unsupported URL format. Provide a Google Slides or Google Drive sharing URL.")


async def download_from_url(url: str, dest_path: Path) -> Path:
    _, download_url = parse_google_drive_url(url)
    async with httpx.AsyncClient(follow_redirects=True, timeout=60.0) as client:
        resp = await client.get(download_url)
        if resp.status_code >= 400:
            raise ValueError(
                f"Failed to download from Google Drive (HTTP {resp.status_code}). "
                "Ensure the link sharing is set to 'Anyone with the link' or upload the file manually."
            )
        content_type = resp.headers.get("content-type", "")
        if "text/html" in content_type and b"<!DOCTYPE html" in resp.content[:512]:
            raise ValueError(
                "Google Drive returned an HTML page instead of the media file (permission restricted or virus-scan prompt). "
                "Please upload the file manually."
            )
        dest_path.write_bytes(resp.content)
    return dest_path

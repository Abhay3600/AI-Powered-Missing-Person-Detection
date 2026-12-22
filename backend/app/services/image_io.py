"""Safe image upload reading, magic-byte validation, decoding, and atomic writes."""

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from fastapi import HTTPException, UploadFile

UPLOAD_CHUNK_SIZE = 64 * 1024
MAX_IMAGE_PIXELS = 40_000_000

MEDIA_TYPES_BY_EXT: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}


@dataclass(frozen=True)
class DecodedImage:
    """Decoded BGR image array paired with magic-byte-derived file extension."""

    array_bgr: np.ndarray
    ext: str


def detect_image_ext(data: bytes) -> str | None:
    """Detect supported image format strictly from leading magic bytes."""
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if data.startswith(b"BM"):
        return ".bmp"
    return None


def media_type_for_ext(ext: str) -> str:
    """Map a normalized image extension to its HTTP media type."""
    return MEDIA_TYPES_BY_EXT.get(ext.lower(), "application/octet-stream")


async def read_upload_limited(
    upload: UploadFile,
    max_bytes: int,
    chunk_size: int = UPLOAD_CHUNK_SIZE,
) -> bytes:
    """Read an UploadFile in chunks, raising HTTP 413 as soon as max_bytes is exceeded."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds maximum size of {max_bytes} bytes",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def decode_image(data: bytes) -> DecodedImage:
    """Validate magic bytes, decode BGR image with OpenCV, and enforce megapixel limit."""
    if not data:
        raise HTTPException(status_code=422, detail="not a valid image")

    ext = detect_image_ext(data)
    if ext is None:
        raise HTTPException(status_code=422, detail="unsupported image format")

    buf = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise HTTPException(status_code=422, detail="not a valid image")

    height, width = image.shape[:2]
    if height * width > MAX_IMAGE_PIXELS:
        raise HTTPException(
            status_code=422,
            detail=f"image exceeds maximum allowed size of {MAX_IMAGE_PIXELS} pixels",
        )

    return DecodedImage(array_bgr=image, ext=ext)


def write_bytes_atomic(target: Path, data: bytes) -> Path:
    """Write raw bytes atomically via temp file in the same directory and os.replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f"{target.stem}_",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(data)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return target

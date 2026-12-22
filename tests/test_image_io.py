"""Tests for image upload size limits, magic-byte validation, and decoding."""

import cv2
import numpy as np
import pytest
from app.services import image_io
from app.services.image_io import decode_image, read_upload_limited
from fastapi import HTTPException

from tests.stubs import make_face_image, png_bytes


class _FakeUploadFile:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0
        self.bytes_read = 0

    async def read(self, size: int = -1) -> bytes:
        if self._pos >= len(self._data):
            return b""
        if size is None or size < 0:
            chunk = self._data[self._pos :]
        else:
            chunk = self._data[self._pos : self._pos + size]
        self._pos += len(chunk)
        self.bytes_read += len(chunk)
        return chunk


def test_magic_byte_extension_detection() -> None:
    """Extension is derived from file magic bytes, never client filename."""
    img = make_face_image(identity=1, size=64)

    png_data = png_bytes(img)
    decoded_png = decode_image(png_data)
    assert decoded_png.ext == ".png"
    assert decoded_png.array_bgr.shape == (64, 64, 3)

    ok_jpg, jpg_buf = cv2.imencode(".jpg", img)
    assert ok_jpg
    assert decode_image(jpg_buf.tobytes()).ext == ".jpg"

    ok_bmp, bmp_buf = cv2.imencode(".bmp", img)
    assert ok_bmp
    assert decode_image(bmp_buf.tobytes()).ext == ".bmp"

    ok_webp, webp_buf = cv2.imencode(".webp", img)
    if ok_webp:
        assert decode_image(webp_buf.tobytes()).ext == ".webp"


def test_non_image_and_unsupported_formats_return_422() -> None:
    """Empty bytes, plain text, corrupted image headers, and GIFs raise HTTP 422."""
    for payload in (b"", b"hello world", b"GIF89a\x01\x00\x01\x00\x00\x00\x00;"):
        with pytest.raises(HTTPException) as exc_info:
            decode_image(payload)
        assert exc_info.value.status_code == 422

    with pytest.raises(HTTPException) as exc_info:
        decode_image(b"\x89PNG\r\n\x1a\n" + b"broken-body")
    assert exc_info.value.status_code == 422


@pytest.mark.asyncio
async def test_oversize_upload_stops_early_with_413() -> None:
    """read_upload_limited raises HTTP 413 without reading the entire oversized payload."""
    upload = _FakeUploadFile(b"x" * (512 * 1024))
    with pytest.raises(HTTPException) as exc_info:
        await read_upload_limited(upload, max_bytes=100 * 1024, chunk_size=32 * 1024)  # type: ignore[arg-type]
    assert exc_info.value.status_code == 413
    assert upload.bytes_read < len(upload._data)


def test_megapixel_cap_returns_422(monkeypatch: pytest.MonkeyPatch) -> None:
    """Decoded images exceeding MAX_IMAGE_PIXELS raise HTTP 422."""
    monkeypatch.setattr(image_io, "MAX_IMAGE_PIXELS", 1000)
    oversized = np.zeros((50, 50, 3), dtype=np.uint8)
    with pytest.raises(HTTPException) as exc_info:
        decode_image(png_bytes(oversized))
    assert exc_info.value.status_code == 422

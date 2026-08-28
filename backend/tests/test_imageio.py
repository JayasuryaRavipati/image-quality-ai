import numpy as np
import pytest

from iq.imageio import ImageDecodeError, decode_image, resize_for_analysis
from tests.conftest import encode


def test_decode_jpeg_and_png(clean_image):
    for ext in (".jpg", ".png"):
        d = decode_image(encode(clean_image, ext))
        assert d.width == clean_image.shape[1] and d.height == clean_image.shape[0]
        assert d.format in ("JPEG", "PNG")
        assert max(d.bgr.shape[:2]) <= 768
        assert not d.truncated


def test_decode_rejects_garbage_and_empty():
    with pytest.raises(ImageDecodeError):
        decode_image(b"")
    with pytest.raises(ImageDecodeError):
        decode_image(b"this is not an image at all" * 10)


def test_truncated_jpeg_is_flagged(clean_image):
    data = encode(clean_image)
    d = decode_image(data[: len(data) // 2])
    assert d.truncated


def test_resize_for_analysis_keeps_aspect():
    big = np.zeros((1500, 3000, 3), dtype=np.uint8)
    small = resize_for_analysis(big)
    assert small.shape[1] == 768 and abs(small.shape[0] - 384) <= 1
    assert resize_for_analysis(np.zeros((100, 100, 3), dtype=np.uint8)).shape == (100, 100, 3)

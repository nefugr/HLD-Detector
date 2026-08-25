import pytest

from hld_detector.backend import PaperBackend


def test_backend_is_lightweight_until_algorithm_is_used():
    assert PaperBackend("cpu").device == "cpu"


def test_backend_rejects_unknown_device():
    with pytest.raises(ValueError, match="device"):
        PaperBackend("tpu")

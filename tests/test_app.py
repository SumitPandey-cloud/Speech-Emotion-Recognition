"""Run with `python -m pytest` from the project folder."""

import io
import subprocess
import sys
import tempfile
import threading
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app as ser  # noqa: E402


@pytest.fixture
def upload_dir(tmp_path, monkeypatch):
    """Send temporary files to an empty folder, so the tests can see what is left in it."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path


def send(data, filename="voice.wav"):
    with ser.app.test_client() as client:
        return client.post("/predict", data={"file": (io.BytesIO(data), filename)})


def tone(seconds=1, rate=22050, volume=12000):
    t = np.arange(seconds * rate) / rate
    samples = (np.sin(2 * np.pi * 220 * t) * volume).astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(samples.tobytes())
    return out.getvalue()


def test_a_recording_gets_a_score_for_each_emotion(upload_dir):
    response = send(tone())
    assert response.status_code == 200
    result = response.get_json()
    assert {item["emotion"] for item in result["all"]} == set(ser.EMOTION_EMOJI)
    assert result["emotion"] == result["all"][0]["emotion"]
    assert sum(item["score"] for item in result["all"]) == pytest.approx(100, abs=1)
    assert list(upload_dir.iterdir()) == []


def test_uploads_at_the_same_time_do_not_mix(upload_dir, monkeypatch):
    both_saved = threading.Barrier(2, timeout=10)
    read = []

    def extract_features(path):
        both_saved.wait()  # both uploads are on the disk before either one is read
        read.append(Path(path).read_bytes())
        both_saved.wait()
        return np.zeros(180)

    monkeypatch.setattr(ser, "extract_features", extract_features)
    with ThreadPoolExecutor(2) as pool:
        responses = list(pool.map(send, [b"first", b"second"]))
    assert sorted(read) == [b"first", b"second"]
    assert [r.status_code for r in responses] == [200, 200]
    assert list(upload_dir.iterdir()) == []


@pytest.mark.parametrize("data", [b"this is not audio", b""])
def test_an_unreadable_file_gives_a_clear_error_and_is_removed(upload_dir, data):
    response = send(data)
    assert response.status_code == 400
    assert "could not be read" in response.get_json()["error"]
    assert list(upload_dir.iterdir()) == []


@pytest.mark.parametrize("data", [tone(volume=0), tone(seconds=0)])
def test_a_silent_recording_gets_no_emotion(upload_dir, data):
    response = send(data)
    assert response.status_code == 400
    assert "No sound" in response.get_json()["error"]
    assert list(upload_dir.iterdir()) == []


def test_a_quiet_recording_still_gets_an_emotion(upload_dir):
    assert send(tone(volume=60)).status_code == 200


def test_a_file_that_is_too_large_is_refused(monkeypatch):
    monkeypatch.setitem(ser.app.config, "MAX_CONTENT_LENGTH", 1000)
    response = send(tone())
    assert response.status_code == 413
    assert "too large" in response.get_json()["error"]


def test_an_unexpected_error_does_not_show_its_details(upload_dir, monkeypatch):
    def fail(path):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(ser, "extract_features", fail)
    response = send(tone())
    assert response.status_code == 500
    assert "secret" not in response.get_json()["error"]


def test_the_app_starts_from_another_folder(tmp_path):
    code = f"import sys; sys.path.insert(0, {str(ROOT)!r}); import app; print(app.app.test_client().get('/').status_code)"
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, text=True, capture_output=True)
    assert result.stdout.strip() == "200", result.stderr


def test_a_missing_file_is_refused():
    with ser.app.test_client() as client:
        assert client.post("/predict").status_code == 400

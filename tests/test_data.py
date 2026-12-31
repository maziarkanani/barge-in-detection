import numpy as np
import pytest
from scipy.io.wavfile import write

from bargein.audit import check_splits
from bargein.data import mix, read, rms, speaker_split, trim
from bargein.fetch import manifest, obtain


def test_aec_manifest_split_integrity():
    source = list(manifest())
    assert len(source) == 400
    assert check_splits(source) == (80, 399)
    assert not any(split != "test" and "_doubletalk" in name for split, name, _ in source)


@pytest.mark.parametrize(
    "name,digest", [("id_farend_singletalk_mic.wav", "other"), ("another_doubletalk_mic.wav", "x")]
)
def test_reject_session_or_audio_leakage(name, digest):
    with pytest.raises(ValueError):
        check_splits([("fit", "id_farend_singletalk_lpb.wav", "x"), ("test", name, digest)])


def test_speaker_grouping():
    assert speaker_split("0000000a") == "fit"
    assert speaker_split("00000010") == "calibration"
    assert speaker_split("00000012") == "test"


def test_invalid_local_cache_is_never_replaced(tmp_path):
    p = tmp_path / "source.wav"
    p.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Unexpected data"):
        obtain((p, "", "wrong"))
    assert p.read_bytes() == b"corrupt"


def test_speech_trim_rejects_silence():
    samples = np.zeros(16000, dtype=np.float32)
    assert trim(samples) is None
    samples[160:3360] = 0.2
    out = trim(samples)
    assert len(out) == 3200 and out[0] == out[-1] == 0


def test_ratio_and_channel_integrity():
    rng = np.random.default_rng(1)
    dry = rng.normal(0, 0.01, (16000, 2)).astype(np.float32)
    near = rng.standard_normal(3200)
    result = mix(dry, near, 1600, -5)
    np.testing.assert_array_equal(result[:, 1], dry[:, 1])
    np.testing.assert_array_equal(result[:1600], dry[:1600])
    diff = result[1600:4800, 0] - dry[1600:4800, 0]
    assert 20 * np.log10(rms(diff) / rms(dry[1600:4800, 0])) == pytest.approx(-5, abs=1e-5)


def test_invalid_samplerate(tmp_path):
    path = tmp_path / "x.wav"
    write(path, 8000, np.zeros(800, dtype=np.int16))
    with pytest.raises(ValueError, match="16 kHz"):
        read(path)

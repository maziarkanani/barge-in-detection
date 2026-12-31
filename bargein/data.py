"""Paired playback trials. Source IDs are split before drawing any mixtures."""

import io
from dataclasses import dataclass
from zipfile import ZipFile

import numpy as np
from scipy.io import wavfile
from scipy.signal import lfilter

from . import HOP, RATE
from .fetch import ARCHIVE, manifest


@dataclass
class Call:
    session: str
    moving: bool
    audio: np.ndarray  # [samples, 2], mic first, digital playback second


@dataclass
class Word:
    speaker: str
    audio: np.ndarray


def read(source):
    sr, samples = wavfile.read(source)
    if sr != RATE or samples.ndim != 1 or samples.dtype != np.int16:
        raise ValueError(f"Expected 16 kHz mono signed PCM16: {source}")
    return samples.astype(np.float32) / 32768


def calls(root, split, talk="farend_singletalk"):
    suffix = f"_{talk}"
    for group, name, _ in manifest():
        if group != split or suffix not in name or not name.endswith("_mic.wav"):
            continue
        mic = read(root / "aec" / name)
        ref = read(root / "aec" / name.replace("_mic.wav", "_lpb.wav"))
        n = min(len(mic), len(ref)) // HOP * HOP
        if n < 3 * RATE or not np.any(ref[:n]):
            raise ValueError(f"Invalid pair {name}")
        yield Call(
            name.split(suffix)[0], "_with_movement_" in name, np.stack([mic[:n], ref[:n]], axis=1)
        )


def speaker_split(speaker):
    # The prefix before _nohash_ identifies the person across words.
    bucket = int(speaker, 16) % 10
    return "test" if bucket >= 8 else "calibration" if bucket >= 6 else "fit"


def rms(x):
    return float(np.sqrt(np.mean(x**2, dtype=np.float64)))


def trim(x):
    """Estimate an onset from isolated speech before mixing it with the echo."""
    x = x[: len(x) // HOP * HOP]
    energy = np.mean(x.reshape(-1, HOP) ** 2, axis=1)
    if not len(energy) or energy.max() < 1e-6:
        return None
    active = np.flatnonzero(energy >= energy.max() * 0.01)
    if len(active) < 12:
        return None
    word = x[active[0] * HOP : (active[-1] + 1) * HOP].copy()
    # Fade both cuts so an artificial discontinuity cannot signal an onset.
    ramp = np.linspace(0, 1, HOP)
    word[:HOP] *= ramp
    word[-HOP:] *= ramp[::-1]
    return word


def words(root, split):
    with ZipFile(root / ARCHIVE) as source:
        for name in sorted(source.namelist()):
            if not name.startswith("mini_speech_commands/") or not name.endswith(".wav"):
                continue
            speaker = name.rsplit("/", 1)[1].split("_nohash_")[0]
            if speaker_split(speaker) == split:
                x = trim(read(io.BytesIO(source.read(name))))
                if x is not None:
                    yield Word(speaker, x)


def mix(audio, near, start, db):
    """Add local speech at a given RMS ratio to the captured echo plus background."""
    stop = start + len(near)
    out = audio.copy()
    bed = audio[start:stop, 0]
    if len(bed) != len(near) or not rms(bed) or not rms(near):
        raise ValueError("Invalid mixing interval")
    out[start:stop, 0] += near * (10 ** (db / 20) * rms(bed) / rms(near))
    np.clip(out[:, 0], -1, 1, out=out[:, 0])
    return out


def draw(call, word, rng, frames=240):
    """Pick a background slice with playback active at the interruption point."""
    for _ in range(60):
        start = int(rng.integers(0, len(call.audio) // HOP - frames + 1)) * HOP
        audio = call.audio[start : start + frames * HOP]
        onset = int(rng.integers(65, frames - 40)) * HOP
        near = word.audio[: len(audio) - onset]
        ref = audio[onset - 15 * HOP : onset + 15 * HOP, 1]
        if (
            rms(ref) > max(1e-5, 0.25 * rms(audio[:, 1]))
            and rms(audio[onset : onset + len(near), 0]) > 1e-5
        ):
            return audio, onset, near
    raise ValueError(f"No active playback windows in {call.session}")


def training_clips(root, count, seed):
    rng = np.random.default_rng(seed)
    backgrounds = list(calls(root, "fit"))
    speech = list(words(root, "fit"))
    for i in range(count):
        call = backgrounds[rng.integers(len(backgrounds))]
        word = speech[rng.integers(len(speech))]
        audio, start, near = draw(call, word, rng)
        target = np.zeros(len(audio) // HOP, dtype=np.float32)
        if i % 5:
            # Vary local speech colour independently of playback gain.
            pole = rng.uniform(-0.4, 0.85)
            near = lfilter([1 - pole], [1, -pole], near).astype(np.float32)
            audio = mix(audio, near, start, rng.uniform(-12, 12))
            target[start // HOP : (start + len(near)) // HOP] = 1
        else:
            audio = audio.copy()
        audio *= 10 ** (rng.uniform(-8, 3, 2) / 20)
        yield audio, target

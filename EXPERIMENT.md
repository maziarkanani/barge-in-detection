# Measuring interruptions during playback

## Data

Two sources serve different purposes.

- [Microsoft AEC Challenge](https://github.com/microsoft/AEC-Challenge/tree/8f861f0f8ffca26a3d1d16f17f2594ea89abe7ac/datasets) provides paired loudspeaker loopback and microphone recordings. The microphone has real room acoustics, background sound and device processing. The [manifest](bargein/assets/aec.tsv) pins 400 WAV files by SHA-256. It includes stationary and moving conditions.
- [Google Speech Commands](https://arxiv.org/abs/1804.03209) provides the interrupting words. The [TensorFlow mini archive](https://www.tensorflow.org/tutorials/audio/simple_audio) contains 8,000 recordings of eight commands. The label is whether a local voice has started. The command itself is never a target.

The AEC subset consists of 80 complete session IDs from the first 1,000 entries returned by the repository directory listing at the pinned revision. The sample is small and may have selection bias. The split uses a seeded shuffle of session IDs. The movement variants stay together. The word split uses the hexadecimal speaker identifier before `_nohash_` modulo 10, with buckets 0–5 for training, 6–7 reserved and 8–9 for testing.

| Split | AEC sessions | Echo-only pairs | Unmodified double-talk pairs | Eligible words | Word speaker IDs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 44 | 88 | 0 | 4,566 | 1,022 |
| Calibration | 16 | 32 | 0 | 1,509 reserved | 325 |
| Test | 20 | 40 | 40 | 1,773 | 398 |

The [audit](bargein/audit.py) checks audio hashes and split membership. Two playback files in one test session are byte-identical. Their microphone tracks differ. No exact waveform crosses AEC splits. A session ID does not guarantee a unique person or device across the corpus.

## Training scenes

Speech Commands clips are trimmed using 10 ms frames within 20 dB of peak frame power. Clips with fewer than 12 active frames or a peak frame RMS below 0.001 are excluded. Both cut edges have a 10 ms taper. This is a repeatable onset proxy, not a human annotation.

For each of 3,072 training scenes, sample 2.4 seconds of microphone and loopback audio. Select a position during active playback. Four scenes in five receive an isolated word on the microphone channel, with a random one-pole filter and a local voice level between −12 and +12 dB relative to microphone RMS over the overlap. Clip the mixture to the PCM range and vary channel gains independently. The other scenes contain only captured echo and background.

The two models use the same rendered scenes. Framewise binary cross-entropy weights positive frames by three. Training uses AdamW with a cosine learning-rate schedule from 0.003 to 0.0002, batches of 64, and 15 fixed epochs. The first 350 ms of each training scene are excluded from the loss. [Configuration](results/config.json) and [loss history](results/history.jsonl) accompany both sets of weights.

## Causal signal path

1. Compute power in 16 frequency bands using a trailing 20 ms Hann window every 10 ms. Remove each band's trailing half-second mean in the log domain.
2. Compare the microphone changes with 26 possible playback lags from 0 to 250 ms. Choose the lag with the highest trailing average of normalised spectral similarity. The residual is the difference between the microphone and aligned playback changes.
3. The DSP baseline thresholds the mean residual. The mic-only network sees the 16 microphone levels and their changes. The two-input network also sees playback levels and changes, per-band residuals and four similarity or level cues. The networks share the same 24-channel architecture. Their input projections have different parameter counts.
4. Five causal residual blocks with dilations 1, 2, 4, 8 and 16 cover 63 feature frames. Layer normalisation operates across channels at a single time step. The [ONNX step](bargein/model.py) caches 1,488 activations instead of replaying the sequence.

## Scoring

The first 500 ms of each stream serve as warm-up. Three consecutive scores at or above the threshold trigger a stop at the end of the third frame. Subsequent triggers are suppressed for one second. Each method uses the lowest observed cutoff meeting a two-stops-per-minute budget on the calibration recordings, excluding warm-up. The [sweep](results/scores.json) repeats this procedure at six budgets. Thresholds never use the test recordings.

**Timed interruptions.** Each of the 40 test echo recordings contributes eight randomly placed words. Each placement is replayed at −10, −5, 0, +5 and +10 dB. The same 320 placements therefore produce 1,600 trials. A hit requires the first stop to fall strictly after onset and no later than 250 ms after onset. An earlier false stop invalidates the trial. The bootstrap resamples 20 whole AEC session IDs 5,000 times, preserving all matched levels and both movement conditions. The interval does not cover training variability.

**Real recordings.** The 40 echo-only and 40 double-talk files remain unmodified. For ROC AUC the recording score is the maximum three-frame minimum over the first nine seconds, after warm-up. At the default threshold the two-input detector flags 39/40 double-talk and 10/40 echo-only recordings in this window. These labels support recording-level evaluation only. False stops per minute use the full echo-only recordings after warm-up.

**Limits.** Added words do not pass through the device's microphone processing. The measured onset is approximate and no training example tests intent. A nearby conversation can trigger the detector. The short evaluation cannot establish a reliable long-call false-stop rate. Playback delays over 250 ms and mismatched clocks need separate tests.

## Reproduce

From the repository root, install the research dependencies. The data download uses about 320 MiB locally. Re-running the fetch validates existing files. No source recordings are included in Git.

```bash
python -m pip install -e '.[research,dev]'
python -m pytest -q
python -m bargein.fetch
python -m bargein.audit --output audit.json
python -m bargein.check_export --output parity.json
python -m bargein.bench --output cpu.json
```

To repeat the experiment, use a fresh directory. The evaluation stage writes scores and thresholds alongside the two checkpoints. Export uses the two-input network only.

```bash
python -m bargein.train runs/first
python -m bargein.evaluate runs/first
python -m bargein.export runs/first --out runs/first/runtime
python -m bargein.check_export --run runs/first --model runs/first/runtime --output runs/first/parity.json
```

To evaluate the published weights without training, copy `results/mic.npz` and `results/duplex.npz` into an empty run directory and pass that directory to `python -m bargein.evaluate`. The [plot script](results/plot.py) reads the published JSON.

The reference run used Python 3.11.7, NumPy 1.26.4, SciPy 1.11.4, PyTorch 2.1.2, ONNX 1.17.0 and ONNX Runtime 1.20.1 on macOS arm64. Exact scores and timings can vary by build and hardware. The runtime benchmark warms up for 100 calls, then times 11,631 individual 10 ms frames from ten held-out echo recordings, excluding file and device I/O. The export check replays all 80 held-out pairs in 511-sample chunks against full-sequence PyTorch.

## Sources

- Pete Warden (2018). [Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition](https://arxiv.org/abs/1804.03209). Google, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The experiment trims, filters and mixes individual recordings.
- Ross Cutler et al. (2023). [ICASSP 2023 Acoustic Echo Cancellation Challenge](https://arxiv.org/abs/2309.12553). See the [dataset terms](https://github.com/microsoft/AEC-Challenge#dataset-licenses) and the [recording protocol](https://github.com/microsoft/AEC-Challenge/blob/main/datasets/README.md). This experiment uses a custom split and metric. It is separate from the official challenge.

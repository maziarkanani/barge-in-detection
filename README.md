# Barge-in detection

When a voice assistant is speaking, its microphone hears the loudspeaker too. If a caller says “stop” over the reply, how quickly can the device tell that a second voice has joined?

This detector takes two 16 kHz streams, the microphone and the audio sent to the loudspeaker. Every 10 ms it reports a score and a decision about whether to pause playback. It runs locally on CPU.

## What does the playback signal add?

On 1,600 timed interruptions, the two-input model caught **790 within 250 ms**. A microphone-only model caught 528. The gain was **16.4 percentage points** (95% paired bootstrap interval 11.8–21.2). The comparison includes a separate test on real double-talk recordings.

| Detector | Timely detections | Median delay on hits | False stops/min | Recording ROC AUC |
| --- | ---: | ---: | ---: | ---: |
| Spectral residual | 8.3% | 120 ms | 2.83 | 0.768 |
| Mic only | 33.0% | 140 ms | 3.24 | 0.871 |
| Mic + playback | **49.4%** | **130 ms** | **2.29** | **0.944** |

The timing test adds isolated [Speech Commands](https://www.tensorflow.org/tutorials/audio/simple_audio) words to real echo recordings at known times. The last column uses 80 untouched [Microsoft AEC Challenge](https://github.com/microsoft/AEC-Challenge) recordings. It measures how well the detector ranks calls with two voices above echo-only calls. A high recording score can hide late responses.

![Timely detection by local voice level and by false stops per minute for all three detectors.](results/operating-points.png)

Circles mark the default operating points. Each threshold was set on separate calibration calls. At −10 dB the two-input model caught just 66 of 320 interruptions. At the default threshold, 17 false stops in 7.4 minutes of echo-only audio would be disruptive in a live conversation.

## Run the demo

From the repository root in a Python 3.11 virtual environment:

```bash
python -m pip install .
bargein --demo --csv demo.csv
```

The first run downloads four checksum-verified WAVs from Microsoft. The model ships with the package. No microphone access, PyTorch installation or cloud inference is required.

The first example exposes a failure. The detector flags an echo-only recording at 8.14 s. On the paired two-speaker example, it first fires at 1.66 s. The CSV includes every frame so you can inspect either decision.

For your own synchronised mono PCM16 files, give the microphone first and the digital playback reference second.

```bash
bargein mic.wav playback.wav --csv call.csv
```

## Stream audio

```python
from bargein.runtime import Stream

detector = Stream()
for block in audio_blocks:  # float32 [samples, 2], mic then playback
    for decision in detector.push(block):
        if decision.stop:
            print("Pause playback at", decision.elapsed_ms, "ms")
detector.finish()
```

Use one stream per call. The detector accepts irregular block sizes and retains a bounded history. It suppresses alerts for the first 500 ms. A stop requires three successive positive frames. Scores are decision signals, not calibrated probabilities.

The 11,065-parameter causal network runs in ONNX Runtime. On one Apple Silicon CPU thread, [processing a 10 ms block](results/cpu.json) took 0.23 ms at p95 including feature extraction. The 130 ms median response above also includes the time it took for evidence of speech to accumulate.

[Experiment and reproduction](EXPERIMENT.md) · [Data audit](results/data.json) · [Full results](results/scores.json) · [Export parity](results/parity.json)

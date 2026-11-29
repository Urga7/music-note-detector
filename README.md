# music-note-detector

Intonation trainer that decides **which note a singer intended** and how close they
got, judged in the singer's *own* tuning rather than against A4 = 440 Hz.

```
audio ─► pYIN f0 ─► notes (glide trimmed, vibrato averaged) ─► tuning model ─► intended note,
                                                                               deviation, score
```

Three tuning models get exactly the same measured note pitches:

| model | reference r_k | use |
|---|---|---|
| `standard` | 0 cents (A4 = 440 Hz) | what every tuner app does |
| `global` | one value for the whole take (circular mean) | offline only |
| `kalman` | follows the singer note by note (robust Kalman filter) | causal, real-time capable — **own contribution** |

## Layout

```
src/notedetector/   pitch.py       pYIN wrapper, own YIN, pitch units
                    notes.py       segmentation into notes, note pitch measurement
                    tuning.py      the three tuning models (formal model in the docstring)
                    scoring.py     note points, interval errors, take score
                    synth.py       synthetic sung melodies with known intended notes
                    evaluate.py    metrics: f0 / segmentation / note pitch / intended note
                    datasets.py    loader for vocadito (real solo singing, expert annotations)
                    experiments.py one synthetic take through the whole pipeline
                    realtime.py    block-based tuner (ring buffer + YIN + hysteresis)
                    analysis.py    end-to-end analysis of a recording
                    plotting.py    figures (Slovene labels, IEEE sizes)
                    repro.py       saves config + library versions with every result
scripts/            command-line entry points (below)
tests/              pytest unit tests
results/            outputs of every script: CSV/JSON + figures + config.json + environment.json
reports/            topic_submission/ (submitted), intermediate/ (vmesno poročilo)
data/               audio and datasets (not committed, see data/README.md)
third_party/pyin/   official pYIN repo, reference implementation + test data (not committed)
course/             course templates and example reports (local only, not committed)
```

## Setup (Windows, PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
git clone https://github.com/c4dm/pyin.git third_party/pyin   # reference data
pytest
```

WAV, FLAC and OGG load directly. Other formats (m4a/AAC, wma, ...) are converted
to a temporary .wav with [ffmpeg](https://ffmpeg.org/), which must be on `PATH`.

## Commands

| command | what it does | output |
|---|---|---|
| `python scripts/analyze.py take.wav` | analysis of one recording, common plot | `results/analysis/<name>/` |
| `python scripts/tune_kalman.py` | chooses Kalman parameters on validation seeds 1000–1049 | `results/kalman_validation/` |
| `python scripts/run_synthetic_eval.py` | main comparison on test seeds 0–29 (`--figures-only` redraws figures) | `results/synthetic_eval/` |
| `python scripts/compare_pyin_reference.py` | our pYIN vs. official pYIN; tones of known pitch | `results/pyin_reference/` |
| `python scripts/eval_vocadito.py` | real singing: f0 vs. corrected f0, notes vs. two annotators, how real singers drift | `results/vocadito/` |
| `python scripts/transposition_test.py` | raising the whole take must not change interval errors | `results/transposition/` |
| `python scripts/eval_realtime.py` | block-boundary check, latency budget, flicker | `results/realtime/` |
| `python scripts/tuner.py --log results/realtime/live.csv` | live tuner from the microphone, logs capture→display latency | console + CSV |

## Design decisions

* **Intended note.** Chromatic 12-TET grid shifted by the singer's tuning r_k:
  n_k = round(p_k − r_k/100). No key is assumed.
* **Initial reference.** Circular mean of the first 12 notes (chosen on validation takes;
  fewer notes risk locking the whole take one semitone off).
* **Ambiguity.** A whole-take shift by a semitone cannot be identified without an external
  reference; notes within 10 cents of the ±50 cent decision boundary are flagged, and
  accuracy is also reported up to one global transposition.
* **Kalman filter.** State = singer's tuning in cents (random walk, q = 80 c²/s);
  observation = note pitch minus intended note (R = 25² c²); the innovation is clipped to
  ±1.0·√S so a single badly sung note moves the estimate by a bounded amount.
* **f0 precision.** librosa's pYIN returns f0 on a 10-cent grid; every voiced frame is refined
  with YIN + parabolic interpolation (on the raw difference function) within ±1 semitone of
  pYIN's estimate. Error on test tones drops from up to 13 cents to below 2.1 cents.
* **Live tuner.** Ring buffer of 2048 samples (46 ms) updated every 512 samples (11.6 ms); the
  displayed note changes only beyond 50 + 25 cents, because hysteresis smaller than the vibrato
  depth does not stop flicker near a note boundary.
* **Evaluation.** Onset tolerance 50 ms; f0 errors, note-pitch errors and intended-note
  errors are reported separately; tuning models are compared on identical inputs, both on
  measured notes and on the true sung pitches ("oracle").

# results/

Every script writes its outputs here together with `config.json` (all settings) and
`environment.json` (Python and library versions), so each comparison can be repeated.

Committed: the compact summaries below. Not committed until you regenerate them locally:
figures (`*.pdf`, `*.png`), `synthetic_eval/per_take.csv`, `synthetic_eval/failures.csv`,
the validation grids and the per-frame CSVs.

| folder | produced by | key file |
|---|---|---|
| `synthetic_eval/` | `scripts/run_synthetic_eval.py` | `summary.md`, `failure_examples.csv` |
| `kalman_validation/` | `scripts/tune_kalman.py` | `best.json` |
| `pyin_reference/` | `scripts/compare_pyin_reference.py` | `summary.json` |
| `vocadito/` | `scripts/eval_vocadito.py` (needs `data/vocadito/`) | `summary.md`, `per_track.csv` |
| `transposition/` | `scripts/transposition_test.py` | `transposition.csv` |
| `realtime/` | `scripts/eval_realtime.py` (+ `scripts/tuner.py --log` for live latency) | `summary.json` |
| `analysis/<take>/` | `scripts/analyze.py <take>.wav` | `summary.json`, `analysis_kalman.pdf` |

Regenerate everything (about 6 minutes):

```powershell
python scripts/tune_kalman.py
python scripts/run_synthetic_eval.py
python scripts/compare_pyin_reference.py
python scripts/eval_vocadito.py
python scripts/transposition_test.py
python scripts/eval_realtime.py
python scripts/analyze.py third_party/pyin/testdata/bob_02.wav
```

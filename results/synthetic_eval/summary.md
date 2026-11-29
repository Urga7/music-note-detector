# Synthetic evaluation (test seeds 0-29)

Intended-note accuracy on matched notes, mean ± 95 % CI over takes.


## Condition: measured

| scenario | standard | global | kalman | kalman_nonrobust |
|---|---|---|---|---|
| A_in_tune | 99.7 ± 0.4 | 99.7 ± 0.4 | 99.7 ± 0.4 | 99.7 ± 0.4 |
| B_offset | 86.0 ± 4.2 | 99.7 ± 0.4 | 96.4 ± 6.5 | 96.4 ± 6.5 |
| C_drift | 63.9 ± 5.6 | 75.6 ± 11.7 | 99.1 ± 0.7 | 95.6 ± 5.0 |
| D_drift_isolated | 64.1 ± 5.0 | 75.9 ± 9.3 | 95.1 ± 2.9 | 94.9 ± 3.5 |
| E_vibrato_glides | 92.0 ± 3.7 | 99.0 ± 0.9 | 99.4 ± 0.5 | 99.4 ± 0.5 |
| F_boundary | 47.5 ± 4.8 | 46.4 ± 18.1 | 56.6 ± 18.0 | 56.6 ± 18.0 |

## Condition: oracle

| scenario | standard | global | kalman | kalman_nonrobust |
|---|---|---|---|---|
| A_in_tune | 99.9 ± 0.2 | 99.8 ± 0.3 | 99.8 ± 0.4 | 99.7 ± 0.6 |
| B_offset | 87.4 ± 3.9 | 99.8 ± 0.3 | 99.8 ± 0.4 | 99.7 ± 0.6 |
| C_drift | 64.0 ± 5.3 | 76.9 ± 11.3 | 99.2 ± 0.7 | 98.9 ± 0.9 |
| D_drift_isolated | 63.5 ± 4.9 | 74.7 ± 9.8 | 95.0 ± 3.0 | 92.9 ± 4.9 |
| E_vibrato_glides | 91.7 ± 3.6 | 99.0 ± 1.0 | 99.8 ± 0.3 | 99.9 ± 0.2 |
| F_boundary | 47.8 ± 4.5 | 46.6 ± 18.1 | 50.0 ± 18.2 | 50.0 ± 18.2 |

## Transposition-invariant accuracy (measured)

| scenario | standard | global | kalman | kalman_nonrobust |
|---|---|---|---|---|
| A_in_tune | 99.7 | 99.7 | 99.7 | 99.7 |
| B_offset | 86.0 | 99.7 | 99.7 | 99.7 |
| C_drift | 66.7 | 89.0 | 99.1 | 96.5 |
| D_drift_isolated | 66.4 | 83.4 | 95.1 | 95.2 |
| E_vibrato_glides | 92.0 | 99.0 | 99.4 | 99.4 |
| F_boundary | 60.3 | 99.7 | 99.7 | 99.7 |

## Tuning-tracking error, cents (measured)

| scenario | standard | global | kalman | kalman_nonrobust |
|---|---|---|---|---|
| A_in_tune | 0.0 | 1.8 | 4.0 | 4.0 |
| B_offset | 34.0 | 1.8 | 3.9 | 4.0 |
| C_drift | 27.6 | 21.1 | 10.0 | 10.1 |
| D_drift_isolated | 27.5 | 22.3 | 13.0 | 13.0 |
| E_vibrato_glides | 21.5 | 10.5 | 6.2 | 6.2 |
| F_boundary | 47.8 | 1.8 | 3.9 | 4.0 |

## Isolated errors (scenario D, measured)

- standard: accuracy on isolated notes 53.3 %, jump of the estimate at isolated note 0.0 c (normal note 0.0 c), accuracy on the next 3 notes 57.5 %
- global: accuracy on isolated notes 61.7 %, jump of the estimate at isolated note 0.0 c (normal note 0.0 c), accuracy on the next 3 notes 71.8 %
- kalman: accuracy on isolated notes 68.9 %, jump of the estimate at isolated note 7.1 c (normal note 3.6 c), accuracy on the next 3 notes 97.0 %
- kalman_nonrobust: accuracy on isolated notes 68.9 %, jump of the estimate at isolated note 9.0 c (normal note 3.9 c), accuracy on the next 3 notes 96.3 %

## Measurement (model independent)

| scenario | f0_rpa | f0_median_abs_cents | f0_gross_err_rate | voicing_recall | voicing_false_alarm | onset_f | note_pitch_mae_cents | note_pitch_p95_cents |
|---|---|---|---|---|---|---|---|---|
| A_in_tune | 0.985 | 1.562 | 0.000 | 0.985 | 0.113 | 0.910 | 1.872 | 4.324 |
| B_offset | 0.985 | 1.566 | 0.000 | 0.985 | 0.113 | 0.914 | 1.851 | 4.207 |
| C_drift | 0.985 | 1.563 | 0.000 | 0.985 | 0.113 | 0.911 | 1.865 | 4.209 |
| D_drift_isolated | 0.985 | 1.561 | 0.000 | 0.985 | 0.114 | 0.908 | 1.914 | 4.319 |
| E_vibrato_glides | 0.983 | 2.479 | 0.000 | 0.983 | 0.110 | 0.907 | 3.278 | 6.945 |
| F_boundary | 0.985 | 1.561 | 0.000 | 0.985 | 0.113 | 0.910 | 1.854 | 4.249 |

## Failure causes (measured, wrongly decided notes)

| scenario | model | wrong | measurement | semitone_lock | singer_error_near_boundary | reference_error |
|---|---|---|---|---|---|---|
| A_in_tune | standard | 3 | 1 | 0 | 2 | 0 |
| A_in_tune | global | 3 | 1 | 0 | 2 | 0 |
| A_in_tune | kalman | 3 | 1 | 0 | 1 | 1 |
| A_in_tune | kalman_nonrobust | 3 | 1 | 0 | 1 | 1 |
| B_offset | standard | 120 | 0 | 0 | 7 | 113 |
| B_offset | global | 3 | 1 | 0 | 2 | 0 |
| B_offset | kalman | 32 | 1 | 30 | 0 | 1 |
| B_offset | kalman_nonrobust | 32 | 1 | 30 | 0 | 1 |
| C_drift | standard | 317 | 0 | 0 | 4 | 313 |
| C_drift | global | 213 | 0 | 105 | 5 | 103 |
| C_drift | kalman | 8 | 1 | 0 | 3 | 4 |
| C_drift | kalman_nonrobust | 40 | 1 | 0 | 4 | 35 |
| D_drift_isolated | standard | 315 | 0 | 0 | 39 | 276 |
| D_drift_isolated | global | 214 | 0 | 56 | 32 | 126 |
| D_drift_isolated | kalman | 44 | 1 | 0 | 26 | 17 |
| D_drift_isolated | kalman_nonrobust | 46 | 1 | 0 | 27 | 18 |
| E_vibrato_glides | standard | 69 | 0 | 0 | 6 | 63 |
| E_vibrato_glides | global | 9 | 0 | 0 | 5 | 4 |
| E_vibrato_glides | kalman | 5 | 1 | 0 | 2 | 2 |
| E_vibrato_glides | kalman_nonrobust | 5 | 1 | 0 | 2 | 2 |
| F_boundary | standard | 457 | 0 | 25 | 7 | 425 |
| F_boundary | global | 466 | 1 | 464 | 1 | 0 |
| F_boundary | kalman | 371 | 1 | 370 | 0 | 0 |
| F_boundary | kalman_nonrobust | 371 | 1 | 370 | 0 | 0 |

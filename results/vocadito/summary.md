# vocadito (40 tracks) - medians over tracks

## 1. f0 vs hand-corrected annotation

| | RPA | RCA | voicing recall | voicing false alarm | median abs cents | octave err |
|---|---|---|---|---|---|---|
| ours (refined pYIN) | 0.931 | 0.931 | 0.938 | 0.096 | 3.32 | 0.000 |
| librosa pYIN as is | 0.929 | 0.929 | 0.938 | 0.096 | 4.44 | 0.000 |

## 2. Notes (onset 50 ms, pitch 50 cents, offset 20 %)

| comparison | onset F | onset+pitch F | onset+pitch+offset F | matched pitch, median abs cents |
|---|---|---|---|---|
| ours vs A1 | 0.750 | 0.699 | 0.579 | 7.9 |
| ours vs A2 | 0.727 | 0.675 | 0.501 | 8.1 |
| A2 vs A1 | 0.834 | 0.752 | 0.656 | 0.2 |

## 3. Tuning of real singers

Typical deviation = median |deviation from the intended note|; singer spread = robust sd of the deviations around their median (a constant offset does not count).

| input | global offset abs | Kalman range | typical dev. A440 | typical dev. global | typical dev. Kalman | singer spread (global) | A440 vs Kalman disagree | global vs Kalman disagree |
|---|---|---|---|---|---|---|---|---|
| A1 notes | 23.5 c | 36.0 c | 24.0 c | 20.1 c | 21.6 c | 30.8 c | 16.2 % | 7.0 % |
| ours notes | 18.4 c | 33.1 c | 24.2 c | 18.9 c | 19.9 c | 28.2 c | 17.2 % | 6.8 % |

Same decision from our notes as from A1's notes (onset-matched notes): standard 81.4 %, global 83.0 %, kalman 78.8 %

Pooled over all A1 notes, median |deviation from the intended note|: standard 24.4 c, global 20.6 c, kalman 22.1 c

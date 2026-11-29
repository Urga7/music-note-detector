# data/

Audio and datasets live here and are not committed (see `.gitignore`).

| What | Where to get it | Put it in |
|---|---|---|
| pYIN test recordings (`bob_02.wav` + official regression output) | `git clone https://github.com/c4dm/pyin.git third_party/pyin` | `third_party/pyin/` |
| Molina et al. 2014 singing-transcription dataset (38 melodies) | http://www.atic.uma.es/ismir2014singing | `data/molina2014/` |
| Own recordings | — | `data/own/` |

Note on the Molina dataset: its note labels are the *perceived sung pitch* with
cents resolution (annotated by experts), not the notes the singer intended. It is
therefore used to evaluate f0 / note measurement and segmentation, not intended-note
recognition (that is evaluated on synthetic takes with known targets).

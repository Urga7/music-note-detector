# data/

Audio and datasets live here and are not committed (see `.gitignore`).

| What | Where to get it | Put it in |
|---|---|---|
| pYIN test recordings (`bob_02.wav` + official regression output) | `git clone https://github.com/c4dm/pyin.git third_party/pyin` | `third_party/pyin/` |
| Molina et al. 2014 singing-transcription dataset (38 melodies) | original page http://www.atic.uma.es/ismir2014singing now redirects to the ATIC group homepage without the files; try the Wayback Machine copy of that URL or ask the ATIC group | `data/molina2014/` |
| vocadito (40 solo-singing tracks, f0 + notes by two annotators, CC BY 4.0) | https://zenodo.org/record/5578807, or `pip install mirdata` then `mirdata.initialize('vocadito', data_home='data/vocadito').download()` | `data/vocadito/` |
| Own recordings | — | `data/own/` |

Note on both singing datasets: their note labels give the *sung* pitch with continuous
(cents) resolution, annotated by experts, not the notes the singer intended. They are
therefore used to evaluate f0 / note measurement and segmentation, not intended-note
recognition (that is evaluated on synthetic takes with known targets).

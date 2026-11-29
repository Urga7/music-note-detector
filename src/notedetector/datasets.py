"""Loaders for annotated singing datasets.

vocadito (Bittner et al., 2021; Zenodo record 5578807, CC BY 4.0): 40 short solo
singing tracks, many recorded on phone or laptop microphones.

    data/vocadito/Audio/vocadito_<n>.wav
    data/vocadito/Annotations/F0/vocadito_<n>_f0.csv          time_s, f0_hz (0 = unvoiced)
    data/vocadito/Annotations/Notes/vocadito_<n>_notesA1.csv  onset_s, pitch_hz, duration_s
    data/vocadito/Annotations/Notes/vocadito_<n>_notesA2.csv  (second annotator)
    data/vocadito/vocadito_metadata.csv                       track_id, singer_id, average_pitch, language

Both kinds of annotation were made in Tony: the f0 is pYIN output corrected by
hand, and note pitches are continuous (the sung pitch, not an intended score note).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class NoteAnnotation:
    onset: np.ndarray       # s
    offset: np.ndarray      # s
    pitch_hz: np.ndarray

    @property
    def intervals(self) -> np.ndarray:
        return np.column_stack([self.onset, self.offset])

    @property
    def duration(self) -> np.ndarray:
        return self.offset - self.onset

    def __len__(self) -> int:
        return len(self.onset)


@dataclass
class VocaditoTrack:
    track_id: int
    audio_path: Path
    f0_times: np.ndarray
    f0_hz: np.ndarray                        # 0 where unvoiced
    notes: dict[str, NoteAnnotation] = field(default_factory=dict)   # "A1", "A2"
    meta: dict = field(default_factory=dict)


def _load_notes(path: Path) -> NoteAnnotation:
    a = np.loadtxt(path, delimiter=",", ndmin=2)
    if a.size == 0:
        z = np.zeros(0)
        return NoteAnnotation(z, z, z)
    order = np.argsort(a[:, 0])
    a = a[order]
    return NoteAnnotation(a[:, 0], a[:, 0] + a[:, 2], a[:, 1])


def load_vocadito(root) -> list[VocaditoTrack]:
    root = Path(root)
    audio_dir = root / "Audio"
    if not audio_dir.is_dir():
        raise FileNotFoundError(f"{audio_dir} not found - extract vocadito.zip into {root}")
    meta = {}
    meta_path = root / "vocadito_metadata.csv"
    if meta_path.is_file():
        with open(meta_path, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                meta[int(row["track_id"])] = row
    tracks = []
    for wav in sorted(audio_dir.glob("vocadito_*.wav"), key=lambda p: int(p.stem.split("_")[1])):
        n = int(wav.stem.split("_")[1])
        f0 = np.loadtxt(root / "Annotations" / "F0" / f"vocadito_{n}_f0.csv", delimiter=",",
                        ndmin=2)
        notes = {}
        for ann in ("A1", "A2"):
            p = root / "Annotations" / "Notes" / f"vocadito_{n}_notes{ann}.csv"
            if p.is_file():
                notes[ann] = _load_notes(p)
        tracks.append(VocaditoTrack(n, wav, f0[:, 0], f0[:, 1], notes, meta.get(n, {})))
    return tracks

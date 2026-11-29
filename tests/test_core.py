import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from notedetector.pitch import hz_to_midi, midi_to_hz, midi_to_name, yin_frame  # noqa: E402
from notedetector.realtime import BlockTuner, TunerParams  # noqa: E402
from notedetector.scoring import interval_errors, note_points  # noqa: E402
from notedetector.synth import SynthConfig, synthesize  # noqa: E402
from notedetector.tuning import (GlobalTuning, KalmanParams, KalmanTuning,  # noqa: E402
                                 StandardTuning, circular_mean_cents)


def test_units_roundtrip():
    assert hz_to_midi(440.0) == pytest.approx(69.0)
    assert midi_to_hz(60.0) == pytest.approx(261.6256, rel=1e-6)
    assert midi_to_name(60) == "C4" and midi_to_name(70) == "A#4"
    assert np.isnan(hz_to_midi(0.0))


@pytest.mark.parametrize("f0", [82.41, 196.0, 440.0, 880.0])
def test_own_yin_harmonic_tone(f0):
    sr = 22050
    t = np.arange(2048) / sr
    x = sum(np.sin(2 * np.pi * h * f0 * t) / h for h in range(1, 8))
    est, aper = yin_frame(x, sr)
    assert abs(1200 * np.log2(est / f0)) < 2.0
    assert aper < 0.15


def test_yin_silence_is_unvoiced():
    est, _ = yin_frame(np.random.default_rng(0).normal(0, 1, 2048), 22050)
    assert np.isnan(est)


def test_circular_mean_wraps_around_boundary():
    # notes 48 and 52 cents sharp of the grid are, on the circle, about -50 / +50
    p = np.array([60.48, 62.52, 64.49, 65.51])
    assert abs(abs(circular_mean_cents(p)) - 50) < 2


def test_models_agree_when_in_tune():
    p = np.array([60.02, 62.0, 63.97, 65.01, 67.03])
    for m in (StandardTuning(), GlobalTuning(), KalmanTuning()):
        assert list(m.fit_predict(p, np.arange(5.0), np.ones(5)).intended) == [60, 62, 64, 65, 67]


def test_global_handles_constant_offset_that_breaks_a440():
    rng = np.random.default_rng(1)
    target = rng.choice([60, 62, 64, 65, 67], 60)
    p = target + 0.47 + rng.normal(0, 0.06, 60)        # sung 47 cents sharp
    assert np.mean(StandardTuning().fit_predict(p).intended == target) < 0.8
    assert np.all(GlobalTuning().fit_predict(p).intended == target)


def test_kalman_tracks_slow_drift():
    n = 60
    target = np.tile([60, 62, 64, 65, 67, 65, 64, 62], 8)[:n]
    drift = np.linspace(0, 110, n)                      # 110 cents over the take: no single
                                                        # reference can cover all notes
    p = target + drift / 100.0
    onset = np.arange(n) * 0.6
    res = KalmanTuning().fit_predict(p, onset, np.full(n, 0.5))
    assert np.all(res.intended == target)
    assert np.all(GlobalTuning().fit_predict(p).intended[:5] == target[:5])
    assert not np.all(GlobalTuning().fit_predict(p).intended == target)


def test_isolated_error_has_bounded_influence():
    n = 30
    target = np.tile([60, 62, 64, 65, 67], 6)
    err = np.zeros(n)
    err[15] = 42.0                                      # one badly sung note
    p = target + err / 100.0
    onset = np.arange(n) * 0.6
    robust = KalmanTuning().fit_predict(p, onset)
    plain = KalmanTuning(KalmanParams(huber_c=np.inf)).fit_predict(p, onset)
    jump_r = robust.posterior[15] - robust.reference[15]
    jump_p = plain.posterior[15] - plain.reference[15]
    assert 0 < jump_r < jump_p                          # clipping limits the jump
    assert np.all(robust.intended == target)


def test_interval_errors_are_tuning_independent():
    target = np.array([60, 62, 64, 62, 60])
    p = target + np.array([3, -8, 12, 0, 5]) / 100.0
    for shift in (0.0, 0.3, 1.0):
        res = GlobalTuning().fit_predict(p + shift)
        np.testing.assert_allclose(interval_errors(p + shift, res.intended),
                                   [-11, 20, -12, 5], atol=1e-9)


def test_note_points():
    np.testing.assert_allclose(note_points(np.array([0, 20, 35, 50, -60])), [1, 1, 0.5, 0, 0])


def test_block_tuner_is_independent_of_block_size():
    sr = 44100
    t = np.arange(sr) / sr
    y = sum(np.sin(2 * np.pi * h * 220.0 * t) / h for h in range(1, 10))
    res = {}
    for block in (256, 512):
        tuner = BlockTuner(TunerParams(block=block, median_of=1))
        r = None
        for i in range(0, 32768, block):
            r = tuner.process(y[i:i + block])
        res[block] = r.f0
    assert res[256] == pytest.approx(res[512], abs=1e-9)   # same last 2048 samples
    assert res[256] == pytest.approx(220.0, rel=1e-3)


def test_synth_ground_truth_consistent():
    _, gt = synthesize(0, SynthConfig(offset_cents=30.0, intonation_sd=0.0, jitter_cents=0.0),
                       audio=False)
    np.testing.assert_allclose(100 * (gt.sung - gt.target), 30.0)


def test_vocadito_loader(tmp_path):
    import soundfile as sf
    from notedetector.datasets import load_vocadito

    for d in ("Audio", "Annotations/F0", "Annotations/Notes"):
        (tmp_path / d).mkdir(parents=True)
    for n in (2, 10):                                   # numeric, not alphabetical order
        sf.write(tmp_path / "Audio" / f"vocadito_{n}.wav", np.zeros(4410, np.float32), 44100)
        (tmp_path / "Annotations/F0" / f"vocadito_{n}_f0.csv").write_text("0.0,0.0\n0.0058,220.0\n")
        (tmp_path / "Annotations/Notes" / f"vocadito_{n}_notesA1.csv").write_text(
            "0.5,261.6,0.25\n0.1,220.0,0.2\n")             # unsorted on purpose
    (tmp_path / "vocadito_metadata.csv").write_text(
        "track_id,singer_id,average_pitch,language\n2,S1,57,English\n10,S2,60,French\n")
    tracks = load_vocadito(tmp_path)
    assert [t.track_id for t in tracks] == [2, 10]
    a1 = tracks[0].notes["A1"]
    np.testing.assert_allclose(a1.onset, [0.1, 0.5])
    np.testing.assert_allclose(a1.offset, [0.3, 0.75])
    assert "A2" not in tracks[0].notes and tracks[1].meta["language"] == "French"

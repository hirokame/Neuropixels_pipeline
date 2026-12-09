#!/usr/bin/env python3
"""Tests of split_stim_line / load_stim_line (data_loader.py) on synthetic edges of the NIDQ stim line.

Plain asserts, no test framework:  python test_split_stim_line.py
The edge sets mirror what the raw digital word showed on 2026-12-08 (CWCCW_NP2_DA/decode_nidq_lines.py):
mouse 1818 (markers + task-flag epochs + 10 Hz tagging trains), 5972 09-09 (three 600 s epochs, no
trains), and the 9153 / 9302 tagging protocol (single pulses every 2 s, then 10 Hz trains).
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_loader import load_stim_line, split_stim_line, stim_line_intervals  # noqa: E402

KEYS = ("epoch_on", "epoch_off", "pulse_on", "pulse_off", "train_id", "train_ipi_s", "marker_on", "marker_off")


def trains(t0, n_trains=20, n_pulses=10, rate_hz=10.0, every_s=6.0, width_s=0.0019):
    on = np.concatenate([t0 + k * every_s + np.arange(n_pulses) / rate_hz for k in range(n_trains)])
    return on, on + width_s


def same(a, b):
    assert set(a) == set(b) == set(KEYS), (sorted(a), sorted(b))
    for k in KEYS:
        assert np.array_equal(a[k], b[k], equal_nan=True), k


def mouse_1818():
    """Two ~50 ms markers, 14 irregular epochs of 30-250 s, then 20 trains of 10 x 1.9 ms at 10 Hz."""
    rng = np.random.default_rng(1818)
    dur = rng.uniform(30, 250, 14); gap = rng.uniform(20, 90, 14)
    e_on = 10.0 + np.cumsum(gap) + np.r_[0, np.cumsum(dur)[:-1]]; e_off = e_on + dur
    m_on = np.array([2.0, e_off[-1] + 30.0]); m_off = m_on + np.array([0.050, 0.051])
    p_on, p_off = trains(e_off[-1] + 66.0)
    return (m_on, m_off), (e_on, e_off), (p_on, p_off)


def test_a_1818():
    (m_on, m_off), (e_on, e_off), (p_on, p_off) = mouse_1818()
    S = split_stim_line(np.r_[m_on, e_on, p_on], np.r_[m_off, e_off, p_off])
    assert set(S) == set(KEYS)
    assert np.allclose(S["epoch_on"], e_on) and np.allclose(S["epoch_off"], e_off) and S["epoch_on"].size == 14
    assert np.allclose(S["marker_on"], m_on) and np.allclose(S["marker_off"], m_off)
    assert np.allclose(S["pulse_on"], p_on) and np.allclose(S["pulse_off"], p_off) and S["pulse_on"].size == 200
    assert np.array_equal(S["train_id"], np.repeat(np.arange(20), 10))
    assert S["train_ipi_s"].shape == (20,) and np.allclose(S["train_ipi_s"], 0.1)
    assert S["pulse_on"].min() > S["epoch_off"].max()          # the tagging comes after the last epoch
    # the literal two-class reading of the reference decoder gives the same answer here
    same(S, split_stim_line(np.r_[m_on, e_on, p_on], np.r_[m_off, e_off, p_off], slow_gap_s=None))


def test_b_5972_0909():
    e_on = np.array([609.9, 1809.6, 3009.3]); e_off = np.array([1209.7, 2409.4, 3482.8])
    S = split_stim_line(e_on, e_off)
    assert np.array_equal(S["epoch_on"], e_on) and np.array_equal(S["epoch_off"], e_off)
    assert S["pulse_on"].size == S["pulse_off"].size == S["train_id"].size == S["train_ipi_s"].size == 0
    assert S["marker_on"].size == S["marker_off"].size == 0
    # with the session markers of the real file (50 ms at the start and at the end)
    S = split_stim_line(np.r_[3.0, e_on, 3490.0], np.r_[3.05, e_off, 3490.05])
    assert np.array_equal(S["epoch_on"], e_on) and np.allclose(S["marker_on"], [3.0, 3490.0]) and S["pulse_on"].size == 0


def test_c_trains_only():
    p_on, p_off = trains(100.0, n_trains=7)
    S = split_stim_line(p_on, p_off)
    assert np.array_equal(S["pulse_on"], p_on) and np.array_equal(S["pulse_off"], p_off)
    assert np.array_equal(S["train_id"], np.repeat(np.arange(7), 10))
    assert S["epoch_on"].size == 0 and S["marker_on"].size == 0
    # fewer than train_min pulses is not a train; neither is an irregular (lick-like) burst
    S = split_stim_line(p_on[:4], p_off[:4])
    assert S["pulse_on"].size == 0 and S["marker_on"].size == 4
    rng = np.random.default_rng(0); lick = 50.0 + np.cumsum(rng.uniform(0.08, 0.6, 30))
    S = split_stim_line(lick, lick + 0.02)
    assert S["pulse_on"].size == 0 and S["marker_on"].size == 30


def test_d_empty():
    for S in (split_stim_line([], []), split_stim_line(np.zeros(0), None), split_stim_line(np.zeros(0), np.zeros(0), t_end=10.0)):
        assert set(S) == set(KEYS)
        assert all(S[k].size == 0 for k in KEYS)
        assert S["train_id"].dtype.kind == "i" and S["epoch_on"].dtype == float
    on, off = stim_line_intervals(split_stim_line([], []))
    assert on.size == 0 and off.size == 0


def test_e_open_epoch():
    """The line is still high when the recording ends: a rising edge without a falling edge."""
    on = np.array([5.0, 100.0, 900.0]); off = np.array([5.05, 400.0])
    S = split_stim_line(on, off)
    assert np.array_equal(S["epoch_on"], [100.0, 900.0])
    assert S["epoch_off"][0] == 400.0 and np.isnan(S["epoch_off"][1])
    assert np.array_equal(S["marker_on"], [5.0])
    S = split_stim_line(on, off, t_end=1000.0)
    assert np.array_equal(S["epoch_off"], [400.0, 1000.0])
    # the line starts high: a falling edge before the first rising edge belongs to no event
    S = split_stim_line(on, np.r_[1.0, off])
    assert np.array_equal(S["epoch_on"], [100.0, 900.0]) and np.array_equal(S["marker_off"], [5.05])
    # exclusion intervals: the open epoch excludes the rest of the recording
    a, b = stim_line_intervals(S)
    assert np.array_equal(a, on) and b[0] == 5.05 and b[1] == 400.0 and np.isinf(b[2])
    # no off file at all: nominal 1 ms pulses, nothing can be called an epoch
    S = split_stim_line(on, None)
    assert S["epoch_on"].size == 0 and np.allclose(S["marker_off"] - S["marker_on"], 0.001)
    # a falling edge missing in the middle: that edge is unclassifiable, the events around it are not shifted
    S = split_stim_line(np.array([10.0, 20.0, 30.0]), np.array([10.05, 30.05]))
    assert np.array_equal(S["marker_on"], [10.0, 20.0, 30.0]) and np.isnan(S["marker_off"][1]) and S["epoch_on"].size == 0


def test_f_unsorted():
    (m_on, m_off), (e_on, e_off), (p_on, p_off) = mouse_1818()
    on, off = np.r_[m_on, e_on, p_on], np.r_[m_off, e_off, p_off]
    rng = np.random.default_rng(3)
    same(split_stim_line(on, off), split_stim_line(rng.permutation(on), rng.permutation(off)))
    same(split_stim_line(on, off), split_stim_line(list(on[::-1]), list(off[::-1])))


def tagging_9153():
    """Marker, 120 single ~1 ms pulses every 2 s, then 20 trains of 10 at 10 Hz, marker."""
    s_on = 60.0 + 2.0 * np.arange(120); s_off = s_on + 0.001
    p_on, p_off = trains(s_on[-1] + 8.0, width_s=0.001)
    m_on = np.array([57.3, p_on[-1] + 5.0]); m_off = m_on + 0.05
    return (m_on, m_off), (s_on, s_off), (p_on, p_off)


def test_g_single_pulses_every_2s():
    """The tagging pulses of 9153 / 9302 are isolated pulses every 2 s: light, not markers."""
    (m_on, m_off), (s_on, s_off), (p_on, p_off) = tagging_9153()
    on, off = np.r_[m_on, s_on, p_on], np.r_[m_off, s_off, p_off]
    S = split_stim_line(on, off)
    assert np.allclose(S["pulse_on"], np.r_[s_on, p_on]) and S["pulse_on"].size == 320
    assert np.allclose(S["marker_on"], m_on)
    assert np.array_equal(S["train_id"], np.r_[np.zeros(120, int), np.repeat(np.arange(1, 21), 10)])
    assert np.isclose(S["train_ipi_s"][0], 2.0) and np.allclose(S["train_ipi_s"][1:], 0.1)
    # the extract_si2.py arithmetic holds on pulse_on: 120 single pulses, then the first pulse of each train
    assert np.allclose(S["pulse_on"][:120], s_on) and np.allclose(S["pulse_on"][np.arange(120, 320, 10)], p_on[::10])
    # the isolated-pulse rule of 06_tagged_units.py / Shank_msn_tan_tagged.py picks the same 120 pulses from
    # pulse_on + marker_on as it did from the mixed file
    a, b = stim_line_intervals(S, kinds=("pulse", "marker")); w = b - a
    gb, ga = np.r_[np.inf, np.diff(a)], np.r_[np.diff(a), np.inf]
    assert np.allclose(a[(w < 0.002) & (gb > 1.5) & (ga > 1.5)], s_on)
    # without the slow pass the single pulses fall under marker_*
    S0 = split_stim_line(on, off, slow_gap_s=None)
    assert np.allclose(S0["pulse_on"], p_on) and S0["marker_on"].size == 122
    # a marker 0.4 s before a train does not cost the train
    S = split_stim_line(np.r_[p_on[0] - 0.4, p_on], np.r_[p_on[0] - 0.35, p_off])
    assert np.allclose(S["pulse_on"], p_on) and np.allclose(S["marker_on"], [p_on[0] - 0.4])
    # a marker 2.6 s before the single pulses does not join them (interval), nor one exactly 2 s before (width)
    for lead in (2.6, 2.0):
        S = split_stim_line(np.r_[s_on[0] - lead, s_on], np.r_[s_on[0] - lead + 0.05, s_off])
        assert np.allclose(S["pulse_on"], s_on) and S["marker_on"].size == 1
    # a marker 0.1 s before a train (on the train's own period) is cut off by its width
    S = split_stim_line(np.r_[p_on[0] - 0.1, p_on], np.r_[p_on[0] - 0.05, p_off])
    assert np.allclose(S["pulse_on"], p_on) and S["marker_on"].size == 1
    # everything on one line: 1818-like epochs before the 9153-like tagging
    e_on = np.array([300.0, 700.0]) + 2000.0; e_off = e_on + np.array([120.0, 45.0])
    S = split_stim_line(np.r_[on, e_on], np.r_[off, e_off])
    assert S["pulse_on"].size == 320 and np.array_equal(S["epoch_on"], e_on) and S["marker_on"].size == 2


def test_h_loader_old_and_new_folder():
    """A mixed (old) folder and a separated (new) folder give the same dict."""
    (m_on, m_off), (e_on, e_off), (p_on, p_off) = mouse_1818()
    t_end = p_on[-1] + 200.0
    on, off = np.r_[m_on, e_on, p_on, p_on[-1] + 50.0], np.r_[m_off, e_off, p_off]      # plus an epoch still open at the end
    want = split_stim_line(on, off)
    assert np.isnan(want["epoch_off"][-1]) and want["epoch_on"].size == 15
    with tempfile.TemporaryDirectory() as tmp:
        old, new, none = Path(tmp) / "old", Path(tmp) / "new", Path(tmp) / "none"
        for d in (old, new, none):
            d.mkdir()
        np.save(old / "stimulation_seconds.npy", on); np.save(old / "stimulation_off_seconds.npy", off)
        same(load_stim_line(old), want)
        same(load_stim_line(str(old), t_end=t_end), split_stim_line(on, off, t_end=t_end))
        # what the digital stage writes: the off file of an open epoch is one entry short
        np.save(new / "stimulation_seconds.npy", want["pulse_on"]); np.save(new / "stimulation_off_seconds.npy", want["pulse_off"])
        np.save(new / "taskflag_seconds.npy", want["epoch_on"]); np.save(new / "taskflag_off_seconds.npy", want["epoch_off"][np.isfinite(want["epoch_off"])])
        np.save(new / "stimmarker_seconds.npy", want["marker_on"]); np.save(new / "stimmarker_off_seconds.npy", want["marker_off"])
        np.save(new / "stimline_all_seconds.npy", on); np.save(new / "stimline_all_off_seconds.npy", off)
        same(load_stim_line(new), want)
        same(load_stim_line(new, t_end=t_end), split_stim_line(on, off, t_end=t_end))
        S = load_stim_line(none)
        assert set(S) == set(KEYS) and all(S[k].size == 0 for k in KEYS)
        # an old folder without the off file: nominal 1 ms, as the old readers assumed
        (old / "stimulation_off_seconds.npy").unlink()
        S = load_stim_line(old)
        assert S["epoch_on"].size == 0 and S["pulse_on"].size == 200


def test_i_sample_convention():
    """The digital stage's own edges: on = first high sample, off = last high sample (one sample short)."""
    fs = 10593.2
    (m_on, m_off), (e_on, e_off), (p_on, p_off) = mouse_1818()
    on_s = np.rint(np.r_[m_on, e_on, p_on] * fs).astype(np.int64); off_s = np.rint(np.r_[m_off, e_off, p_off] * fs).astype(np.int64) - 1
    S = split_stim_line(on_s / fs, off_s / fs)
    assert S["pulse_on"].size == 200 and S["epoch_on"].size == 14 and S["marker_on"].size == 2
    back = np.rint(np.r_[S["marker_on"], S["epoch_on"], S["pulse_on"]] * fs).astype(np.int64)
    assert np.array_equal(np.sort(back), np.sort(on_s))                          # seconds -> samples is exact
    # a one-sample pulse (off == on in this convention) is still paired with its own falling edge
    S = split_stim_line(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
    assert np.array_equal(S["marker_off"], [1.0, 2.0])


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} tests passed")

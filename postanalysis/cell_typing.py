"""
Striatal cell-type classification from waveform + firing pattern (no tagging).

Scheme follows Peters et al. 2021 (Nature) / the BombCell striatum classifier:

    trough-to-peak < 0.20 ms                      -> 'Axon'  (non-somatic / fibre-like; excluded from cell-type analyses)
    wide  (>= 0.40 ms) and post-spike suppression <= 40 ms -> 'MSN'
    wide  (>= 0.40 ms) and post-spike suppression  > 40 ms -> 'TAN'
    narrow (0.20-0.40 ms) and prop. long ISI < 0.10        -> 'FSI'
    narrow (0.20-0.40 ms) and prop. long ISI >= 0.10       -> 'UIN' (unidentified interneuron)

prop. long ISI  = fraction of session time spent in inter-spike intervals > 2 s.
post-spike suppression = time for the autocorrelogram to recover to its 600-900 ms mean.

Waveform alone is NOT sufficient: it labelled most units 'FSI' in sessions that are full of
very narrow, axon-like spikes (dorsal-most recordings, probably corpus callosum).

Only numpy / pandas are required so this module can be imported from the preprocessing
pipeline as well as from analysis scripts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CLASSIFIER_VERSION = 2
CELL_TYPES = ("MSN", "FSI", "TAN", "UIN", "Axon")
CELL_TYPE_COLORS = {"MSN": "#1f77b4", "FSI": "#d62728", "TAN": "#2ca02c", "UIN": "#9467bd",
                    "Axon": "#7f7f7f", "Other": "#bcbd22"}

AXON_MAX_MS = 0.20
WIDE_MIN_MS = 0.40
LONG_ISI_S = 2.0
PROP_LONG_ISI_FSI = 0.10
PSS_TAN_MS = 40.0


def autocorrelogram(t: np.ndarray, bin_ms: float = 5.0, window_ms: float = 1000.0,
                    max_ref_spikes: int = 20000, rng: np.random.Generator | None = None):
    """One-sided ACG in Hz. Returns (lags_ms (bin centres), rate_hz)."""
    t = np.sort(np.asarray(t, dtype=np.float64))
    edges = np.arange(0.0, window_ms + bin_ms, bin_ms) / 1000.0
    centres = (edges[:-1] + edges[1:]) / 2 * 1000.0
    if len(t) < 50:
        return centres, np.full(len(centres), np.nan)
    ref = t[t < t[-1] - edges[-1]]
    if len(ref) > max_ref_spikes:
        rng = rng or np.random.default_rng(0)
        ref = np.sort(rng.choice(ref, max_ref_spikes, replace=False))
    if len(ref) == 0:
        return centres, np.full(len(centres), np.nan)
    # counts of spikes in (ref + edge_k, ref + edge_k+1]
    idx = np.searchsorted(t, ref[:, None] + edges[None, :], side="right")
    counts = np.diff(idx, axis=1).sum(axis=0).astype(float)
    return centres, counts / (len(ref) * bin_ms / 1000.0)


def post_spike_suppression_ms(lags_ms: np.ndarray, acg_hz: np.ndarray) -> float:
    if not np.any(np.isfinite(acg_hz)):
        return np.nan
    base = np.nanmean(acg_hz[(lags_ms >= 600) & (lags_ms <= 900)])
    if not np.isfinite(base) or base <= 0:
        return np.nan
    k = np.ones(3) / 3.0
    sm = np.convolve(acg_hz, k, mode="same")
    above = np.where(sm >= base)[0]
    return float(lags_ms[above[0]]) if len(above) else float(lags_ms[-1])


def firing_features(t: np.ndarray, duration_s: float) -> dict:
    t = np.sort(np.asarray(t, dtype=np.float64))
    n = len(t)
    out = dict(n_spikes=n, firing_rate=n / duration_s if duration_s > 0 else np.nan,
               prop_long_isi=np.nan, cv2=np.nan, burst_index=np.nan, post_spike_suppression_ms=np.nan)
    if n < 3:
        out["prop_long_isi"] = 1.0
        return out
    isi = np.diff(t)
    out["prop_long_isi"] = float(isi[isi > LONG_ISI_S].sum() / duration_s)
    out["cv2"] = float(np.mean(2 * np.abs(np.diff(isi)) / (isi[1:] + isi[:-1] + 1e-12)))
    out["burst_index"] = float(np.mean(isi < 0.010))          # fraction of ISIs < 10 ms
    lags, acg = autocorrelogram(t)
    out["post_spike_suppression_ms"] = post_spike_suppression_ms(lags, acg)
    return out


def classify_one(ptv_ms: float, prop_long_isi: float, pss_ms: float) -> str:
    if not np.isfinite(ptv_ms):
        return "Other"
    if ptv_ms < AXON_MAX_MS:
        return "Axon"
    if ptv_ms >= WIDE_MIN_MS:
        return "TAN" if (np.isfinite(pss_ms) and pss_ms > PSS_TAN_MS) else "MSN"
    return "FSI" if (np.isfinite(prop_long_isi) and prop_long_isi < PROP_LONG_ISI_FSI) else "UIN"


def classify_units(template_metrics: pd.DataFrame, spike_times_s: np.ndarray, spike_clusters: np.ndarray,
                   unit_ids=None, duration_s: float | None = None) -> pd.DataFrame:
    """
    template_metrics needs columns unit_id, peak_to_valley (s) and optionally half_width (s), x, y.
    Returns one row per unit with features and 'cell_type'.
    """
    tm = template_metrics.copy()
    if "unit_id" not in tm.columns:
        tm = tm.rename(columns={tm.columns[0]: "unit_id"})
    tm["unit_id"] = tm["unit_id"].astype(int)
    tm = tm.set_index("unit_id")
    spike_times_s = np.asarray(spike_times_s).ravel()
    spike_clusters = np.asarray(spike_clusters).ravel()
    if duration_s is None:
        duration_s = float(spike_times_s.max() - spike_times_s.min()) if len(spike_times_s) else np.nan
    if unit_ids is None:
        unit_ids = np.unique(spike_clusters)
    order = np.argsort(spike_clusters, kind="stable")
    sc, st = spike_clusters[order], spike_times_s[order]
    lo = np.searchsorted(sc, unit_ids, side="left")
    hi = np.searchsorted(sc, unit_ids, side="right")
    rows = []
    for uid, a, b in zip(unit_ids, lo, hi):
        uid = int(uid)
        f = firing_features(st[a:b], duration_s)
        ptv = float(tm.at[uid, "peak_to_valley"]) * 1000.0 if uid in tm.index else np.nan
        hw = float(tm.at[uid, "half_width"]) * 1000.0 if (uid in tm.index and "half_width" in tm.columns) else np.nan
        row = dict(unit_id=uid, peak_to_valley=ptv / 1000.0, half_width=hw / 1000.0,
                   trough_to_peak_ms=ptv, half_width_ms=hw, **f)
        for c in ("x", "y"):
            if c in tm.columns and uid in tm.index:
                row[c] = float(tm.at[uid, c])
        row["cell_type"] = classify_one(ptv, f["prop_long_isi"], f["post_spike_suppression_ms"])
        rows.append(row)
    df = pd.DataFrame(rows)
    df["classifier_version"] = CLASSIFIER_VERSION
    return df

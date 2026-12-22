"""Align the continuation cache to the historical model's price and volume basis."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.dual_ppo.evaluation.walk_forward_selector_trial import PanelData, SOURCE, mining

BRIDGE_CUTOFF = "2025-12-31"
MIN_SESSIONS = 20
RATIO_TOLERANCE = .002
PRICE_FIELDS = ("open", "high", "low", "close")


def _calendar(folder):
    return np.load(folder / "dates.npy", allow_pickle=False).astype("datetime64[D]")


def _ids(folder):
    return json.loads((folder / "codes.json").read_bytes())


@lru_cache(maxsize=2)
def calibration(historical, recent, cutoff=BRIDGE_CUTOFF):
    old_ids, new_ids = {key: i for i, key in enumerate(_ids(historical))}, _ids(recent)
    old_days, new_days = _calendar(historical), _calendar(recent)
    shared = np.intersect1d(old_days, new_days)
    shared = shared[shared <= np.datetime64(cutoff)][-126:]
    if len(shared) < MIN_SESSIONS:
        raise ValueError("Insufficient overlap before the model's training cutoff")
    old = np.load(historical / "close.npy", mmap_mode="r")[old_days.searchsorted(shared)]
    new = np.load(recent / "close.npy", mmap_mode="r")[new_days.searchsorted(shared)]
    scale = np.ones(len(new_ids), dtype=np.float64)
    accepted, unstable, sparse, new_names = [], [], [], []
    for index, key in enumerate(new_ids):
        if key not in old_ids:
            new_names.append(key)
            continue
        left, right = old[:, old_ids[key]], new[:, index]
        available = np.isfinite(left) & np.isfinite(right) & (left > 0.) & (right > 0.)
        if available.sum() < MIN_SESSIONS:
            sparse.append(key)
            continue
        ratio = left[available].astype(float) / right[available]
        center = np.median(ratio)
        if np.quantile(np.abs(ratio / center - 1.), .95) > RATIO_TOLERANCE:
            unstable.append(key)
            continue
        scale[index] = center
        accepted.append(key)
    return scale, dict(cutoff=cutoff, overlap_start=str(shared[0]), overlap_end=str(shared[-1]), overlap_sessions=len(shared),
                       aligned=len(accepted), sparse=sparse, inconsistent=unstable, outside_training_universe=new_names,
                       multiplier_p10_p50_p90=np.quantile(scale[np.isin(new_ids, accepted)], [.1, .5, .9]))


def align(panel, recent, name):
    scale, audit = calibration(SOURCE / name, recent)
    fields = dict(panel._arrays)
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid stock-specific price scaling")
    for field in PRICE_FIELDS:
        fields[field] = (fields[field] * scale).astype("float32")
    fields["volume"] = (fields["volume"] / scale).astype("float32")
    other = recent.parent / ("csi500" if name == "csi300" else "csi300")
    if _ids(recent) != _ids(other) or not np.array_equal(_calendar(recent), _calendar(other)):
        raise ValueError("The index universes need matching columns to reconstruct ranked volume")
    eligible = np.load(recent / "membership.npy", mmap_mode="r") | np.load(other / "membership.npy", mmap_mode="r")
    fields["pct_volume"] = pd.DataFrame(np.where(eligible, fields["volume"], np.nan)).rank(axis=1, pct=True).to_numpy(dtype="float32")
    return PanelData(fields, panel.dates, panel.stock_ids), audit


def verify(recent, output, name):
    historic = SOURCE / name
    panel = PanelData.from_memmap(recent)
    fixed, audit = align(panel, recent, name)
    old_ids = {key: i for i, key in enumerate(_ids(historic))}
    common = [(i, old_ids[key]) for i, key in enumerate(panel.stock_ids) if key in old_ids]
    left, right = map(np.asarray, zip(*common, strict=True))
    old_days, new_days = _calendar(historic), _calendar(recent)
    compared = np.intersect1d(old_days, new_days)
    compared = compared[(compared >= np.datetime64("2025-01-01")) & (compared <= np.datetime64(BRIDGE_CUTOFF))]
    old_indices = np.ix_(old_days.searchsorted(compared), right)
    new_indices = np.ix_(new_days.searchsorted(compared), left)
    member = np.load(historic / "membership.npy", mmap_mode="r")[old_indices] & np.load(recent / "membership.npy", mmap_mode="r")[new_indices]
    measures = {}
    for field in ("close", "open", "volume", "pct_volume", "daily_return", "amount"):
        source = np.load(historic / f"{field}.npy", mmap_mode="r")[old_indices]
        original = panel._arrays[field][new_indices]
        aligned = fixed._arrays[field][new_indices]
        scores = []
        for value in (original, aligned):
            common_data = member & np.isfinite(source) & np.isfinite(value)
            x = pd.DataFrame(np.where(common_data, source, np.nan)).rank(axis=1)
            y = pd.DataFrame(np.where(common_data, value, np.nan)).rank(axis=1)
            scores.append(float(x.T.corrwith(y.T).median()))
        measures[field] = {"original_rank": scores[0], "bridge_rank": scores[1]}
    mining.save_json(output / f"{name}-source-basis.json", {**audit, "cross_section_rank": measures})
    print(name, audit["aligned"], measures, flush=True)

"""
Parallel-Line Batch Scheduling & Lot-Sizing Matheuristic
(ALNS + Exact Gurobi WLS LP + Validator + Gantt Chart + Parallel Batch Runner)
==============================================================================
"""

from __future__ import annotations

import argparse
import atexit
import copy
import csv
import math
import os
import random
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.io as sio

# Gurobi Python API (requires `pip install gurobipy` and a valid WLS license)
import gurobipy as gp
from gurobipy import GRB


# =============================================================================
# USER CONFIGURATION
# =============================================================================

# --- Batch Execution Settings ---
INSTANCES_TXT: str = "instances_list_No_dep.txt"          # .txt file listing all 50 .mat instance names
DATA_DIR: str = "."                           # Folder containing the .mat files (if bare names in .txt)
OUTPUT_DIR: str = "results_Sens_nodep"        # Output folder for all Gantt charts and CSV summary
CSV_FILENAME: str = "results_summary.csv"     # CSV file written inside OUTPUT_DIR
MAX_WORKERS: int = 4                          # Number of instances solved in parallel
TIME_LIMIT_SEC: float = 60.0                 # ALNS time budget per instance (seconds)

# --- Problem Model Settings ---
SHIFT_LENGTH: float = 1440.0                  # Shift duration in minutes (0 to 1440)
LOST_SALES: bool = True                       # True = unmet demand is lost; False = backordered
STRICT_BOUNDARY_CARRYOVER: bool = False
# If True : Carry-over requires prev shift's last batch to end at 1440 and next to start at 0.
# If False: Continuing the last SKU from shift t-1 into slot 0 of shift t gets
#           0 changeover time/cost and 0 min batch time within its valid [a, b] window.

# --- Gurobi WLS License Credentials ---
# Option A: Leave blank to automatically use your local WLS `gurobi.lic` file OR
#           environment variables (GRB_WLSACCESSID, GRB_WLSSECRET, GRB_LICENSEID).
# Option B: Paste your Gurobi WLS credentials directly below.
GUROBI_WLS_ACCESS_ID: str = "f48dd988-332b-48da-aa39-430e57afdd0c"
GUROBI_WLS_SECRET: str = "6f54c935-4651-4e10-9032-87b05c2dffdf"
GUROBI_WLS_LICENSE_ID: int = 2649393

# --- Algorithmic Tuning ---
N_MULTISTART: int = 5                         # Multi-start Stage 1 baselines (1 deterministic + randomized)
REHEAT_STAGNATION: int = 180                  # Reheat SA temperature after N unimproved feasible iterations
RANDOM_SEED: int = 42                         # Reproducible random seed per instance

# --- Output Flags ---
SAVE_SOLUTION_MAT: bool = False               # Set True to also export solution_<name>.mat files
PRINT_ALL_SHIFTS: bool = True                 # Used in --single mode console summary
SHOW_GANTT_WINDOW: bool = False               # Used only in --single mode (parallel mode always saves PNG)


# =============================================================================
# 1. GUROBI WLS ENVIRONMENT FACTORY
# =============================================================================

def create_gurobi_wls_env(
    wls_access_id: str = GUROBI_WLS_ACCESS_ID,
    wls_secret: str = GUROBI_WLS_SECRET,
    license_id: int = GUROBI_WLS_LICENSE_ID,
    quiet: bool = False,
) -> gp.Env:
    """
    Creates ONE reusable Gurobi WLS environment per process.

    Why reuse a single Env?
    During ALNS, the exact LP subproblem is solved hundreds to thousands of times.
    Opening a new `gp.Env()` per solve triggers repeated cloud WLS handshakes,
    which adds latency and can hit concurrent session limits. Creating one Env per
    worker process (4 total for 4 parallel workers) keeps every LP solve fast.
    """
    access_id = wls_access_id or os.environ.get("GRB_WLSACCESSID", "")
    secret = wls_secret or os.environ.get("GRB_WLSSECRET", "")
    env_lic_str = os.environ.get("GRB_LICENSEID", "0") or "0"
    lic_id = int(license_id) if license_id else int(env_lic_str)

    # Create an empty Env first so OutputFlag=0 takes effect before startup banners print
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)   # Suppress per-LP Gurobi logs inside ALNS loop
    env.setParam("Threads", 1)      # Single thread per worker prevents CPU oversubscription

    if access_id and secret and lic_id > 0:
        env.setParam("WLSACCESSID", access_id)
        env.setParam("WLSSECRET", secret)
        env.setParam("LICENSEID", lic_id)
        auth_mode = f"WLS credentials (LicenseID={lic_id})"
    else:
        auth_mode = "default gurobi.lic / WLS license file"

    env.start()
    if not quiet:
        print(f"[Gurobi] Initialized reusable environment via {auth_mode}.")
    return env


# =============================================================================
# 2. DATA STRUCTURES & FLEXIBLE .MAT LOADER
# =============================================================================

@dataclass
class ProblemData:
    """Normalized container holding all problem dimensions and broadcast arrays."""
    I: int                                              # Number of SKUs
    S: int                                              # Number of shifts
    P: int                                              # Number of parallel lines
    shift_len: float                                    # Shift duration (e.g., 1440.0 mins)
    win_intervals: List[List[List[Tuple[float, float]]]]  # [sku][line][shift] -> sorted [(a, b), ...]
    alp: np.ndarray                                     # (I, P, S) min batch production time (mins)
    bet: np.ndarray                                     # (I, P, S) max batch production time (mins)
    C: np.ndarray                                       # (I, I, P, S) changeover cost ($)
    tau: np.ndarray                                     # (I, I, P, S) changeover time (mins)
    Ci: np.ndarray                                      # (I, S) unit inventory holding cost
    Cp: np.ndarray                                      # (I, P, S) unit production cost
    Cu: np.ndarray                                      # (I, S) unit unmet demand penalty
    d: np.ndarray                                       # (I, S) customer demand (units)
    Pr: np.ndarray                                      # (I, P, S) production rate (units/min)
    init_inv: np.ndarray                                # (I,) initial inventory at t=0
    init_sku: List[Optional[int]]                       # length P: initial 0-based SKU on each line
    lost_sales: bool = True
    strict_boundary_carryover: bool = False


def _load_raw_mat(path: str) -> Dict[str, object]:
    """Loads a MATLAB .mat file and flattens top-level structs into a plain dict."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"MAT file not found: {os.path.abspath(path)}")
    raw = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    flat: Dict[str, object] = {}
    for k, v in raw.items():
        if k.startswith("__"):
            continue
        if hasattr(v, "_fieldnames"):
            for fn in v._fieldnames:
                flat[fn] = getattr(v, fn)
        else:
            flat[k] = v
    return flat


def inspect_mat(path: str) -> None:
    """Prints variable names, shapes, dtypes, and min/max previews of a .mat file."""
    raw = _load_raw_mat(path)
    print(f"\nVariables in {path}:")
    print("-" * 74)
    for k, v in raw.items():
        arr = np.asarray(v)
        preview = ""
        if arr.size <= 6:
            preview = f"  values={arr.tolist()}"
        else:
            try:
                num = arr.astype(float)
                preview = f"  min={np.nanmin(num):.4g}, max={np.nanmax(num):.4g}"
            except (TypeError, ValueError):
                pass
        print(f"  {k:<18s} shape={str(arr.shape):<16s} dtype={str(arr.dtype):<10s}{preview}")
    print("-" * 74)


def _get_req(raw: Dict[str, object], name: str) -> np.ndarray:
    """Retrieves a required variable from the loaded .mat dictionary as a float array."""
    if name not in raw:
        raise KeyError(f"Required variable '{name}' not found. Available: {list(raw.keys())}")
    return np.asarray(raw[name], dtype=float)


def _to_IPS(arr: np.ndarray, I: int, P: int, S: int, name: str) -> np.ndarray:
    """Broadcasts scalar, 1D, 2D, or 3D parameter arrays cleanly to shape (I, P, S)."""
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 0:
        return np.full((I, P, S), float(arr))
    if arr.ndim == 1:
        if arr.shape == (I,):
            return np.broadcast_to(arr[:, None, None], (I, P, S)).copy()
        if arr.shape == (P,):
            return np.broadcast_to(arr[None, :, None], (I, P, S)).copy()
        if arr.shape == (S,):
            return np.broadcast_to(arr[None, None, :], (I, P, S)).copy()
    if arr.ndim == 2:
        if arr.shape == (I, P):
            return np.broadcast_to(arr[:, :, None], (I, P, S)).copy()
        if arr.shape == (I, S):
            return np.broadcast_to(arr[:, None, :], (I, P, S)).copy()
        if arr.shape == (P, I):
            return np.broadcast_to(arr.T[:, :, None], (I, P, S)).copy()
        if arr.shape == (S, I):
            return np.broadcast_to(arr.T[:, None, :], (I, P, S)).copy()
        if arr.shape == (P, S):
            return np.broadcast_to(arr[None, :, :], (I, P, S)).copy()
        if arr.shape == (S, P):
            return np.broadcast_to(arr.T[None, :, :], (I, P, S)).copy()
    if arr.ndim == 3:
        perms = {
            (I, P, S): (0, 1, 2),
            (I, S, P): (0, 2, 1),
            (P, I, S): (1, 0, 2),
            (S, I, P): (1, 2, 0),
            (P, S, I): (2, 0, 1),
            (S, P, I): (2, 1, 0),
        }
        if arr.shape in perms:
            return np.transpose(arr, perms[arr.shape]).copy()
    raise ValueError(
        f"Unexpected shape {arr.shape} for '{name}'; could not broadcast to (I={I}, P={P}, S={S})."
    )


def _to_IS(
    arr: np.ndarray, I: int, S: int, name: str, sum_extra_dim: bool = False, verbose: bool = True
) -> np.ndarray:
    """Broadcasts scalar, 1D, 2D, or 3D SKU-by-shift arrays to shape (I, S)."""
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 0:
        return np.full((I, S), float(arr))
    if arr.shape == (I,):
        return np.repeat(arr[:, None], S, axis=1)
    if arr.shape == (S,) and S != I:
        return np.repeat(arr[None, :], I, axis=0)
    if arr.shape == (I, S):
        return arr.copy()
    if arr.shape == (S, I):
        return arr.T.copy()
    if arr.ndim == 3:
        dims = list(arr.shape)
        if I in dims and S in dims:
            ax_i = dims.index(I)
            rem = [ax for ax in range(3) if ax != ax_i]
            ax_s = next((ax for ax in rem if dims[ax] == S), None)
            if ax_s is not None:
                ax_k = next(ax for ax in range(3) if ax not in (ax_i, ax_s))
                trans = np.transpose(arr, (ax_i, ax_s, ax_k))
                if sum_extra_dim:
                    if verbose:
                        print(f"  [Info] Summed 3D '{name}' {arr.shape} over axis {ax_k} -> ({I}, {S})")
                    return np.sum(np.nan_to_num(trans, nan=0.0), axis=2)
                if verbose:
                    print(f"  [Info] Averaged 3D '{name}' {arr.shape} over axis {ax_k} -> ({I}, {S})")
                return np.nanmean(trans, axis=2)
    raise ValueError(f"Unexpected shape {arr.shape} for '{name}'; expected ({I},) or ({I}, {S}).")


def _to_IIPS(arr: np.ndarray, I: int, P: int, S: int, name: str) -> np.ndarray:
    """Broadcasts changeover matrices (0D, 2D, 3D, or 4D) cleanly to shape (I, I, P, S)."""
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 0:
        out = np.full((I, I, P, S), float(arr))
        for i in range(I):
            out[i, i, :, :] = 0.0
        return out
    if arr.ndim == 2 and arr.shape == (I, I):
        return np.broadcast_to(arr[:, :, None, None], (I, I, P, S)).copy()
    if arr.ndim == 3:
        if arr.shape == (I, I, P):
            return np.broadcast_to(arr[:, :, :, None], (I, I, P, S)).copy()
        if arr.shape == (I, I, S):
            return np.broadcast_to(arr[:, :, None, :], (I, I, P, S)).copy()
        if arr.shape == (P, I, I):
            return np.broadcast_to(np.transpose(arr, (1, 2, 0))[:, :, :, None], (I, I, P, S)).copy()
        if arr.shape == (S, I, I):
            return np.broadcast_to(np.transpose(arr, (1, 2, 0))[:, :, None, :], (I, I, P, S)).copy()
    if arr.ndim == 4:
        perms = {
            (I, I, P, S): (0, 1, 2, 3),
            (I, I, S, P): (0, 1, 3, 2),
            (P, S, I, I): (2, 3, 0, 1),
            (S, P, I, I): (2, 3, 1, 0),
            (P, I, I, S): (1, 2, 0, 3),
            (S, I, I, P): (1, 2, 3, 0),
        }
        if arr.shape in perms:
            return np.transpose(arr, perms[arr.shape]).copy()
    raise ValueError(
        f"Unexpected shape {arr.shape} for '{name}'; "
        f"expected ({I}, {I}), ({I}, {I}, {P}), ({I}, {I}, {S}), or ({I}, {I}, {P}, {S})."
    )


def _convert_interval(
    lo: float, hi: float, s: int, shift_len: float, is_global: bool
) -> Optional[Tuple[float, float]]:
    """Clips a raw time window [lo, hi] into shift-local coordinates [0, shift_len]."""
    if np.isnan(lo) or np.isnan(hi):
        return None
    if is_global:
        s_start = s * shift_len
        s_end = (s + 1) * shift_len
        lo_c = max(lo, s_start) - s_start
        hi_c = min(hi, s_end) - s_start
    else:
        lo_c = max(0.0, min(shift_len, lo))
        hi_c = max(0.0, min(shift_len, hi))
    if hi_c > lo_c + 1e-9:
        return (float(lo_c), float(hi_c))
    return None


def _parse_time_windows(
    a_raw: np.ndarray, b_raw: np.ndarray, I: int, P: int, S: int, shift_len: float
) -> Tuple[List[List[List[Tuple[float, float]]]], str]:
    """
    Parses 'a' and 'b' into win_intervals[sku][line][shift] = sorted [(lo, hi), ...].
    Supports 1D/2D, 3D line-specific (I, P, S), and 3D multi-window (I, K, S).
    Auto-detects shift-local (0..1440) vs global horizon (0..1440*S) timestamps.
    """
    a_raw = np.asarray(a_raw, dtype=float)
    b_raw = np.asarray(b_raw, dtype=float)
    if a_raw.shape != b_raw.shape:
        raise ValueError(f"Shape mismatch: 'a' has shape {a_raw.shape}, 'b' has shape {b_raw.shape}.")

    is_global = bool(np.nanmax(b_raw) > shift_len + 1e-6)
    ts_label = f"global 0..{S * shift_len:.0f}m" if is_global else f"shift-local 0..{shift_len:.0f}m"

    win_intervals: List[List[List[Tuple[float, float]]]] = [
        [[[] for _ in range(S)] for _ in range(P)] for _ in range(I)
    ]

    perms_ips = {
        (I, P, S): (0, 1, 2),
        (I, S, P): (0, 2, 1),
        (P, I, S): (1, 0, 2),
        (S, I, P): (1, 2, 0),
        (P, S, I): (2, 0, 1),
        (S, P, I): (2, 1, 0),
    }
    if a_raw.ndim == 3 and a_raw.shape in perms_ips:
        perm = perms_ips[a_raw.shape]
        a_ips = np.transpose(a_raw, perm)
        b_ips = np.transpose(b_raw, perm)
        for i in range(I):
            for l in range(P):
                for s in range(S):
                    iv = _convert_interval(a_ips[i, l, s], b_ips[i, l, s], s, shift_len, is_global)
                    if iv is not None:
                        win_intervals[i][l][s].append(iv)
        return win_intervals, f"3D line-specific {a_raw.shape} -> (I, P, S), {ts_label}"

    if a_raw.ndim == 3:
        dims = list(a_raw.shape)
        if I in dims and S in dims:
            ax_i = dims.index(I)
            rem = [ax for ax in range(3) if ax != ax_i]
            ax_s = next((ax for ax in rem if dims[ax] == S), None)
            if ax_s is not None:
                ax_k = next(ax for ax in range(3) if ax not in (ax_i, ax_s))
                K = dims[ax_k]
                a_iks = np.transpose(a_raw, (ax_i, ax_k, ax_s))
                b_iks = np.transpose(b_raw, (ax_i, ax_k, ax_s))
                for i in range(I):
                    for s in range(S):
                        ivs: List[Tuple[float, float]] = []
                        for k in range(K):
                            iv = _convert_interval(a_iks[i, k, s], b_iks[i, k, s], s, shift_len, is_global)
                            if iv is not None:
                                ivs.append(iv)
                        ivs.sort()
                        for l in range(P):
                            win_intervals[i][l][s] = list(ivs)
                return win_intervals, f"3D multi-window {a_raw.shape} (K={K} windows/shift), {ts_label}"
        raise ValueError(
            f"Unexpected 3D shape {a_raw.shape} for 'a'/'b'; cannot align with I={I}, P={P}, S={S}."
        )

    a_ips = _to_IPS(a_raw, I, P, S, "a")
    b_ips = _to_IPS(b_raw, I, P, S, "b")
    for i in range(I):
        for l in range(P):
            for s in range(S):
                iv = _convert_interval(a_ips[i, l, s], b_ips[i, l, s], s, shift_len, is_global)
                if iv is not None:
                    win_intervals[i][l][s].append(iv)
    return win_intervals, f"{a_raw.ndim}D {a_raw.shape} -> (I, P, S), {ts_label}"


def load_mat_data(
    path: str,
    shift_len: float = SHIFT_LENGTH,
    lost_sales: bool = LOST_SALES,
    strict_boundary_carryover: bool = STRICT_BOUNDARY_CARRYOVER,
    verbose: bool = True,
) -> ProblemData:
    """Loads and normalizes all arrays from a MATLAB .mat file into a ProblemData object."""
    if verbose:
        inspect_mat(path)

    raw = _load_raw_mat(path)

    I = int(np.asarray(_get_req(raw, "I")).item())
    S = int(np.asarray(_get_req(raw, "S")).item())
    P = int(np.asarray(_get_req(raw, "P")).item())

    a_raw = _get_req(raw, "a")
    b_raw = _get_req(raw, "b")
    win_intervals, win_mode = _parse_time_windows(a_raw, b_raw, I, P, S, shift_len)

    alp = np.nan_to_num(_to_IPS(_get_req(raw, "alp"), I, P, S, "alp"), nan=0.0)
    bet = np.nan_to_num(_to_IPS(_get_req(raw, "bet"), I, P, S, "bet"), nan=shift_len)
    bet = np.minimum(bet, shift_len)

    C = np.nan_to_num(_to_IIPS(_get_req(raw, "C"), I, P, S, "C"), nan=0.0)
    tau = np.nan_to_num(_to_IIPS(_get_req(raw, "tau"), I, P, S, "tau"), nan=0.0)
    for i in range(I):
        # Same-SKU transition always incurs zero changeover cost and time
        C[i, i, :, :] = 0.0
        tau[i, i, :, :] = 0.0

    Ci = np.nan_to_num(_to_IS(_get_req(raw, "Ci"), I, S, "Ci", verbose=verbose), nan=0.0)
    Cp = np.nan_to_num(_to_IPS(_get_req(raw, "Cp"), I, P, S, "Cp"), nan=0.0)
    Cu = np.nan_to_num(_to_IS(_get_req(raw, "Cu"), I, S, "Cu", verbose=verbose), nan=0.0)
    d = np.nan_to_num(_to_IS(_get_req(raw, "d"), I, S, "d", sum_extra_dim=True, verbose=verbose), nan=0.0)
    Pr = np.nan_to_num(_to_IPS(_get_req(raw, "Pr"), I, P, S, "Pr"), nan=0.0)

    # Optional initial inventory (defaults to 0)
    init_inv = np.zeros(I, dtype=float)
    for key in ("I0", "init_inv", "inv0"):
        if key in raw:
            arr = np.asarray(raw[key], dtype=float)
            init_inv = np.full(I, float(arr)) if arr.ndim == 0 else arr.reshape(I)
            break

    # Optional initial SKU setup on each line (auto-detects 1-based MATLAB vs 0-based indexing)
    init_sku: List[Optional[int]] = [None] * P
    for key in ("init_sku", "initial_sku", "sku0"):
        if key in raw:
            vals = np.asarray(raw[key], dtype=float).reshape(P)
            valid_vals = vals[~np.isnan(vals)]
            offset = 1 if (valid_vals.size > 0 and np.min(valid_vals) >= 1 and np.max(valid_vals) <= I) else 0
            init_sku = [
                None if (np.isnan(v) or int(v) - offset < 0 or int(v) - offset >= I) else int(v) - offset
                for v in vals
            ]
            break

    if verbose:
        print(
            f"Loaded '{os.path.basename(path)}': I={I} SKUs, S={S} shifts ({shift_len:.0f}m), "
            f"P={P} lines | Windows: {win_mode} | "
            f"{'Lost Sales' if lost_sales else 'Backorders'} | "
            f"Carry-over: {'Strict (1440->0)' if strict_boundary_carryover else 'Flexible'}"
        )

    return ProblemData(
        I=I, S=S, P=P, shift_len=shift_len,
        win_intervals=win_intervals,
        alp=alp, bet=bet,
        C=C, tau=tau,
        Ci=Ci, Cp=Cp, Cu=Cu,
        d=d, Pr=Pr,
        init_inv=init_inv,
        init_sku=init_sku,
        lost_sales=lost_sales,
        strict_boundary_carryover=strict_boundary_carryover,
    )


# =============================================================================
# 3. SCHEDULE REPRESENTATION, FEASIBILITY HELPERS & EXACT GUROBI WLS LP
# =============================================================================

# Discrete schedule representation:
# seq[l][t] = ordered list of 0-based SKU indices produced on line l in shift t
Schedule = List[List[List[int]]]
ScheduleKey = Tuple[Tuple[Tuple[int, ...], ...], ...]


def _schedule_key(seq: Schedule) -> ScheduleKey:
    """Converts a mutable Schedule into an immutable hashable key for LP memoization."""
    return tuple(tuple(tuple(shift_run) for shift_run in line_runs) for line_runs in seq)


@dataclass
class EvaluationResult:
    """Continuous timing, lot-sizing, inventory, and cost solution returned by Gurobi LP."""
    total_cost: float
    co_cost: float
    prod_cost: float
    hold_cost: float
    unmet_cost: float
    starts: Dict[Tuple[int, int, int], float]       # (l, t, k) -> start minute in [0, shift_len]
    durations: Dict[Tuple[int, int, int], float]    # (l, t, k) -> duration in minutes
    quantities: Dict[Tuple[int, int, int], float]   # (l, t, k) -> units produced
    carry_flags: Dict[Tuple[int, int, int], bool]   # (l, t, k) -> True if direct shift carry-over
    slot_co_time: Dict[Tuple[int, int, int], float] # (l, t, k) -> setup minutes preceding slot k
    slot_co_cost: Dict[Tuple[int, int, int], float] # (l, t, k) -> setup cost preceding slot k
    inventory: np.ndarray                           # (I, S) end-of-shift inventory
    unmet: np.ndarray                               # (I, S) unmet demand (or backlog)
    shift_co_time: np.ndarray                       # (P, S) total setup minutes per (line, shift)
    feasible: bool = True


def _infeasible_result(I: int, S: int, P: int) -> EvaluationResult:
    """Returns a sentinel infeasible EvaluationResult with infinite costs."""
    return EvaluationResult(
        total_cost=float("inf"),
        co_cost=float("inf"),
        prod_cost=float("inf"),
        hold_cost=float("inf"),
        unmet_cost=float("inf"),
        starts={},
        durations={},
        quantities={},
        carry_flags={},
        slot_co_time={},
        slot_co_cost={},
        inventory=np.zeros((I, S)),
        unmet=np.zeros((I, S)),
        shift_co_time=np.zeros((P, S)),
        feasible=False,
    )


def _max_window_span(sku: int, l: int, t: int, data: ProblemData) -> float:
    ivs = data.win_intervals[sku][l][t]
    return max((hi - lo for lo, hi in ivs), default=0.0)


def _earliest_win_a(sku: int, l: int, t: int, data: ProblemData) -> float:
    ivs = data.win_intervals[sku][l][t]
    return ivs[0][0] if ivs else data.shift_len


def _latest_win_b(sku: int, l: int, t: int, data: ProblemData) -> float:
    ivs = data.win_intervals[sku][l][t]
    return max((hi for _, hi in ivs), default=0.0)


def _is_sku_eligible(sku: int, l: int, t: int, is_carry: bool, data: ProblemData) -> bool:
    """Checks basic eligibility: positive rate, valid batch bounds, and sufficient time window."""
    if data.Pr[sku, l, t] <= 0.0 or data.bet[sku, l, t] <= 0.0:
        return False
    ivs = data.win_intervals[sku][l][t]
    if not ivs:
        return False
    if not is_carry:
        if data.alp[sku, l, t] > data.bet[sku, l, t] + 1e-9:
            return False
        if _max_window_span(sku, l, t, data) < data.alp[sku, l, t] - 1e-9:
            return False
    elif data.strict_boundary_carryover:
        # Strict boundary carry-over must be allowed to start at minute 0
        if all(lo > 1e-6 for lo, _ in ivs):
            return False
    return True


def _can_direct_carry(
    sku: int, l: int, ended_prev_shift: Optional[int], t: int, data: ProblemData
) -> bool:
    """Checks whether `sku` in slot 0 of shift `t` qualifies for a zero-setup carry-over."""
    if ended_prev_shift is None or sku != ended_prev_shift:
        return False
    if not data.win_intervals[sku][l][t]:
        return False
    if data.strict_boundary_carryover:
        if t > 0:
            prev_ivs = data.win_intervals[sku][l][t - 1]
            if not prev_ivs or max(hi for _, hi in prev_ivs) < data.shift_len - 1e-6:
                return False
        if min(lo for lo, _ in data.win_intervals[sku][l][t]) > 1e-6:
            return False
    return True


def _pick_interval_for_slot(
    sku: int,
    l: int,
    t: int,
    earliest_ready: float,
    min_dur: float,
    is_carry: bool,
    data: ProblemData,
) -> Optional[Tuple[float, float, float, float]]:
    """
    Finds the earliest valid time window (lo, hi) that accommodates `min_dur`
    starting no earlier than `earliest_ready`. Returns (lo, hi, earliest_start, earliest_finish).
    """
    for lo, hi in data.win_intervals[sku][l][t]:
        if is_carry and data.strict_boundary_carryover and lo > 1e-6:
            continue
        es = max(earliest_ready, lo)
        ef = es + min_dur
        if ef <= hi + 1e-9 and ef <= data.shift_len + 1e-9:
            return (lo, hi, es, ef)
    return None


def _shift_sequence_feasible(
    run: List[int],
    l: int,
    t: int,
    last_produced: Optional[int],
    ended_prev_shift: Optional[int],
    data: ProblemData,
) -> Tuple[bool, float, float, List[Tuple[float, float]]]:
    """
    Fast greedy time-window check for a single (line, shift) SKU sequence.
    Returns (is_feasible, earliest_end_time, shift_co_cost, matched_windows).
    """
    cur_time = 0.0
    cur_prev = last_produced
    co_cost = 0.0
    matched_windows: List[Tuple[float, float]] = []

    for k, sku in enumerate(run):
        if k > 0 and run[k - 1] == sku:
            return False, float("inf"), float("inf"), []

        is_carry = (k == 0 and _can_direct_carry(sku, l, ended_prev_shift, t, data))
        if not _is_sku_eligible(sku, l, t, is_carry, data):
            return False, float("inf"), float("inf"), []

        if is_carry:
            st, sc, mt = 0.0, 0.0, 0.0
        else:
            st = 0.0 if cur_prev is None else data.tau[cur_prev, sku, l, t]
            sc = 0.0 if cur_prev is None else data.C[cur_prev, sku, l, t]
            mt = data.alp[sku, l, t]

        picked = _pick_interval_for_slot(sku, l, t, cur_time + st, mt, is_carry, data)
        if picked is None:
            return False, float("inf"), float("inf"), []

        lo, hi, _, ef = picked
        matched_windows.append((lo, hi))
        cur_time = ef
        cur_prev = sku
        co_cost += sc

    return True, cur_time, co_cost, matched_windows


def sanitize_schedule(seq: Schedule, data: ProblemData) -> Schedule:
    """
    Deterministic repair operator that strips consecutive duplicates, ineligible SKUs,
    and time-window-infeasible batches so every candidate passed to the LP is clean.
    """
    clean: Schedule = [[[] for _ in range(data.S)] for _ in range(data.P)]
    for l in range(data.P):
        last_produced: Optional[int] = data.init_sku[l]
        ended_prev_shift: Optional[int] = data.init_sku[l]

        for t in range(data.S):
            valid_list: List[int] = []
            cur_time = 0.0
            cur_prev = last_produced

            for sku in seq[l][t]:
                if valid_list and valid_list[-1] == sku:
                    continue
                is_carry = (len(valid_list) == 0 and _can_direct_carry(sku, l, ended_prev_shift, t, data))
                if not _is_sku_eligible(sku, l, t, is_carry, data):
                    continue

                if is_carry:
                    st, mt = 0.0, 0.0
                else:
                    st = 0.0 if cur_prev is None else data.tau[cur_prev, sku, l, t]
                    mt = data.alp[sku, l, t]

                picked = _pick_interval_for_slot(sku, l, t, cur_time + st, mt, is_carry, data)
                if picked is not None:
                    _, _, _, ef = picked
                    valid_list.append(sku)
                    cur_time = ef
                    cur_prev = sku

            clean[l][t] = valid_list
            if valid_list:
                last_produced = valid_list[-1]
                ended_prev_shift = valid_list[-1]
            else:
                ended_prev_shift = None
    return clean


def evaluate_schedule_lp(
    seq: Schedule,
    data: ProblemData,
    env: gp.Env,
    lp_cache: Optional[Dict[ScheduleKey, EvaluationResult]] = None,
) -> EvaluationResult:
    """
    Lower-Level Exact Timing & Lot-Sizing LP solved with Gurobi (WLS).

    Given a fixed discrete schedule `seq[l][t]`, changeover costs and transitions
    are fixed. This function solves a continuous Linear Program for globally optimal:
      - dur[m]    : production duration (minutes) of batch slot m
      - start[m]  : start time (minute in [0, shift_len]) of batch slot m
      - inv[i, t] : end-of-shift inventory (units) of SKU i in shift t
      - unmet[i,t]: lost sales or backorders (units) of SKU i in shift t

    If `lp_cache` is provided, identical sanitized schedules return immediately in O(1).
    """
    key: Optional[ScheduleKey] = None
    if lp_cache is not None:
        key = _schedule_key(seq)
        cached = lp_cache.get(key)
        if cached is not None:
            return cached

    I, S, P = data.I, data.S, data.P

    # ------------------------------------------------------------------
    # Step 1: Extract ordered batch slots and verify time-window chain
    # ------------------------------------------------------------------
    slots: List[
        Tuple[int, int, int, int, float, float, float, float, bool, Optional[int], Optional[int], float, float]
    ] = []
    shift_co_time = np.zeros((P, S), dtype=float)
    total_co_cost = 0.0
    slots_by_it: Dict[Tuple[int, int], List[int]] = {}

    for l in range(P):
        last_produced: Optional[int] = data.init_sku[l]
        ended_prev_shift: Optional[int] = data.init_sku[l]
        prev_shift_last_slot: Optional[int] = None

        for t in range(S):
            run = seq[l][t]
            if not run:
                ended_prev_shift = None
                prev_shift_last_slot = None
                continue

            ok, _, _, matched_windows = _shift_sequence_feasible(
                run, l, t, last_produced, ended_prev_shift, data
            )
            if not ok:
                res_inf = _infeasible_result(I, S, P)
                if lp_cache is not None and key is not None:
                    lp_cache[key] = res_inf
                return res_inf

            s_co_t = 0.0
            cur_prev = last_produced
            prev_slot_in_shift: Optional[int] = None

            for k, sku in enumerate(run):
                is_carry = (k == 0 and _can_direct_carry(sku, l, ended_prev_shift, t, data))
                if is_carry:
                    st, sc, min_d = 0.0, 0.0, 0.0
                else:
                    st = 0.0 if cur_prev is None else data.tau[cur_prev, sku, l, t]
                    sc = 0.0 if cur_prev is None else data.C[cur_prev, sku, l, t]
                    min_d = data.alp[sku, l, t]

                s_co_t += st
                total_co_cost += sc

                win_a, win_b = matched_windows[k]
                # Slot 0 must also allow time for initial changeover `st` from minute 0
                start_lb = max(win_a, st) if k == 0 else win_a
                max_d = min(data.bet[sku, l, t], win_b - start_lb)
                if max_d < min_d - 1e-9:
                    res_inf = _infeasible_result(I, S, P)
                    if lp_cache is not None and key is not None:
                        lp_cache[key] = res_inf
                    return res_inf
                max_d = max(min_d, max_d)

                slot_id = len(slots)
                slots.append((
                    l, t, k, sku, min_d, max_d, start_lb, win_b,
                    is_carry, prev_slot_in_shift,
                    prev_shift_last_slot if is_carry else None,
                    st, sc,
                ))
                slots_by_it.setdefault((sku, t), []).append(slot_id)
                prev_slot_in_shift = slot_id
                cur_prev = sku

            shift_co_time[l, t] = s_co_t
            last_produced = run[-1]
            ended_prev_shift = run[-1]
            prev_shift_last_slot = prev_slot_in_shift

    # ------------------------------------------------------------------
    # Step 2: Build and solve the Gurobi LP inside the shared WLS Env
    # ------------------------------------------------------------------
    model = gp.Model("batch_lot_sizing_lp", env=env)
    try:
        dur_vars: List[gp.Var] = []
        start_vars: List[gp.Var] = []

        # 2a. Batch duration and start-time decision variables
        for s_idx, (l, t, k, sku, min_d, max_d, start_lb, win_b, is_carry, _, _, _, _) in enumerate(slots):
            obj_coeff = float(data.Cp[sku, l, t] * data.Pr[sku, l, t])
            dv = model.addVar(lb=min_d, ub=max_d, obj=obj_coeff, vtype=GRB.CONTINUOUS, name=f"dur_{s_idx}")
            dur_vars.append(dv)

            if is_carry and data.strict_boundary_carryover:
                # Strict carry-over must start exactly at minute 0
                sv = model.addVar(lb=0.0, ub=0.0, obj=0.0, vtype=GRB.CONTINUOUS, name=f"start_{s_idx}")
            else:
                start_ub = max(start_lb, win_b - min_d)
                sv = model.addVar(lb=start_lb, ub=start_ub, obj=0.0, vtype=GRB.CONTINUOUS, name=f"start_{s_idx}")
            start_vars.append(sv)

        # 2b. Inventory and unmet-demand variables per (SKU, shift)
        inv_vars: Dict[Tuple[int, int], gp.Var] = {}
        unmet_vars: Dict[Tuple[int, int], gp.Var] = {}
        for i in range(I):
            for t in range(S):
                inv_vars[(i, t)] = model.addVar(
                    lb=0.0, ub=GRB.INFINITY, obj=float(data.Ci[i, t]),
                    vtype=GRB.CONTINUOUS, name=f"inv_{i}_{t}",
                )
                u_ub = float(data.d[i, t]) if data.lost_sales else GRB.INFINITY
                unmet_vars[(i, t)] = model.addVar(
                    lb=0.0, ub=u_ub, obj=float(data.Cu[i, t]),
                    vtype=GRB.CONTINUOUS, name=f"unmet_{i}_{t}",
                )

        model.ModelSense = GRB.MINIMIZE

        # 2c. Time-window finish bounds, intra-shift precedence, and strict carry-over pinning
        for s_idx, (l, t, k, sku, min_d, max_d, start_lb, win_b, is_carry, prev_in_shift, prev_shift_end, st, _) in enumerate(slots):
            model.addConstr(start_vars[s_idx] + dur_vars[s_idx] <= win_b, name=f"win_end_{s_idx}")

            if prev_in_shift is not None:
                model.addConstr(
                    start_vars[prev_in_shift] + dur_vars[prev_in_shift] + st <= start_vars[s_idx],
                    name=f"prec_{s_idx}",
                )

            if data.strict_boundary_carryover and is_carry and prev_shift_end is not None:
                model.addConstr(
                    start_vars[prev_shift_end] + dur_vars[prev_shift_end] == data.shift_len,
                    name=f"strict_carry_{s_idx}",
                )

        # 2d. Multi-period inventory balance constraints
        for i in range(I):
            for t in range(S):
                slot_ids = slots_by_it.get((i, t), [])
                prod_expr = gp.quicksum(
                    float(data.Pr[i, slots[s_id][0], t]) * dur_vars[s_id] for s_id in slot_ids
                )

                if t == 0:
                    model.addConstr(
                        float(data.init_inv[i]) + prod_expr + unmet_vars[(i, 0)] - inv_vars[(i, 0)]
                        == float(data.d[i, 0]),
                        name=f"bal_{i}_{t}",
                    )
                elif data.lost_sales:
                    model.addConstr(
                        inv_vars[(i, t - 1)] + prod_expr + unmet_vars[(i, t)] - inv_vars[(i, t)]
                        == float(data.d[i, t]),
                        name=f"bal_{i}_{t}",
                    )
                else:
                    model.addConstr(
                        inv_vars[(i, t - 1)] - unmet_vars[(i, t - 1)] + prod_expr
                        + unmet_vars[(i, t)] - inv_vars[(i, t)]
                        == float(data.d[i, t]),
                        name=f"bal_{i}_{t}",
                    )

        # 2e. Optimize using Gurobi
        model.optimize()

        if model.Status != GRB.OPTIMAL:
            res_inf = _infeasible_result(I, S, P)
            if lp_cache is not None and key is not None:
                lp_cache[key] = res_inf
            return res_inf

        # ------------------------------------------------------------------
        # Step 3: Extract optimal continuous solution and cost breakdown
        # ------------------------------------------------------------------
        starts: Dict[Tuple[int, int, int], float] = {}
        durations: Dict[Tuple[int, int, int], float] = {}
        quantities: Dict[Tuple[int, int, int], float] = {}
        carry_flags: Dict[Tuple[int, int, int], bool] = {}
        slot_co_time: Dict[Tuple[int, int, int], float] = {}
        slot_co_cost: Dict[Tuple[int, int, int], float] = {}
        prod_c = 0.0

        for s_idx, (l, t, k, sku, _, _, _, _, is_carry, _, _, st, sc) in enumerate(slots):
            dur = max(0.0, float(dur_vars[s_idx].X))
            st_time = max(0.0, float(start_vars[s_idx].X))
            qty = dur * float(data.Pr[sku, l, t])
            starts[(l, t, k)] = st_time
            durations[(l, t, k)] = dur
            quantities[(l, t, k)] = qty
            carry_flags[(l, t, k)] = is_carry
            slot_co_time[(l, t, k)] = st
            slot_co_cost[(l, t, k)] = sc
            prod_c += float(data.Cp[sku, l, t]) * qty

        inv = np.zeros((I, S), dtype=float)
        unmet = np.zeros((I, S), dtype=float)
        for i in range(I):
            for t in range(S):
                inv[i, t] = max(0.0, float(inv_vars[(i, t)].X))
                unmet[i, t] = max(0.0, float(unmet_vars[(i, t)].X))

        hold_c = float(np.sum(inv * data.Ci))
        unmet_c = float(np.sum(unmet * data.Cu))
        total_c = total_co_cost + prod_c + hold_c + unmet_c

        result = EvaluationResult(
            total_cost=total_c,
            co_cost=total_co_cost,
            prod_cost=prod_c,
            hold_cost=hold_c,
            unmet_cost=unmet_c,
            starts=starts,
            durations=durations,
            quantities=quantities,
            carry_flags=carry_flags,
            slot_co_time=slot_co_time,
            slot_co_cost=slot_co_cost,
            inventory=inv,
            unmet=unmet,
            shift_co_time=shift_co_time,
            feasible=True,
        )
        if lp_cache is not None and key is not None:
            lp_cache[key] = result
        return result

    finally:
        # Release native Gurobi model memory immediately after every LP solve
        model.dispose()


# =============================================================================
# 4. STAGE 0: PREPROCESSING & LINE-AFFINITY CLUSTERING
# =============================================================================

def compute_lookahead_windows(data: ProblemData) -> np.ndarray:
    """Computes an EOQ-inspired Silver-Meal look-ahead horizon W[i] for each SKU."""
    W = np.ones(data.I, dtype=int)
    for i in range(data.I):
        avg_d = max(1e-6, float(np.mean(data.d[i])))
        avg_h = max(1e-6, float(np.mean(data.Ci[i])))
        mask = np.ones(data.I, dtype=bool)
        mask[i] = False
        avg_sc = float(np.mean(data.C[mask, i, :, :])) if data.I > 1 else 0.0
        w_est = int(round(math.sqrt(2.0 * max(0.0, avg_sc) / (avg_h * avg_d))))
        W[i] = max(1, min(data.S - 1, w_est, 6))
    return W


def cluster_skus_to_lines(data: ProblemData, rng: random.Random, jitter: float = 1e-4) -> np.ndarray:
    """
    Assigns each SKU a preferred line by separating mutually expensive changeover
    families (farthest-first medoid selection) while balancing expected line workloads.
    """
    I, P = data.I, data.P
    avg_co = np.mean(data.C, axis=(2, 3))  # (I, I)
    dist = 0.5 * (avg_co + avg_co.T)

    mean_pr = np.mean(data.Pr, axis=2)  # (I, P)
    tot_dem = np.sum(data.d, axis=1)
    pos_rates = np.where(mean_pr > 0, mean_pr, np.nan)
    with np.errstate(all="ignore"):
        avg_rate = np.nanmean(pos_rates, axis=1)
    avg_rate = np.where(np.isnan(avg_rate) | (avg_rate <= 0), 1.0, avg_rate)
    workload = tot_dem / avg_rate

    # Pick up to min(P, I) maximally separated seed SKUs
    seeds: List[int] = [int(np.argmax(workload))]
    while len(seeds) < min(P, I):
        min_d = np.min(dist[:, seeds], axis=1)
        min_d[seeds] = -1.0
        seeds.append(int(np.argmax(min_d)))

    line_medoid: List[Optional[int]] = [None] * P
    used_lines = set()
    for s in seeds:
        elig = [l for l in range(P) if mean_pr[s, l] > 0 and l not in used_lines]
        if not elig:
            elig = [l for l in range(P) if l not in used_lines]
        chosen = max(elig, key=lambda l: mean_pr[s, l])
        line_medoid[chosen] = s
        used_lines.add(chosen)

    pref = np.zeros(I, dtype=int)
    line_load = np.zeros(P, dtype=float)
    tot_cap = data.S * data.shift_len
    mean_dist = float(np.mean(dist)) + 1.0

    for i in np.argsort(-workload):
        elig = [l for l in range(P) if mean_pr[i, l] > 0]
        if not elig:
            pref[i] = 0
            continue
        best_l = elig[0]
        best_score = float("inf")
        for l in elig:
            m = line_medoid[l]
            d_co = dist[i, m] if m is not None else 0.0
            load_pen = (line_load[l] / max(1e-6, tot_cap)) * mean_dist
            score = d_co + 0.5 * load_pen + rng.uniform(0.0, jitter * mean_dist)
            if score < best_score:
                best_score = score
                best_l = l
        pref[i] = best_l
        line_load[best_l] += tot_dem[i] / max(1e-6, mean_pr[i, best_l])
    return pref


# =============================================================================
# 5. STAGE 1: TIME-WINDOW-AWARE ROLLING-HORIZON CONSTRUCTIVE HEURISTIC
# =============================================================================

def _silver_meal_target(
    sku: int, t: int, cur_inv: float, W: int, co_cost_est: float, data: ProblemData
) -> float:
    """Estimates target production quantity by aggregating future net demand up to W shifts."""
    rem_inv = cur_inv
    qty = 0.0
    cum_hold = 0.0
    max_t = min(data.S - 1, t + W)

    for tau_t in range(t, max_t + 1):
        net = max(0.0, data.d[sku, tau_t] - rem_inv)
        rem_inv = max(0.0, rem_inv - data.d[sku, tau_t])
        if tau_t == t:
            qty += net
        else:
            h_rate = float(np.sum(data.Ci[sku, t:tau_t]))
            add_hold = net * h_rate
            if net > 0 and (cum_hold + add_hold) <= co_cost_est * 1.15:
                qty += net
                cum_hold += add_hold
            elif net > 0:
                break
    return qty


def _best_feasible_insert_pos(
    run: List[int],
    sku: int,
    l: int,
    t: int,
    last_produced: Optional[int],
    ended_prev_shift: Optional[int],
    data: ProblemData,
) -> Tuple[Optional[int], float]:
    """Finds the insertion index in `run` minimizing changeover cost + completion-time tie-breaker."""
    best_pos: Optional[int] = None
    best_obj = float("inf")

    for pos in range(len(run) + 1):
        cand = run[:pos] + [sku] + run[pos:]
        ok, end_t, co_c, _ = _shift_sequence_feasible(
            cand, l, t, last_produced, ended_prev_shift, data
        )
        if not ok:
            continue
        obj = co_c + 0.05 * end_t
        if obj < best_obj:
            best_obj = obj
            best_pos = pos
    return best_pos, best_obj


def _optimize_shift_sequence(
    run: List[int],
    l: int,
    t: int,
    last_produced: Optional[int],
    ended_prev_shift: Optional[int],
    next_preferred: Optional[int],
    data: ProblemData,
    lock_first: bool,
) -> List[int]:
    """Refines a single (line, shift) SKU ordering via EDD check + pairwise 2-swap local search."""
    m = len(run)
    if m <= 1 or (m == 2 and lock_first):
        return run

    next_t = min(data.S - 1, t + 1)

    def eval_order(order: List[int]) -> float:
        ok, end_t, co_c, _ = _shift_sequence_feasible(
            order, l, t, last_produced, ended_prev_shift, data
        )
        if not ok:
            return float("inf")
        bonus = 0.0
        if next_preferred is not None and order[-1] != next_preferred:
            bonus = 0.25 * data.C[order[-1], next_preferred, l, next_t]
        return co_c + 0.02 * end_t + bonus

    start = 1 if lock_first else 0
    best = list(run)
    best_c = eval_order(best)

    # Check Earliest Due Date (EDD) ordering as a strong time-window baseline
    edd = best[:start] + sorted(
        best[start:], key=lambda s: (_latest_win_b(s, l, t, data), _earliest_win_a(s, l, t, data))
    )
    c_edd = eval_order(edd)
    if c_edd + 1e-9 < best_c:
        best, best_c = edd, c_edd

    # Steepest-descent pairwise swaps
    improved = True
    while improved:
        improved = False
        for i in range(start, m):
            for j in range(i + 1, m):
                cand = list(best)
                cand[i], cand[j] = cand[j], cand[i]
                c = eval_order(cand)
                if c + 1e-9 < best_c:
                    best, best_c = cand, c
                    improved = True
    return best


def build_constructive_schedule(
    data: ProblemData,
    pref_line: np.ndarray,
    W: np.ndarray,
    rng: Optional[random.Random] = None,
    noise_scale: float = 0.0,
) -> Schedule:
    """
    Constructs an initial feasible schedule shift-by-shift using:
      1. Direct shift-boundary carry-over continuations
      2. Greedy net-benefit-per-minute batch insertions (with optional randomized jitter)
      3. Intra-shift EDD + 2-swap polishing
    """
    I, S, P = data.I, data.S, data.P
    seq: Schedule = [[[] for _ in range(S)] for _ in range(P)]
    inv = data.init_inv.copy()
    last_produced: List[Optional[int]] = list(data.init_sku)
    ended_prev_shift: List[Optional[int]] = list(data.init_sku)

    for t in range(S):
        est_used_time = np.zeros(P, dtype=float)
        lock_first = [False] * P

        # Step 1: Direct carry-over continuations first (0 changeover, 0 min batch)
        for l in range(P):
            sku = ended_prev_shift[l]
            if sku is None:
                continue
            if not _can_direct_carry(sku, l, ended_prev_shift[l], t, data):
                continue
            if not _is_sku_eligible(sku, l, t, True, data):
                continue
            avg_sc = float(np.mean(data.C[:, sku, l, t]))
            target_q = _silver_meal_target(sku, t, inv[sku], int(W[sku]), avg_sc, data)
            if target_q > 1e-6:
                max_dur = min(data.bet[sku, l, t], _max_window_span(sku, l, t, data))
                dur = min(max_dur, target_q / data.Pr[sku, l, t])
                if dur > 1e-6:
                    seq[l][t].append(sku)
                    lock_first[l] = True
                    est_used_time[l] += dur
                    inv[sku] += dur * data.Pr[sku, l, t]

        # Step 2: Greedily insert highest net-benefit-per-minute (SKU, line) batches
        while True:
            best_score = 0.0
            best_choice = None

            for l in range(P):
                rem_budget = data.shift_len - est_used_time[l]
                if rem_budget <= 1e-6:
                    continue

                for sku in range(I):
                    if sku in seq[l][t]:
                        continue
                    if not _is_sku_eligible(sku, l, t, False, data):
                        continue

                    pos, _ = _best_feasible_insert_pos(
                        seq[l][t], sku, l, t, last_produced[l], ended_prev_shift[l], data
                    )
                    if pos is None:
                        continue

                    left = last_produced[l] if pos == 0 else seq[l][t][pos - 1]
                    right = seq[l][t][pos] if pos < len(seq[l][t]) else None
                    old_st = 0.0 if (left is None or right is None) else data.tau[left, right, l, t]
                    new_st = (0.0 if left is None else data.tau[left, sku, l, t]) + (
                        0.0 if right is None else data.tau[sku, right, l, t]
                    )
                    delta_st = max(0.0, new_st - old_st)

                    old_sc = 0.0 if (left is None or right is None) else data.C[left, right, l, t]
                    new_sc = (0.0 if left is None else data.C[left, sku, l, t]) + (
                        0.0 if right is None else data.C[sku, right, l, t]
                    )
                    delta_sc = new_sc - old_sc

                    mt = data.alp[sku, l, t]
                    max_dur = min(
                        data.bet[sku, l, t],
                        _max_window_span(sku, l, t, data),
                        rem_budget - delta_st,
                    )
                    if max_dur < mt - 1e-9:
                        continue

                    rate = data.Pr[sku, l, t]
                    target_q = _silver_meal_target(sku, t, inv[sku], int(W[sku]), max(0.0, delta_sc), data)
                    if target_q <= 1e-6 and t + 1 < S:
                        net_next = max(0.0, data.d[sku, t] + data.d[sku, t + 1] - inv[sku])
                        if net_next > 1e-6:
                            target_q = net_next
                    if target_q <= 1e-6:
                        continue

                    dur = min(max_dur, max(mt, target_q / rate))
                    q = dur * rate

                    net_now = max(0.0, data.d[sku, t] - inv[sku])
                    covered_now = min(q, net_now)
                    excess = max(0.0, q - net_now)
                    next_need = data.d[sku, t + 1] if t + 1 < S else 0.0
                    useful_excess = min(excess, next_need)

                    benefit = (
                        covered_now * data.Cu[sku, t]
                        + useful_excess * (data.Cu[sku, min(S - 1, t + 1)] - data.Ci[sku, t])
                        - max(0.0, excess - useful_excess) * data.Ci[sku, t] * 2.0
                        - q * data.Cp[sku, l, t]
                        - delta_sc
                    )
                    if pref_line[sku] == l:
                        benefit += 0.15 * abs(delta_sc) + 1.0

                    score = benefit / max(1e-6, delta_st + dur)
                    if noise_scale > 0.0 and rng is not None and score > 0.0:
                        score *= rng.uniform(1.0 - noise_scale, 1.0 + noise_scale)

                    if score > best_score:
                        best_score = score
                        best_choice = (l, pos, sku, delta_st, dur, q)

            if best_choice is None:
                break

            l, pos, sku, delta_st, dur, q = best_choice
            seq[l][t].insert(pos, sku)
            est_used_time[l] += delta_st + dur
            inv[sku] += q

        # Step 3: Polish shift ordering & update line state
        for l in range(P):
            if seq[l][t]:
                next_pref = None
                if t + 1 < S:
                    cand_next = [
                        s for s in seq[l][t]
                        if _can_direct_carry(s, l, s, t + 1, data)
                        and _is_sku_eligible(s, l, t + 1, True, data)
                    ]
                    if cand_next:
                        next_pref = max(cand_next, key=lambda s: data.d[s, t + 1] * data.Cu[s, t + 1])
                seq[l][t] = _optimize_shift_sequence(
                    seq[l][t], l, t, last_produced[l], ended_prev_shift[l],
                    next_pref, data, lock_first[l],
                )
                last_produced[l] = seq[l][t][-1]
                ended_prev_shift[l] = seq[l][t][-1]
            else:
                ended_prev_shift[l] = None

        if data.lost_sales:
            inv = np.maximum(0.0, inv - data.d[:, t])
        else:
            inv = inv - data.d[:, t]

    return sanitize_schedule(seq, data)


# =============================================================================
# 6. STAGE 2: ADAPTIVE LARGE NEIGHBORHOOD SEARCH (ALNS) + FINAL POLISH
# =============================================================================

def _line_prev_state(
    seq: Schedule, l: int, t: int, data: ProblemData
) -> Tuple[Optional[int], Optional[int]]:
    """Returns (last_produced_before_t, ended_immediately_in_t_minus_1) for line l."""
    ended_prev = seq[l][t - 1][-1] if (t > 0 and seq[l][t - 1]) else (data.init_sku[l] if t == 0 else None)
    last_prod = data.init_sku[l]
    for pt in range(t - 1, -1, -1):
        if seq[l][pt]:
            last_prod = seq[l][pt][-1]
            break
    return last_prod, ended_prev


def _op_prune_and_insert_unmet(
    seq: Schedule, sol: EvaluationResult, data: ProblemData, rng: random.Random
) -> Schedule:
    """Operator 1: Removes zero-duration batches and inserts SKUs weighted by unmet penalty."""
    cand = copy.deepcopy(seq)

    for l in range(data.P):
        for t in range(data.S):
            if cand[l][t]:
                cand[l][t] = [
                    sku for k, sku in enumerate(cand[l][t])
                    if sol.durations.get((l, t, k), 0.0) > 1e-4 or rng.random() < 0.2
                ]

    unmet_cost_mat = sol.unmet * data.Cu
    flat = unmet_cost_mat.ravel()
    nz = np.flatnonzero(flat > 1e-4)
    if len(nz) == 0:
        return sanitize_schedule(cand, data)

    probs = flat[nz] / np.sum(flat[nz])
    n_insert = min(len(nz), rng.randint(1, max(2, data.P)))
    chosen = rng.choices(nz.tolist(), weights=probs.tolist(), k=n_insert)

    for idx in chosen:
        sku, t_target = divmod(idx, data.S)
        t_cands = [tt for tt in (t_target, t_target - 1, t_target - 2) if tt >= 0]
        best_move = None
        best_val = float("inf")

        for t_ins in t_cands:
            for l in range(data.P):
                if sku in cand[l][t_ins]:
                    continue
                if not _is_sku_eligible(sku, l, t_ins, False, data):
                    continue
                last_p, ended_p = _line_prev_state(cand, l, t_ins, data)
                pos, obj = _best_feasible_insert_pos(
                    cand[l][t_ins], sku, l, t_ins, last_p, ended_p, data
                )
                if pos is None:
                    continue
                hold_pen = (t_target - t_ins) * data.Ci[sku, t_ins] * 10.0
                score = obj + hold_pen
                if score < best_val:
                    best_val = score
                    best_move = (l, t_ins, pos)

        if best_move is not None:
            l, t_ins, pos = best_move
            cand[l][t_ins].insert(pos, sku)

    return sanitize_schedule(cand, data)


def _op_line_window_destroy_repair(
    seq: Schedule, sol: EvaluationResult, data: ProblemData, rng: random.Random
) -> Schedule:
    """Operator 2: Clears 1-2 lines over a 3-5 shift window and rebuilds via carry-over + EDD."""
    cand = copy.deepcopy(seq)
    win = min(data.S, rng.randint(3, 5))
    t0 = rng.randint(0, data.S - win)
    n_lines = min(data.P, rng.randint(1, 2))
    lines = rng.sample(range(data.P), n_lines)

    removed_skus = set()
    for l in lines:
        for t in range(t0, t0 + win):
            removed_skus.update(cand[l][t])
            cand[l][t] = []

    unmet_in_win = np.sum(sol.unmet[:, t0:t0 + win], axis=1)
    for s in np.argsort(-unmet_in_win)[:4]:
        if unmet_in_win[s] > 1e-4:
            removed_skus.add(int(s))

    pool = list(removed_skus)
    rng.shuffle(pool)

    for t in range(t0, t0 + win):
        for l in lines:
            last_p, ended_p = _line_prev_state(cand, l, t, data)
            if ended_p is not None and _can_direct_carry(ended_p, l, ended_p, t, data):
                if _is_sku_eligible(ended_p, l, t, True, data):
                    if np.sum(data.d[ended_p, t:min(data.S, t + 2)]) > 1e-4:
                        cand[l][t].append(ended_p)

            elig_pool = [
                s for s in pool
                if s not in cand[l][t]
                and _is_sku_eligible(s, l, t, False, data)
                and np.sum(data.d[s, t:min(data.S, t + 3)]) > 1e-4
            ]
            elig_pool.sort(
                key=lambda s: (_latest_win_b(s, l, t, data), -data.d[s, t] * data.Cu[s, t])
            )
            max_add = rng.randint(1, min(4, max(1, len(elig_pool))))
            for s in elig_pool[:max_add]:
                pos, _ = _best_feasible_insert_pos(cand[l][t], s, l, t, last_p, ended_p, data)
                if pos is not None:
                    cand[l][t].insert(pos, s)

    return sanitize_schedule(cand, data)


def _op_sku_campaign_consolidate(
    seq: Schedule, sol: EvaluationResult, data: ProblemData, rng: random.Random
) -> Schedule:
    """Operator 3: Strips high-pain SKUs across a window and consolidates around peak demand."""
    cand = copy.deepcopy(seq)
    n_skus = min(data.I, rng.randint(1, 2))
    sku_pain = np.sum(sol.unmet * data.Cu + sol.inventory * data.Ci, axis=1) + 1.0
    skus = rng.choices(range(data.I), weights=sku_pain.tolist(), k=n_skus)

    for sku in set(skus):
        win = min(data.S, rng.randint(4, 8))
        t0 = rng.randint(0, data.S - win)
        for l in range(data.P):
            for t in range(t0, t0 + win):
                if sku in cand[l][t]:
                    cand[l][t] = [s for s in cand[l][t] if s != sku]

        dem_slice = data.d[sku, t0:t0 + win]
        if np.sum(dem_slice) <= 1e-6:
            continue
        t_peak = t0 + int(np.argmax(dem_slice))
        elig_lines = [l for l in range(data.P) if _is_sku_eligible(sku, l, t_peak, False, data)]
        if not elig_lines:
            continue
        l_target = rng.choice(elig_lines)

        if (
            t_peak > t0
            and rng.random() < 0.6
            and _is_sku_eligible(sku, l_target, t_peak - 1, False, data)
            and _can_direct_carry(sku, l_target, sku, t_peak, data)
            and _is_sku_eligible(sku, l_target, t_peak, True, data)
        ):
            cand[l_target][t_peak - 1].append(sku)
            cand[l_target][t_peak].insert(0, sku)
        else:
            last_p, ended_p = _line_prev_state(cand, l_target, t_peak, data)
            pos, _ = _best_feasible_insert_pos(
                cand[l_target][t_peak], sku, l_target, t_peak, last_p, ended_p, data
            )
            if pos is not None:
                cand[l_target][t_peak].insert(pos, sku)

    return sanitize_schedule(cand, data)


def _op_merge_carryover(
    seq: Schedule, sol: EvaluationResult, data: ProblemData, rng: random.Random
) -> Schedule:
    """Operator 4: Aligns a SKU appearing in consecutive shifts onto one line as a direct carry-over."""
    cand = copy.deepcopy(seq)
    pairs = []
    for t in range(data.S - 1):
        skus_t = {s for l in range(data.P) for s in cand[l][t]}
        skus_next = {s for l in range(data.P) for s in cand[l][t + 1]}
        for s in skus_t & skus_next:
            if any(_can_direct_carry(s, l, s, t + 1, data) for l in range(data.P)):
                pairs.append((s, t))
    if not pairs:
        return _op_shift_sequence_polish(seq, sol, data, rng)

    sku, t = rng.choice(pairs)
    elig = [
        l for l in range(data.P)
        if _is_sku_eligible(sku, l, t, False, data)
        and _can_direct_carry(sku, l, sku, t + 1, data)
        and _is_sku_eligible(sku, l, t + 1, True, data)
    ]
    if not elig:
        return cand

    preferred = [l for l in elig if (sku in cand[l][t] or sku in cand[l][t + 1])]
    l_target = rng.choice(preferred if preferred else elig)

    for l in range(data.P):
        cand[l][t] = [s for s in cand[l][t] if s != sku]
        cand[l][t + 1] = [s for s in cand[l][t + 1] if s != sku]

    cand[l_target][t].append(sku)
    cand[l_target][t + 1].insert(0, sku)
    return sanitize_schedule(cand, data)


def _op_cross_line_swap(
    seq: Schedule, sol: EvaluationResult, data: ProblemData, rng: random.Random
) -> Schedule:
    """Operator 5: Swaps complete shift sequences between two parallel lines over a 2-6 shift block."""
    if data.P < 2:
        return _op_shift_sequence_polish(seq, sol, data, rng)
    cand = copy.deepcopy(seq)
    l1, l2 = rng.sample(range(data.P), 2)
    win = min(data.S, rng.randint(2, 6))
    t0 = rng.randint(0, data.S - win)
    for t in range(t0, t0 + win):
        cand[l1][t], cand[l2][t] = cand[l2][t], cand[l1][t]
    return sanitize_schedule(cand, data)


def _op_shift_sequence_polish(
    seq: Schedule, sol: EvaluationResult, data: ProblemData, rng: random.Random
) -> Schedule:
    """Operator 6: Re-optimizes SKU orderings within 2..max(3,P) random (line, shift) runs."""
    cand = copy.deepcopy(seq)
    for _ in range(rng.randint(2, max(3, data.P))):
        l = rng.randrange(data.P)
        t = rng.randrange(data.S)
        if len(cand[l][t]) < 2:
            continue
        last_p, ended_p = _line_prev_state(cand, l, t, data)
        nxt = cand[l][t + 1][0] if (t + 1 < data.S and cand[l][t + 1]) else None
        lock = _can_direct_carry(cand[l][t][0], l, ended_p, t, data)
        cand[l][t] = _optimize_shift_sequence(
            cand[l][t], l, t, last_p, ended_p, nxt, data, lock
        )
    return sanitize_schedule(cand, data)


def _op_drop_expensive_run(
    seq: Schedule, sol: EvaluationResult, data: ProblemData, rng: random.Random
) -> Schedule:
    """Operator 7: Randomly drops 1-3 batches to eliminate marginal setups or overproduction."""
    cand = copy.deepcopy(seq)
    non_empty = [(l, t) for l in range(data.P) for t in range(data.S) if cand[l][t]]
    if not non_empty:
        return cand
    for _ in range(min(len(non_empty), rng.randint(1, 3))):
        l, t = rng.choice(non_empty)
        if cand[l][t]:
            cand[l][t].pop(rng.randrange(len(cand[l][t])))
    return sanitize_schedule(cand, data)


def _op_relocate_batch(
    seq: Schedule, sol: EvaluationResult, data: ProblemData, rng: random.Random
) -> Schedule:
    """
    Operator 8 (Improvement): Surgical single-batch relocation.
    Moves one batch from (l1, t1) to its best feasible position on another line or
    adjacent shift (t1-1, t1, t1+1), favoring higher speed and lower changeover/production cost.
    """
    cand = copy.deepcopy(seq)
    non_empty = [(l, t) for l in range(data.P) for t in range(data.S) if cand[l][t]]
    if not non_empty:
        return cand

    l1, t1 = rng.choice(non_empty)
    k1 = rng.randrange(len(cand[l1][t1]))
    sku = cand[l1][t1].pop(k1)

    t_cands = [tt for tt in (t1, t1 - 1, t1 + 1) if 0 <= tt < data.S]
    best_move = None
    best_score = float("inf")

    for t2 in t_cands:
        for l2 in range(data.P):
            if l2 == l1 and t2 == t1:
                continue
            if sku in cand[l2][t2]:
                continue
            if not _is_sku_eligible(sku, l2, t2, False, data):
                continue
            last_p, ended_p = _line_prev_state(cand, l2, t2, data)
            pos, co_obj = _best_feasible_insert_pos(
                cand[l2][t2], sku, l2, t2, last_p, ended_p, data
            )
            if pos is None:
                continue
            rate_bonus = 20.0 * (data.Pr[sku, l2, t2] - data.Pr[sku, l1, t1])
            prod_pen = 50.0 * (data.Cp[sku, l2, t2] - data.Cp[sku, l1, t1])
            shift_pen = abs(t2 - t1) * data.Ci[sku, min(t1, t2)] * 5.0
            score = co_obj + prod_pen + shift_pen - rate_bonus
            if score < best_score:
                best_score = score
                best_move = (l2, t2, pos)

    if best_move is not None:
        l2, t2, pos = best_move
        cand[l2][t2].insert(pos, sku)
    else:
        cand[l1][t1].insert(k1, sku)

    return sanitize_schedule(cand, data)


def polish_final_schedule(
    best: Schedule,
    best_sol: EvaluationResult,
    data: ProblemData,
    env: gp.Env,
    lp_cache: Dict[ScheduleKey, EvaluationResult],
    verbose: bool = True,
) -> Tuple[Schedule, EvaluationResult]:
    """
    Post-ALNS deterministic cleanup:
      1. Strips zero-duration batches left unused by the LP (eliminating wasted setups).
      2. Tests single-batch deletions to remove unprofitable forced minimum-run batches.
      3. Runs deterministic intra-shift sequence polishing, accepting strict LP improvements.
    """
    cur = copy.deepcopy(best)
    cur_sol = best_sol
    polished = 0

    # Pass 1: Prune zero-duration slots if LP-verified cost improves or stays equal
    pruned = copy.deepcopy(cur)
    changed = False
    for l in range(data.P):
        for t in range(data.S):
            new_run = [
                sku for k, sku in enumerate(pruned[l][t])
                if cur_sol.durations.get((l, t, k), 0.0) > 1e-5
            ]
            if len(new_run) != len(pruned[l][t]):
                pruned[l][t] = new_run
                changed = True
    if changed:
        pruned = sanitize_schedule(pruned, data)
        cand_sol = evaluate_schedule_lp(pruned, data, env, lp_cache)
        if cand_sol.feasible and cand_sol.total_cost <= cur_sol.total_cost + 1e-6:
            cur, cur_sol = pruned, cand_sol
            polished += 1

    # Pass 2: Deterministic single-batch drop check
    improved = True
    while improved:
        improved = False
        for l in range(data.P):
            for t in range(data.S):
                for k in range(len(cur[l][t])):
                    cand = copy.deepcopy(cur)
                    cand[l][t].pop(k)
                    cand = sanitize_schedule(cand, data)
                    cand_sol = evaluate_schedule_lp(cand, data, env, lp_cache)
                    if cand_sol.feasible and cand_sol.total_cost < cur_sol.total_cost - 1e-6:
                        cur, cur_sol = cand, cand_sol
                        polished += 1
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break

    # Pass 3: Deterministic intra-shift sequence polish on every (l, t)
    for l in range(data.P):
        for t in range(data.S):
            if len(cur[l][t]) < 2:
                continue
            cand = copy.deepcopy(cur)
            last_p, ended_p = _line_prev_state(cand, l, t, data)
            nxt = cand[l][t + 1][0] if (t + 1 < data.S and cand[l][t + 1]) else None
            lock = _can_direct_carry(cand[l][t][0], l, ended_p, t, data)
            cand[l][t] = _optimize_shift_sequence(cand[l][t], l, t, last_p, ended_p, nxt, data, lock)
            cand = sanitize_schedule(cand, data)
            cand_sol = evaluate_schedule_lp(cand, data, env, lp_cache)
            if cand_sol.feasible and cand_sol.total_cost < cur_sol.total_cost - 1e-6:
                cur, cur_sol = cand, cand_sol
                polished += 1

    if verbose and polished > 0:
        print(
            f"[Post-ALNS Polish] {polished} deterministic refinement(s) -> "
            f"Total={cur_sol.total_cost:,.2f}"
        )
    return cur, cur_sol


def optimize_alns(
    data: ProblemData,
    env: gp.Env,
    time_limit: float = TIME_LIMIT_SEC,
    seed: int = RANDOM_SEED,
    verbose: bool = True,
) -> Tuple[Schedule, EvaluationResult, Dict[str, Any]]:
    """
    Runs the complete three-stage ALNS + Exact Gurobi WLS LP matheuristic:
      - Stage 0: EOQ look-ahead & changeover line-affinity clustering
      - Stage 1: Multi-start constructive baseline evaluated via Gurobi LP
      - Stage 2: ALNS (8 operators, SA acceptance + stagnation reheating, LP memoization)
      - Final  : Deterministic post-ALNS cleanup
    Returns (best_schedule, best_eval_result, search_stats).
    """
    rng = random.Random(seed)
    t_start = time.perf_counter()
    lp_cache: Dict[ScheduleKey, EvaluationResult] = {}

    # --- Stage 0 & Multi-Start Stage 1 ---
    W = compute_lookahead_windows(data)
    best: Optional[Schedule] = None
    best_sol: Optional[EvaluationResult] = None

    for ms in range(max(1, N_MULTISTART)):
        jitter = 1e-4 if ms == 0 else 0.15
        noise = 0.0 if ms == 0 else 0.12
        pref_line = cluster_skus_to_lines(data, rng, jitter=jitter)
        cand = build_constructive_schedule(data, pref_line, W, rng=rng, noise_scale=noise)
        cand_sol = evaluate_schedule_lp(cand, data, env, lp_cache)
        if best_sol is None or (cand_sol.feasible and cand_sol.total_cost < best_sol.total_cost):
            best = copy.deepcopy(cand)
            best_sol = cand_sol

    assert best is not None and best_sol is not None
    stage1_cost = float(best_sol.total_cost)
    current = copy.deepcopy(best)
    cur_sol = best_sol

    if verbose:
        print(
            f"[Stage 1 Multi-Start ({N_MULTISTART} starts) | {time.perf_counter() - t_start:.2f}s] "
            f"Total={best_sol.total_cost:,.2f} "
            f"(CO={best_sol.co_cost:,.2f}, Prod={best_sol.prod_cost:,.2f}, "
            f"Hold={best_sol.hold_cost:,.2f}, Unmet={best_sol.unmet_cost:,.2f})"
        )

    # --- Stage 2: ALNS Loop ---
    operators = [
        ("prune_insert", _op_prune_and_insert_unmet),
        ("line_window", _op_line_window_destroy_repair),
        ("sku_campaign", _op_sku_campaign_consolidate),
        ("merge_carry", _op_merge_carryover),
        ("cross_line", _op_cross_line_swap),
        ("seq_polish", _op_shift_sequence_polish),
        ("drop_run", _op_drop_expensive_run),
        ("relocate", _op_relocate_batch),
    ]
    weights = [1.0] * len(operators)

    init_temp = max(1.0, 0.03 * best_sol.total_cost) if math.isfinite(best_sol.total_cost) else 100.0
    temp = init_temp
    cooling = 0.992

    iters = 0
    improvements = 0
    no_improve_iters = 0
    reheats = 0
    cache_hits = 0

    while (time.perf_counter() - t_start) < time_limit:
        iters += 1
        op_idx = rng.choices(range(len(operators)), weights=weights, k=1)[0]
        _, op_fn = operators[op_idx]

        cand = op_fn(current, cur_sol, data, rng)
        prev_cache_size = len(lp_cache)
        cand_sol = evaluate_schedule_lp(cand, data, env, lp_cache)
        if len(lp_cache) == prev_cache_size:
            cache_hits += 1

        if not cand_sol.feasible:
            weights[op_idx] = max(0.2, weights[op_idx] * 0.98)
            continue

        delta = cand_sol.total_cost - cur_sol.total_cost
        accept = (delta < -1e-6) or (
            temp > 1e-6 and rng.random() < math.exp(-max(0.0, delta) / temp)
        )

        if accept:
            current, cur_sol = cand, cand_sol
            if cand_sol.total_cost < best_sol.total_cost - 1e-6:
                best = copy.deepcopy(cand)
                best_sol = cand_sol
                improvements += 1
                no_improve_iters = 0
                weights[op_idx] = min(10.0, weights[op_idx] + 0.6)
                if verbose:
                    print(
                        f"  [Iter {iters:4d} | {time.perf_counter() - t_start:5.2f}s | {operators[op_idx][0]:<12s}] "
                        f"New Best={best_sol.total_cost:,.2f} "
                        f"(CO={best_sol.co_cost:,.2f}, Hold={best_sol.hold_cost:,.2f}, Unmet={best_sol.unmet_cost:,.2f})"
                    )
            else:
                no_improve_iters += 1
                weights[op_idx] = min(10.0, weights[op_idx] + 0.1)
        else:
            no_improve_iters += 1
            weights[op_idx] = max(0.2, weights[op_idx] * 0.995)

        temp = max(1e-3, temp * cooling)

        # Stagnation-triggered SA reheating + reset to incumbent
        if no_improve_iters >= REHEAT_STAGNATION:
            current = copy.deepcopy(best)
            cur_sol = best_sol
            temp = max(1.0, 0.5 * init_temp)
            no_improve_iters = 0
            reheats += 1

    # --- Post-ALNS Deterministic Polish ---
    best, best_sol = polish_final_schedule(best, best_sol, data, env, lp_cache, verbose=verbose)

    elapsed = time.perf_counter() - t_start
    stats = {
        "stage1_cost": stage1_cost,
        "iterations": iters,
        "improvements": improvements,
        "reheats": reheats,
        "unique_lps": len(lp_cache),
        "cache_hits": cache_hits,
        "elapsed_sec": elapsed,
    }

    if verbose:
        print(
            f"[ALNS Done | {iters} iters, {improvements} improvements, "
            f"{reheats} reheats, {len(lp_cache)} unique LPs ({cache_hits} cache hits), "
            f"{elapsed:.2f}s]"
        )
    return best, best_sol, stats


# =============================================================================
# 7. INDEPENDENT SOLUTION VALIDATOR MODULE
# =============================================================================

@dataclass
class ValidationReport:
    """Audit result returned by the independent feasibility validator."""
    is_feasible: bool
    checks_passed: List[str] = field(default_factory=list)
    violations: List[str] = field(default_factory=list)
    recalculated_costs: Dict[str, float] = field(default_factory=dict)


def validate_solution(
    seq: Schedule,
    sol: EvaluationResult,
    data: ProblemData,
    tol: float = 1e-4,
) -> ValidationReport:
    """
    Independently verifies ALL hard scheduling, changeover, time-window, batch-size,
    carry-over, inventory-balance, and objective-accounting constraints from raw data.
    """
    report = ValidationReport(is_feasible=True)
    violations = report.violations

    if not sol.feasible:
        violations.append("Solution is flagged infeasible (sol.feasible == False).")
        report.is_feasible = False
        return report

    I, S, P = data.I, data.S, data.P

    # 1. Structural key consistency between discrete schedule and LP output dicts
    expected_keys = {
        (l, t, k) for l in range(P) for t in range(S) for k in range(len(seq[l][t]))
    }
    if set(sol.starts.keys()) != expected_keys or set(sol.durations.keys()) != expected_keys:
        violations.append("Slot key mismatch between discrete schedule `seq` and continuous solution dicts.")

    # 2. Sequencing, eligibility, time windows, durations, changeovers, and carry-over rules
    recalc_co_cost = 0.0
    recalc_prod_cost = 0.0
    prod_matrix = np.zeros((I, S), dtype=float)

    for l in range(P):
        last_produced: Optional[int] = data.init_sku[l]
        ended_prev_shift: Optional[int] = data.init_sku[l]
        prev_shift_end_time: Optional[float] = None

        for t in range(S):
            run = seq[l][t]
            if not run:
                if abs(sol.shift_co_time[l, t]) > tol:
                    violations.append(
                        f"L{l+1} S{t+1}: idle shift has nonzero shift_co_time={sol.shift_co_time[l,t]:.3f}"
                    )
                ended_prev_shift = None
                prev_shift_end_time = None
                continue

            cur_prev = last_produced
            shift_co_accum = 0.0
            prev_end_in_shift: Optional[float] = None

            for k, sku in enumerate(run):
                # 2a. No consecutive duplicate SKUs
                if k > 0 and run[k - 1] == sku:
                    violations.append(f"L{l+1} S{t+1} slot {k}: consecutive duplicate SKU {sku+1}.")

                # 2b. Carry-over and changeover parameters
                is_carry = (k == 0 and _can_direct_carry(sku, l, ended_prev_shift, t, data))
                if sol.carry_flags.get((l, t, k), False) != is_carry:
                    violations.append(f"L{l+1} S{t+1} slot {k} (SKU {sku+1}): carry_flag mismatch.")

                if is_carry:
                    st, sc, min_d = 0.0, 0.0, 0.0
                else:
                    st = 0.0 if cur_prev is None else float(data.tau[cur_prev, sku, l, t])
                    sc = 0.0 if cur_prev is None else float(data.C[cur_prev, sku, l, t])
                    min_d = float(data.alp[sku, l, t])

                shift_co_accum += st
                recalc_co_cost += sc

                # 2c. Production rate & batch duration bounds
                rate = float(data.Pr[sku, l, t])
                max_d = float(data.bet[sku, l, t])
                if rate <= 0.0:
                    violations.append(f"L{l+1} S{t+1} slot {k}: SKU {sku+1} has non-positive rate Pr={rate}.")

                start_t = sol.starts.get((l, t, k), -1.0)
                dur_t = sol.durations.get((l, t, k), -1.0)
                end_t = start_t + dur_t
                qty_t = sol.quantities.get((l, t, k), -1.0)

                if dur_t < min_d - tol or dur_t > max_d + tol:
                    violations.append(
                        f"L{l+1} S{t+1} slot {k} (SKU {sku+1}): duration {dur_t:.3f} outside "
                        f"[{min_d:.3f}, {max_d:.3f}]."
                    )

                # 2d. Shift bounds & time-window containment
                if start_t < -tol or end_t > data.shift_len + tol:
                    violations.append(
                        f"L{l+1} S{t+1} slot {k} (SKU {sku+1}): [{start_t:.2f}, {end_t:.2f}] "
                        f"exceeds shift [0, {data.shift_len:.0f}]."
                    )

                ivs = data.win_intervals[sku][l][t]
                in_any_window = any((start_t >= lo - tol and end_t <= hi + tol) for lo, hi in ivs)
                if not in_any_window:
                    violations.append(
                        f"L{l+1} S{t+1} slot {k} (SKU {sku+1}): [{start_t:.2f}, {end_t:.2f}] "
                        f"not contained in any valid window {ivs}."
                    )

                # 2e. Non-overlap & sequence-dependent changeover timing
                if k == 0:
                    if start_t < st - tol:
                        violations.append(
                            f"L{l+1} S{t+1} slot 0 (SKU {sku+1}): start {start_t:.2f} < initial setup {st:.2f}."
                        )
                else:
                    assert prev_end_in_shift is not None
                    if start_t < prev_end_in_shift + st - tol:
                        violations.append(
                            f"L{l+1} S{t+1} slot {k} (SKU {sku+1}): overlap/setup violation "
                            f"(prev_end={prev_end_in_shift:.2f} + tau={st:.2f} > start={start_t:.2f})."
                        )

                # 2f. Strict boundary carry-over pinning check (if enabled)
                if data.strict_boundary_carryover and is_carry:
                    if abs(start_t) > tol:
                        violations.append(
                            f"L{l+1} S{t+1} slot 0 (SKU {sku+1}): strict carry-over start={start_t:.3f} != 0."
                        )
                    if t > 0 and prev_shift_end_time is not None:
                        if abs(prev_shift_end_time - data.shift_len) > tol:
                            violations.append(
                                f"L{l+1} S{t}: strict carry-over prev shift ended at "
                                f"{prev_shift_end_time:.3f} != {data.shift_len:.1f}."
                            )

                # 2g. Quantity & production cost consistency
                expected_qty = dur_t * rate
                if abs(qty_t - expected_qty) > tol * max(1.0, expected_qty):
                    violations.append(
                        f"L{l+1} S{t+1} slot {k}: qty={qty_t:.3f} != dur*Pr={expected_qty:.3f}."
                    )
                prod_matrix[sku, t] += expected_qty
                recalc_prod_cost += expected_qty * float(data.Cp[sku, l, t])

                prev_end_in_shift = end_t
                cur_prev = sku

            if abs(shift_co_accum - sol.shift_co_time[l, t]) > tol:
                violations.append(
                    f"L{l+1} S{t+1}: shift_co_time mismatch ({sol.shift_co_time[l,t]:.2f} vs {shift_co_accum:.2f})."
                )

            last_produced = run[-1]
            ended_prev_shift = run[-1]
            prev_shift_end_time = prev_end_in_shift

    # 3. Inventory balance & variable bounds across all (SKU, shift)
    for i in range(I):
        for t in range(S):
            inv_it = float(sol.inventory[i, t])
            unmet_it = float(sol.unmet[i, t])
            dem_it = float(data.d[i, t])

            if inv_it < -tol:
                violations.append(f"SKU {i+1} S{t+1}: negative inventory {inv_it:.4f}.")
            if unmet_it < -tol:
                violations.append(f"SKU {i+1} S{t+1}: negative unmet demand {unmet_it:.4f}.")
            if data.lost_sales and unmet_it > dem_it + tol:
                violations.append(
                    f"SKU {i+1} S{t+1}: lost sales unmet {unmet_it:.3f} > demand {dem_it:.3f}."
                )

            if t == 0:
                lhs = float(data.init_inv[i]) + prod_matrix[i, 0] + unmet_it - inv_it
            elif data.lost_sales:
                lhs = float(sol.inventory[i, t - 1]) + prod_matrix[i, t] + unmet_it - inv_it
            else:
                lhs = (
                    float(sol.inventory[i, t - 1])
                    - float(sol.unmet[i, t - 1])
                    + prod_matrix[i, t]
                    + unmet_it
                    - inv_it
                )

            if abs(lhs - dem_it) > tol * max(1.0, dem_it):
                violations.append(
                    f"SKU {i+1} S{t+1}: inventory balance violation (LHS={lhs:.4f} vs d={dem_it:.4f})."
                )

    # 4. Exact objective cost reconciliation
    recalc_hold_cost = float(np.sum(sol.inventory * data.Ci))
    recalc_unmet_cost = float(np.sum(sol.unmet * data.Cu))
    recalc_total = recalc_co_cost + recalc_prod_cost + recalc_hold_cost + recalc_unmet_cost

    report.recalculated_costs = {
        "co_cost": recalc_co_cost,
        "prod_cost": recalc_prod_cost,
        "hold_cost": recalc_hold_cost,
        "unmet_cost": recalc_unmet_cost,
        "total_cost": recalc_total,
    }

    cost_tol = max(1e-2, 1e-5 * max(1.0, recalc_total))
    if abs(recalc_total - sol.total_cost) > cost_tol:
        violations.append(
            f"Total cost mismatch: reported={sol.total_cost:,.4f} vs audited={recalc_total:,.4f}."
        )

    if not violations:
        report.is_feasible = True
        report.checks_passed = [
            "No consecutive duplicate SKUs",
            "SKU eligibility & production rate checks",
            "Time-window [a, b] and shift [0, L] containment",
            "Minimum (alp) & maximum (bet) batch duration bounds",
            "Intra-shift non-overlap & sequence-dependent changeover times (tau)",
            "Shift-boundary carry-over rules" + (" (Strict 1440->0)" if data.strict_boundary_carryover else " (Flexible)"),
            "Production quantity (qty = dur * Pr) consistency",
            "Multi-shift inventory balance & bounds (" + ("Lost Sales" if data.lost_sales else "Backorders") + ")",
            "Exact total & component cost reconciliation",
        ]
    else:
        report.is_feasible = False

    return report


def print_validation_report(report: ValidationReport) -> None:
    """Prints a readable audit summary of the validator checks."""
    print("\n================ FEASIBILITY VALIDATION ================")
    if report.is_feasible:
        print("  STATUS: PASS (ALL CONSTRAINTS INDEPENDENTLY VERIFIED)")
        for chk in report.checks_passed:
            print(f"    [OK] {chk}")
    else:
        print(f"  STATUS: FAIL ({len(report.violations)} violation(s) detected)")
        for v in report.violations[:20]:
            print(f"    [FAIL] {v}")
        if len(report.violations) > 20:
            print(f"    ... and {len(report.violations) - 20} more violations.")


# =============================================================================
# 8. GANTT CHART VISUALIZATION MODULE
# =============================================================================

def plot_gantt_chart(
    seq: Schedule,
    sol: EvaluationResult,
    data: ProblemData,
    instance_label: str = "",
    report: Optional[ValidationReport] = None,
    save_path: Optional[str] = None,
    show: bool = False,
    verbose: bool = True,
) -> None:
    """
    Renders a multi-line, multi-shift Gantt chart showing:
      - Color-coded SKU production batches across the continuous horizon [0, S * shift_len]
      - Hatched gray sequence-dependent changeover blocks immediately before batches
      - `[CONT]` carry-over indicators with bold black borders
      - Vertical dashed shift dividers and a header summarizing costs, fill rate, and validity
    """
    try:
        import matplotlib
        if not show:
            matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        if verbose:
            print("[Warning] matplotlib is not installed. Run `pip install matplotlib` for Gantt charts.")
        return

    if not sol.feasible:
        if verbose:
            print("[Warning] Cannot plot Gantt chart for an infeasible solution.")
        return

    I, S, P = data.I, data.S, data.P
    L = data.shift_len
    horizon = S * L

    cmap_name = "tab10" if I <= 10 else "tab20"
    cmap = plt.get_cmap(cmap_name)
    sku_colors = [cmap(i % cmap.N) for i in range(I)]

    fig_w = max(12.0, min(26.0, 4.2 * S))
    fig_h = max(4.5, 1.45 * P + 2.4)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    bar_h = 0.56

    # Alternating shift shading and dashed shift boundary lines
    for t in range(S):
        if t % 2 == 1:
            ax.axvspan(t * L, (t + 1) * L, color="#f3f5f8", zorder=0)
        if t > 0:
            ax.axvline(t * L, color="#444444", linestyle="--", linewidth=1.2, zorder=2)

    # Plot changeover blocks and production batches per (line, shift)
    for l in range(P):
        y_center = P - 1 - l  # Line 1 on top, Line P at bottom

        for t in range(S):
            offset = t * L
            for k, sku in enumerate(seq[l][t]):
                st_local = sol.starts.get((l, t, k), 0.0)
                dur = sol.durations.get((l, t, k), 0.0)
                qty = sol.quantities.get((l, t, k), 0.0)
                co_t = sol.slot_co_time.get((l, t, k), 0.0)
                is_carry = sol.carry_flags.get((l, t, k), False)

                g_start = offset + st_local

                # Hatched changeover bar immediately before the batch
                if co_t > 1e-4:
                    co_start = max(offset, g_start - co_t)
                    co_width = g_start - co_start
                    if co_width > 1e-4:
                        ax.barh(
                            y=y_center,
                            width=co_width,
                            left=co_start,
                            height=bar_h * 0.72,
                            color="#d0d5dd",
                            edgecolor="#667085",
                            hatch="///",
                            linewidth=0.8,
                            zorder=3,
                        )

                # Production batch bar
                if dur > 1e-4:
                    edge_col = "#111111" if is_carry else "#2b2b2b"
                    edge_lw = 2.0 if is_carry else 0.9
                    ax.barh(
                        y=y_center,
                        width=dur,
                        left=g_start,
                        height=bar_h,
                        color=sku_colors[sku],
                        edgecolor=edge_col,
                        linewidth=edge_lw,
                        alpha=0.92,
                        zorder=4,
                    )

                    rel_width = dur / max(1.0, horizon)
                    tag = " [CONT]" if is_carry else ""
                    if rel_width >= 0.085:
                        lbl = f"SKU {sku + 1}{tag}\n{dur:.0f}m | {qty:.0f}u"
                        ax.text(
                            g_start + dur / 2.0, y_center, lbl,
                            ha="center", va="center", fontsize=8, fontweight="bold",
                            color="white", zorder=5,
                        )
                    elif rel_width >= 0.045:
                        lbl = f"S{sku + 1}" + ("*" if is_carry else "")
                        ax.text(
                            g_start + dur / 2.0, y_center, lbl,
                            ha="center", va="center", fontsize=7.5, fontweight="bold",
                            color="white", zorder=5,
                        )

    # Shift header labels along the top
    for t in range(S):
        ax.text(
            t * L + L / 2.0, P - 0.35, f"Shift {t + 1}",
            ha="center", va="bottom", fontsize=10, fontweight="bold", color="#222222",
        )

    # Axes & ticks
    ax.set_xlim(0.0, horizon)
    ax.set_ylim(-0.6, P - 0.15)
    ax.set_yticks([P - 1 - l for l in range(P)])
    ax.set_yticklabels([f"Line {l + 1}" for l in range(P)], fontsize=10, fontweight="bold")

    tick_step = 360.0 if S <= 4 else 720.0
    ticks = np.arange(0.0, horizon + 1e-6, tick_step)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{int(x)}m" for x in ticks], fontsize=8.5)
    ax.set_xlabel("Planning Horizon (minutes)", fontsize=10, fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=1)

    # Legend
    handles = [
        mpatches.Patch(facecolor=sku_colors[i], edgecolor="#2b2b2b", label=f"SKU {i + 1}")
        for i in range(I)
    ]
    handles.append(
        mpatches.Patch(facecolor="#d0d5dd", edgecolor="#667085", hatch="///", label="Changeover")
    )
    handles.append(
        mpatches.Patch(facecolor="white", edgecolor="#111111", linewidth=2.0, label="Carry-over [CONT]")
    )
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=min(len(handles), 8),
        frameon=True,
        fontsize=8.5,
    )

    # Title with instance name, validation badge, and KPI breakdown
    total_dem = float(np.sum(data.d))
    total_unmet = float(np.sum(sol.unmet))
    fill_rate = 100.0 * (1.0 - total_unmet / max(1e-9, total_dem))
    val_str = ""
    if report is not None:
        val_str = " | VALIDATED FEASIBLE" if report.is_feasible else " | VALIDATION FAILED"
    name_prefix = f"{instance_label} — " if instance_label else ""

    ax.set_title(
        f"{name_prefix}Parallel-Line Batch Schedule (ALNS + Gurobi WLS){val_str}\n"
        f"Total=${sol.total_cost:,.2f}  "
        f"(CO=${sol.co_cost:,.2f}, Prod=${sol.prod_cost:,.2f}, "
        f"Hold=${sol.hold_cost:,.2f}, Unmet=${sol.unmet_cost:,.2f})  |  Fill={fill_rate:.2f}%",
        fontsize=11,
        fontweight="bold",
        pad=14,
    )

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=180, bbox_inches="tight")
        if verbose:
            print(f"[Gantt] Saved Gantt chart to {os.path.abspath(save_path)}")
    if show:
        plt.show()
    else:
        plt.close(fig)


# =============================================================================
# 9. CONSOLE REPORTING & OPTIONAL .MAT EXPORT
# =============================================================================

def print_schedule_summary(
    seq: Schedule, sol: EvaluationResult, data: ProblemData, all_shifts: bool = True
) -> None:
    """Prints cost breakdown, fill rate, and per-line shift-by-shift batch timing."""
    print("\n================ COST SUMMARY ================")
    print(f"  Changeover Cost : {sol.co_cost:14,.2f}")
    print(f"  Production Cost : {sol.prod_cost:14,.2f}")
    print(f"  Holding Cost    : {sol.hold_cost:14,.2f}")
    print(f"  Unmet Cost      : {sol.unmet_cost:14,.2f}")
    print("  --------------------------------------------")
    print(f"  TOTAL COST      : {sol.total_cost:14,.2f}")
    total_dem = float(np.sum(data.d))
    total_unmet = float(np.sum(sol.unmet))
    fill_rate = 100.0 * (1.0 - total_unmet / max(1e-9, total_dem))
    print(f"  Demand Fill Rate: {fill_rate:13.2f}%  (Unmet={total_unmet:,.1f} / {total_dem:,.1f})")

    n_show = data.S if all_shifts else min(5, data.S)
    print(f"\n================ SCHEDULE (Shifts 1..{n_show}) ================")
    for l in range(data.P):
        print(f"\nLine {l + 1}:")
        for t in range(n_show):
            entries = []
            for k, sku in enumerate(seq[l][t]):
                st = sol.starts.get((l, t, k), 0.0)
                dur = sol.durations.get((l, t, k), 0.0)
                en = st + dur
                qty = sol.quantities.get((l, t, k), 0.0)
                tag = "[CONT]" if sol.carry_flags.get((l, t, k), False) else ""
                entries.append(f"SKU{sku + 1}{tag}[{st:.0f}-{en:.0f}m, dur={dur:.1f}m, q={qty:.1f}]")
            line_str = " -> ".join(entries) if entries else "[IDLE]"
            print(f"  Shift {t + 1:2d} (CO={sol.shift_co_time[l, t]:5.1f}m): {line_str}")


def save_solution_mat(
    out_path: str, seq: Schedule, sol: EvaluationResult, data: ProblemData, verbose: bool = True
) -> None:
    """Exports numeric solution arrays back to MATLAB .mat format."""
    prod_qty = np.zeros((data.I, data.S, data.P), dtype=float)
    prod_dur = np.zeros((data.I, data.S, data.P), dtype=float)
    for (l, t, k), dur in sol.durations.items():
        sku = seq[l][t][k]
        prod_dur[sku, t, l] += dur
        prod_qty[sku, t, l] += sol.quantities[(l, t, k)]

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    sio.savemat(
        out_path,
        {
            "total_cost": sol.total_cost,
            "co_cost": sol.co_cost,
            "prod_cost": sol.prod_cost,
            "hold_cost": sol.hold_cost,
            "unmet_cost": sol.unmet_cost,
            "inventory": sol.inventory,
            "unmet": sol.unmet,
            "prod_qty": prod_qty,
            "prod_dur": prod_dur,
            "shift_co_time": sol.shift_co_time,
        },
    )
    if verbose:
        print(f"\nSaved solution to {out_path}")


# =============================================================================
# 10. PARALLEL BATCH RUNNER (4 WORKERS x 300s, GANTT -> results_Sens_nodep, CSV)
# =============================================================================

_WORKER_ENV: Optional[gp.Env] = None  # Persistent Gurobi WLS Env inside each worker process

CSV_FIELDS: List[str] = [
    "index",
    "instance",
    "mat_file",
    "I",
    "P",
    "S",
    "status",
    "validated_feasible",
    "stage1_cost",
    "total_cost",
    "co_cost",
    "prod_cost",
    "hold_cost",
    "unmet_cost",
    "fill_rate_pct",
    "total_demand",
    "total_unmet",
    "alns_iters",
    "alns_improvements",
    "unique_lps",
    "runtime_sec",
    "gantt_path",
    "error",
]


def _cleanup_worker_env() -> None:
    """Disposes the worker's Gurobi WLS environment cleanly when the child process exits."""
    global _WORKER_ENV
    if _WORKER_ENV is not None:
        try:
            _WORKER_ENV.dispose()
        except Exception:
            pass
        _WORKER_ENV = None


def _init_worker(wls_access_id: str, wls_secret: str, wls_license_id: int) -> None:
    """
    Runs once per worker process (4 times total for MAX_WORKERS=4):
      - Forces headless Matplotlib 'Agg' backend for crash-free parallel PNG saving.
      - Opens ONE reusable Gurobi WLS environment for all instances assigned to this worker.
    """
    global _WORKER_ENV
    os.environ["MPLBACKEND"] = "Agg"
    _WORKER_ENV = create_gurobi_wls_env(
        wls_access_id=wls_access_id,
        wls_secret=wls_secret,
        license_id=wls_license_id,
        quiet=True,
    )
    atexit.register(_cleanup_worker_env)


def _solve_single_worker_task(task: Dict[str, Any]) -> Dict[str, Any]:
    """
    Executes load -> ALNS+Gurobi LP -> validate -> save Gantt PNG for one instance
    inside a worker process, returning a dictionary row for CSV output.
    """
    idx: int = task["index"]
    raw_name: str = task["raw_name"]
    mat_path: str = task["mat_path"]
    out_dir: str = task["out_dir"]
    time_limit: float = task["time_limit"]
    shift_len: float = task["shift_len"]
    lost_sales: bool = task["lost_sales"]
    strict_carry: bool = task["strict_carry"]
    seed: int = task["seed"]
    save_mat: bool = task["save_mat"]

    stem = Path(mat_path).stem
    gantt_path = str(Path(out_dir) / f"gantt_{stem}.png")
    t0 = time.perf_counter()

    row: Dict[str, Any] = {
        "index": idx,
        "instance": raw_name,
        "mat_file": os.path.basename(mat_path),
        "I": "",
        "P": "",
        "S": "",
        "status": "ERROR",
        "validated_feasible": False,
        "stage1_cost": "",
        "total_cost": "",
        "co_cost": "",
        "prod_cost": "",
        "hold_cost": "",
        "unmet_cost": "",
        "fill_rate_pct": "",
        "total_demand": "",
        "total_unmet": "",
        "alns_iters": "",
        "alns_improvements": "",
        "unique_lps": "",
        "runtime_sec": 0.0,
        "gantt_path": "",
        "error": "",
    }

    try:
        assert _WORKER_ENV is not None, "Worker Gurobi WLS Env was not initialized."

        # 1. Load .mat instance
        data = load_mat_data(
            mat_path,
            shift_len=shift_len,
            lost_sales=lost_sales,
            strict_boundary_carryover=strict_carry,
            verbose=False,
        )
        row["I"], row["P"], row["S"] = data.I, data.P, data.S

        # 2. Run ALNS + Exact Gurobi WLS LP
        best_seq, best_sol, stats = optimize_alns(
            data,
            env=_WORKER_ENV,
            time_limit=time_limit,
            seed=seed,
            verbose=False,
        )
        row["runtime_sec"] = round(time.perf_counter() - t0, 2)
        row["alns_iters"] = stats["iterations"]
        row["alns_improvements"] = stats["improvements"]
        row["unique_lps"] = stats["unique_lps"]
        if math.isfinite(stats["stage1_cost"]):
            row["stage1_cost"] = round(float(stats["stage1_cost"]), 4)

        if not best_sol.feasible:
            row["status"] = "INFEASIBLE"
            row["error"] = "No feasible schedule found."
            return row

        # 3. Independently validate feasibility and exact cost reconciliation
        report = validate_solution(best_seq, best_sol, data)

        # 4. Save Gantt chart into results_Sens_nodep/
        plot_gantt_chart(
            best_seq,
            best_sol,
            data,
            instance_label=stem,
            report=report,
            save_path=gantt_path,
            show=False,
            verbose=False,
        )

        # 5. Optional .mat solution export
        if save_mat:
            sol_mat_path = str(Path(out_dir) / f"solution_{stem}.mat")
            save_solution_mat(sol_mat_path, best_seq, best_sol, data, verbose=False)

        # 6. Fill objective and fill-rate columns
        total_dem = float(np.sum(data.d))
        total_unmet = float(np.sum(best_sol.unmet))
        fill_rate = 100.0 * (1.0 - total_unmet / max(1e-9, total_dem))

        row.update({
            "status": "OK" if report.is_feasible else "VALIDATION_FAILED",
            "validated_feasible": report.is_feasible,
            "total_cost": round(float(best_sol.total_cost), 4),
            "co_cost": round(float(best_sol.co_cost), 4),
            "prod_cost": round(float(best_sol.prod_cost), 4),
            "hold_cost": round(float(best_sol.hold_cost), 4),
            "unmet_cost": round(float(best_sol.unmet_cost), 4),
            "fill_rate_pct": round(fill_rate, 4),
            "total_demand": round(total_dem, 4),
            "total_unmet": round(total_unmet, 4),
            "gantt_path": gantt_path,
            "error": "; ".join(report.violations[:3]) if not report.is_feasible else "",
        })
        return row

    except Exception as exc:
        row["runtime_sec"] = round(time.perf_counter() - t0, 2)
        row["status"] = "ERROR"
        row["error"] = f"{type(exc).__name__}: {exc}"
        print(f"[Worker Error] {raw_name}: {exc}\n{traceback.format_exc(limit=3)}")
        return row


def read_instance_list(txt_path: str, data_dir: str) -> List[Tuple[int, str, str]]:
    """
    Reads instance names from `txt_path` (one per line; ignores blanks and `#` comments).
    Appends `.mat` automatically if omitted and resolves relative paths against `data_dir`.
    """
    p = Path(txt_path)
    if not p.exists():
        raise FileNotFoundError(f"Instance list file not found: {p.resolve()}")

    entries: List[Tuple[int, str, str]] = []
    base_dir = Path(data_dir)

    with p.open("r", encoding="utf-8") as f:
        for line in f:
            clean = line.strip()
            if not clean or clean.startswith("#"):
                continue

            candidate = Path(clean)
            if candidate.suffix.lower() != ".mat":
                candidate = candidate.with_suffix(".mat")

            resolved = candidate if candidate.is_absolute() else (base_dir / candidate)
            entries.append((len(entries) + 1, clean, str(resolved)))

    if not entries:
        raise ValueError(f"No instance names found in {txt_path}.")
    return entries


def write_results_csv(csv_path: Path, rows_by_index: Dict[int, Dict[str, Any]]) -> None:
    """
    Writes all completed rows sorted in original .txt order using an atomic file swap
    so the CSV stays intact even if the batch is interrupted mid-run.
    """
    tmp_path = csv_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for idx in sorted(rows_by_index.keys()):
            writer.writerow(rows_by_index[idx])
    os.replace(tmp_path, csv_path)


def run_batch(args: argparse.Namespace) -> None:
    """Runs all instances listed in args.list across args.workers parallel processes."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = Path(args.csv)
    if not csv_path.is_absolute() and csv_path.parent == Path("."):
        csv_path = out_dir / csv_path

    instances = read_instance_list(args.list, args.data_dir)
    n_total = len(instances)

    print("=" * 82)
    print(f"Batch Run  : {n_total} instances from '{args.list}'")
    print(f"Parallel   : {args.workers} workers | Budget: {args.time:.1f}s per instance")
    print(f"Model      : {'Lost Sales' if not args.backorder else 'Backorders'} | "
          f"Carry-over: {'Strict (1440->0)' if args.strict_carry else 'Flexible'}")
    print(f"Output Dir : {out_dir.resolve()}")
    print(f"CSV Output : {csv_path.resolve()}")
    print("=" * 82)

    tasks: List[Dict[str, Any]] = [
        {
            "index": idx,
            "raw_name": raw_name,
            "mat_path": mat_path,
            "out_dir": str(out_dir),
            "time_limit": args.time,
            "shift_len": SHIFT_LENGTH,
            "lost_sales": not args.backorder,
            "strict_carry": args.strict_carry,
            "seed": args.seed,
            "save_mat": args.save_mat,
        }
        for idx, raw_name, mat_path in instances
    ]

    t_batch_start = time.perf_counter()
    results_by_index: Dict[int, Dict[str, Any]] = {}
    completed = 0

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(args.wls_access_id, args.wls_secret, args.wls_license_id),
    ) as pool:
        future_to_task = {pool.submit(_solve_single_worker_task, t): t for t in tasks}

        for fut in as_completed(future_to_task):
            completed += 1
            res = fut.result()
            results_by_index[res["index"]] = res

            # Incrementally persist CSV after every finished instance
            write_results_csv(csv_path, results_by_index)

            cost_str = f"{res['total_cost']:,.2f}" if isinstance(res["total_cost"], (int, float)) else "N/A"
            fill_str = f"{res['fill_rate_pct']:.2f}%" if isinstance(res["fill_rate_pct"], (int, float)) else "N/A"
            print(
                f"[{completed:2d}/{n_total}] #{res['index']:02d} {res['mat_file']:<28s} | "
                f"{res['status']:<10s} | Total={cost_str:>12s} | Fill={fill_str:>7s} | "
                f"{res['runtime_sec']:6.1f}s"
            )

    total_wall = time.perf_counter() - t_batch_start
    n_ok = sum(1 for r in results_by_index.values() if r["status"] == "OK")
    n_fail = n_total - n_ok

    print("=" * 82)
    print(f"Batch Complete in {total_wall / 60.0:.2f} min | Passed: {n_ok}/{n_total} | Failed/Errors: {n_fail}")
    print(f"Gantt charts saved in : {out_dir.resolve()}")
    print(f"Objective CSV saved to: {csv_path.resolve()}")
    print("=" * 82)


def run_single(args: argparse.Namespace) -> None:
    """Runs one .mat file with full verbose ALNS progress, audit report, and Gantt chart."""
    mat_path = args.single
    if args.inspect:
        inspect_mat(mat_path)
        return

    data = load_mat_data(
        mat_path,
        shift_len=SHIFT_LENGTH,
        lost_sales=(not args.backorder),
        strict_boundary_carryover=args.strict_carry,
        verbose=True,
    )

    env = create_gurobi_wls_env(
        wls_access_id=args.wls_access_id,
        wls_secret=args.wls_secret,
        license_id=args.wls_license_id,
        quiet=False,
    )
    try:
        best_seq, best_sol, _ = optimize_alns(
            data, env=env, time_limit=args.time, seed=args.seed, verbose=True
        )
    finally:
        env.dispose()

    print_schedule_summary(best_seq, best_sol, data, all_shifts=PRINT_ALL_SHIFTS)

    report = validate_solution(best_seq, best_sol, data)
    print_validation_report(report)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(mat_path).stem
    gantt_path = str(out_dir / f"gantt_{stem}.png")
    plot_gantt_chart(
        best_seq,
        best_sol,
        data,
        instance_label=stem,
        report=report,
        save_path=gantt_path,
        show=args.show_gantt,
        verbose=True,
    )

    if args.save_mat:
        save_solution_mat(str(out_dir / f"solution_{stem}.mat"), best_seq, best_sol, data, verbose=True)


# =============================================================================
# 11. CLI ENTRY POINT
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="ALNS + Exact Gurobi WLS Batch Scheduling & Lot-Sizing Solver"
    )
    # Batch vs. single-file mode
    parser.add_argument("--list", type=str, default=INSTANCES_TXT, help="Text file listing .mat instance names")
    parser.add_argument("--data-dir", type=str, default=DATA_DIR, help="Directory containing the .mat files")
    parser.add_argument("--single", type=str, default=None, help="Run a single .mat file instead of batch mode")
    parser.add_argument("--inspect", action="store_true", default=False, help="Inspect --single .mat variables and exit")

    # Output & parallel runtime settings
    parser.add_argument("--out-dir", type=str, default=OUTPUT_DIR, help="Folder for Gantt PNGs and CSV (default: results_Sens_nodep)")
    parser.add_argument("--csv", type=str, default=CSV_FILENAME, help="CSV summary filename")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS, help="Parallel instances to run (default: 4)")
    parser.add_argument("--time", type=float, default=TIME_LIMIT_SEC, help="ALNS seconds per instance (default: 300)")

    # Model & output options
    parser.add_argument("--backorder", action="store_true", default=(not LOST_SALES), help="Use backorders instead of lost sales")
    parser.add_argument("--strict-carry", action="store_true", default=STRICT_BOUNDARY_CARRYOVER, help="Require strict 1440->0 carry-over")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed")
    parser.add_argument("--save-mat", action="store_true", default=SAVE_SOLUTION_MAT, help="Also export .mat solution files")
    parser.add_argument("--show-gantt", action="store_true", default=SHOW_GANTT_WINDOW, help="Show interactive Gantt in --single mode")

    # Optional CLI overrides for Gurobi WLS credentials
    parser.add_argument("--wls-access-id", type=str, default=GUROBI_WLS_ACCESS_ID, help="Gurobi WLS Access ID")
    parser.add_argument("--wls-secret", type=str, default=GUROBI_WLS_SECRET, help="Gurobi WLS Secret")
    parser.add_argument("--wls-license-id", type=int, default=GUROBI_WLS_LICENSE_ID, help="Gurobi WLS License ID")

    args, _ = parser.parse_known_args()

    if args.single:
        run_single(args)
    else:
        run_batch(args)


if __name__ == "__main__":
    main()
"""
Parallel-Line Batch Scheduling & Lot-Sizing Matheuristic (with SKU Interdependencies)
(ALNS + Exact Gurobi WLS LP + Elastic LP Repair + Validator + Gantt + Batch Runner)
====================================================================================
Implements exact intra-shift interdependency constraints (34)-(44) inside the
lower-level Gurobi LP and independent feasibility validator.
"""

from __future__ import annotations

import argparse
import atexit
import copy
import csv
import heapq
import math
import os
import random
import time
import traceback
from collections import deque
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
INSTANCES_TXT: str = "instances_list_dep.txt"  # .txt file listing .mat instance names
DATA_DIR: str = "."                            # Folder containing the .mat files
OUTPUT_DIR: str = "results_Sens_dep"           # Output folder for all Gantt charts and CSV summary
CSV_FILENAME: str = "results_summary.csv"      # CSV file written inside OUTPUT_DIR
MAX_WORKERS: int = 4                           # Number of instances solved in parallel
TIME_LIMIT_SEC: float = 600.0                  # ALNS time budget per instance (seconds)

# --- Problem Model Settings ---
SHIFT_LENGTH: float = 1440.0                   # Shift duration in minutes (0 to 1440)
LOST_SALES: bool = True                        # True = unmet demand is lost; False = backordered
STRICT_BOUNDARY_CARRYOVER: bool = False
# If True : Carry-over requires prev shift's last batch to end at 1440 and next to start at 0.
# If False: Continuing the last SKU from shift t-1 into slot 0 of shift t gets
#           0 changeover time/cost and 0 min batch time within its valid [a, b] window.

# Orientation of `m` and `cr` inside the .mat file:
#   "succ_pred" : m[row, col] > 0 means col is predecessor of row (m[succ, pred], cr[succ, pred])
#   "pred_succ" : m[row, col] > 0 means row is predecessor of col (m[pred, succ], cr[pred, succ])
MAT_DEP_ORIENTATION: str = "succ_pred"

# --- Gurobi WLS License Credentials ---
# Option A: Leave blank / 0 to automatically use your local WLS `gurobi.lic` file OR
#           environment variables (GRB_WLSACCESSID, GRB_WLSSECRET, GRB_LICENSEID).
# Option B: Paste your Gurobi WLS credentials directly below.
GUROBI_WLS_ACCESS_ID: str = ""
GUROBI_WLS_SECRET: str = ""
GUROBI_WLS_LICENSE_ID: int = 0

# --- Algorithmic Tuning ---
N_MULTISTART: int = 5                          # Multi-start Stage 1 baselines (1 deterministic + randomized)
REHEAT_STAGNATION: int = 180                   # Reheat SA temperature after N unimproved feasible iterations
RANDOM_SEED: int = 42                          # Reproducible random seed per instance

# --- Output Flags ---
SAVE_SOLUTION_MAT: bool = False                # Set True to also export solution_<name>.mat files
PRINT_ALL_SHIFTS: bool = True                  # Used in --single mode console summary
SHOW_GANTT_WINDOW: bool = False                # Used only in --single mode (parallel mode always saves PNG)


# =============================================================================
# 1. GUROBI WLS ENVIRONMENT FACTORY
# =============================================================================

def create_gurobi_wls_env(
    wls_access_id: str = GUROBI_WLS_ACCESS_ID,
    wls_secret: str = GUROBI_WLS_SECRET,
    license_id: int = GUROBI_WLS_LICENSE_ID,
    quiet: bool = False,
) -> gp.Env:
    """Creates ONE reusable Gurobi WLS environment per process."""
    access_id = wls_access_id or os.environ.get("GRB_WLSACCESSID", "")
    secret = wls_secret or os.environ.get("GRB_WLSSECRET", "")
    env_lic_str = os.environ.get("GRB_LICENSEID", "0") or "0"
    lic_id = int(license_id) if license_id else int(env_lic_str)

    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.setParam("Threads", 1)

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
    """
    Normalized container holding all problem dimensions, arrays, and SKU interdependencies.

    Internal dependency indexing matches Equations (34)-(44):
      m_ps[i, j]  > 0  iff  i in prec(j)  (j in succ(i))
      cr_ps[i, j]      =    consumption rate of predecessor i per unit of successor j
    """
    I: int                                                # Number of SKUs
    S: int                                                # Number of shifts
    P: int                                                # Number of parallel lines
    shift_len: float                                      # Shift duration (e.g., 1440.0 mins)
    win_intervals: List[List[List[Tuple[float, float]]]]  # [sku][line][shift] -> sorted [(a, b), ...]
    alp: np.ndarray                                       # (I, P, S) min batch production time (mins)
    bet: np.ndarray                                       # (I, P, S) max batch production time (mins)
    C: np.ndarray                                         # (I, I, P, S) changeover cost ($)
    tau: np.ndarray                                       # (I, I, P, S) changeover time (mins)
    Ci: np.ndarray                                        # (I, S) unit inventory holding cost
    Cp: np.ndarray                                        # (I, P, S) unit production cost
    Cu: np.ndarray                                        # (I, S) unit unmet demand penalty
    d: np.ndarray                                         # (I, S) external customer demand (units)
    Pr: np.ndarray                                        # (I, P, S) production rate (units/min)
    init_inv: np.ndarray                                  # (I,) initial inventory l_{i, -1}
    init_sku: List[Optional[int]]                         # length P: initial 0-based SKU on each line
    m_ps: np.ndarray                                      # (I, I) m_{i, j} for i in prec(j)
    cr_ps: np.ndarray                                     # (I, I) cr_{i, j} for i in prec(j)
    preds: List[List[int]]                                # preds[j] = prec(j)
    succs: List[List[int]]                                # succs[i] = succ(i)
    ancestors: List[List[int]]                            # ancestors[j] = transitive preds in topo order
    topo_order: List[int]                                 # Predecessors before successors
    eff_d: np.ndarray                                     # (I, S) effective demand (external + internal)
    eff_cu: np.ndarray                                    # (I, S) multi-hop + cross-shift effective Cu
    has_dependencies: bool = False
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


def _to_II(arr: np.ndarray, I: int, name: str) -> np.ndarray:
    """Normalizes a static (I, I) dependency matrix."""
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 0:
        out = np.full((I, I), float(arr))
        np.fill_diagonal(out, 0.0)
        return out
    if arr.shape == (I, I):
        out = np.nan_to_num(arr, nan=0.0).copy()
        np.fill_diagonal(out, 0.0)
        return out
    raise ValueError(f"Unexpected shape {arr.shape} for '{name}'; expected ({I}, {I}).")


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
    """Parses 'a' and 'b' into win_intervals[sku][line][shift] = sorted [(lo, hi), ...]."""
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


def _build_dependency_graph(
    I: int, m_ps: np.ndarray, cr_ps: np.ndarray, d: np.ndarray, Cu: np.ndarray, Ci: np.ndarray
) -> Tuple[List[List[int]], List[List[int]], List[List[int]], List[int], np.ndarray, np.ndarray, bool]:
    """
    Extracts prec(j), succ(i), transitive ancestors[j], topological order,
    derived effective demand `eff_d`, and multi-hop/cross-shift effective penalty `eff_cu`.
    """
    preds: List[List[int]] = [[] for _ in range(I)]
    succs: List[List[int]] = [[] for _ in range(I)]
    in_deg = [0] * I
    n_edges = 0

    for i in range(I):
        for j in range(I):
            if i != j and m_ps[i, j] > 1e-9:
                preds[j].append(i)
                succs[i].append(j)
                in_deg[j] += 1
                n_edges += 1

    q = deque([u for u in range(I) if in_deg[u] == 0])
    topo: List[int] = []
    while q:
        u = q.popleft()
        topo.append(u)
        for v in succs[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                q.append(v)

    if len(topo) < I:
        remaining = [u for u in range(I) if u not in set(topo)]
        topo.extend(remaining)

    topo_rank = {u: idx for idx, u in enumerate(topo)}

    # Transitive ancestors ordered from earliest root down to direct predecessors
    ancestors: List[List[int]] = [[] for _ in range(I)]
    for j in range(I):
        vis: set[int] = set()
        stack = list(preds[j])
        while stack:
            u = stack.pop()
            if u not in vis and u != j:
                vis.add(u)
                stack.extend(preds[u])
        ancestors[j] = sorted(vis, key=lambda u: topo_rank[u])

    # Propagate effective demand backward from successors to predecessors
    eff_d = d.copy()
    for j in reversed(topo):
        for i in preds[j]:
            if cr_ps[i, j] > 1e-9:
                eff_d[i, :] += cr_ps[i, j] * eff_d[j, :]

    # Propagate effective unmet penalty backward across ALL dependency hops & shifts
    S = d.shape[1]
    eff_cu = Cu.copy()
    for j in reversed(topo):
        for i in preds[j]:
            scale = float(cr_ps[i, j]) if cr_ps[i, j] > 1e-9 else 1.0
            for s in range(S):
                eff_cu[i, s] = max(eff_cu[i, s], eff_cu[j, s] / scale)
    for i in range(I):
        for s in range(S - 2, -1, -1):
            eff_cu[i, s] = max(eff_cu[i, s], max(0.0, eff_cu[i, s + 1] - Ci[i, s]))

    return preds, succs, ancestors, topo, eff_d, eff_cu, (n_edges > 0)


def load_mat_data(
    path: str,
    shift_len: float = SHIFT_LENGTH,
    lost_sales: bool = LOST_SALES,
    strict_boundary_carryover: bool = STRICT_BOUNDARY_CARRYOVER,
    dep_orientation: str = MAT_DEP_ORIENTATION,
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
        C[i, i, :, :] = 0.0
        tau[i, i, :, :] = 0.0

    Ci = np.nan_to_num(_to_IS(_get_req(raw, "Ci"), I, S, "Ci", verbose=verbose), nan=0.0)
    Cp = np.nan_to_num(_to_IPS(_get_req(raw, "Cp"), I, P, S, "Cp"), nan=0.0)
    Cu = np.nan_to_num(_to_IS(_get_req(raw, "Cu"), I, S, "Cu", verbose=verbose), nan=0.0)
    d = np.nan_to_num(_to_IS(_get_req(raw, "d"), I, S, "d", sum_extra_dim=True, verbose=verbose), nan=0.0)
    Pr = np.nan_to_num(_to_IPS(_get_req(raw, "Pr"), I, P, S, "Pr"), nan=0.0)

    # Interdependency matrices normalized to m_ps[pred, succ] and cr_ps[pred, succ]
    m_raw = _to_II(np.asarray(raw["m"], dtype=float), I, "m") if "m" in raw else np.zeros((I, I), dtype=float)
    cr_raw = _to_II(np.asarray(raw["cr"], dtype=float), I, "cr") if "cr" in raw else np.zeros((I, I), dtype=float)

    if dep_orientation == "succ_pred":
        m_ps = m_raw.T.copy()
        cr_ps = cr_raw.T.copy()
    elif dep_orientation == "pred_succ":
        m_ps = m_raw.copy()
        cr_ps = cr_raw.copy()
    else:
        raise ValueError(f"Unknown dep_orientation='{dep_orientation}'; use 'succ_pred' or 'pred_succ'.")

    cr_ps = np.where(m_ps > 1e-9, cr_ps, 0.0)
    preds, succs, ancestors, topo_order, eff_d, eff_cu, has_deps = _build_dependency_graph(
        I, m_ps, cr_ps, d, Cu, Ci
    )

    # Optional initial inventory l_{i, -1} (defaults to 0)
    init_inv = np.zeros(I, dtype=float)
    for key in ("I0", "init_inv", "inv0", "l0"):
        if key in raw:
            arr = np.asarray(raw[key], dtype=float)
            init_inv = np.full(I, float(arr)) if arr.ndim == 0 else arr.reshape(I)
            break

    # Optional initial SKU setup on each line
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
        edges = [(i, j) for i in range(I) for j in succs[i]]
        print(
            f"Loaded '{os.path.basename(path)}': I={I} SKUs, S={S} shifts ({shift_len:.0f}m), "
            f"P={P} lines | Dependencies ({dep_orientation}): {len(edges)} edge(s) | "
            f"Windows: {win_mode} | "
            f"{'Lost Sales' if lost_sales else 'Backorders'} | "
            f"Carry-over: {'Strict (1440->0)' if strict_boundary_carryover else 'Flexible'}"
        )
        if edges:
            edge_desc = ", ".join(
                f"SKU{i+1}->SKU{j+1}(m={m_ps[i,j]:.4g}, cr={cr_ps[i,j]:.4g})" for i, j in edges[:12]
            )
            extra = f" ... (+{len(edges) - 12} more)" if len(edges) > 12 else ""
            print(f"  [Dependencies pred->succ] {edge_desc}{extra}")

    return ProblemData(
        I=I, S=S, P=P, shift_len=shift_len,
        win_intervals=win_intervals,
        alp=alp, bet=bet,
        C=C, tau=tau,
        Ci=Ci, Cp=Cp, Cu=Cu,
        d=d, Pr=Pr,
        init_inv=init_inv,
        init_sku=init_sku,
        m_ps=m_ps, cr_ps=cr_ps,
        preds=preds, succs=succs,
        ancestors=ancestors,
        topo_order=topo_order,
        eff_d=eff_d,
        eff_cu=eff_cu,
        has_dependencies=has_deps,
        lost_sales=lost_sales,
        strict_boundary_carryover=strict_boundary_carryover,
    )


# =============================================================================
# 3. SCHEDULE REPRESENTATION, FEASIBILITY HELPERS, EXACT LP & ELASTIC REPAIR
# =============================================================================

Schedule = List[List[List[int]]]
ScheduleKey = Tuple[Tuple[Tuple[int, ...], ...], ...]


def _schedule_key(seq: Schedule) -> ScheduleKey:
    """Converts a mutable Schedule into an immutable hashable key for LP memoization."""
    return tuple(tuple(tuple(shift_run) for shift_run in line_runs) for line_runs in seq)


@dataclass
class EvaluationResult:
    """Continuous timing, lot-sizing, inventory, dependency allocation, and cost solution."""
    total_cost: float
    co_cost: float
    prod_cost: float
    hold_cost: float
    unmet_cost: float
    starts: Dict[Tuple[int, int, int], float]       # (p, s, k) -> start time t^p_{sku, s}
    durations: Dict[Tuple[int, int, int], float]    # (p, s, k) -> duration xi^p_{sku, s}
    quantities: Dict[Tuple[int, int, int], float]   # (p, s, k) -> xi^p_{sku, s} * Pr
    carry_flags: Dict[Tuple[int, int, int], bool]
    slot_co_time: Dict[Tuple[int, int, int], float]
    slot_co_cost: Dict[Tuple[int, int, int], float]
    inventory: np.ndarray                           # (I, S) l_{i, s}
    unmet: np.ndarray                               # (I, S) u_{i, s} (where c_{i, s} = d_{i, s} - u_{i, s})
    shift_co_time: np.ndarray                       # (P, S)
    delta: Dict[Tuple[int, int, int], int] = field(default_factory=dict)    # (i, j, s) -> delta_{ijs}
    gamma: Dict[Tuple[int, int, int], float] = field(default_factory=dict)  # (i, j, s) -> gamma_{ijs}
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
        delta={},
        gamma={},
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
    """Finds the earliest valid time window (lo, hi) accommodating `min_dur` from `earliest_ready`."""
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
    Fast greedy feasibility check for a single (line, shift) SKU sequence.
    Enforces:
      - At most one occurrence per SKU on (line, shift) (matching sum_k x^p_{kjs} <= 1)
      - Same-line intra-shift precedence: if i in prec(j) and both appear on (l, t), i precedes j (Eq. 43)
      - Time windows, changeovers, and minimum batch durations
    """
    cur_time = 0.0
    cur_prev = last_produced
    co_cost = 0.0
    matched_windows: List[Tuple[float, float]] = []
    seen: set[int] = set()

    for k, sku in enumerate(run):
        if sku in seen:
            return False, float("inf"), float("inf"), []
        if data.has_dependencies:
            for succ in data.succs[sku]:
                if succ in seen:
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
        seen.add(sku)
        cur_time = ef
        cur_prev = sku
        co_cost += sc

    return True, cur_time, co_cost, matched_windows


def _topo_reorder_preserving_order(run: List[int], data: ProblemData) -> List[int]:
    """Deduplicates a shift run and orders any same-line (pred, succ) pairs as pred before succ."""
    dedup: List[int] = []
    seen: set[int] = set()
    for sku in run:
        if sku not in seen:
            dedup.append(sku)
            seen.add(sku)

    if not data.has_dependencies or len(dedup) <= 1:
        return dedup

    pos_map = {sku: idx for idx, sku in enumerate(dedup)}
    in_deg = {sku: 0 for sku in dedup}
    adj: Dict[int, List[int]] = {sku: [] for sku in dedup}
    for j in dedup:
        for i in data.preds[j]:
            if i in pos_map:
                adj[i].append(j)
                in_deg[j] += 1

    heap: List[Tuple[int, int]] = [(pos_map[sku], sku) for sku in dedup if in_deg[sku] == 0]
    heapq.heapify(heap)
    ordered: List[int] = []
    while heap:
        _, u = heapq.heappop(heap)
        ordered.append(u)
        for v in adj[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                heapq.heappush(heap, (pos_map[v], v))

    if len(ordered) < len(dedup):
        ordered_set = set(ordered)
        ordered.extend(sku for sku in dedup if sku not in ordered_set)
    return ordered


def sanitize_schedule(seq: Schedule, data: ProblemData) -> Schedule:
    """
    Deterministic repair operator that strips duplicate SKUs per (line, shift),
    reorders same-line (pred, succ) pairs into valid topological order, and drops
    ineligible or time-window-infeasible batches.
    """
    clean: Schedule = [[[] for _ in range(data.S)] for _ in range(data.P)]
    for l in range(data.P):
        last_produced: Optional[int] = data.init_sku[l]
        ended_prev_shift: Optional[int] = data.init_sku[l]

        for t in range(data.S):
            ordered_cand = _topo_reorder_preserving_order(seq[l][t], data)
            valid_list: List[int] = []
            seen: set[int] = set()
            cur_time = 0.0
            cur_prev = last_produced

            for sku in ordered_cand:
                if sku in seen:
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
                    seen.add(sku)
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
    Lower-Level Exact Timing & Lot-Sizing Pure LP solved with Gurobi (WLS).

    Directly enforces intra-shift interdependency constraints (34)-(44):
      (34) m_{ij} * delta_{ijs} <= gamma_{ijs}
      (35) gamma_{ijs} <= M_i * delta_{ijs}
      (36)-(38) delta_{ijs} = 1 iff SKU j is scheduled on >= 1 line in shift s (same across all i in prec(j))
      (39) l_{i,s-1} + sum_p xi^p_{is} pr^p_{is} >= sum_{j in succ(i)} m_{ij} * delta_{ijs}
      (40) sum_{j in succ(i)} gamma_{ijs} <= l_{i,s-1} + sum_p xi^p_{is} pr^p_{is}
      (41) cr_{ij} * sum_p xi^p_{js} pr^p_{js} <= gamma_{ijs}
      (42) l_{is} = l_{i,s-1} + sum_p xi^p_{is} pr^p_{is} - c_{is} - sum_{j in succ(i)} cr_{ij} sum_p xi^p_{js} pr^p_{js}
      (43) t^p_{js} >= t^{p'}_{is} + max(0, (sum_{k in succ(i)} m_{ik} delta_{iks} - l_{i,s-1}) / pr^{p'}_{is})
           (linearized exactly as two LP inequalities when delta_{ijs} = X_{i,p',s} = X_{j,p,s} = 1)
      (44) xi^{p'}_{is} pr^{p'}_{is} >= sum_{k in succ(i)} m_{ik} delta_{iks} - l_{i,s-1}
           (enforced when delta_{ijs} = X_{i,p',s} = 1)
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
    slot_by_ips: Dict[Tuple[int, int, int], int] = {}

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
                slot_by_ips[(sku, l, t)] = slot_id
                prev_slot_in_shift = slot_id
                cur_prev = sku

            shift_co_time[l, t] = s_co_t
            last_produced = run[-1]
            ended_prev_shift = run[-1]
            prev_shift_last_slot = prev_slot_in_shift

    # ------------------------------------------------------------------
    # Step 2: Determine fixed delta_{ijs} from Eqs. (36)-(38)
    # ------------------------------------------------------------------
    delta_map: Dict[Tuple[int, int, int], int] = {}
    if data.has_dependencies:
        for s in range(S):
            for j in range(I):
                if not data.preds[j]:
                    continue
                d_val = 1 if bool(slots_by_it.get((j, s))) else 0
                for i in data.preds[j]:
                    delta_map[(i, j, s)] = d_val

    # ------------------------------------------------------------------
    # Step 3: Build and solve the exact Pure LP in Gurobi
    # ------------------------------------------------------------------
    model = gp.Model("batch_lot_sizing_dep_lp", env=env)
    try:
        dur_vars: List[gp.Var] = []
        start_vars: List[gp.Var] = []

        # 3a. Batch duration (xi^p_{is}) and start-time (t^p_{is}) variables
        for s_idx, (l, t, k, sku, min_d, max_d, start_lb, win_b, is_carry, _, _, _, _) in enumerate(slots):
            obj_coeff = float(data.Cp[sku, l, t] * data.Pr[sku, l, t])
            dv = model.addVar(lb=min_d, ub=max_d, obj=obj_coeff, vtype=GRB.CONTINUOUS, name=f"dur_{s_idx}")
            dur_vars.append(dv)

            if is_carry and data.strict_boundary_carryover:
                sv = model.addVar(lb=0.0, ub=0.0, obj=0.0, vtype=GRB.CONTINUOUS, name=f"start_{s_idx}")
            else:
                start_ub = max(start_lb, win_b - min_d)
                sv = model.addVar(lb=start_lb, ub=start_ub, obj=0.0, vtype=GRB.CONTINUOUS, name=f"start_{s_idx}")
            start_vars.append(sv)

        # 3b. Inventory (l_{is}) and unmet demand (u_{is} = d_{is} - c_{is}) variables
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

        # 3c. Allocation variables gamma_{ijs} satisfying Eqs. (34)-(35)
        gamma_vars: Dict[Tuple[int, int, int], gp.Var] = {}
        if data.has_dependencies:
            M_qty = np.zeros(I, dtype=float)
            for i in range(I):
                max_pr_i = float(np.max(data.Pr[i])) if data.Pr[i].size > 0 else 0.0
                M_qty[i] = float(data.init_inv[i]) + S * P * data.shift_len * max_pr_i + float(np.sum(data.m_ps[i, :])) + 1.0

            for (i, j, s), d_val in delta_map.items():
                if d_val == 1:
                    lb_g = float(data.m_ps[i, j])
                    ub_g = float(M_qty[i])
                else:
                    lb_g = 0.0
                    ub_g = 0.0
                gamma_vars[(i, j, s)] = model.addVar(
                    lb=lb_g, ub=ub_g, obj=0.0, vtype=GRB.CONTINUOUS, name=f"gam_{i}_{j}_{s}"
                )

        model.ModelSense = GRB.MINIMIZE

        # 3d. Time-window finish bounds, intra-shift precedence, and strict carry-over pinning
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

        # 3e. Pre-build total production expressions sum_p xi^p_{is} pr^p_{is}
        prod_expr_map: Dict[Tuple[int, int], gp.LinExpr] = {}
        for i in range(I):
            for s in range(S):
                slot_ids = slots_by_it.get((i, s), [])
                if slot_ids:
                    prod_expr_map[(i, s)] = gp.quicksum(
                        float(data.Pr[i, slots[s_id][0], s]) * dur_vars[s_id] for s_id in slot_ids
                    )
                else:
                    prod_expr_map[(i, s)] = gp.LinExpr(0.0)

        # 3f. Eq. (42): Multi-period inventory balance with internal consumption
        for i in range(I):
            for s in range(S):
                prod_i = prod_expr_map[(i, s)]
                cons_terms = [
                    float(data.cr_ps[i, j]) * prod_expr_map[(j, s)]
                    for j in data.succs[i]
                    if data.cr_ps[i, j] > 1e-12 and slots_by_it.get((j, s))
                ]
                cons_expr = gp.quicksum(cons_terms) if cons_terms else 0.0

                if s == 0:
                    prev_inv = float(data.init_inv[i])
                    model.addConstr(
                        prev_inv + prod_i - cons_expr + unmet_vars[(i, 0)] - inv_vars[(i, 0)]
                        == float(data.d[i, 0]),
                        name=f"eq42_{i}_{s}",
                    )
                elif data.lost_sales:
                    prev_inv = inv_vars[(i, s - 1)]
                    model.addConstr(
                        prev_inv + prod_i - cons_expr + unmet_vars[(i, s)] - inv_vars[(i, s)]
                        == float(data.d[i, s]),
                        name=f"eq42_{i}_{s}",
                    )
                else:
                    prev_inv = inv_vars[(i, s - 1)]
                    model.addConstr(
                        prev_inv - unmet_vars[(i, s - 1)] + prod_i - cons_expr
                        + unmet_vars[(i, s)] - inv_vars[(i, s)]
                        == float(data.d[i, s]),
                        name=f"eq42_{i}_{s}",
                    )

        # 3g. Eqs. (39), (40), (41), (43), (44): Intra-shift interdependency constraints
        if data.has_dependencies:
            for i in range(I):
                if not data.succs[i]:
                    continue
                for s in range(S):
                    prev_inv = float(data.init_inv[i]) if s == 0 else inv_vars[(i, s - 1)]
                    avail_i = prev_inv + prod_expr_map[(i, s)]

                    active_succs = [j for j in data.succs[i] if delta_map.get((i, j, s), 0) == 1]
                    sum_m_delta = sum(float(data.m_ps[i, j]) for j in active_succs)

                    # Eq. (39): l_{i,s-1} + sum_p xi^p_{is} pr^p_{is} >= sum_{j in succ(i)} m_{ij} delta_{ijs}
                    if sum_m_delta > 0.0:
                        model.addConstr(avail_i >= sum_m_delta, name=f"eq39_{i}_{s}")

                    # Eq. (40): sum_{j in succ(i)} gamma_{ijs} <= l_{i,s-1} + sum_p xi^p_{is} pr^p_{is}
                    if active_succs:
                        model.addConstr(
                            gp.quicksum(gamma_vars[(i, j, s)] for j in active_succs) <= avail_i,
                            name=f"eq40_{i}_{s}",
                        )

                    # Eq. (41): cr_{ij} * sum_p xi^p_{js} pr^p_{js} <= gamma_{ijs}
                    for j in active_succs:
                        cr_ij = float(data.cr_ps[i, j])
                        if cr_ij > 1e-12:
                            model.addConstr(
                                cr_ij * prod_expr_map[(j, s)] <= gamma_vars[(i, j, s)],
                                name=f"eq41_{i}_{j}_{s}",
                            )

                    # Eqs. (43) & (44) when at least one successor j is active in shift s
                    if active_succs:
                        pred_lines = [p_pr for p_pr in range(P) if (i, p_pr, s) in slot_by_ips]
                        for p_pr in pred_lines:
                            slot_i = slot_by_ips[(i, p_pr, s)]
                            pr_ip = float(data.Pr[i, p_pr, s])
                            inv_pr_ip = 1.0 / pr_ip

                            # Eq. (44): xi^{p'}_{is} pr^{p'}_{is} >= sum_k m_{ik} delta_{iks} - l_{i,s-1}
                            model.addConstr(
                                dur_vars[slot_i] * pr_ip + prev_inv >= sum_m_delta,
                                name=f"eq44_{i}_{p_pr}_{s}",
                            )

                            # Eq. (43): t^p_{js} >= t^{p'}_{is} + max(0, (sum_k m_{ik} delta_{iks} - l_{i,s-1}) / pr^{p'}_{is})
                            for j in active_succs:
                                for p_line in range(P):
                                    slot_j = slot_by_ips.get((j, p_line, s))
                                    if slot_j is None:
                                        continue
                                    model.addConstr(
                                        start_vars[slot_j] >= start_vars[slot_i],
                                        name=f"eq43a_{i}_{j}_{p_line}_{p_pr}_{s}",
                                    )
                                    model.addConstr(
                                        start_vars[slot_j]
                                        >= start_vars[slot_i] + (sum_m_delta * inv_pr_ip) - (inv_pr_ip * prev_inv),
                                        name=f"eq43b_{i}_{j}_{p_line}_{p_pr}_{s}",
                                    )

        # 3h. Optimize using Gurobi LP
        model.optimize()

        if model.Status != GRB.OPTIMAL:
            res_inf = _infeasible_result(I, S, P)
            if lp_cache is not None and key is not None:
                lp_cache[key] = res_inf
            return res_inf

        # ------------------------------------------------------------------
        # Step 4: Extract optimal continuous solution and cost breakdown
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

        gamma_out: Dict[Tuple[int, int, int], float] = {
            k_g: max(0.0, float(v_g.X)) for k_g, v_g in gamma_vars.items()
        }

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
            delta=delta_map,
            gamma=gamma_out,
            feasible=True,
        )
        if lp_cache is not None and key is not None:
            lp_cache[key] = result
        return result

    finally:
        model.dispose()


def repair_schedule_with_lp(
    seq: Schedule,
    data: ProblemData,
    env: gp.Env,
    lp_cache: Optional[Dict[ScheduleKey, EvaluationResult]] = None,
    max_rounds: int = 10,
) -> Tuple[Schedule, EvaluationResult, Dict[str, int]]:
    """
    Evaluates `seq` with the exact LP. If infeasible under Eqs. (34)-(44), runs an elastic
    Gurobi LP with penalized slack variables on Eqs. (39)-(44) to pinpoint and strip only
    the violating successor batch(es), repeating up to `max_rounds` until LP-feasible.
    """
    cur = sanitize_schedule(seq, data)
    sol = evaluate_schedule_lp(cur, data, env, lp_cache)
    diag: Dict[str, int] = {}
    if sol.feasible or not data.has_dependencies:
        return cur, sol, diag

    I, S, P = data.I, data.S, data.P
    BIG_PEN = 1e9

    for _ in range(max_rounds):
        slots: List[
            Tuple[int, int, int, int, float, float, float, float, bool, Optional[int], Optional[int], float, float]
        ] = []
        slots_by_it: Dict[Tuple[int, int], List[int]] = {}
        slot_by_ips: Dict[Tuple[int, int, int], int] = {}
        ok_all = True

        for l in range(P):
            last_produced: Optional[int] = data.init_sku[l]
            ended_prev_shift: Optional[int] = data.init_sku[l]
            prev_shift_last_slot: Optional[int] = None
            for t in range(S):
                run = cur[l][t]
                if not run:
                    ended_prev_shift = None
                    prev_shift_last_slot = None
                    continue
                ok, _, _, matched_windows = _shift_sequence_feasible(
                    run, l, t, last_produced, ended_prev_shift, data
                )
                if not ok:
                    ok_all = False
                    break
                cur_prev = last_produced
                prev_slot_in_shift: Optional[int] = None
                for k, sku in enumerate(run):
                    is_carry = (k == 0 and _can_direct_carry(sku, l, ended_prev_shift, t, data))
                    st = 0.0 if (is_carry or cur_prev is None) else data.tau[cur_prev, sku, l, t]
                    sc = 0.0 if (is_carry or cur_prev is None) else data.C[cur_prev, sku, l, t]
                    min_d = 0.0 if is_carry else data.alp[sku, l, t]
                    win_a, win_b = matched_windows[k]
                    start_lb = max(win_a, st) if k == 0 else win_a
                    max_d = max(min_d, min(data.bet[sku, l, t], win_b - start_lb))
                    s_id = len(slots)
                    slots.append((
                        l, t, k, sku, min_d, max_d, start_lb, win_b,
                        is_carry, prev_slot_in_shift,
                        prev_shift_last_slot if is_carry else None,
                        st, sc,
                    ))
                    slots_by_it.setdefault((sku, t), []).append(s_id)
                    slot_by_ips[(sku, l, t)] = s_id
                    prev_slot_in_shift = s_id
                    cur_prev = sku
                last_produced = run[-1]
                ended_prev_shift = run[-1]
                prev_shift_last_slot = prev_slot_in_shift
            if not ok_all:
                break

        if not ok_all or not slots:
            break

        delta_map: Dict[Tuple[int, int, int], int] = {}
        for s in range(S):
            for j in range(I):
                if not data.preds[j]:
                    continue
                d_val = 1 if bool(slots_by_it.get((j, s))) else 0
                for i in data.preds[j]:
                    delta_map[(i, j, s)] = d_val

        model = gp.Model("elastic_dep_repair", env=env)
        try:
            dur_vars = []
            start_vars = []
            for s_idx, (l, t, k, sku, min_d, max_d, start_lb, win_b, is_carry, _, _, _, _) in enumerate(slots):
                dv = model.addVar(
                    lb=min_d, ub=max_d, obj=float(data.Cp[sku, l, t] * data.Pr[sku, l, t]),
                    vtype=GRB.CONTINUOUS,
                )
                dur_vars.append(dv)
                if is_carry and data.strict_boundary_carryover:
                    sv = model.addVar(lb=0.0, ub=0.0, obj=0.0, vtype=GRB.CONTINUOUS)
                else:
                    sv = model.addVar(lb=start_lb, ub=max(start_lb, win_b - min_d), obj=0.0, vtype=GRB.CONTINUOUS)
                start_vars.append(sv)

            inv_vars = {}
            unmet_vars = {}
            for i in range(I):
                for s in range(S):
                    inv_vars[(i, s)] = model.addVar(lb=0.0, obj=float(data.Ci[i, s]), vtype=GRB.CONTINUOUS)
                    u_ub = float(data.d[i, s]) if data.lost_sales else GRB.INFINITY
                    unmet_vars[(i, s)] = model.addVar(lb=0.0, ub=u_ub, obj=float(data.Cu[i, s]), vtype=GRB.CONTINUOUS)

            M_qty = np.zeros(I, dtype=float)
            for i in range(I):
                max_pr_i = float(np.max(data.Pr[i])) if data.Pr[i].size > 0 else 0.0
                M_qty[i] = float(data.init_inv[i]) + S * P * data.shift_len * max_pr_i + float(np.sum(data.m_ps[i, :])) + 1.0

            gamma_vars = {}
            for (i, j, s), d_val in delta_map.items():
                lb_g = float(data.m_ps[i, j]) if d_val == 1 else 0.0
                ub_g = float(M_qty[i]) if d_val == 1 else 0.0
                gamma_vars[(i, j, s)] = model.addVar(lb=lb_g, ub=ub_g, obj=0.0, vtype=GRB.CONTINUOUS)

            for s_idx, (l, t, k, sku, min_d, max_d, start_lb, win_b, is_carry, prev_in_shift, prev_shift_end, st, _) in enumerate(slots):
                model.addConstr(start_vars[s_idx] + dur_vars[s_idx] <= win_b)
                if prev_in_shift is not None:
                    model.addConstr(start_vars[prev_in_shift] + dur_vars[prev_in_shift] + st <= start_vars[s_idx])
                if data.strict_boundary_carryover and is_carry and prev_shift_end is not None:
                    sl_c = model.addVar(lb=0.0, obj=BIG_PEN, vtype=GRB.CONTINUOUS)
                    model.addConstr(start_vars[prev_shift_end] + dur_vars[prev_shift_end] + sl_c == data.shift_len)

            prod_expr_map: Dict[Tuple[int, int], gp.LinExpr] = {}
            for i in range(I):
                for s in range(S):
                    s_ids = slots_by_it.get((i, s), [])
                    prod_expr_map[(i, s)] = (
                        gp.quicksum(float(data.Pr[i, slots[x][0], s]) * dur_vars[x] for x in s_ids)
                        if s_ids else gp.LinExpr(0.0)
                    )

            sl_42: Dict[Tuple[int, int], gp.Var] = {}
            for i in range(I):
                for s in range(S):
                    prod_i = prod_expr_map[(i, s)]
                    cons_terms = [
                        float(data.cr_ps[i, j]) * prod_expr_map[(j, s)]
                        for j in data.succs[i]
                        if data.cr_ps[i, j] > 1e-12 and slots_by_it.get((j, s))
                    ]
                    cons_expr = gp.quicksum(cons_terms) if cons_terms else 0.0
                    sv42 = model.addVar(lb=0.0, obj=BIG_PEN, vtype=GRB.CONTINUOUS)
                    sl_42[(i, s)] = sv42
                    if s == 0:
                        model.addConstr(
                            float(data.init_inv[i]) + prod_i - cons_expr
                            + unmet_vars[(i, 0)] - inv_vars[(i, 0)] + sv42 == float(data.d[i, 0])
                        )
                    elif data.lost_sales:
                        model.addConstr(
                            inv_vars[(i, s - 1)] + prod_i - cons_expr
                            + unmet_vars[(i, s)] - inv_vars[(i, s)] + sv42 == float(data.d[i, s])
                        )
                    else:
                        model.addConstr(
                            inv_vars[(i, s - 1)] - unmet_vars[(i, s - 1)] + prod_i - cons_expr
                            + unmet_vars[(i, s)] - inv_vars[(i, s)] + sv42 == float(data.d[i, s])
                        )

            sl_39: Dict[Tuple[int, int], gp.Var] = {}
            sl_40: Dict[Tuple[int, int], gp.Var] = {}
            sl_41: Dict[Tuple[int, int, int], gp.Var] = {}
            sl_43: Dict[Tuple[int, int, int, int, int], gp.Var] = {}
            sl_44: Dict[Tuple[int, int, int], gp.Var] = {}

            for i in range(I):
                if not data.succs[i]:
                    continue
                for s in range(S):
                    prev_inv = float(data.init_inv[i]) if s == 0 else inv_vars[(i, s - 1)]
                    avail_i = prev_inv + prod_expr_map[(i, s)]
                    active_succs = [j for j in data.succs[i] if delta_map.get((i, j, s), 0) == 1]
                    sum_m_delta = sum(float(data.m_ps[i, j]) for j in active_succs)

                    if sum_m_delta > 0.0:
                        sv = model.addVar(lb=0.0, obj=BIG_PEN, vtype=GRB.CONTINUOUS)
                        sl_39[(i, s)] = sv
                        model.addConstr(avail_i + sv >= sum_m_delta)

                    if active_succs:
                        sv = model.addVar(lb=0.0, obj=BIG_PEN, vtype=GRB.CONTINUOUS)
                        sl_40[(i, s)] = sv
                        model.addConstr(gp.quicksum(gamma_vars[(i, j, s)] for j in active_succs) - sv <= avail_i)

                    for j in active_succs:
                        cr_ij = float(data.cr_ps[i, j])
                        if cr_ij > 1e-12:
                            sv = model.addVar(lb=0.0, obj=BIG_PEN, vtype=GRB.CONTINUOUS)
                            sl_41[(i, j, s)] = sv
                            model.addConstr(cr_ij * prod_expr_map[(j, s)] - sv <= gamma_vars[(i, j, s)])

                    if active_succs:
                        pred_lines = [p_pr for p_pr in range(P) if (i, p_pr, s) in slot_by_ips]
                        for p_pr in pred_lines:
                            slot_i = slot_by_ips[(i, p_pr, s)]
                            pr_ip = float(data.Pr[i, p_pr, s])
                            inv_pr_ip = 1.0 / pr_ip
                            sv44 = model.addVar(lb=0.0, obj=BIG_PEN, vtype=GRB.CONTINUOUS)
                            sl_44[(i, p_pr, s)] = sv44
                            model.addConstr(dur_vars[slot_i] * pr_ip + prev_inv + sv44 >= sum_m_delta)

                            for j in active_succs:
                                for p_line in range(P):
                                    slot_j = slot_by_ips.get((j, p_line, s))
                                    if slot_j is None:
                                        continue
                                    sv43 = model.addVar(lb=0.0, obj=BIG_PEN, vtype=GRB.CONTINUOUS)
                                    sl_43[(i, j, p_line, p_pr, s)] = sv43
                                    model.addConstr(start_vars[slot_j] + sv43 >= start_vars[slot_i])
                                    model.addConstr(
                                        start_vars[slot_j] + sv43
                                        >= start_vars[slot_i] + (sum_m_delta * inv_pr_ip) - (inv_pr_ip * prev_inv)
                                    )

            model.ModelSense = GRB.MINIMIZE
            model.optimize()
            if model.Status != GRB.OPTIMAL:
                break

            drop_line_sku: set[Tuple[int, int, int]] = set()
            drop_shift_sku: set[Tuple[int, int]] = set()

            for (i, j, p_line, p_pr, s), sv in sl_43.items():
                if sv.X > 1e-4:
                    drop_line_sku.add((p_line, s, j))
                    diag["Eq43"] = diag.get("Eq43", 0) + 1

            for (i, j, s), sv in sl_41.items():
                if sv.X > 1e-4:
                    drop_shift_sku.add((s, j))
                    diag["Eq41"] = diag.get("Eq41", 0) + 1

            viol_pred_shifts: set[Tuple[int, int]] = set()
            for (i, s), sv in sl_39.items():
                if sv.X > 1e-4:
                    viol_pred_shifts.add((i, s))
                    diag["Eq39"] = diag.get("Eq39", 0) + 1
            for (i, s), sv in sl_40.items():
                if sv.X > 1e-4:
                    viol_pred_shifts.add((i, s))
                    diag["Eq40"] = diag.get("Eq40", 0) + 1
            for (i, p_pr, s), sv in sl_44.items():
                if sv.X > 1e-4:
                    viol_pred_shifts.add((i, s))
                    diag["Eq44"] = diag.get("Eq44", 0) + 1
            for (i, s), sv in sl_42.items():
                if sv.X > 1e-4:
                    viol_pred_shifts.add((i, s))
                    diag["Eq42"] = diag.get("Eq42", 0) + 1

            for (i, s) in viol_pred_shifts:
                active_succs = [j for j in data.succs[i] if delta_map.get((i, j, s), 0) == 1]
                if active_succs and not any((s, j) in drop_shift_sku for j in active_succs):
                    worst_j = max(active_succs, key=lambda j: (data.m_ps[i, j], data.cr_ps[i, j]))
                    drop_shift_sku.add((s, worst_j))

            if not drop_line_sku and not drop_shift_sku:
                break

            new_seq = copy.deepcopy(cur)
            for l in range(P):
                for s in range(S):
                    new_seq[l][s] = [
                        sku for sku in new_seq[l][s]
                        if (l, s, sku) not in drop_line_sku and (s, sku) not in drop_shift_sku
                    ]
            cur = sanitize_schedule(new_seq, data)
        finally:
            model.dispose()

        sol = evaluate_schedule_lp(cur, data, env, lp_cache)
        if sol.feasible:
            return cur, sol, diag

    return cur, sol, diag


# =============================================================================
# 4. STAGE 0: PREPROCESSING & LINE-AFFINITY CLUSTERING
# =============================================================================

def compute_lookahead_windows(data: ProblemData) -> np.ndarray:
    """Computes an EOQ-inspired Silver-Meal look-ahead horizon W[i] using effective demand."""
    W = np.ones(data.I, dtype=int)
    for i in range(data.I):
        avg_d = max(1e-6, float(np.mean(data.eff_d[i])))
        avg_h = max(1e-6, float(np.mean(data.Ci[i])))
        mask = np.ones(data.I, dtype=bool)
        mask[i] = False
        avg_sc = float(np.mean(data.C[mask, i, :, :])) if data.I > 1 else 0.0
        w_est = int(round(math.sqrt(2.0 * max(0.0, avg_sc) / (avg_h * avg_d))))
        W[i] = max(1, min(data.S - 1, w_est, 6))
    return W


def cluster_skus_to_lines(data: ProblemData, rng: random.Random, jitter: float = 1e-4) -> np.ndarray:
    """Assigns each SKU a preferred line balancing changeover families and effective workloads."""
    I, P = data.I, data.P
    avg_co = np.mean(data.C, axis=(2, 3))
    dist = 0.5 * (avg_co + avg_co.T)

    mean_pr = np.mean(data.Pr, axis=2)
    tot_dem = np.sum(data.eff_d, axis=1)
    pos_rates = np.where(mean_pr > 0, mean_pr, np.nan)
    with np.errstate(all="ignore"):
        avg_rate = np.nanmean(pos_rates, axis=1)
    avg_rate = np.where(np.isnan(avg_rate) | (avg_rate <= 0), 1.0, avg_rate)
    workload = tot_dem / avg_rate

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
            m_med = line_medoid[l]
            d_co = dist[i, m_med] if m_med is not None else 0.0
            load_pen = (line_load[l] / max(1e-6, tot_cap)) * mean_dist
            score = d_co + 0.5 * load_pen + rng.uniform(0.0, jitter * mean_dist)
            if score < best_score:
                best_score = score
                best_l = l
        pref[i] = best_l
        line_load[best_l] += tot_dem[i] / max(1e-6, mean_pr[i, best_l])
    return pref


# =============================================================================
# 5. STAGE 1: DEPENDENCY- & TIME-WINDOW-AWARE CONSTRUCTIVE HEURISTIC
# =============================================================================

def _silver_meal_target(
    sku: int, t: int, cur_inv: float, W: int, co_cost_est: float, data: ProblemData
) -> float:
    """Estimates target production quantity using effective demand (external + derived internal)."""
    rem_inv = cur_inv
    qty = 0.0
    cum_hold = 0.0
    max_t = min(data.S - 1, t + W)

    for tau_t in range(t, max_t + 1):
        dem_val = data.eff_d[sku, tau_t]
        net = max(0.0, dem_val - rem_inv)
        rem_inv = max(0.0, rem_inv - dem_val)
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
    """Refines a single (line, shift) SKU ordering via EDD + dependency priority + 2-swap local search."""
    m_len = len(run)
    if m_len <= 1 or (m_len == 2 and lock_first):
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
        dep_bias = 0.0
        if data.has_dependencies:
            for pos_idx, sku in enumerate(order):
                if data.succs[sku]:
                    dep_bias += 0.5 * pos_idx
        return co_c + 0.02 * end_t + bonus + dep_bias

    start = 1 if lock_first else 0
    best = list(run)
    best_c = eval_order(best)

    edd = best[:start] + sorted(
        best[start:],
        key=lambda s: (
            0 if (data.has_dependencies and data.succs[s] and not data.preds[s]) else 1,
            _latest_win_b(s, l, t, data),
            _earliest_win_a(s, l, t, data),
        ),
    )
    c_edd = eval_order(edd)
    if c_edd + 1e-9 < best_c:
        best, best_c = edd, c_edd

    improved = True
    while improved:
        improved = False
        for i in range(start, m_len):
            for j in range(i + 1, m_len):
                cand = list(best)
                cand[i], cand[j] = cand[j], cand[i]
                c = eval_order(cand)
                if c + 1e-9 < best_c:
                    best, best_c = cand, c
                    improved = True
    return best


def _can_schedule_sku_in_shift(
    sku: int,
    l: int,
    t: int,
    seq: Schedule,
    prev_inv_shift: np.ndarray,
    shift_supply: np.ndarray,
    shift_m_req: np.ndarray,
    active_skus_in_shift: set[int],
    data: ProblemData,
) -> bool:
    """
    Fast pre-LP feasibility check against Eqs. (39), (43), and (44) before inserting
    `sku` on line `l` in shift `t`.
    """
    if not data.has_dependencies:
        return True

    if data.preds[sku]:
        added = sku not in active_skus_in_shift
        for i in data.preds[sku]:
            new_req_m = shift_m_req[i] + (data.m_ps[i, sku] if added else 0.0)
            if shift_supply[i] + 1e-6 < new_req_m:
                return False
            for l_p in range(data.P):
                if i in seq[l_p][t]:
                    pr_ip = data.Pr[i, l_p, t]
                    if pr_ip <= 1e-12:
                        return False
                    if data.bet[i, l_p, t] * pr_ip + prev_inv_shift[i] + 1e-6 < new_req_m:
                        return False
                    delay = max(0.0, (new_req_m - prev_inv_shift[i]) / pr_ip)
                    if _earliest_win_a(i, l_p, t, data) + delay + data.alp[sku, l, t] > _latest_win_b(sku, l, t, data) + 1e-6:
                        return False

    if data.succs[sku] and shift_m_req[sku] > 1e-9:
        pr_il = data.Pr[sku, l, t]
        if pr_il <= 1e-12 or data.bet[sku, l, t] * pr_il + prev_inv_shift[sku] + 1e-6 < shift_m_req[sku]:
            return False

    return True


def build_constructive_schedule(
    data: ProblemData,
    pref_line: np.ndarray,
    W: np.ndarray,
    rng: Optional[random.Random] = None,
    noise_scale: float = 0.0,
) -> Schedule:
    """
    Constructs an initial dependency-aware schedule shift-by-shift consistent with Eqs. (34)-(44):
    1. Direct shift-boundary carry-over continuations
    2. Greedy net-benefit-per-minute batch insertions (using multi-hop `eff_cu` and `m_{ij}` targets)
    3. Intra-shift EDD + 2-swap polishing respecting same-line precedence (Eq. 43)
    """
    I, S, P = data.I, data.S, data.P
    seq: Schedule = [[[] for _ in range(S)] for _ in range(P)]
    inv = data.init_inv.copy()
    last_produced: List[Optional[int]] = list(data.init_sku)
    ended_prev_shift: List[Optional[int]] = list(data.init_sku)

    for t in range(S):
        est_used_time = np.zeros(P, dtype=float)
        lock_first = [False] * P
        prev_inv_shift = inv.copy()
        shift_supply = inv.copy()
        shift_rem_inv = inv.copy()
        shift_m_req = np.zeros(I, dtype=float)
        active_skus_in_shift: set[int] = set()

        # Step 1: Direct carry-over continuations first
        for l in range(P):
            sku = ended_prev_shift[l]
            if sku is None:
                continue
            if not _can_direct_carry(sku, l, ended_prev_shift[l], t, data):
                continue
            if not _is_sku_eligible(sku, l, t, True, data):
                continue
            if not _can_schedule_sku_in_shift(
                sku, l, t, seq, prev_inv_shift, shift_supply, shift_m_req, active_skus_in_shift, data
            ):
                continue

            avg_sc = float(np.mean(data.C[:, sku, l, t]))
            target_q = _silver_meal_target(sku, t, shift_rem_inv[sku], int(W[sku]), avg_sc, data)
            needed_m = sum(
                data.m_ps[sku, succ]
                for succ in data.succs[sku]
                if np.sum(data.eff_d[succ, t:]) > 1e-6
            )
            if needed_m > shift_supply[sku]:
                target_q = max(target_q, needed_m - shift_supply[sku])

            if target_q > 1e-6:
                rate = data.Pr[sku, l, t]
                max_dur = min(data.bet[sku, l, t], _max_window_span(sku, l, t, data))
                for i in data.preds[sku]:
                    if data.cr_ps[i, sku] > 1e-9:
                        max_dur = min(max_dur, max(0.0, shift_rem_inv[i]) / (data.cr_ps[i, sku] * rate))
                dur = min(max_dur, target_q / rate)
                if dur > 1e-6:
                    q = dur * rate
                    seq[l][t].append(sku)
                    lock_first[l] = True
                    est_used_time[l] += dur
                    shift_supply[sku] += q
                    shift_rem_inv[sku] += q
                    if sku not in active_skus_in_shift:
                        active_skus_in_shift.add(sku)
                        for i in data.preds[sku]:
                            shift_m_req[i] += data.m_ps[i, sku]
                    for i in data.preds[sku]:
                        shift_rem_inv[i] = max(0.0, shift_rem_inv[i] - data.cr_ps[i, sku] * q)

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
                    if not _can_schedule_sku_in_shift(
                        sku, l, t, seq, prev_inv_shift, shift_supply, shift_m_req, active_skus_in_shift, data
                    ):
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
                    rate = data.Pr[sku, l, t]
                    max_dur = min(
                        data.bet[sku, l, t],
                        _max_window_span(sku, l, t, data),
                        rem_budget - delta_st,
                    )
                    for i in data.preds[sku]:
                        if data.cr_ps[i, sku] > 1e-9:
                            max_dur = min(max_dur, max(0.0, shift_rem_inv[i]) / (data.cr_ps[i, sku] * rate))

                    if max_dur < mt - 1e-9:
                        continue

                    target_q = _silver_meal_target(sku, t, shift_rem_inv[sku], int(W[sku]), max(0.0, delta_sc), data)
                    needed_m = sum(
                        data.m_ps[sku, succ]
                        for succ in data.succs[sku]
                        if np.sum(data.eff_d[succ, t:]) > 1e-6
                    )
                    if needed_m > shift_supply[sku]:
                        target_q = max(target_q, needed_m - shift_supply[sku])

                    if target_q <= 1e-6 and t + 1 < S:
                        net_next = max(0.0, data.eff_d[sku, t] + data.eff_d[sku, t + 1] - shift_rem_inv[sku])
                        if net_next > 1e-6:
                            target_q = net_next
                    if target_q <= 1e-6:
                        continue

                    dur = min(max_dur, max(mt, target_q / rate))
                    q = dur * rate

                    eff_cu_now = data.eff_cu[sku, t]
                    eff_cu_next = data.eff_cu[sku, min(S - 1, t + 1)]
                    net_now = max(0.0, max(data.eff_d[sku, t], needed_m) - shift_rem_inv[sku])
                    covered_now = min(q, net_now)
                    excess = max(0.0, q - net_now)
                    next_need = data.eff_d[sku, t + 1] if t + 1 < S else 0.0
                    useful_excess = min(excess, next_need)

                    benefit = (
                        covered_now * eff_cu_now
                        + useful_excess * max(0.0, eff_cu_next - data.Ci[sku, t])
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
            shift_supply[sku] += q
            shift_rem_inv[sku] += q
            if sku not in active_skus_in_shift:
                active_skus_in_shift.add(sku)
                for i in data.preds[sku]:
                    shift_m_req[i] += data.m_ps[i, sku]
            for i in data.preds[sku]:
                shift_rem_inv[i] = max(0.0, shift_rem_inv[i] - data.cr_ps[i, sku] * q)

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
                        next_pref = max(cand_next, key=lambda s: data.eff_d[s, t + 1] * data.eff_cu[s, t + 1])
                seq[l][t] = _optimize_shift_sequence(
                    seq[l][t], l, t, last_produced[l], ended_prev_shift[l],
                    next_pref, data, lock_first[l],
                )
                last_produced[l] = seq[l][t][-1]
                ended_prev_shift[l] = seq[l][t][-1]
            else:
                ended_prev_shift[l] = None

        if data.lost_sales:
            inv = np.maximum(0.0, shift_rem_inv - data.d[:, t])
        else:
            inv = shift_rem_inv - data.d[:, t]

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


def _try_insert_sku(cand: Schedule, sku: int, t_cands: List[int], data: ProblemData) -> Optional[Tuple[int, int]]:
    """Attempts to insert `sku` at its best feasible (line, shift, pos) among `t_cands`."""
    best_move = None
    best_val = float("inf")
    t_ref = t_cands[0]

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
            hold_pen = abs(t_ref - t_ins) * data.Ci[sku, t_ins] * 10.0
            score = obj + hold_pen
            if score < best_val:
                best_val = score
                best_move = (l, t_ins, pos)

    if best_move is not None:
        l, t_ins, pos = best_move
        cand[l][t_ins].insert(pos, sku)
        return (l, t_ins)
    return None


def _insert_dependency_chain(
    cand: Schedule,
    target_sku: int,
    target_s: int,
    sol: EvaluationResult,
    data: ProblemData,
    rng: random.Random,
) -> None:
    """
    Inserts all missing transitive ancestors of `target_sku` (roots first) across shift
    `target_s` or earlier shifts (including multi-shift buildup if m > bet*Pr), then
    inserts `target_sku` in `target_s`.
    """
    chain_set = set(data.ancestors[target_sku]) | {target_sku}
    prefer_prev_shift = rng.random() < 0.6

    for anc in data.ancestors[target_sku]:
        prev_inv = float(data.init_inv[anc]) if target_s == 0 else float(sol.inventory[anc, target_s - 1])
        req_m = sum(
            float(data.m_ps[anc, k])
            for k in data.succs[anc]
            if (k in chain_set or any(k in cand[ll][target_s] for ll in range(data.P)))
        )
        req_cons = sum(
            float(data.cr_ps[anc, k]) * min(
                (float(data.alp[k, ll, target_s] * data.Pr[k, ll, target_s])
                 for ll in range(data.P) if data.Pr[k, ll, target_s] > 0),
                default=0.0,
            )
            for k in data.succs[anc]
            if k in chain_set
        )
        deficit = max(req_m, req_cons) - prev_inv
        if deficit <= 1e-6:
            continue

        max_single = max(
            (float(data.bet[anc, ll, target_s] * data.Pr[anc, ll, target_s]) for ll in range(data.P)),
            default=1.0,
        )
        n_batches_needed = max(1, int(math.ceil(deficit / max(1e-6, max_single))))

        if n_batches_needed == 1:
            if prefer_prev_shift and target_s > 0:
                s_cands = [target_s - 1, target_s]
            else:
                s_cands = [tt for tt in (target_s, target_s - 1) if tt >= 0]
            if not any(anc in cand[ll][tt] for ll in range(data.P) for tt in s_cands):
                _try_insert_sku(cand, anc, s_cands, data)
        else:
            added = 0
            for back in range(1, target_s + 1):
                tt = target_s - back
                if not any(anc in cand[ll][tt] for ll in range(data.P)):
                    if _try_insert_sku(cand, anc, [tt], data) is not None:
                        added += 1
                else:
                    added += 1
                if added >= n_batches_needed:
                    break
            if added < n_batches_needed and not any(anc in cand[ll][target_s] for ll in range(data.P)):
                _try_insert_sku(cand, anc, [target_s], data)

    if not any(target_sku in cand[ll][target_s] for ll in range(data.P)):
        _try_insert_sku(cand, target_sku, [target_s], data)


def _op_prune_and_insert_unmet(
    seq: Schedule, sol: EvaluationResult, data: ProblemData, rng: random.Random
) -> Schedule:
    """Operator 1: Prunes zero-duration batches and inserts unmet SKUs with full ancestor chains."""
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
    total_batches = sum(len(cand[l][t]) for l in range(data.P) for t in range(data.S))
    max_ins = 1 if (data.has_dependencies and total_batches < data.P * 2) else max(2, data.P)
    n_insert = min(len(nz), rng.randint(1, max_ins))
    chosen = rng.choices(nz.tolist(), weights=probs.tolist(), k=n_insert)

    for idx in chosen:
        sku, t_target = divmod(idx, data.S)
        if data.has_dependencies and data.preds[sku]:
            t_ins = rng.choice([tt for tt in (t_target, t_target - 1) if tt >= 0])
            _insert_dependency_chain(cand, sku, t_ins, sol, data, rng)
        else:
            t_cands = [tt for tt in (t_target, t_target - 1, t_target - 2) if tt >= 0]
            _try_insert_sku(cand, sku, t_cands, data)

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
            removed_skus.update(data.ancestors[int(s)])

    pool = list(removed_skus)
    rng.shuffle(pool)

    for t in range(t0, t0 + win):
        for l in lines:
            last_p, ended_p = _line_prev_state(cand, l, t, data)
            if ended_p is not None and _can_direct_carry(ended_p, l, ended_p, t, data):
                if _is_sku_eligible(ended_p, l, t, True, data):
                    if np.sum(data.eff_d[ended_p, t:min(data.S, t + 2)]) > 1e-4:
                        cand[l][t].append(ended_p)

            elig_pool = [
                s for s in pool
                if s not in cand[l][t]
                and _is_sku_eligible(s, l, t, False, data)
                and np.sum(data.eff_d[s, t:min(data.S, t + 3)]) > 1e-4
            ]
            elig_pool.sort(
                key=lambda s: (_latest_win_b(s, l, t, data), -data.eff_d[s, t] * data.eff_cu[s, t])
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

        dem_slice = data.eff_d[sku, t0:t0 + win]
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
    """Operator 8: Surgical single-batch relocation across lines or adjacent shifts."""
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


def _op_dependency_repair(
    seq: Schedule, sol: EvaluationResult, data: ProblemData, rng: random.Random
) -> Schedule:
    """
    Operator 9 (Dependency-aware): Picks an unmet successor SKU (j, s) and schedules its
    full transitive ancestor chain (same-shift, pre-shift, or multi-shift buildup) + j.
    """
    if not data.has_dependencies:
        return _op_relocate_batch(seq, sol, data, rng)

    cand = copy.deepcopy(seq)
    succ_skus = [j for j in range(data.I) if data.preds[j]]
    if not succ_skus:
        return cand

    unmet_pairs = [
        (j, s, sol.unmet[j, s] * data.Cu[j, s])
        for j in succ_skus
        for s in range(data.S)
        if sol.unmet[j, s] > 1e-4
    ]
    if not unmet_pairs:
        j = rng.choice(succ_skus)
        s = rng.randrange(data.S)
    else:
        weights = [w for _, _, w in unmet_pairs]
        j, s, _ = rng.choices(unmet_pairs, weights=weights, k=1)[0]

    _insert_dependency_chain(cand, j, s, sol, data, rng)
    return sanitize_schedule(cand, data)


def _op_insert_chain_or_root(
    seq: Schedule, sol: EvaluationResult, data: ProblemData, rng: random.Random
) -> Schedule:
    """
    Operator 10: Targets a single highest-pain unmet (SKU, shift) and inserts either that
    root SKU or its full dependency chain cleanly (critical for escaping sparse/empty states).
    """
    cand = copy.deepcopy(seq)
    unmet_cost_mat = sol.unmet * data.Cu
    flat = unmet_cost_mat.ravel()
    nz = np.flatnonzero(flat > 1e-4)
    if len(nz) == 0:
        return cand

    probs = flat[nz] / np.sum(flat[nz])
    idx = rng.choices(nz.tolist(), weights=probs.tolist(), k=1)[0]
    sku, s_target = divmod(idx, data.S)

    if data.has_dependencies and data.preds[sku]:
        _insert_dependency_chain(cand, sku, s_target, sol, data, rng)
    else:
        _try_insert_sku(cand, sku, [tt for tt in (s_target, s_target - 1) if tt >= 0], data)

    return sanitize_schedule(cand, data)


def polish_final_schedule(
    best: Schedule,
    best_sol: EvaluationResult,
    data: ProblemData,
    env: gp.Env,
    lp_cache: Dict[ScheduleKey, EvaluationResult],
    verbose: bool = True,
) -> Tuple[Schedule, EvaluationResult]:
    """Post-ALNS deterministic cleanup: prune zero-duration batches, drop unprofitable batches, polish order."""
    cur = copy.deepcopy(best)
    cur_sol = best_sol
    polished = 0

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
    """Runs the complete three-stage ALNS + Exact Gurobi WLS LP matheuristic."""
    rng = random.Random(seed)
    t_start = time.perf_counter()
    lp_cache: Dict[ScheduleKey, EvaluationResult] = {}

    # --- Stage 0 & Multi-Start Stage 1 (with elastic LP feasibility repair) ---
    W = compute_lookahead_windows(data)
    best: Optional[Schedule] = None
    best_sol: Optional[EvaluationResult] = None
    stage1_diag: Dict[str, int] = {}

    for ms in range(max(1, N_MULTISTART)):
        jitter = 1e-4 if ms == 0 else 0.15
        noise = 0.0 if ms == 0 else 0.12
        pref_line = cluster_skus_to_lines(data, rng, jitter=jitter)
        cand = build_constructive_schedule(data, pref_line, W, rng=rng, noise_scale=noise)
        cand, cand_sol, diag = repair_schedule_with_lp(cand, data, env, lp_cache, max_rounds=12)
        if ms == 0:
            stage1_diag = diag
        if best_sol is None or (cand_sol.feasible and cand_sol.total_cost < best_sol.total_cost):
            best = copy.deepcopy(cand)
            best_sol = cand_sol

    if best_sol is None or not best_sol.feasible:
        empty_seq: Schedule = [[[] for _ in range(data.S)] for _ in range(data.P)]
        best = empty_seq
        best_sol = evaluate_schedule_lp(empty_seq, data, env, lp_cache)

    assert best is not None and best_sol is not None
    stage1_cost = float(best_sol.total_cost)
    current = copy.deepcopy(best)
    cur_sol = best_sol

    if verbose:
        n_batches = sum(len(best[l][t]) for l in range(data.P) for t in range(data.S))
        diag_str = f" | Repaired={stage1_diag}" if stage1_diag else ""
        print(
            f"[Stage 1 Multi-Start ({N_MULTISTART} starts) | {time.perf_counter() - t_start:.2f}s] "
            f"Batches={n_batches} | Total={best_sol.total_cost:,.2f} "
            f"(CO={best_sol.co_cost:,.2f}, Prod={best_sol.prod_cost:,.2f}, "
            f"Hold={best_sol.hold_cost:,.2f}, Unmet={best_sol.unmet_cost:,.2f}){diag_str}"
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
        ("dep_repair", _op_dependency_repair),
        ("insert_chain", _op_insert_chain_or_root),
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
        op_name, op_fn = operators[op_idx]

        cand = op_fn(current, cur_sol, data, rng)
        prev_cache_size = len(lp_cache)
        cand_sol = evaluate_schedule_lp(cand, data, env, lp_cache)
        if len(lp_cache) == prev_cache_size:
            cache_hits += 1

        if not cand_sol.feasible and data.has_dependencies and op_name in (
            "prune_insert", "line_window", "dep_repair", "insert_chain"
        ):
            if rng.random() < 0.35:
                cand, cand_sol, _ = repair_schedule_with_lp(cand, data, env, lp_cache, max_rounds=3)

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
                        f"  [Iter {iters:4d} | {time.perf_counter() - t_start:5.2f}s | {op_name:<12s}] "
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
# 7. INDEPENDENT SOLUTION VALIDATOR MODULE (FULL AUDIT OF EQS. 34-44)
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
    carry-over, intra-shift interdependency constraints (34)-(44), and objective reconciliation.
    """
    report = ValidationReport(is_feasible=True)
    violations = report.violations

    if not sol.feasible:
        violations.append("Solution is flagged infeasible (sol.feasible == False).")
        report.is_feasible = False
        return report

    I, S, P = data.I, data.S, data.P

    # 1. Structural key consistency
    expected_keys = {
        (l, t, k) for l in range(P) for t in range(S) for k in range(len(seq[l][t]))
    }
    if set(sol.starts.keys()) != expected_keys or set(sol.durations.keys()) != expected_keys:
        violations.append("Slot key mismatch between discrete schedule `seq` and continuous solution dicts.")

    # 2. Sequencing, eligibility, time windows, durations, changeovers, and carry-over rules
    recalc_co_cost = 0.0
    recalc_prod_cost = 0.0
    prod_matrix = np.zeros((I, S), dtype=float)
    X_ips = np.zeros((I, P, S), dtype=int)
    start_ips: Dict[Tuple[int, int, int], float] = {}
    dur_ips: Dict[Tuple[int, int, int], float] = {}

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
            seen_in_shift: set[int] = set()

            for k, sku in enumerate(run):
                if sku in seen_in_shift:
                    violations.append(f"L{l+1} S{t+1} slot {k}: duplicate SKU {sku+1} in same (line, shift).")
                seen_in_shift.add(sku)
                X_ips[sku, l, t] = 1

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

                rate = float(data.Pr[sku, l, t])
                max_d = float(data.bet[sku, l, t])
                if rate <= 0.0:
                    violations.append(f"L{l+1} S{t+1} slot {k}: SKU {sku+1} has non-positive rate Pr={rate}.")

                start_t = sol.starts.get((l, t, k), -1.0)
                dur_t = sol.durations.get((l, t, k), -1.0)
                end_t = start_t + dur_t
                qty_t = sol.quantities.get((l, t, k), -1.0)

                start_ips[(sku, l, t)] = start_t
                dur_ips[(sku, l, t)] = dur_t

                if dur_t < min_d - tol or dur_t > max_d + tol:
                    violations.append(
                        f"L{l+1} S{t+1} slot {k} (SKU {sku+1}): duration {dur_t:.3f} outside "
                        f"[{min_d:.3f}, {max_d:.3f}]."
                    )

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

    # 3. Eq. (42): Multi-period inventory balance & variable bounds
    for i in range(I):
        for s in range(S):
            inv_is = float(sol.inventory[i, s])
            unmet_is = float(sol.unmet[i, s])
            dem_is = float(data.d[i, s])

            if inv_is < -tol:
                violations.append(f"SKU {i+1} S{s+1}: negative inventory {inv_is:.4f}.")
            if unmet_is < -tol:
                violations.append(f"SKU {i+1} S{s+1}: negative unmet demand {unmet_is:.4f}.")
            if data.lost_sales and unmet_is > dem_is + tol:
                violations.append(
                    f"SKU {i+1} S{s+1}: lost sales unmet {unmet_is:.3f} > demand {dem_is:.3f}."
                )

            internal_cons = sum(
                float(data.cr_ps[i, j]) * prod_matrix[j, s] for j in data.succs[i]
            )

            if s == 0:
                lhs = float(data.init_inv[i]) + prod_matrix[i, 0] - internal_cons + unmet_is - inv_is
            elif data.lost_sales:
                lhs = float(sol.inventory[i, s - 1]) + prod_matrix[i, s] - internal_cons + unmet_is - inv_is
            else:
                lhs = (
                    float(sol.inventory[i, s - 1])
                    - float(sol.unmet[i, s - 1])
                    + prod_matrix[i, s]
                    - internal_cons
                    + unmet_is
                    - inv_is
                )

            if abs(lhs - dem_is) > tol * max(1.0, dem_is, internal_cons):
                violations.append(
                    f"Eq (42) SKU {i+1} S{s+1}: inventory balance violation (LHS={lhs:.4f} vs d={dem_is:.4f})."
                )

    # 4. Eqs. (34)-(41), (43), (44): Direct audit of every intra-shift interdependency constraint
    if data.has_dependencies:
        for s in range(S):
            for j in range(I):
                if not data.preds[j]:
                    continue
                x_sum_j = int(np.sum(X_ips[j, :, s]))
                first_delta = None
                for i in data.preds[j]:
                    d_ijs = int(sol.delta.get((i, j, s), 0))
                    g_ijs = float(sol.gamma.get((i, j, s), 0.0))
                    m_ij = float(data.m_ps[i, j])

                    if g_ijs < m_ij * d_ijs - tol * max(1.0, m_ij):
                        violations.append(
                            f"Eq (34) S{s+1} ({i+1}->{j+1}): gamma={g_ijs:.3f} < m*delta={m_ij * d_ijs:.3f}."
                        )
                    if d_ijs == 0 and g_ijs > tol:
                        violations.append(
                            f"Eq (35) S{s+1} ({i+1}->{j+1}): delta=0 but gamma={g_ijs:.3f} > 0."
                        )
                    for p in range(P):
                        if d_ijs < X_ips[j, p, s]:
                            violations.append(
                                f"Eq (36) S{s+1} ({i+1}->{j+1}) L{p+1}: delta={d_ijs} < X={X_ips[j, p, s]}."
                            )
                    if d_ijs > x_sum_j:
                        violations.append(
                            f"Eq (37) S{s+1} ({i+1}->{j+1}): delta={d_ijs} > sum_p X={x_sum_j}."
                        )
                    if first_delta is None:
                        first_delta = d_ijs
                    elif d_ijs != first_delta:
                        violations.append(
                            f"Eq (38) S{s+1} succ SKU {j+1}: inconsistent delta across predecessors."
                        )

            for i in range(I):
                if not data.succs[i]:
                    continue
                prev_inv = float(data.init_inv[i]) if s == 0 else float(sol.inventory[i, s - 1])
                avail_i = prev_inv + prod_matrix[i, s]

                sum_m_delta = sum(
                    float(data.m_ps[i, k]) * int(sol.delta.get((i, k, s), 0))
                    for k in data.succs[i]
                )
                sum_gamma = sum(float(sol.gamma.get((i, j, s), 0.0)) for j in data.succs[i])

                if avail_i < sum_m_delta - tol * max(1.0, sum_m_delta):
                    violations.append(
                        f"Eq (39) S{s+1} pred SKU {i+1}: avail={avail_i:.3f} < sum(m*delta)={sum_m_delta:.3f}."
                    )

                if sum_gamma > avail_i + tol * max(1.0, avail_i):
                    violations.append(
                        f"Eq (40) S{s+1} pred SKU {i+1}: sum(gamma)={sum_gamma:.3f} > avail={avail_i:.3f}."
                    )

                for j in data.succs[i]:
                    d_ijs = int(sol.delta.get((i, j, s), 0))
                    g_ijs = float(sol.gamma.get((i, j, s), 0.0))
                    cr_ij = float(data.cr_ps[i, j])

                    cons_ij = cr_ij * prod_matrix[j, s]
                    if cons_ij > g_ijs + tol * max(1.0, g_ijs, cons_ij):
                        violations.append(
                            f"Eq (41) S{s+1} ({i+1}->{j+1}): cr*prod={cons_ij:.3f} > gamma={g_ijs:.3f}."
                        )

                    if d_ijs != 1:
                        continue

                    for p_pr in range(P):
                        if X_ips[i, p_pr, s] != 1:
                            continue
                        pr_ip = float(data.Pr[i, p_pr, s])
                        xi_ip = dur_ips[(i, p_pr, s)]
                        t_ip = start_ips[(i, p_pr, s)]

                        if xi_ip * pr_ip + prev_inv < sum_m_delta - tol * max(1.0, sum_m_delta):
                            violations.append(
                                f"Eq (44) S{s+1} pred SKU {i+1} L{p_pr+1}: "
                                f"xi*Pr+l_prev={xi_ip * pr_ip + prev_inv:.3f} < sum(m*delta)={sum_m_delta:.3f}."
                            )

                        req_delay = max(0.0, (sum_m_delta - prev_inv) / pr_ip)
                        for p_line in range(P):
                            if X_ips[j, p_line, s] != 1:
                                continue
                            t_jp = start_ips[(j, p_line, s)]
                            if t_jp < t_ip + req_delay - tol * max(1.0, data.shift_len):
                                violations.append(
                                    f"Eq (43) S{s+1} ({i+1} L{p_pr+1} -> {j+1} L{p_line+1}): "
                                    f"t_j={t_jp:.2f} < t_i+delay={t_ip + req_delay:.2f}."
                                )

    # 5. Exact objective cost reconciliation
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
            "At most one batch per SKU per (line, shift)",
            "SKU eligibility & production rate checks",
            "Time-window [a, b] and shift [0, L] containment",
            "Minimum (alp) & maximum (bet) batch duration bounds",
            "Intra-shift non-overlap & sequence-dependent changeover times (tau)",
            "Shift-boundary carry-over rules" + (" (Strict 1440->0)" if data.strict_boundary_carryover else " (Flexible)"),
            "Production quantity (qty = dur * Pr) consistency",
            "Eq. (42) Multi-shift inventory balance with internal consumption (" + ("Lost Sales" if data.lost_sales else "Backorders") + ")",
            "Exact total & component cost reconciliation",
        ]
        if data.has_dependencies:
            report.checks_passed.extend([
                "Eqs. (34)-(38) Dependency activation delta_{ijs} & allocation bounds gamma_{ijs}",
                "Eqs. (39)-(41) Minimum in-hand supply, allocation cap, and consumption rate cr_{ij}",
                "Eqs. (43)-(44) Intra-shift predecessor lead-time synchronization & batch supply",
            ])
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
    """Renders a multi-line, multi-shift Gantt chart."""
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

    for t in range(S):
        if t % 2 == 1:
            ax.axvspan(t * L, (t + 1) * L, color="#f3f5f8", zorder=0)
        if t > 0:
            ax.axvline(t * L, color="#444444", linestyle="--", linewidth=1.2, zorder=2)

    for l in range(P):
        y_center = P - 1 - l
        for t in range(S):
            offset = t * L
            for k, sku in enumerate(seq[l][t]):
                st_local = sol.starts.get((l, t, k), 0.0)
                dur = sol.durations.get((l, t, k), 0.0)
                qty = sol.quantities.get((l, t, k), 0.0)
                co_t = sol.slot_co_time.get((l, t, k), 0.0)
                is_carry = sol.carry_flags.get((l, t, k), False)

                g_start = offset + st_local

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

    for t in range(S):
        ax.text(
            t * L + L / 2.0, P - 0.35, f"Shift {t + 1}",
            ha="center", va="bottom", fontsize=10, fontweight="bold", color="#222222",
        )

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
    """Prints cost breakdown, fill rate, per-line batch timing, and active dependency allocations."""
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

    if data.has_dependencies:
        prod_mat = np.zeros((data.I, data.S), dtype=float)
        for (l, t, k), qty in sol.quantities.items():
            prod_mat[seq[l][t][k], t] += qty

        active_entries = [
            (s, i, j)
            for (i, j, s), d_val in sorted(sol.delta.items(), key=lambda x: (x[0][2], x[0][0], x[0][1]))
            if d_val == 1 and s < n_show
        ]
        if active_entries:
            print(f"\n======== ACTIVE INTRA-SHIFT DEPENDENCIES (Eqs. 34-44, Shifts 1..{n_show}) ========")
            for s, i, j in active_entries:
                g_val = sol.gamma.get((i, j, s), 0.0)
                m_val = data.m_ps[i, j]
                cons_val = data.cr_ps[i, j] * prod_mat[j, s]
                prev_inv = data.init_inv[i] if s == 0 else sol.inventory[i, s - 1]
                print(
                    f"  Shift {s + 1:2d} | SKU{i + 1} -> SKU{j + 1} | "
                    f"m={m_val:8.2f} <= gamma={g_val:8.2f} | "
                    f"cr*prod_j={cons_val:8.2f} | l_prev_i={prev_inv:8.2f} | prod_i={prod_mat[i, s]:8.2f}"
                )


def save_solution_mat(
    out_path: str, seq: Schedule, sol: EvaluationResult, data: ProblemData, verbose: bool = True
) -> None:
    """Exports numeric solution arrays (including delta and gamma) back to MATLAB .mat format."""
    prod_qty = np.zeros((data.I, data.S, data.P), dtype=float)
    prod_dur = np.zeros((data.I, data.S, data.P), dtype=float)
    for (l, t, k), dur in sol.durations.items():
        sku = seq[l][t][k]
        prod_dur[sku, t, l] += dur
        prod_qty[sku, t, l] += sol.quantities[(l, t, k)]

    delta_arr = np.zeros((data.I, data.I, data.S), dtype=float)
    gamma_arr = np.zeros((data.I, data.I, data.S), dtype=float)
    for (i, j, s), v in sol.delta.items():
        delta_arr[i, j, s] = float(v)
    for (i, j, s), v in sol.gamma.items():
        gamma_arr[i, j, s] = float(v)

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
            "delta": delta_arr,
            "gamma": gamma_arr,
        },
    )
    if verbose:
        print(f"\nSaved solution to {out_path}")


# =============================================================================
# 10. PARALLEL BATCH RUNNER
# =============================================================================

_WORKER_ENV: Optional[gp.Env] = None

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
    global _WORKER_ENV
    if _WORKER_ENV is not None:
        try:
            _WORKER_ENV.dispose()
        except Exception:
            pass
        _WORKER_ENV = None


def _init_worker(wls_access_id: str, wls_secret: str, wls_license_id: int) -> None:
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
    idx: int = task["index"]
    raw_name: str = task["raw_name"]
    mat_path: str = task["mat_path"]
    out_dir: str = task["out_dir"]
    time_limit: float = task["time_limit"]
    shift_len: float = task["shift_len"]
    lost_sales: bool = task["lost_sales"]
    strict_carry: bool = task["strict_carry"]
    dep_orientation: str = task["dep_orientation"]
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

        data = load_mat_data(
            mat_path,
            shift_len=shift_len,
            lost_sales=lost_sales,
            strict_boundary_carryover=strict_carry,
            dep_orientation=dep_orientation,
            verbose=False,
        )
        row["I"], row["P"], row["S"] = data.I, data.P, data.S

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

        report = validate_solution(best_seq, best_sol, data)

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

        if save_mat:
            sol_mat_path = str(Path(out_dir) / f"solution_{stem}.mat")
            save_solution_mat(sol_mat_path, best_seq, best_sol, data, verbose=False)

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
    """Reads .mat instance names from a plain-text file (handles UTF-8/BOM and latin-1)."""
    p = Path(txt_path)
    if not p.exists():
        raise FileNotFoundError(f"Instance list file not found: {p.resolve()}")
    if p.suffix.lower() == ".mat":
        raise ValueError(
            f"Expected a .txt instance list file, but got '{p.name}'. "
            f"To run a single .mat file, use: --single {txt_path}"
        )

    try:
        text = p.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        text = p.read_text(encoding="latin-1")

    entries: List[Tuple[int, str, str]] = []
    base_dir = Path(data_dir)

    for line in text.splitlines():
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
    tmp_path = csv_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for idx in sorted(rows_by_index.keys()):
            writer.writerow(rows_by_index[idx])
    os.replace(tmp_path, csv_path)


def run_batch(args: argparse.Namespace) -> None:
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
          f"Carry-over: {'Strict (1440->0)' if args.strict_carry else 'Flexible'} | "
          f"Dep Orient: {args.dep_orient}")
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
            "dep_orientation": args.dep_orient,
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
    mat_path = args.single
    if args.inspect:
        inspect_mat(mat_path)
        return

    data = load_mat_data(
        mat_path,
        shift_len=SHIFT_LENGTH,
        lost_sales=(not args.backorder),
        strict_boundary_carryover=args.strict_carry,
        dep_orientation=args.dep_orient,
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
        description="ALNS + Exact Gurobi WLS Batch Scheduling & Lot-Sizing Solver (Eqs. 34-44)"
    )
    parser.add_argument("--list", type=str, default=INSTANCES_TXT, help="Text file listing .mat instance names")
    parser.add_argument("--data-dir", type=str, default=DATA_DIR, help="Directory containing the .mat files")
    parser.add_argument("--single", type=str, default=None, help="Run a single .mat file instead of batch mode")
    parser.add_argument("--inspect", action="store_true", default=False, help="Inspect --single .mat variables and exit")

    parser.add_argument("--out-dir", type=str, default=OUTPUT_DIR, help="Folder for Gantt PNGs and CSV")
    parser.add_argument("--csv", type=str, default=CSV_FILENAME, help="CSV summary filename")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS, help="Parallel instances to run (default: 4)")
    parser.add_argument("--time", type=float, default=TIME_LIMIT_SEC, help="ALNS seconds per instance (default: 300)")

    parser.add_argument("--backorder", action="store_true", default=(not LOST_SALES), help="Use backorders instead of lost sales")
    parser.add_argument("--strict-carry", action="store_true", default=STRICT_BOUNDARY_CARRYOVER, help="Require strict 1440->0 carry-over")
    parser.add_argument(
        "--dep-orient",
        type=str,
        choices=("succ_pred", "pred_succ"),
        default=MAT_DEP_ORIENTATION,
        help="Orientation of m/cr in .mat: 'succ_pred' = m[succ,pred], 'pred_succ' = m[pred,succ]",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed")
    parser.add_argument("--save-mat", action="store_true", default=SAVE_SOLUTION_MAT, help="Also export .mat solution files")
    parser.add_argument("--show-gantt", action="store_true", default=SHOW_GANTT_WINDOW, help="Show interactive Gantt in --single mode")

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

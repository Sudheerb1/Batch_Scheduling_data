import os
import glob
import re
import csv
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import gurobipy as gp
from gurobipy import GRB


# =====================================================================
# 1. EXTRACT .MAT DATA AND MAP TO FORMULATION INDICES (0, 1..|N|, "*")
# =====================================================================
def _extract_count(arr):
    """Returns integer count whether the .mat entry is a scalar (e.g. 5) or a vector (1..5)."""
    sq = np.squeeze(arr)
    return int(sq) if sq.ndim == 0 else int(sq.size)


def _get_ips(arr, i, p, s, I, P, S):
    """Extracts value for 1-based MATLAB (i, p, s) from a .mat array."""
    sq = np.squeeze(arr)
    if sq.ndim == 0:
        return float(sq)
    if sq.ndim == 3:
        if sq.shape == (I, P, S):
            return float(sq[i - 1, p - 1, s - 1])
        elif sq.shape == (P, I, S):
            return float(sq[p - 1, i - 1, s - 1])
    if sq.ndim == 2:
        if sq.shape == (I, P):
            return float(sq[i - 1, p - 1])
        elif sq.shape == (I, S):
            return float(sq[i - 1, s - 1])
        elif sq.shape == (P, I):
            return float(sq[p - 1, i - 1])
    if sq.ndim == 1:
        return float(sq[i - 1])
    return float(sq[i - 1, p - 1, s - 1])


def _get_ijps(arr, i, j, p, s, I, P, S):
    """Extracts value for 1-based MATLAB (i, j, p, s) from a .mat array."""
    sq = np.squeeze(arr)
    if sq.ndim == 0:
        return float(sq)
    if sq.ndim == 4:
        if sq.shape == (I, I, P, S):
            return float(sq[i - 1, j - 1, p - 1, s - 1])
        elif sq.shape == (P, I, I, S):
            return float(sq[p - 1, i - 1, j - 1, s - 1])
    if sq.ndim == 3:
        if sq.shape == (I, I, P):
            return float(sq[i - 1, j - 1, p - 1])
        elif sq.shape == (P, I, I):
            return float(sq[p - 1, i - 1, j - 1])
        elif sq.shape == (I, I, S):
            return float(sq[i - 1, j - 1, s - 1])
    if sq.ndim == 2:
        return float(sq[i - 1, j - 1])
    return float(sq[i - 1, j - 1, p - 1, s - 1])


def _get_is(arr, i, s, I, S):
    """Extracts value for 1-based MATLAB (i, s) from a .mat array."""
    sq = np.squeeze(arr)
    if sq.ndim == 0:
        return float(sq)
    if sq.ndim == 2:
        if sq.shape == (I, S):
            return float(sq[i - 1, s - 1])
        elif sq.shape == (S, I):
            return float(sq[s - 1, i - 1])
    flat = sq.flatten()
    return float(flat[i - 1])


# [INTERDEP] Exact 2D MATLAB matrix extractor for m and cr (supports (I, I) or (I-2, I-2))
def _get_ij_mat(arr, r, c, I):
    """Extracts 1-based MATLAB (r, c) entry from (I, I) or (I-2, I-2) SKU-only matrix."""
    sq = np.squeeze(arr)
    if sq.ndim == 0:
        return float(sq)
    if sq.shape == (I, I):
        return float(sq[r - 1, c - 1])
    elif sq.shape == (I - 2, I - 2):
        if 2 <= r <= I - 1 and 2 <= c <= I - 1:
            return float(sq[r - 2, c - 2])
        return 0.0
    return float(sq[r - 1, c - 1])


# [SENSITIVITY] Cumulative BOM matrix R = (I - CR)^(-1) for echelon effective cost & critical ratio
def compute_leontief_bom(N, cr):
    """
    Computes R = (I - CR)^(-1), where R[i, j] gives total direct + indirect units of
    predecessor SKU i required to produce 1 unit of SKU j (R[j, j] = 1).
    Reduces to the identity matrix when cr is empty (no interdependencies).
    """
    n = len(N)
    idx = {sku: k for k, sku in enumerate(N)}
    CR_mat = np.zeros((n, n), dtype=float)
    for (i, j), cr_val in cr.items():
        CR_mat[idx[i], idx[j]] = cr_val

    A = np.eye(n) - CR_mat
    if abs(np.linalg.det(A)) < 1e-12:
        raise ValueError("BOM matrix (I - CR) is singular; check for cyclic interdependencies.")
    R_mat = np.linalg.inv(A)
    return {(i, j): float(R_mat[idx[i], idx[j]]) for i in N for j in N}


def load_data_from_mat(mat_path="data.mat"):
    """
    Loads ['C', 'Ci', 'Cp', 'Cu', 'I', 'P', 'Pr', 'S', 'T', 'a', 'alp', 'b', 'bet',
    'd', 'tau', 'm', 'cr'] from .mat file(s) and maps MATLAB 1..I indices to:
      - START = 0         (0_s)  <- MATLAB index 1
      - N     = 1 .. I-2  (SKUs) <- MATLAB indices 2 .. I-1
      - END   = "*"       (*_s)  <- MATLAB index I
    MATLAB m(row=j, col=i) and cr(row=j, col=i) are mapped into formulation order
    m[i, j] and cr[i, j] with i in prec(j), j in succ(i).
    """
    mat_dict = {}
    if os.path.isdir(mat_path):
        mat_files = glob.glob(os.path.join(mat_path, "*.mat"))
        if not mat_files:
            raise FileNotFoundError(f"No .mat files found in directory: {mat_path}")
        for fpath in mat_files:
            mat_dict.update(sio.loadmat(fpath, squeeze_me=False))
        print(f"[INFO] Loaded {len(mat_files)} .mat files from folder: {mat_path}")
    else:
        if not os.path.exists(mat_path):
            raise FileNotFoundError(f".mat file not found: {mat_path}")
        mat_dict.update(sio.loadmat(mat_path, squeeze_me=False))
        print(f"[INFO] Loaded .mat file: {mat_path}")

    I = _extract_count(mat_dict["I"])
    P = _extract_count(mat_dict["P"])
    S = _extract_count(mat_dict["S"])

    START = 0                           # Starting depot: 0_s
    END = "*"                           # Ending depot:   *_s
    N = list(range(1, I - 1))           # Physical SKUs:  1 .. |N|  (where |N| = I - 2)
    N_0 = [START] + N                   # N U {0_s}
    N_star = N + [END]                  # N U {*_s}
    N_all = [START] + N + [END]         # N U {0_s, *_s}
    P_set = list(range(1, P + 1))       # 1 .. |P|
    S_set = list(range(1, S + 1))       # 1 .. |S|

    mat_idx = {START: 1, **{i: i + 1 for i in N}, END: I}

    print(f"[INFO] Dimensions -> Start Depot=0, |N|={len(N)} (SKUs 1..{len(N)}), End Depot=*, |P|={P}, |S|={S}")

    T_sq = np.squeeze(mat_dict["T"])
    if T_sq.ndim == 0 or T_sq.size == 1:
        T_scalar = float(T_sq)
        T = {s: T_scalar for s in S_set}
    else:
        T_flat = T_sq.flatten()
        T = {s: float(T_flat[s - 1]) for s in S_set}

    Pr_arr = mat_dict["Pr"]
    tau_arr = mat_dict["tau"]
    alp_arr = mat_dict["alp"]
    bet_arr = mat_dict["bet"]
    a_arr = mat_dict["a"]
    b_arr = mat_dict["b"]
    d_arr = mat_dict["d"]
    C_arr = mat_dict["C"]
    Cp_arr = mat_dict["Cp"]
    Cu_arr = mat_dict["Cu"]
    Ci_arr = mat_dict["Ci"]
    m_arr = mat_dict["m"]
    cr_arr = mat_dict["cr"]

    Pr, alp, bet, a, b, Cp = {}, {}, {}, {}, {}, {}
    for i in N_all:
        mi = mat_idx[i]
        for p in P_set:
            for s in S_set:
                Pr[i, p, s] = _get_ips(Pr_arr, mi, p, s, I, P, S)
                alp[i, p, s] = _get_ips(alp_arr, mi, p, s, I, P, S)
                bet[i, p, s] = _get_ips(bet_arr, mi, p, s, I, P, S)
                a[i, p, s] = _get_ips(a_arr, mi, p, s, I, P, S)
                b[i, p, s] = _get_ips(b_arr, mi, p, s, I, P, S)
                Cp[i, p, s] = _get_ips(Cp_arr, mi, p, s, I, P, S)

    tau, C = {}, {}
    for i in N_all:
        mi = mat_idx[i]
        for j in N_all:
            mj = mat_idx[j]
            for p in P_set:
                for s in S_set:
                    tau[i, j, p, s] = _get_ijps(tau_arr, mi, mj, p, s, I, P, S)
                    C[i, j, p, s] = _get_ijps(C_arr, mi, mj, p, s, I, P, S)

    d, Cu, Ci = {}, {}, {}
    for i in N_all:
        mi = mat_idx[i]
        for s in S_set:
            d[i, s] = _get_is(d_arr, mi, s, I, S)
            Cu[i, s] = _get_is(Cu_arr, mi, s, I, S)
            Ci[i, s] = _get_is(Ci_arr, mi, s, I, S)

    # [INTERDEP] Extract m_{ij} and cr_{ij} from MATLAB m(succ=j, pred=i) & cr(succ=j, pred=i)
    m, cr = {}, {}
    prec = {j: [] for j in N}
    succ = {i: [] for i in N}
    dep_edges = []

    for i in N:
        for j in N:
            if i == j:
                continue
            m_val = _get_ij_mat(m_arr, mat_idx[j], mat_idx[i], I)
            cr_val = _get_ij_mat(cr_arr, mat_idx[j], mat_idx[i], I)
            if abs(m_val) > 1e-9:
                if cr_val <= 1e-9:
                    raise ValueError(
                        f"Active dependency SKU {i} -> SKU {j} has m={m_val}, but cr={cr_val} <= 0."
                    )
                m[i, j] = m_val
                cr[i, j] = cr_val
                succ[i].append(j)
                prec[j].append(i)
                dep_edges.append((i, j))

    # [SENSITIVITY] Precompute cumulative BOM matrix R_bom = (I - CR)^(-1)
    R_bom = compute_leontief_bom(N, cr)

    active_links = [(i, j, m[i, j], cr[i, j]) for (i, j) in dep_edges]
    print(f"[INFO] Active predecessor->successor links (i -> j, m_ij, cr_ij): {active_links}")

    return (
        START, END, N, N_0, N_star, N_all, P_set, S_set,
        T, Pr, tau, alp, bet, a, b, d, C, Cp, Cu, Ci,
        m, cr, prec, succ, dep_edges, R_bom
    )


# =====================================================================
# 2. VERIFICATION, SCHEDULE PRINTING, GANTT CHART & LOG PARSING
# =====================================================================
# [INTERDEP] Solution auditor (returns list of issues; prints optionally)
def verify_solution(
    START, END, N, N_0, N_star, P_set, S_set, T, a, b, tau, Pr,
    x_val, t_val, xi_val, c_val, l_val,
    m, cr, prec, succ, delta_val, gamma_val, tol=1e-3, verbose=True
):
    """Independently audits the Gurobi solution against all physical constraints."""
    issues = []

    for s in S_set:
        for p in P_set:
            curr = START
            visited = set()
            while curr != END:
                nxts = [j for j in N_star if j != curr and x_val.get((curr, j, p, s), 0.0) > 0.5]
                if len(nxts) != 1:
                    issues.append(f"Broken path at ({curr}, line={p}, shift={s}): outgoing={nxts}")
                    break
                nxt = nxts[0]
                if nxt != END:
                    if nxt in visited:
                        issues.append(f"Cycle detected at SKU {nxt} (line={p}, shift={s})")
                        break
                    visited.add(nxt)
                curr = nxt

            active = {i for i in N if sum(x_val.get((k, i, p, s), 0.0) for k in N_0 if k != i) > 0.5}
            if active - visited:
                issues.append(f"Disconnected subtour on line={p}, shift={s}: SKUs {sorted(active - visited)}")

            for i in N_0:
                for j in N:
                    if i != j and x_val.get((i, j, p, s), 0.0) > 0.5:
                        lhs = (T[s] if i == START else t_val[i, p, s] + xi_val[i, p, s]) + tau[i, j, p, s]
                        if lhs > t_val[j, p, s] + tol:
                            issues.append(
                                f"Timing violation arc ({i}->{j}, line={p}, shift={s}): {lhs:.2f} > {t_val[j, p, s]:.2f}"
                            )

            for i in active:
                if t_val[i, p, s] < a[i, p, s] - tol:
                    issues.append(f"TW start violation (SKU {i}, line={p}, shift={s})")
                if t_val[i, p, s] + xi_val[i, p, s] > b[i, p, s] + tol:
                    issues.append(f"TW end violation (SKU {i}, line={p}, shift={s})")

        for i in N:
            prev_inv = l_val[i, s - 1] if s > 1 else 0.0
            prod = sum(xi_val[i, p, s] * Pr[i, p, s] for p in P_set)
            trans_out = sum(gamma_val.get((i, j, s), 0.0) for j in succ[i])
            expected_l = prev_inv + prod - c_val[i, s] - trans_out
            if abs(l_val[i, s] - expected_l) > 1e-1:
                issues.append(f"Inv balance mismatch (SKU {i}, shift={s}): {l_val[i, s]:.2f} vs {expected_l:.2f}")

        for j in N:
            for i in prec[j]:
                cum_prod = sum(xi_val[j, p, k] * Pr[j, p, k] for k in range(1, s + 1) for p in P_set)
                cum_gam = sum(gamma_val.get((i, j, k), 0.0) for k in range(1, s + 1))
                if cum_prod > cum_gam / cr[i, j] + 1e-1:
                    issues.append(f"BOM violation ({i}->{j}, shift={s})")

        for i in N:
            if not succ[i]:
                continue
            prev_inv = l_val[i, s - 1] if s > 1 else 0.0
            req_qty = sum(m[i, k] * delta_val.get((i, k, s), 0.0) for k in succ[i])
            for j in succ[i]:
                if delta_val.get((i, j, s), 0.0) <= 0.5:
                    continue
                for p in P_set:
                    if sum(x_val.get((node, j, p, s), 0.0) for node in N_0 if node != j) <= 0.5:
                        continue
                    for p1 in P_set:
                        if sum(x_val.get((node, i, p1, s), 0.0) for node in N_0 if node != i) <= 0.5:
                            continue
                        lag = max(0.0, (req_qty - prev_inv) / Pr[i, p1, s]) if Pr[i, p1, s] > 1e-9 else 0.0
                        if t_val[j, p, s] < t_val[i, p1, s] + lag - tol:
                            issues.append(
                                f"Prec timing violation ({i}->{j}, p'={p1}, p={p}, shift={s}): "
                                f"{t_val[j, p, s]:.2f} < {t_val[i, p1, s] + lag:.2f}"
                            )

    if verbose:
        if not issues:
            print("[CHECK PASSED] Zero subtours; all timing, time-window, inventory, and dependency constraints verified.")
        else:
            print(f"[CHECK FAILED] Found {len(issues)} issue(s):")
            for msg in issues[:15]:
                print("  -", msg)

    return issues


# [INTERDEP] Detailed schedule printer with intermediate transfer breakdown
def print_detailed_schedule(
    START, END, N, N_0, N_star, P_set, S_set, a, b, Pr, tau, d, succ, dep_edges,
    x_val, t_val, xi_val, c_val, l_val, delta_val, gamma_val
):
    """Prints shift-by-shift production, continuity, intermediate transfers, and inventory schedule."""
    S = len(S_set)
    print("\n" + "=" * 104)
    print("DETAILED PRODUCTION, INTERDEPENDENCY TRANSFER & INVENTORY SCHEDULE (RLT)")
    print("=" * 104)

    for s in S_set:
        s_start = min(a[i, p, s] for i in N for p in P_set)
        s_end = max(b[i, p, s] for i in N for p in P_set)
        print(f"\n>>> SHIFT {s} (Window: {s_start:.1f} to {s_end:.1f}) <<<")
        print("-" * 104)

        for p in P_set:
            curr = START
            path_edges = []
            visited = set()
            while curr != END:
                next_nodes = [j for j in N_star if j != curr and x_val.get((curr, j, p, s), 0.0) > 0.5]
                if not next_nodes:
                    break
                nxt = next_nodes[0]
                if nxt == END or nxt in visited:
                    break
                path_edges.append((curr, nxt))
                visited.add(nxt)
                curr = nxt

            if not path_edges:
                print(f"  Line {p}: [IDLE ENTIRE SHIFT] (0 -> *)")
            else:
                seq_str = " -> ".join(["0"] + [str(nxt) for _, nxt in path_edges] + ["*"])
                print(f"  Line {p} Sequence: {seq_str}")
                for pred_node, i in path_edges:
                    start = t_val.get((i, p, s), 0.0)
                    dur = xi_val.get((i, p, s), 0.0)
                    end = start + dur
                    qty = dur * Pr[i, p, s]
                    setup_t = tau[pred_node, i, p, s]

                    is_split_out = (
                        s < S
                        and x_val.get((i, END, p, s), 0.0) > 0.5
                        and x_val.get((START, i, p, s + 1), 0.0) > 0.5
                    )
                    is_split_in = (
                        s > 1
                        and x_val.get((i, END, p, s - 1), 0.0) > 0.5
                        and x_val.get((START, i, p, s), 0.0) > 0.5
                    )
                    setup_str = f"Setup({pred_node}->{i}): {setup_t:.2f} | " if setup_t > 1e-4 else ""
                    cont_in = f"[CONTINUED FROM SHIFT {s - 1}] " if is_split_in else ""
                    cont_out = f" [CONTINUES INTO SHIFT {s + 1}]" if is_split_out else ""
                    print(
                        f"    SKU {i:<2} | {cont_in}{setup_str}"
                        f"Start: {start:6.2f} -> End: {end:6.2f} "
                        f"(Run: {dur:5.2f}, Qty: {qty:6.1f}u){cont_out}"
                    )

        active_transfers = [
            (i, j, delta_val[i, j, s], gamma_val[i, j, s])
            for (i, j) in dep_edges
            if delta_val.get((i, j, s), 0.0) > 0.5 or gamma_val.get((i, j, s), 0.0) > 1e-4
        ]
        if active_transfers:
            print("  Active Intermediate Transfers (i -> j):")
            for (i, j, dv, gv) in active_transfers:
                print(f"    SKU {i} -> SKU {j} | delta={dv:.0f} | gamma={gv:8.2f}u")

        print("  " + "." * 100)
        print(
            f"  {'Node':<6} | {'Demand (d)':>10} | {'Supplied (c)':>14} | "
            f"{'Unmet (d-c)':>12} | {'Transferred (gam)':>19} | {'End Inv (l)':>12}"
        )
        for i in N:
            unmet_val = max(0.0, d[i, s] - c_val[i, s])
            trans_val = sum(gamma_val.get((i, j, s), 0.0) for j in succ[i])
            print(
                f"  SKU {i:<2} | {d[i, s]:10.1f} | {c_val[i, s]:14.1f} | "
                f"{unmet_val:12.1f} | {trans_val:19.1f} | {l_val[i, s]:12.1f}"
            )
    print("=" * 104 + "\n")


# [INTERDEP] Multi-line Gantt chart generator (Agg-safe: saves and closes cleanly)
def plot_gantt_chart(
    START, END, N, N_0, P_set, S_set, T, a, b, tau, Pr,
    x_val, t_val, xi_val, filename="gantt_interdependencies_RLT.png"
):
    """Plots a multi-line Gantt chart for physical SKUs (i in N)."""
    S = len(S_set)
    fig, ax = plt.subplots(figsize=(14.0, max(5.0, len(P_set) * 1.4)))
    cmap = plt.get_cmap("tab20" if len(N) > 10 else "tab10")
    colors = {i: cmap((i - 1) % cmap.N) for i in N}

    s1_max_b = max(b[i, p, 1] for i in N for p in P_set)
    s2_min_a = min(a[i, p, 2] for i in N for p in P_set) if S > 1 else s1_max_b
    reset_per_shift = (S > 1 and s2_min_a < s1_max_b - 1e-4)

    shift_offsets = {}
    shift_boundaries = []
    if reset_per_shift:
        cursor = 0.0
        shift_boundaries.append(cursor)
        for s in S_set:
            s_min = min(min(a[i, p, s] for i in N for p in P_set), T[s])
            s_max = max(b[i, p, s] for i in N for p in P_set)
            shift_offsets[s] = cursor - s_min
            cursor += (s_max - s_min)
            shift_boundaries.append(cursor)
    else:
        s1_min = min(min(a[i, p, 1] for i in N for p in P_set), T[1])
        shift_boundaries.append(s1_min)
        for s in S_set:
            shift_offsets[s] = 0.0
            shift_boundaries.append(max(b[i, p, s] for i in N for p in P_set))

    for idx, p in enumerate(P_set):
        y_pos = idx * 10
        for s in S_set:
            offset = shift_offsets[s]
            for i in N:
                dur = xi_val.get((i, p, s), 0.0)
                start = offset + t_val.get((i, p, s), 0.0)

                for k in N_0:
                    if k != i and x_val.get((k, i, p, s), 0.0) > 0.5:
                        setup_dur = tau[k, i, p, s]
                        if setup_dur > 1e-4:
                            setup_start = start - setup_dur
                            ax.broken_barh(
                                [(setup_start, setup_dur)],
                                (y_pos - 3, 6),
                                facecolors="lightgrey",
                                edgecolors="dimgray",
                                hatch="//",
                                linewidth=1.0
                            )
                            ax.text(
                                setup_start + setup_dur / 2, y_pos,
                                f"S({k}->{i})",
                                ha="center", va="center", fontsize=7, color="black", rotation=90
                            )

                if dur > 1e-4:
                    qty = dur * Pr[i, p, s]
                    is_split_out = (
                        s < S
                        and x_val.get((i, END, p, s), 0.0) > 0.5
                        and x_val.get((START, i, p, s + 1), 0.0) > 0.5
                    )
                    is_split_in = (
                        s > 1
                        and x_val.get((i, END, p, s - 1), 0.0) > 0.5
                        and x_val.get((START, i, p, s), 0.0) > 0.5
                    )
                    is_continuous = is_split_out or is_split_in
                    edge_col = "crimson" if is_continuous else "black"
                    line_w = 2.4 if is_continuous else 1.2

                    ax.broken_barh(
                        [(start, dur)],
                        (y_pos - 3, 6),
                        facecolors=colors[i],
                        edgecolors=edge_col,
                        linewidth=line_w,
                        alpha=0.90
                    )
                    tag = ""
                    if is_split_in and is_split_out:
                        tag = "\n[Cont. <->]"
                    elif is_split_out:
                        tag = "\n[Cont. ->]"
                    elif is_split_in:
                        tag = "\n[<- Cont.]"

                    ax.text(
                        start + dur / 2, y_pos,
                        f"SKU {i}\n({qty:.0f}u){tag}",
                        ha="center", va="center", color="white", fontweight="bold", fontsize=8
                    )

    for s_time in shift_boundaries:
        ax.axvline(x=s_time, color="black", linestyle="--", linewidth=1.3, alpha=0.75)

    ax.set_yticks([idx * 10 for idx in range(len(P_set))])
    ax.set_yticklabels([f"Line {p}" for p in P_set], fontsize=10, fontweight="bold")
    ax.set_xlim(shift_boundaries[0], shift_boundaries[-1])
    ax.set_ylim(-6, (len(P_set) - 1) * 10 + 8)
    ax.set_xlabel("Time", fontsize=10, fontweight="bold")
    ax.set_title("Production Schedule Gantt Chart (Interdependencies - RLT)", fontsize=12, fontweight="bold")
    ax.grid(True, axis="x", linestyle=":", alpha=0.5)

    legend_handles = [mpatches.Patch(color=colors[i], label=f"SKU {i}") for i in N]
    legend_handles.append(mpatches.Patch(facecolor="lightgrey", edgecolor="dimgray", hatch="//", label="Changeover"))
    legend_handles.append(mpatches.Patch(facecolor="white", edgecolor="crimson", linewidth=2.4, label="Continuous Split Batch"))
    ax.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.5)

    plt.tight_layout()
    abs_path = os.path.abspath(filename)
    plt.savefig(abs_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def parse_gurobi_log(log_path):
    """Extracts presolve stats and root relaxation objective from a Gurobi log file."""
    metrics = {
        "rows_after_presolve": None,
        "cols_after_presolve": None,
        "nzs_after_presolve": None,
        "presolve_time_sec": None,
        "root_node_relaxation": None,
    }
    if not os.path.exists(log_path):
        return metrics

    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    m_presolved = re.search(
        r"Presolved:\s+(\d+)\s+rows,\s+(\d+)\s+columns,\s+(\d+)\s+nonzeros", text
    )
    if m_presolved:
        metrics["rows_after_presolve"] = int(m_presolved.group(1))
        metrics["cols_after_presolve"] = int(m_presolved.group(2))
        metrics["nzs_after_presolve"] = int(m_presolved.group(3))
    elif "Presolve: All rows and columns removed" in text:
        metrics["rows_after_presolve"] = 0
        metrics["cols_after_presolve"] = 0
        metrics["nzs_after_presolve"] = 0

    m_ptime = re.search(r"Presolve time:\s+([0-9.]+)s", text)
    if m_ptime:
        metrics["presolve_time_sec"] = float(m_ptime.group(1))

    m_root = re.search(r"Root relaxation:\s+objective\s+([-+0-9.eE]+)", text)
    if m_root:
        metrics["root_node_relaxation"] = round(float(m_root.group(1)), 4)

    return metrics


# =====================================================================
# 3. OPTIMIZATION MODEL (RLT + INTERDEPENDENCIES + CU/CP SENSITIVITY SWEEP)
# =====================================================================
def solve_batch_model_interdep_RLT(
    mat_path="data.mat",
    output_dir="results_sensitivity_dep",
    threads_per_worker=2,
    cp_values=None,
    cu_values=None,
    cp_mode="absolute",
    cu_mode="relative_to_cp_eff",
    ci_constant=0.05,
    time_limit=3600.0,
    verify_each_run=True,
    save_gantt=False,
):
    """
    Builds the RLT batch scheduling MILP with interdependencies (Constraints 1-14 & 24-31)
    once per instance, then runs a full (CP, CU) sensitivity sweep using model.reset(1).
    """
    if cp_values is None:
        cp_values = [round(float(v), 4) for v in np.linspace(0.1, 1.0, 7)]
    if cu_values is None:
        cu_values = [round(float(v), 4) for v in np.linspace(0.5, 2.5, 9)]

    instance_name = os.path.splitext(os.path.basename(mat_path))[0]
    os.makedirs(os.path.join(output_dir, "logs"), exist_ok=True)
    if save_gantt:
        os.makedirs(os.path.join(output_dir, "gantt"), exist_ok=True)

    wls_options = {
        "WLSACCESSID": "f48dd988-332b-48da-aa39-430e57afdd0c",
        "WLSSECRET": "6f54c935-4651-4e10-9032-87b05c2dffdf",
        "LICENSEID": 2649393,           # Must be an int, not a string
    }

    (
        START, END, N, N_0, N_star, N_all, P_set, S_set,
        T, Pr, tau, alp, bet, a, b, d, C, base_Cp, base_Cu, base_Ci,
        m, cr, prec, succ, dep_edges, R_bom
    ) = load_data_from_mat(mat_path=mat_path)

    N_set = set(N)
    S = len(S_set)

    # [SENSITIVITY] Validate CU sweep bounds so relative sweeps straddle the break-even threshold
    if cu_mode in ("relative_to_cp", "relative_to_cp_eff"):
        if min(cu_values) <= 0.0 or min(cu_values) >= 1.0:
            raise ValueError(
                f"In '{cu_mode}' mode, cu_values ({cu_values}) must start strictly "
                f"between 0 and 1 to span the break-even threshold."
            )

    if cp_mode == "absolute":
        min_cp = min(float(v) for v in cp_values)
    elif cp_mode == "multiplier":
        min_cp = min(
            base_Cp[i, p, s] * float(v)
            for i in N for p in P_set for s in S_set for v in cp_values
        )
    else:
        raise ValueError(f"Unknown cp_mode '{cp_mode}'. Use 'absolute' or 'multiplier'.")

    if ci_constant is not None:
        ci_val = float(ci_constant)
        if ci_val < 0.0 or ci_val >= min_cp:
            raise ValueError(
                f"Constant CI ({ci_val}) must satisfy 0 <= CI < min(CP) ({min_cp})."
            )
        Ci = {
            (i, s): (ci_val if i in N_set else base_Ci[i, s])
            for (i, s) in base_Ci
        }
    else:
        Ci = base_Ci

    instance_results = []

    with gp.Env(empty=True) as env:
        env.setParam("LogToConsole", 0)
        if wls_options["WLSACCESSID"] and wls_options["WLSSECRET"] and wls_options["LICENSEID"]:
            for k, v in wls_options.items():
                env.setParam(k, v)
        env.start()

        with gp.Model(f"Batch_Scheduling_Interdep_Model_{instance_name}", env=env) as model:
            model.setParam("LogToConsole", 0)
            model.setParam("Threads", threads_per_worker)
            model.setParam("DisplayInterval", 1)
            model.setParam("MIPGap", 1e-4)
            model.setParam("TimeLimit", time_limit)

            # --- Decision Variables (exact structure from reference interdependency code) ---
            x = model.addVars(N_0, N_star, P_set, S_set, lb=0.0, ub=1.0, vtype=GRB.BINARY, name="x")
            t = model.addVars(N_all, P_set, S_set, lb=0.0, vtype=GRB.CONTINUOUS, name="t")
            xi = model.addVars(N_all, P_set, S_set, lb=0.0, vtype=GRB.CONTINUOUS, name="xi")
            c = model.addVars(N, S_set, lb=0.0, vtype=GRB.CONTINUOUS, name="c")
            l = model.addVars(N, S_set, lb=0.0, vtype=GRB.CONTINUOUS, name="l")
            t_bar = model.addVars(N_0, N_star, P_set, S_set, lb=0.0, vtype=GRB.CONTINUOUS, name="t_bar")
            xi_bar = model.addVars(N_0, N_star, P_set, S_set, lb=0.0, vtype=GRB.CONTINUOUS, name="xi_bar")
            # [INTERDEP] Binary activation delta and continuous intermediate transfer gamma
            delta = model.addVars(N, N, S_set, lb=0.0, ub=1.0, vtype=GRB.BINARY, name="delta")
            gamma = model.addVars(N, N, S_set, lb=0.0, vtype=GRB.CONTINUOUS, name="gamma")

            # --- Static Objective Components (independent of CP and CU) ---
            changeover_cost = gp.quicksum(
                C[i, j, p, s] * x[i, j, p, s]
                for i in N_0 for j in N_star for p in P_set for s in S_set if i != j
            )
            holding_cost = gp.quicksum(
                Ci[i, s] * l[i, s]
                for i in N for s in S_set
            )

            # =================================================================
            # BASE CONSTRAINTS WITH RLT SEQUENCING (Built once per instance)
            # =================================================================

            # Zero out depot durations, idle arc t_bar, and diagonal self-arcs
            for s in S_set:
                for p in P_set:
                    model.addConstr(xi[0, p, s] == 0.0, name=f"Zero_xi_start_{s}_{p}")
                    model.addConstr(xi["*", p, s] == 0.0, name=f"Zero_xi_end_{s}_{p}")
                    model.addConstr(t_bar[0, "*", p, s] == 0.0, name=f"Zero_tbar_idle_{s}_{p}")
                    for j in N_star:
                        model.addConstr(xi_bar[0, j, p, s] == 0.0, name=f"Zero_xibar_start_{s}_{p}_{j}")
                    for i in N:
                        model.addConstr(x[i, i, p, s] == 0, name=f"No_self_arc_{s}_{p}_{i}")
                        model.addConstr(t_bar[i, i, p, s] == 0.0, name=f"Zero_tbar_diag_{s}_{p}_{i}")
                        model.addConstr(xi_bar[i, i, p, s] == 0.0, name=f"Zero_xibar_diag_{s}_{p}_{i}")

            # (1) & (2) All shifts start at 0 and end at "*"
            for s in S_set:
                for p in P_set:
                    model.addConstr(
                        gp.quicksum(x[0, j, p, s] for j in N_star) == 1,
                        name=f"C1_shift_start_{s}_{p}"
                    )
                    model.addConstr(
                        gp.quicksum(x[j, "*", p, s] for j in N_0) == 1,
                        name=f"C2_shift_end_{s}_{p}"
                    )

            # (3) & (4) Visit at most once and flow balance
            for s in S_set:
                for p in P_set:
                    for i in N:
                        model.addConstr(
                            gp.quicksum(x[j, i, p, s] for j in N_0 if j != i) <= 1,
                            name=f"C3_atmost_once_{s}_{p}_{i}"
                        )
                        model.addConstr(
                            gp.quicksum(x[j, i, p, s] for j in N_0 if j != i)
                            == gp.quicksum(x[i, j, p, s] for j in N_star if j != i),
                            name=f"C4_flow_balance_{s}_{p}_{i}"
                        )

            # (5) Shift start time at depot 0 (including initial setup into first SKU j)
            for s in S_set:
                for p in P_set:
                    model.addConstr(t[0, p, s] == T[s], name=f"C5_start_time_{s}_{p}")
                    for j in N:
                        model.addConstr(
                            t_bar[0, j, p, s] >= (T[s] + tau[0, j, p, s]) * x[0, j, p, s],
                            name=f"RLT_start_setup_{s}_{p}_{j}"
                        )

            # (6) Head-indexed RLT arc bounds, disaggregation, and sequence timing
            for s in S_set:
                for p in P_set:
                    for i in N_0:
                        for j in N:
                            if i != j:
                                model.addConstr(
                                    a[j, p, s] * x[i, j, p, s] <= t_bar[i, j, p, s],
                                    name=f"RLT_tbar_lb_{s}_{p}_{i}_{j}"
                                )
                                model.addConstr(
                                    t_bar[i, j, p, s] <= b[j, p, s] * x[i, j, p, s],
                                    name=f"RLT_tbar_ub_{s}_{p}_{i}_{j}"
                                )

                    for i in N:
                        model.addConstr(
                            a[i, p, s] * x[i, "*", p, s] <= t_bar[i, "*", p, s],
                            name=f"RLT_tbar_end_lb_{s}_{p}_{i}"
                        )
                        model.addConstr(
                            t_bar[i, "*", p, s] <= b[i, p, s] * x[i, "*", p, s],
                            name=f"RLT_tbar_end_ub_{s}_{p}_{i}"
                        )
                        for j in N_star:
                            if i != j:
                                model.addConstr(
                                    xi_bar[i, j, p, s] <= bet[i, p, s] * x[i, j, p, s],
                                    name=f"RLT_xibar_ub_{s}_{p}_{i}_{j}"
                                )

                        # Disaggregation equalities & sequence inequality
                        model.addConstr(
                            gp.quicksum(t_bar[j, i, p, s] for j in N_0 if j != i) == t[i, p, s],
                            name=f"RLT_t_disagg_{s}_{p}_{i}"
                        )
                        model.addConstr(
                            gp.quicksum(xi_bar[i, j, p, s] for j in N_star if j != i) == xi[i, p, s],
                            name=f"RLT_xi_disagg_{s}_{p}_{i}"
                        )
                        model.addConstr(
                            gp.quicksum(t_bar[j, i, p, s] for j in N_0 if j != i)
                            + gp.quicksum(tau[i, j, p, s] * x[i, j, p, s] for j in N if j != i)
                            <= gp.quicksum(t_bar[i, j, p, s] - xi_bar[i, j, p, s] for j in N_star if j != i),
                            name=f"RLT_seq_{s}_{p}_{i}"
                        )

            # (7) & (8) SKU start and completion time windows
            for s in S_set:
                for p in P_set:
                    for i in N:
                        inflow = gp.quicksum(x[k, i, p, s] for k in N_0 if k != i)
                        model.addConstr(
                            t[i, p, s] >= a[i, p, s] * inflow,
                            name=f"C7_tw_start_{s}_{p}_{i}"
                        )
                        model.addConstr(
                            t[i, p, s] + xi[i, p, s] <= b[i, p, s] * inflow,
                            name=f"C8_tw_end_{s}_{p}_{i}"
                        )

            # (9), (10), (11) Min/max run-time bounds with shift carryover relaxation
            for p in P_set:
                for i in N:
                    model.addConstr(
                        alp[i, p, 1] * gp.quicksum(x[j, i, p, 1] for j in N_0 if j != i) <= xi[i, p, 1],
                        name=f"C9_min_lot_s1_{p}_{i}"
                    )

            for s in range(2, S + 1):
                for p in P_set:
                    for i in N:
                        model.addConstr(
                            alp[i, p, s] * (gp.quicksum(x[i, j, p, s] for j in N_star if j != i) - x[i, "*", p, s - 1])
                            <= xi[i, p, s],
                            name=f"C10_min_lot_{s}_{p}_{i}"
                        )

            for s in S_set:
                for p in P_set:
                    for i in N:
                        model.addConstr(
                            xi[i, p, s] <= bet[i, p, s] * gp.quicksum(x[i, j, p, s] for j in N_star if j != i),
                            name=f"C11_max_lot_{s}_{p}_{i}"
                        )

            # (12) Customer supply <= production + previous shift inventory
            for s in S_set:
                for i in N:
                    prod_i_s = gp.quicksum(xi[i, p, s] * Pr[i, p, s] for p in P_set)
                    if s > 1:
                        model.addConstr(
                            c[i, s] <= prod_i_s + l[i, s - 1],
                            name=f"C12_supply_limit_{s}_{i}"
                        )
                    else:
                        model.addConstr(
                            c[i, s] <= prod_i_s,
                            name=f"C12_supply_limit_{s}_{i}"
                        )

            # (13) Customer supply <= demand
            for s in S_set:
                for i in N:
                    model.addConstr(c[i, s] <= d[i, s], name=f"C13_demand_cap_{s}_{i}")

            # (14) Shift carryover
            for s in range(1, S):
                for p in P_set:
                    for j in N:
                        model.addConstr(
                            x[j, "*", p, s] <= x[0, j, p, s + 1],
                            name=f"C14_shift_change_{s}_{p}_{j}"
                        )

            # =================================================================
            # [INTERDEP] INTERDEPENDENCY CONSTRAINTS (24) - (31)
            # Exact match to your reference interdependency formulation
            # =================================================================

            # Fix unused delta and gamma for non-dependency pairs
            for i in N:
                for j in N:
                    if i not in prec[j]:
                        for s in S_set:
                            model.addConstr(delta[i, j, s] == 0, name=f"Fix_delta_{i}_{j}_{s}")
                            model.addConstr(gamma[i, j, s] == 0.0, name=f"Fix_gamma_{i}_{j}_{s}")

            # (24) & (25) Minimum and maximum intermediate transfer
            for s in S_set:
                for j in N:
                    for i in prec[j]:
                        M_gam = max(
                            m[i, j],
                            sum(bet[i, p, k] * Pr[i, p, k] for k in range(1, s + 1) for p in P_set)
                        )
                        model.addConstr(
                            m[i, j] * delta[i, j, s] <= gamma[i, j, s],
                            name=f"C24_gam_LB_{s}_{i}_{j}"
                        )
                        model.addConstr(
                            gamma[i, j, s] <= M_gam * delta[i, j, s],
                            name=f"C25_gam_UB_{s}_{i}_{j}"
                        )

            # (26) All-or-none predecessor activation
            for s in S_set:
                for j in N:
                    if len(prec[j]) > 1:
                        i0 = prec[j][0]
                        for i_prime in prec[j][1:]:
                            model.addConstr(
                                delta[i0, j, s] == delta[i_prime, j, s],
                                name=f"C26_all_or_none_{s}_{i0}_{i_prime}_{j}"
                            )

            # (27) & (28) Predecessor minimum availability and total outgoing transfer cap
            for s in S_set:
                for i in N:
                    if succ[i]:
                        prev_inv = l[i, s - 1] if s > 1 else 0.0
                        avail_i_s = prev_inv + gp.quicksum(xi[i, p, s] * Pr[i, p, s] for p in P_set)

                        model.addConstr(
                            avail_i_s >= gp.quicksum(m[i, j] * delta[i, j, s] for j in succ[i]),
                            name=f"C27_min_req_pred_{s}_{i}"
                        )
                        model.addConstr(
                            gp.quicksum(gamma[i, j, s] for j in succ[i]) <= avail_i_s,
                            name=f"C28_max_sent_pred_{s}_{i}"
                        )

            # (29) Cumulative BOM balance for successor production across shifts 1..s
            for s in S_set:
                for j in N:
                    for i in prec[j]:
                        cum_prod_j = gp.quicksum(
                            xi[j, p, k] * Pr[j, p, k]
                            for k in range(1, s + 1) for p in P_set
                        )
                        cum_gam_ij = gp.quicksum(gamma[i, j, k] for k in range(1, s + 1))
                        model.addConstr(
                            cum_prod_j <= cum_gam_ij / cr[i, j],
                            name=f"C29_max_prod_succ_{s}_{i}_{j}"
                        )

            # (30) Inventory balance with intermediate transfers
            for s in S_set:
                for i in N:
                    prev_inv = l[i, s - 1] if s > 1 else 0.0
                    prod_i_s = gp.quicksum(xi[i, p, s] * Pr[i, p, s] for p in P_set)
                    trans_out = gp.quicksum(gamma[i, j, s] for j in succ[i])
                    model.addConstr(
                        l[i, s] == prev_inv + prod_i_s - c[i, s] - trans_out,
                        name=f"C30_inv_balance_{s}_{i}"
                    )

            # (31) Predecessor timing with tight Big-M bounds (exact split of max(0, .))
            for s in S_set:
                for i in N:
                    if not succ[i]:
                        continue
                    prev_inv = l[i, s - 1] if s > 1 else 0.0
                    min_req_all_succ = gp.quicksum(m[i, k] * delta[i, k, s] for k in succ[i])
                    total_m_succ = sum(m[i, k] for k in succ[i])

                    for j in succ[i]:
                        for p in P_set:
                            in_j_p = gp.quicksum(x[node, j, p, s] for node in N_0 if node != j)
                            for p_prime in P_set:
                                in_i_p1 = gp.quicksum(x[node, i, p_prime, s] for node in N_0 if node != i)
                                relax_factor = 3 - delta[i, j, s] - in_i_p1 - in_j_p

                                # (31a) Branch 0 of max(0, ...)
                                M1 = max(0.0, b[i, p_prime, s])
                                model.addConstr(
                                    t[j, p, s] >= t[i, p_prime, s] - M1 * relax_factor,
                                    name=f"C31a_pred_first_0_{s}_{i}_{j}_{p}_{p_prime}"
                                )

                                # (31b) Positive lag branch of max(0, ...)
                                if Pr[i, p_prime, s] > 1e-9:
                                    req_dur = (min_req_all_succ - prev_inv) / Pr[i, p_prime, s]
                                    M2 = max(0.0, b[i, p_prime, s]) + total_m_succ / Pr[i, p_prime, s]
                                    model.addConstr(
                                        t[j, p, s] >= t[i, p_prime, s] + req_dur - M2 * relax_factor,
                                        name=f"C31b_pred_first_lag_{s}_{i}_{j}_{p}_{p_prime}"
                                    )

            # Capture model size once before presolve
            model.update()
            rows_before = model.NumConstrs
            cols_before = model.NumVars
            nzs_before = model.NumNZs

            avg_ci = float(np.mean([Ci[i, s] for i in N for s in S_set]))

            # =================================================================
            # [SENSITIVITY] FULL-FACTORIAL (CP, CU) SENSITIVITY SWEEP
            # =================================================================
            for cp_idx, cp_param in enumerate(cp_values):
                for cu_idx, cu_param in enumerate(cu_values):
                    run_start_wall = time.time()

                    # 1) Update CP for current sweep level
                    if cp_mode == "absolute":
                        cp_curr = {
                            (i, p, s): (float(cp_param) if i in N_set else base_Cp[i, p, s])
                            for (i, p, s) in base_Cp
                        }
                    elif cp_mode == "multiplier":
                        cp_curr = {k: v * cp_param for k, v in base_Cp.items()}
                    else:
                        raise ValueError(f"Unknown cp_mode '{cp_mode}'. Use 'absolute' or 'multiplier'.")

                    # 2) Compute echelon-adjusted effective CP and CI via Leontief BOM R_bom:
                    #    CP_eff[j, s] = sum_{i in N} R_bom[i, j] * mean_p(CP[i, p, s])
                    #    CI_eff[j, s] = sum_{i in N} R_bom[i, j] * CI[i, s]
                    cp_bar = {
                        (i, s): float(np.mean([cp_curr[i, p, s] for p in P_set]))
                        for i in N for s in S_set
                    }
                    cp_eff = {
                        (j, s): sum(R_bom[i, j] * cp_bar[i, s] for i in N)
                        for j in N for s in S_set
                    }
                    ci_eff = {
                        (j, s): sum(R_bom[i, j] * Ci[i, s] for i in N)
                        for j in N for s in S_set
                    }

                    # 3) Update CU for current sweep level
                    if cu_mode == "relative_to_cp_eff":
                        cu_curr = {
                            (j, s): (float(cu_param) * cp_eff[j, s] if j in N_set else base_Cu[j, s])
                            for (j, s) in base_Cu
                        }
                    elif cu_mode == "relative_to_cp":
                        cu_curr = {
                            (i, s): (float(cu_param) * cp_bar[i, s] if i in N_set else base_Cu[i, s])
                            for (i, s) in base_Cu
                        }
                    elif cu_mode == "multiplier":
                        cu_curr = {k: v * cu_param for k, v in base_Cu.items()}
                    elif cu_mode == "absolute":
                        cu_curr = {
                            (i, s): (float(cu_param) if i in N_set else base_Cu[i, s])
                            for (i, s) in base_Cu
                        }
                    else:
                        raise ValueError(
                            f"Unknown cu_mode '{cu_mode}'. "
                            f"Use 'relative_to_cp_eff', 'relative_to_cp', 'multiplier', or 'absolute'."
                        )

                    # 4) Compute demand-weighted Effective Critical Ratio: CU / (CP_eff + CI_eff)
                    #    Restricted to external-demand pairs (d[j, s] > 0) so pure intermediates
                    #    with zero external demand do not dilute the ratio.
                    dem_pairs = [
                        (j, s) for j in N for s in S_set
                        if d[j, s] > 0 and (cp_eff[j, s] + ci_eff[j, s]) > 0
                    ]
                    total_d_pos = sum(d[j, s] for (j, s) in dem_pairs)
                    if total_d_pos > 0:
                        critical_ratio = sum(
                            d[j, s] * (cu_curr[j, s] / (cp_eff[j, s] + ci_eff[j, s]))
                            for (j, s) in dem_pairs
                        ) / total_d_pos
                        avg_cp_eff = sum(d[j, s] * cp_eff[j, s] for (j, s) in dem_pairs) / total_d_pos
                        avg_ci_eff = sum(d[j, s] * ci_eff[j, s] for (j, s) in dem_pairs) / total_d_pos
                        avg_cu_dem = sum(d[j, s] * cu_curr[j, s] for (j, s) in dem_pairs) / total_d_pos
                    else:
                        critical_ratio = avg_cp_eff = avg_ci_eff = avg_cu_dem = float("nan")

                    avg_cp = float(np.mean([cp_curr[i, p, s] for i in N for p in P_set for s in S_set]))
                    avg_cu = float(np.mean([cu_curr[i, s] for i in N for s in S_set]))

                    # 5) Rebuild CP/CU objective terms and solve cleanly from scratch
                    production_cost = gp.quicksum(
                        cp_curr[i, p, s] * Pr[i, p, s] * xi[i, p, s]
                        for i in N for p in P_set for s in S_set
                    )
                    unmet_demand_cost = gp.quicksum(
                        cu_curr[i, s] * (d[i, s] - c[i, s])
                        for i in N for s in S_set
                    )

                    model.reset(1)
                    run_tag = f"{instance_name}_cp{cp_idx + 1}_{cp_param}_cu{cu_idx + 1}_{cu_param}"
                    run_log_path = os.path.join(output_dir, "logs", f"{run_tag}.log")
                    if os.path.exists(run_log_path):
                        os.remove(run_log_path)

                    model.setParam("LogFile", run_log_path)
                    model.setObjective(
                        changeover_cost + production_cost + unmet_demand_cost + holding_cost,
                        GRB.MINIMIZE
                    )

                    # --- Solve ---
                    model.optimize()
                    model.setParam("LogFile", "")

                    status = model.Status
                    solve_time = round(model.Runtime, 4)
                    nodes_explored = int(model.NodeCount)
                    incumbent_obj = round(model.ObjVal, 4) if model.SolCount > 0 else None
                    try:
                        best_obj_bound = round(model.ObjBound, 4)
                    except gp.GurobiError:
                        best_obj_bound = None

                    verification_passed = None
                    if model.SolCount > 0:
                        chg_val = round(changeover_cost.getValue(), 4)
                        prod_val = round(production_cost.getValue(), 4)
                        unmet_val = round(unmet_demand_cost.getValue(), 4)
                        hold_val = round(holding_cost.getValue(), 4)
                        total_demand = sum(d[i, s] for i in N for s in S_set)
                        total_supplied = sum(c[i, s].X for i in N for s in S_set)
                        fill_rate = round(total_supplied / total_demand, 4) if total_demand > 0 else None

                        if verify_each_run or save_gantt:
                            x_val = {k: v.X for k, v in x.items()}
                            t_val = {k: v.X for k, v in t.items()}
                            xi_val = {k: v.X for k, v in xi.items()}

                        if verify_each_run:
                            c_val = {k: v.X for k, v in c.items()}
                            l_val = {k: v.X for k, v in l.items()}
                            delta_val = {k: v.X for k, v in delta.items()}
                            gamma_val = {k: v.X for k, v in gamma.items()}
                            issues = verify_solution(
                                START, END, N, N_0, N_star, P_set, S_set, T, a, b, tau, Pr,
                                x_val, t_val, xi_val, c_val, l_val,
                                m, cr, prec, succ, delta_val, gamma_val, verbose=False
                            )
                            verification_passed = (len(issues) == 0)
                            if issues:
                                print(f"[WARNING] {run_tag} failed verification ({len(issues)} issues): {issues[0]}")

                        if save_gantt:
                            gantt_path = os.path.join(output_dir, "gantt", f"gantt_{run_tag}.png")
                            plot_gantt_chart(
                                START, END, N, N_0, P_set, S_set, T, a, b, tau, Pr,
                                x_val, t_val, xi_val, filename=gantt_path
                            )
                    else:
                        chg_val = prod_val = unmet_val = hold_val = fill_rate = None

                    log_metrics = parse_gurobi_log(run_log_path)
                    total_runtime = round(time.time() - run_start_wall, 4)

                    instance_results.append({
                        "instance_name": instance_name,
                        "num_dep_edges": len(dep_edges),
                        "cp_mode": cp_mode,
                        "cu_mode": cu_mode,
                        "ci_constant": ci_constant,
                        "cp_level": cp_param,
                        "cu_level": cu_param,
                        "avg_CP": round(avg_cp, 6),
                        "avg_CU": round(avg_cu, 6),
                        "avg_CI": round(avg_ci, 6),
                        "avg_CP_eff": round(avg_cp_eff, 6) if not np.isnan(avg_cp_eff) else float("nan"),
                        "avg_CI_eff": round(avg_ci_eff, 6) if not np.isnan(avg_ci_eff) else float("nan"),
                        "avg_CU_dem": round(avg_cu_dem, 6) if not np.isnan(avg_cu_dem) else float("nan"),
                        "critical_ratio": round(critical_ratio, 6) if not np.isnan(critical_ratio) else float("nan"),
                        "status": status,
                        "verification_passed": verification_passed,
                        "incumbent_objective": incumbent_obj,
                        "best_objective_bound": best_obj_bound,
                        "changeover_cost": chg_val,
                        "production_cost": prod_val,
                        "unmet_demand_cost": unmet_val,
                        "holding_cost": hold_val,
                        "fill_rate": fill_rate,
                        "nodes_explored": nodes_explored,
                        "root_node_relaxation": log_metrics["root_node_relaxation"],
                        "rows_before_presolve": rows_before,
                        "cols_before_presolve": cols_before,
                        "nzs_before_presolve": nzs_before,
                        "rows_after_presolve": log_metrics["rows_after_presolve"],
                        "cols_after_presolve": log_metrics["cols_after_presolve"],
                        "nzs_after_presolve": log_metrics["nzs_after_presolve"],
                        "presolve_time_sec": log_metrics["presolve_time_sec"],
                        "solve_time_sec": solve_time,
                        "total_runtime_sec": total_runtime,
                    })

    return instance_results


# =====================================================================
# 4. AVERAGE OBJECTIVE vs. EFFECTIVE CRITICAL RATIO PLOTTING
# =====================================================================
def plot_sensitivity_results(all_results, output_dir="results_sensitivity_dep"):
    """
    Aggregates and plots Average Objective Function Value vs. Effective Critical Ratio
    CU / (CP_eff + CI_eff):
      1) Mean across instances for each (CP, CU) setting (CP curves across CU levels),
         plus CSV export: 'avg_across_instances_summary.csv'.
      2) Each instance's own average objective across CP values for each CU level,
         plus CSV export: 'per_instance_avg_summary.csv'.
    """
    os.makedirs(output_dir, exist_ok=True)
    valid = [
        r for r in all_results
        if r["incumbent_objective"] is not None and not np.isnan(r["critical_ratio"])
    ]
    if not valid:
        print("[WARNING] No valid solved runs to plot.")
        return

    instances = sorted({r["instance_name"] for r in valid})
    cp_levels = sorted({r["cp_level"] for r in valid})
    cu_levels = sorted({r["cu_level"] for r in valid})
    cp_mode = valid[0]["cp_mode"]
    cp_prefix = "CP × " if cp_mode == "multiplier" else "CP = "
    markers = ["o", "s", "^", "D", "v", "P", "X"]
    cr_label = "CU / (CP_eff + CI_eff)"

    # -----------------------------------------------------------------
    # 1) AVERAGE ACROSS INSTANCES FOR EACH (CP, CU) LEVEL
    # -----------------------------------------------------------------
    grouped_cp_cu = defaultdict(list)
    for r in valid:
        grouped_cp_cu[(r["cp_level"], r["cu_level"])].append(r)

    avg_across_rows = []
    for (cp_val, cu_val), rows in sorted(grouped_cp_cu.items()):
        objs = [r["incumbent_objective"] for r in rows]
        crs = [r["critical_ratio"] for r in rows]
        avg_across_rows.append({
            "cp_level": cp_val,
            "cu_level": cu_val,
            "num_instances": len(rows),
            "mean_critical_ratio": round(float(np.mean(crs)), 6),
            "mean_objective": round(float(np.mean(objs)), 4),
            "std_objective": round(float(np.std(objs, ddof=1)), 4) if len(objs) > 1 else 0.0,
            "mean_solve_time_sec": round(float(np.mean([r["solve_time_sec"] for r in rows])), 4),
        })

    avg_csv_path = os.path.abspath(os.path.join(output_dir, "avg_across_instances_summary.csv"))
    with open(avg_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=avg_across_rows[0].keys())
        writer.writeheader()
        writer.writerows(avg_across_rows)
    print(f"[INFO] Cross-instance average CSV saved to: {avg_csv_path}")

    fig1, ax1 = plt.subplots(figsize=(10.5, 6.2))
    cp_colors = plt.get_cmap("viridis")(np.linspace(0.05, 0.92, max(len(cp_levels), 1)))

    if len(cu_levels) > 1:
        for c_idx, cp_val in enumerate(cp_levels):
            pts = sorted(
                [r for r in avg_across_rows if r["cp_level"] == cp_val],
                key=lambda r: r["mean_critical_ratio"]
            )
            if not pts:
                continue
            x_cr = [p["mean_critical_ratio"] for p in pts]
            y_mean = [p["mean_objective"] for p in pts]
            ax1.plot(
                x_cr, y_mean,
                marker=markers[c_idx % len(markers)],
                color=cp_colors[c_idx],
                linewidth=2.0,
                markersize=6.0,
                label=f"{cp_prefix}{cp_val:g}"
            )
        ax1.legend(title="CP Values", loc="best", fontsize=9)
    else:
        pts = sorted(avg_across_rows, key=lambda r: r["mean_critical_ratio"])
        x_cr = np.array([p["mean_critical_ratio"] for p in pts])
        y_mean = np.array([p["mean_objective"] for p in pts])
        y_std = np.array([p["std_objective"] for p in pts])

        ax1.plot(
            x_cr, y_mean, marker="o", color="tab:blue", linewidth=2.2, markersize=6.5,
            label=f"Mean ({len(instances)} Instances)"
        )
        ax1.fill_between(x_cr, y_mean - y_std, y_mean + y_std, color="tab:blue", alpha=0.18, label="±1 Std Dev")
        for p in pts:
            ax1.annotate(
                f"{cp_prefix}{p['cp_level']:g}",
                (p["mean_critical_ratio"], p["mean_objective"]),
                textcoords="offset points", xytext=(5, 6), fontsize=8.5
            )
        ax1.legend(loc="best", fontsize=9)

    ax1.set_title(
        f"Average Objective Function (Across {len(instances)} Instances) vs. Effective Critical Ratio {cr_label}",
        fontsize=12.0, fontweight="bold"
    )
    ax1.set_xlabel(f"Average Effective Critical Ratio  {cr_label}", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Average Objective Function Value", fontsize=11, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.45)
    plt.tight_layout()
    fig1_path = os.path.abspath(os.path.join(output_dir, "avg_across_instances_obj_vs_cr.png"))
    plt.savefig(fig1_path, dpi=300, bbox_inches="tight")
    plt.close(fig1)
    print(f"[INFO] Cross-instance average plot saved to: {fig1_path}")

    # -----------------------------------------------------------------
    # 2) EACH INSTANCE'S OWN AVERAGE OBJECTIVE (AVERAGED OVER CP VALUES)
    # -----------------------------------------------------------------
    grouped_inst_cu = defaultdict(list)
    for r in valid:
        grouped_inst_cu[(r["instance_name"], r["cu_level"])].append(r)

    per_inst_avg_rows = []
    for (inst, cu_val), rows in sorted(grouped_inst_cu.items()):
        objs = [r["incumbent_objective"] for r in rows]
        crs = [r["critical_ratio"] for r in rows]
        per_inst_avg_rows.append({
            "instance_name": inst,
            "cu_level": cu_val,
            "num_cp_values": len(rows),
            "mean_critical_ratio": round(float(np.mean(crs)), 6),
            "mean_objective": round(float(np.mean(objs)), 4),
            "std_objective_across_cp": round(float(np.std(objs, ddof=1)), 4) if len(objs) > 1 else 0.0,
        })

    per_inst_csv_path = os.path.abspath(os.path.join(output_dir, "per_instance_avg_summary.csv"))
    with open(per_inst_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=per_inst_avg_rows[0].keys())
        writer.writeheader()
        writer.writerows(per_inst_avg_rows)
    print(f"[INFO] Per-instance average CSV saved to: {per_inst_csv_path}")

    fig2, ax2 = plt.subplots(figsize=(10.5, 6.2))
    inst_cmap = plt.get_cmap("tab10")

    for i_idx, inst in enumerate(instances):
        color = inst_cmap(i_idx % 10)
        if len(cu_levels) > 1:
            pts = sorted(
                [r for r in per_inst_avg_rows if r["instance_name"] == inst],
                key=lambda r: r["mean_critical_ratio"]
            )
            ax2.plot(
                [p["mean_critical_ratio"] for p in pts],
                [p["mean_objective"] for p in pts],
                marker=markers[i_idx % len(markers)],
                color=color,
                linewidth=2.0,
                markersize=6.2,
                label=inst
            )
        else:
            pts = sorted(
                [r for r in valid if r["instance_name"] == inst],
                key=lambda r: r["critical_ratio"]
            )
            ax2.plot(
                [p["critical_ratio"] for p in pts],
                [p["incumbent_objective"] for p in pts],
                marker=markers[i_idx % len(markers)],
                color=color,
                linewidth=1.7,
                markersize=5.5,
                alpha=0.85,
                label=inst
            )

    if len(cu_levels) == 1:
        mean_pts = sorted(avg_across_rows, key=lambda r: r["mean_critical_ratio"])
        ax2.plot(
            [p["mean_critical_ratio"] for p in mean_pts],
            [p["mean_objective"] for p in mean_pts],
            color="black",
            linestyle="--",
            linewidth=2.6,
            marker="o",
            markersize=6.5,
            label=f"Average (All {len(instances)} Instances)"
        )

    title_suffix = (
        f"Each Instance's Average Objective (Over {len(cp_levels)} CP Values) vs. Effective Critical Ratio"
        if len(cu_levels) > 1
        else f"Objective Function vs. Effective Critical Ratio ({len(instances)} Instances + Overall Average)"
    )
    ax2.set_title(title_suffix, fontsize=12.0, fontweight="bold")
    ax2.set_xlabel(f"Effective Critical Ratio  {cr_label}", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Average Objective Function Value", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(title="Instance", loc="best", fontsize=9)
    plt.tight_layout()
    fig2_path = os.path.abspath(os.path.join(output_dir, "per_instance_avg_obj_vs_cr.png"))
    plt.savefig(fig2_path, dpi=300, bbox_inches="tight")
    plt.close(fig2)
    print(f"[INFO] Per-instance average plot saved to: {fig2_path}")


# =====================================================================
# 5. PARALLEL RUNNER (FROM .TXT INSTANCE LIST)
# =====================================================================
def load_instances_from_txt(txt_path):
    """Reads relative or absolute .mat file paths from a text file (one per line)."""
    if not os.path.exists(txt_path):
        raise FileNotFoundError(f"Instance list file not found: {txt_path}")

    mat_files = []
    missing_files = []

    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            entry = line.strip()
            if not entry or entry.startswith("#"):
                continue

            if not entry.endswith(".mat"):
                entry += ".mat"

            if os.path.exists(entry):
                mat_files.append(entry)
            else:
                missing_files.append(entry)

    if missing_files:
        print("[WARNING] The following files from the list were not found:")
        for mf in missing_files:
            print(f"  - {mf}")

    if not mat_files:
        raise FileNotFoundError("No valid .mat files found from the provided text list.")

    return mat_files


if __name__ == "__main__":
    INSTANCE_LIST_TXT = "instances_list_Dep_Lines_CU_Sens.txt"
    OUTPUT_DIR = "results_sensitivity_dep"
    CSV_FILENAME = "sensitivity_summary_CU_CP_Dep_RLT.csv"

    NUM_INSTANCES = 5  # Run across 5 different instances

    CP_MODE = "absolute"  # Replaces existing CP of all physical SKUs (i in N)
    CP_VALUES = [round(float(v), 4) for v in np.linspace(0.1, 1.0, 7)]

    # Scale CU relative to echelon effective CP_eff so sweep straddles break-even (~1.0+)
    CU_MODE = "relative_to_cp_eff"
    CU_VALUES = [round(float(v), 4) for v in np.linspace(0.5, 2.5, 9)]

    CI_VALUE = 0.05
    TIME_LIMIT = 3600.0
    VERIFY_EACH_RUN = True   # Runs verify_solution() on every solved sensitivity case
    SAVE_GANTT = False       # Set True if you want a Gantt PNG saved for every (CP, CU) run

    mat_files = load_instances_from_txt(INSTANCE_LIST_TXT)[:NUM_INSTANCES]
    MAX_WORKERS = min(len(mat_files), 5)

    total_cores = os.cpu_count() or 32
    threads_per_worker = max(1, total_cores // MAX_WORKERS)

    print(
        f"Loaded {len(mat_files)} instances from '{INSTANCE_LIST_TXT}'.\n"
        f"CP ({CP_MODE}): {CP_VALUES}\n"
        f"CU ({CU_MODE}): {CU_VALUES}\n"
        f"CI (constant): {CI_VALUE}\n"
        f"Total solves: {len(mat_files) * len(CP_VALUES) * len(CU_VALUES)} | "
        f"Running {MAX_WORKERS} instances in parallel ({threads_per_worker} Gurobi threads each)..."
    )

    all_results = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_file = {
            executor.submit(
                solve_batch_model_interdep_RLT,
                fpath,
                OUTPUT_DIR,
                threads_per_worker,
                CP_VALUES,
                CU_VALUES,
                CP_MODE,
                CU_MODE,
                CI_VALUE,
                TIME_LIMIT,
                VERIFY_EACH_RUN,
                SAVE_GANTT,
            ): fpath
            for fpath in mat_files
        }

        for future in as_completed(future_to_file):
            fpath = future_to_file[future]
            name = os.path.basename(fpath)
            try:
                inst_res_list = future.result()
                all_results.extend(inst_res_list)
                n_passed = sum(1 for r in inst_res_list if r["verification_passed"] is True)
                print(
                    f"[DONE] {name} | Completed {len(inst_res_list)} sensitivity runs "
                    f"(Verified passed: {n_passed}/{len(inst_res_list)})."
                )
            except Exception as exc:
                print(f"[FAILED] {name} generated an exception: {exc}")

    if all_results:
        all_results.sort(key=lambda r: (r["instance_name"], r["cp_level"], r["cu_level"]))
        with open(CSV_FILENAME, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
            writer.writeheader()
            writer.writerows(all_results)
        print(f"\nAll done. Full sensitivity CSV saved to: {os.path.abspath(CSV_FILENAME)}")

        plot_sensitivity_results(all_results, output_dir=OUTPUT_DIR)
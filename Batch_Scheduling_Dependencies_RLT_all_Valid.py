import os
import glob
import re
import csv
import time
from itertools import combinations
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

    # Extract m_{ij} and cr_{ij} from MATLAB m(succ=j, pred=i)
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

    active_links = [(i, j, m[i, j], cr[i, j]) for (i, j) in dep_edges]
    print(f"[INFO] Active predecessor->successor links (i -> j, m_ij, cr_ij): {active_links}")

    return (
        START, END, N, N_0, N_star, N_all, P_set, S_set,
        T, Pr, tau, alp, bet, a, b, d, C, Cp, Cu, Ci,
        m, cr, prec, succ, dep_edges
    )


# =====================================================================
# 2. VERIFICATION, SCHEDULE PRINTING & GANTT CHART UTILITIES
# =====================================================================
def verify_solution(
    START, END, N, N_0, N_star, P_set, S_set, T, a, b, tau, Pr,
    x_val, t_val, xi_val, c_val, l_val,
    m, cr, prec, succ, delta_val, gamma_val, tol=1e-3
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

    if not issues:
        print("[CHECK PASSED] Zero subtours; all timing, time-window, inventory, and dependency constraints verified.")
    else:
        print(f"[CHECK FAILED] Found {len(issues)} issue(s):")
        for msg in issues[:15]:
            print("  -", msg)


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
    print(f"[INFO] Gantt chart saved successfully to: {abs_path}")
    plt.show()
    plt.close(fig)

#Parse presolve size, presolve time, and root node relaxation from Gurobi log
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

# Helper to identify identical adjacent production lines (P_id)
def get_identical_line_pairs(
    N, N_0, N_star, P_set, S_set, Pr, tau, alp, bet, a, b, C, Cp, tol=1e-9
):
    """Returns P_id: list of line indices p where lines p and p + 1 have identical parameters."""
    P_id = []
    for idx in range(len(P_set) - 1):
        p = P_set[idx]
        p_next = P_set[idx + 1]
        identical = True

        for s in S_set:
            for i in N:
                if (
                    abs(Pr[i, p, s] - Pr[i, p_next, s]) > tol
                    or abs(alp[i, p, s] - alp[i, p_next, s]) > tol
                    or abs(bet[i, p, s] - bet[i, p_next, s]) > tol
                    or abs(a[i, p, s] - a[i, p_next, s]) > tol
                    or abs(b[i, p, s] - b[i, p_next, s]) > tol
                    or abs(Cp[i, p, s] - Cp[i, p_next, s]) > tol
                ):
                    identical = False
                    break
            if not identical:
                break

            for i in N_0:
                for j in N_star:
                    if i != j and abs(C[i, j, p, s] - C[i, j, p_next, s]) > tol:
                        identical = False
                        break
                if not identical:
                    break
                for j in N:
                    if i != j and abs(tau[i, j, p, s] - tau[i, j, p_next, s]) > tol:
                        identical = False
                        break
                if not identical:
                    break
            if not identical:
                break

        if identical:
            P_id.append(p)

    return P_id


# =====================================================================
# 3. OPTIMIZATION MODEL (RLT WITH INTERDEPENDENCIES)
# =====================================================================
def solve_batch_model_interdep_RLT(
    mat_path="data.mat", output_dir="results_Interdep_RLT", threads_per_worker=2, time_limit=3600.0
):
    instance_name = os.path.splitext(os.path.basename(mat_path))[0]
    os.makedirs(os.path.join(output_dir, "logs"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "gantt"), exist_ok=True)
    wls_options = {
        "WLSACCESSID": "f48dd988-332b-48da-aa39-430e57afdd0c",
        "WLSSECRET": "6f54c935-4651-4e10-9032-87b05c2dffdf",
        "LICENSEID": 2649393
    }

    start_wall = time.time()

    (
        START, END, N, N_0, N_star, N_all, P_set, S_set,
        T, Pr, tau, alp, bet, a, b, d, C, Cp, Cu, Ci,
        m, cr, prec, succ, dep_edges
    ) = load_data_from_mat(mat_path=mat_path)

    S = len(S_set)

    log_path = os.path.join(output_dir, "logs", f"{instance_name}.log")

    with gp.Env(empty=True) as env:
        env.setParam("LogToConsole", 0)
        for k, v in wls_options.items():
            env.setParam(k, v)
        env.start()

        with gp.Model(f"Batch_Scheduling_Model_{instance_name}", env=env) as model:
            model.setParam("LogToConsole", 0)
            model.setParam("LogFile", log_path)
            model.setParam("Threads", threads_per_worker)
            model.setParam("DisplayInterval", 1)
            model.setParam("MIPGap", 1e-4)
            model.setParam("TimeLimit", 3600.0)

            # --- Decision Variables (no key lists) ---
            x = model.addVars(N_0, N_star, P_set, S_set, lb=0.0, ub=1.0, vtype=GRB.BINARY, name="x")
            t = model.addVars(N_all, P_set, S_set, lb=0.0, vtype=GRB.CONTINUOUS, name="t")
            xi = model.addVars(N_all, P_set, S_set, lb=0.0, vtype=GRB.CONTINUOUS, name="xi")
            c = model.addVars(N, S_set, lb=0.0, vtype=GRB.CONTINUOUS, name="c")
            l = model.addVars(N, S_set, lb=0.0, vtype=GRB.CONTINUOUS, name="l")
            t_bar = model.addVars(N_0, N_star, P_set, S_set, lb=0.0, vtype=GRB.CONTINUOUS, name="t_bar")
            xi_bar = model.addVars(N_0, N_star, P_set, S_set, lb=0.0, vtype=GRB.CONTINUOUS, name="xi_bar")
            delta = model.addVars(N, N, S_set, lb=0.0, ub=1.0, vtype=GRB.BINARY, name="delta")
            gamma = model.addVars(N, N, S_set, lb=0.0, vtype=GRB.CONTINUOUS, name="gamma")

            # --- Objective Function ---
            changeover_cost = gp.quicksum(
                C[i, j, p, s] * x[i, j, p, s]
                for i in N_0 for j in N_star for p in P_set for s in S_set if i != j
            )
            production_cost = gp.quicksum(
                Cp[i, p, s] * Pr[i, p, s] * xi[i, p, s]
                for i in N for p in P_set for s in S_set
            )
            unmet_demand_cost = gp.quicksum(
                Cu[i, s] * (d[i, s] - c[i, s])
                for i in N for s in S_set
            )
            holding_cost = gp.quicksum(
                Ci[i, s] * l[i, s]
                for i in N for s in S_set
            )

            model.setObjective(
                changeover_cost + production_cost + unmet_demand_cost + holding_cost,
                GRB.MINIMIZE
            )

            # =================================================================
            # BASE CONSTRAINTS WITH RLT SEQUENCING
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
            # INTERDEPENDENCY CONSTRAINTS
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

            # (29) Cumulative BOM balance for successor production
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

            # (31) Predecessor timing with tight Big-M bounds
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

            # =================================================================
            # Valid inequalities
            # =================================================================

            # Symmetry breaking for identical adjacent lines (p in P_id)
            P_id = get_identical_line_pairs(
                N, N_0, N_star, P_set, S_set, Pr, tau, alp, bet, a, b, C, Cp
            )
            print(f"[INFO] Identical adjacent line pairs (P_id): {P_id}")
            for p in P_id:
                model.addConstr(
                    gp.quicksum(
                        x[k, i, p, s]
                        for s in S_set for i in N for k in N_0 if k != i
                    )
                    >= gp.quicksum(
                        x[k, i, p + 1, s]
                        for s in S_set for i in N for k in N_0 if k != i
                    ),
                    name=f"SymBreak_id_lines_{p}_{p + 1}"
                )

            """# Shift time-capacity constraint: sum(xi) + sum(tau * x) <= T^e_s - T^*_s
            T_e = {s: max(b[i, p, s] for i in N for p in P_set) for s in S_set}
            for p in P_set:
                for s in S_set:
                    model.addConstr(
                        gp.quicksum(xi[i, p, s] for i in N)
                        + gp.quicksum(
                            tau[i, j, p, s] * x[i, j, p, s]
                            for i in N_0 for j in N if j != i
                        )
                        <= T_e[s] - T[s],
                        name=f"Shift_time_cap_{s}_{p}"
                    )

            # 2-cycle elimination: x[i,j,p,s] + x[j,i,p,s] <= 1 for i < j
            for s in S_set:
                for p in P_set:
                    for i in N:
                        for j in N:
                            if i < j:
                                model.addConstr(
                                    x[i, j, p, s] + x[j, i, p, s] <= 1,
                                    name=f"No_2cycle_{s}_{p}_{i}_{j}"
                                )

            # Infeasible time-window arc elimination: x[i,j,p,s] == 0 if a[i,p,s] + tau[i,j,p,s] > b[j,p,s]
            for s in S_set:
                for p in P_set:
                    for i in N:
                        for j in N:
                            if i != j and a[i, p, s] + tau[i, j, p, s] > b[j, p, s] + 1e-9:
                                model.addConstr(
                                    x[i, j, p, s] == 0,
                                    name=f"Infeas_tw_arc_{s}_{p}_{i}_{j}"
                                )"""

            #Precompute maximum possible beginning inventory l_{i, s-1}
            # bet[i, p, r] * Pr[i, p, r] converts max run-time to max quantity.
            l_max_prev = {}
            for i in N:
                cum_max_prod = 0.0
                for s in S_set:
                    l_max_prev[i, s] = cum_max_prod
                    cum_max_prod += sum(
                        min(
                            bet[i, p, s] * Pr[i, p, s],
                            Pr[i, p, s] * max(0.0, b[i, p, s] - a[i, p, s])
                        )
                        for p in P_set
                    )

            """# Successor subset activation cover inequalities
            for i in N:
                if not succ[i]:
                    continue
                for s in S_set:
                    max_avail_i_s = l_max_prev[i, s] + sum(
                        bet[i, p, s] * Pr[i, p, s] for p in P_set
                    )
                    minimal_covers = []
                    for r in range(1, len(succ[i]) + 1):
                        for J in combinations(succ[i], r):
                            J_set = frozenset(J)
                            if any(prev.issubset(J_set) for prev in minimal_covers):
                                continue
                            if sum(m[i, j] for j in J) > max_avail_i_s + 1e-9:
                                minimal_covers.append(J_set)
                                J_tag = "_".join(str(j) for j in J)
                                model.addConstr(
                                    gp.quicksum(delta[i, j, s] for j in J) <= len(J) - 1,
                                    name=f"C62_succ_cover_{s}_{i}_{J_tag}"
                                )"""

            # Mandatory predecessor scheduling when beginning inventory < m_{ij}
            for s in S_set:
                for j in N:
                    for i in prec[j]:
                        if l_max_prev[i, s] < m[i, j] - 1e-9:
                            model.addConstr(
                                delta[i, j, s]
                                <= gp.quicksum(
                                    x[k, i, p, s]
                                    for p in P_set for k in N_0 if k != i
                                ),
                                name=f"C64_req_pred_sched_{s}_{i}_{j}"
                            )


            #Capture model size before presolve
            model.update()
            rows_before = model.NumConstrs
            cols_before = model.NumVars
            nzs_before = model.NumNZs

            # --- Solve ---
            model.optimize()

            #Collect the performance metrics from the Gurobi log
            status = model.Status
            solve_time = round(model.Runtime, 4)
            nodes_explored = int(model.NodeCount)
            incumbent_obj = round(model.ObjVal, 4) if model.SolCount > 0 else None
            try:
                best_obj_bound = round(model.ObjBound, 4)
            except gp.GurobiError:
                best_obj_bound = None

            if model.SolCount > 0:
                x_val = {k: v.X for k, v in x.items()}
                t_val = {k: v.X for k, v in t.items()}
                xi_val = {k: v.X for k, v in xi.items()}

                gantt_path = os.path.join(output_dir, "gantt", f"gantt_{instance_name}.png")
                plot_gantt_chart(
                    START, END, N, N_0, P_set, S_set, T, a, b, tau, Pr,
                    x_val, t_val, xi_val, filename=gantt_path
                )

            #Parse the Gurobi log for presolve and root relaxation metrics
            log_metrics = parse_gurobi_log(log_path)
    total_runtime = round(time.time() - start_wall, 4)

    return {
        "instance_name": instance_name,
        "status": status,
        "nodes_explored": nodes_explored,
        "incumbent_objective": incumbent_obj,
        "best_objective_bound": best_obj_bound,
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
    }

# =====================================================================
# 4. PARALLEL RUNNER (FROM .TXT INSTANCE LIST, 3 AT A TIME)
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
    INSTANCE_LIST_TXT = "instances_list_dep.txt"  # .txt file with relative paths
    OUTPUT_DIR = "results"                    # Saves logs/ and gantt/
    CSV_FILENAME = "results_summary_Dep_RLT_L5.csv"      # Saved directly in current working directory
    MAX_WORKERS = 6                           # Run 4 instances in parallel

    mat_files = load_instances_from_txt(INSTANCE_LIST_TXT)

    total_cores = os.cpu_count() or 32
    threads_per_worker = max(1, total_cores // MAX_WORKERS)

    print(
        f"Loaded {len(mat_files)} instances from '{INSTANCE_LIST_TXT}'. "
        f"Running {MAX_WORKERS} in parallel ({threads_per_worker} Gurobi threads each)..."
    )

    all_results = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_file = {
            executor.submit(solve_batch_model_interdep_RLT, fpath, OUTPUT_DIR, threads_per_worker): fpath
            for fpath in mat_files
        }

        for future in as_completed(future_to_file):
            fpath = future_to_file[future]
            name = os.path.basename(fpath)
            try:
                res = future.result()
                all_results.append(res)
                print(
                    f"[DONE] {name} | Nodes: {res['nodes_explored']} | "
                    f"Incumbent: {res['incumbent_objective']} | "
                    f"Best Bound: {res['best_objective_bound']} | "
                    f"Solve: {res['solve_time_sec']}s"
                )
            except Exception as exc:
                print(f"[FAILED] {name} generated an exception: {exc}")

    if all_results:
        all_results.sort(key=lambda r: r["instance_name"])
        with open(CSV_FILENAME, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
            writer.writeheader()
            writer.writerows(all_results)
        print(f"\nAll done. Summary saved to: {os.path.abspath(CSV_FILENAME)}")
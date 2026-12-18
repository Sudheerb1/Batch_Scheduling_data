import os
import glob
import re
import csv
import time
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


def load_data_from_mat(mat_path="data.mat"):
    """
    Loads ['C', 'Ci', 'Cp', 'Cu', 'I', 'P', 'Pr', 'S', 'T', 'a', 'alp', 'b', 'bet', 'd', 'tau']
    from .mat file(s) and maps MATLAB 1..I indices directly onto the formulation sets:
      - START = 0         (0_s)  <- MATLAB index 1
      - N     = 1 .. I-2  (SKUs) <- MATLAB indices 2 .. I-1
      - END   = "*"       (*_s)  <- MATLAB index I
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

    # Map symbolic formulation node -> 1-based MATLAB array index
    mat_idx = {START: 1, **{i: i + 1 for i in N}, END: I}

    print(f"[INFO] Dimensions -> Start Depot=0, |N|={len(N)} (SKUs 1..{len(N)}), End Depot=*, |P|={P}, |S|={S}")

    # Shift start parameter T^0_s (supports scalar T or vector T(s))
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

    # Optional initial inventory l_{i,0} (defaults to 0 if not present in .mat)
    l0 = {}
    if "l0" in mat_dict:
        l0_flat = np.squeeze(mat_dict["l0"]).flatten()
        for i in N:
            l0[i] = float(l0_flat[mat_idx[i] - 1]) if l0_flat.size == I else float(l0_flat[i - 1])
    else:
        for i in N:
            l0[i] = 0.0

    return (
        START, END, N, N_0, N_star, N_all, P_set, S_set,
        T, Pr, tau, alp, bet, a, b, d, C, Cp, Cu, Ci, l0
    )


# =====================================================================
# 2. SCHEDULE PRINTING & GANTT CHART UTILITIES
# =====================================================================
def print_detailed_schedule(
    START, END, N, N_0, P_set, S_set, a, b, Pr, tau, d,
    x_val, t_val, xi_val, c_val, l_val
):
    """Prints shift-by-shift production, continuity, and inventory schedule."""
    S = len(S_set)
    print("\n" + "=" * 92)
    print("DETAILED PRODUCTION, CONTINUITY & INVENTORY SCHEDULE")
    print("=" * 92)

    for s in S_set:
        s_start = min(a[i, p, s] for i in N for p in P_set)
        s_end = max(b[i, p, s] for i in N for p in P_set)
        print(f"\n>>> SHIFT {s} (Window: {s_start:.1f} to {s_end:.1f}) <<<")
        print("-" * 92)

        for p in P_set:
            active_runs = []
            for i in N:
                dur = xi_val.get((i, p, s), 0.0)
                inflow = sum(x_val.get((k, i, p, s), 0.0) for k in N_0 if k != i)
                if inflow > 0.5 or dur > 1e-4:
                    start = t_val.get((i, p, s), 0.0)
                    end = start + dur
                    qty = dur * Pr[i, p, s]
                    pred = [k for k in N_0 if k != i and x_val.get((k, i, p, s), 0.0) > 0.5]
                    pred_node = pred[0] if pred else START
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
                    active_runs.append((start, i, dur, end, qty, pred_node, setup_t, is_split_in, is_split_out))

            active_runs.sort(key=lambda item: item[0])
            if not active_runs:
                print(f"  Line {p}: [IDLE ENTIRE SHIFT] (0 -> *)")
            else:
                seq_str = " -> ".join(["0"] + [str(item[1]) for item in active_runs] + ["*"])
                print(f"  Line {p} Sequence: {seq_str}")
                for start, i, dur, end, qty, pred_node, setup_t, is_split_in, is_split_out in active_runs:
                    setup_str = f"Setup({pred_node}->{i}): {setup_t:.2f} | " if setup_t > 1e-4 else ""
                    cont_in = f"[CONTINUED FROM SHIFT {s - 1}] " if is_split_in else ""
                    cont_out = f" [CONTINUES INTO SHIFT {s + 1}]" if is_split_out else ""
                    print(
                        f"    SKU {i:<2} | {cont_in}{setup_str}"
                        f"Start: {start:6.2f} -> End: {end:6.2f} "
                        f"(Run: {dur:5.2f}, Qty: {qty:6.1f}u){cont_out}"
                    )

        print("  " + "." * 88)
        print(f"  {'Node':<6} | {'Demand (d)':>10} | {'Supplied (c)':>14} | {'Unmet (d-c)':>12} | {'End Inv (l)':>12}")
        for i in N:
            unmet_val = max(0.0, d[i, s] - c_val[i, s])
            print(
                f"  SKU {i:<2} | {d[i, s]:10.1f} | {c_val[i, s]:14.1f} | "
                f"{unmet_val:12.1f} | {l_val[i, s]:12.1f}"
            )
    print("=" * 92 + "\n")


def plot_gantt_chart(
    START, END, N, N_0, P_set, S_set, T, a, b, tau, Pr,
    x_val, t_val, xi_val, filename="gantt_No_dependencies_formulation.png"
):
    """Plots a multi-line Gantt chart for physical SKUs (i in N)."""
    S = len(S_set)
    fig, ax = plt.subplots(figsize=(13.5, max(5.0, len(P_set) * 1.4)))
    cmap = plt.get_cmap("tab20" if len(N) > 10 else "tab10")
    colors = {i: cmap((i - 1) % cmap.N) for i in N}

    # Check if shift time windows reset each shift (e.g. 0..8 every shift) or are cumulative
    s1_min_a = min(min(a[i, p, 1] for i in N for p in P_set), T[1])
    s1_max_b = max(b[i, p, 1] for i in N for p in P_set)
    s2_min_a = min(a[i, p, 2] for i in N for p in P_set) if S > 1 else s1_max_b
    reset_per_shift = (S > 1 and s2_min_a < s1_max_b - 1e-4)
    shift_span = s1_max_b - s1_min_a

    shift_boundaries = [s1_min_a]
    for s in S_set:
        offset = (s - 1) * shift_span if reset_per_shift else 0.0
        s_end = offset + max(b[i, p, s] for i in N for p in P_set)
        shift_boundaries.append(s_end)

    for idx, p in enumerate(P_set):
        y_pos = idx * 10
        for s in S_set:
            offset = (s - 1) * shift_span if reset_per_shift else 0.0
            for i in N:
                dur = xi_val.get((i, p, s), 0.0)
                start = offset + t_val.get((i, p, s), 0.0)

                # Draw setup/changeover block (including from start depot 0 if tau > 0)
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
    ax.set_title("Production Schedule Gantt Chart", fontsize=12, fontweight="bold")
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

    # Model size after presolve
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

    # Presolve time
    m_ptime = re.search(r"Presolve time:\s+([0-9.]+)s", text)
    if m_ptime:
        metrics["presolve_time_sec"] = float(m_ptime.group(1))

    # Root node relaxation value
    m_root = re.search(r"Root relaxation:\s+objective\s+([-+0-9.eE]+)", text)
    if m_root:
        metrics["root_node_relaxation"] = round(float(m_root.group(1)), 4)

    return metrics


# =====================================================================
# 3. OPTIMIZATION MODEL (EXACT FORMULATION: 0 = START, "*" = END)
# =====================================================================
def solve_Batch_model(mat_path="data.mat", output_dir="results", threads_per_worker=4, verbose=True):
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
        T, Pr, tau, alp, bet, a, b, d, C, Cp, Cu, Ci, l0
    ) = load_data_from_mat(mat_path=mat_path)

    S = len(S_set)

    # Constraint (18) arc domain: i in N U {0}, j in N U {"*"}, i != j, p in P, s in S
    x_keys = [
        (i, j, p, s)
        for i in N_0
        for j in N_star
        if i != j
        for p in P_set
        for s in S_set
    ]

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

            # --- Decision Variables ---
            x = model.addVars(x_keys, vtype=GRB.BINARY, name="x")
            t = model.addVars(N_all, P_set, S_set, lb=0.0, vtype=GRB.CONTINUOUS, name="t")
            xi = model.addVars(N, P_set, S_set, lb=0.0, vtype=GRB.CONTINUOUS, name="xi")
            c = model.addVars(N, S_set, lb=0.0, vtype=GRB.CONTINUOUS, name="c")
            l = model.addVars(N, S_set, lb=0.0, vtype=GRB.CONTINUOUS, name="l")

            # --- Objective Function ---
            changeover_cost = gp.quicksum(
                C[i, j, p, s] * x[i, j, p, s]
                for (i, j, p, s) in x_keys
            )
            production_cost = gp.quicksum(
                Cp[i, p, s] * Pr[i, p, s] * xi[i, p, s]
                for s in S_set for p in P_set for i in N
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
            # CONSTRAINTS
            # =================================================================

            # (1) sum_{j in N U {*}} x[0, j, p, s] == 1,  forall s in S, p in P
            for s in S_set:
                for p in P_set:
                    model.addConstr(
                        gp.quicksum(x[0, j, p, s] for j in N_star) == 1,
                        name=f"C1_leave_0_{s}_{p}"
                    )

            # (2) sum_{j in N U {0}} x[j, "*", p, s] == 1,  forall s in S, p in P
            for s in S_set:
                for p in P_set:
                    model.addConstr(
                        gp.quicksum(x[j, "*", p, s] for j in N_0) == 1,
                        name=f"C2_enter_star_{s}_{p}"
                    )

            # (3) sum_{j in N U {0}, j != i} x[j, i, p, s] <= 1,  forall i in N, s in S, p in P
            for i in N:
                for s in S_set:
                    for p in P_set:
                        model.addConstr(
                            gp.quicksum(x[j, i, p, s] for j in N_0 if j != i) <= 1,
                            name=f"C3_visit_atmost_once_{i}_{s}_{p}"
                        )

            # (4) Flow conservation: sum_{j in N U {0}, j != i} x[j,i,p,s] == sum_{j in N U {*}, j != i} x[i,j,p,s]
            for i in N:
                for s in S_set:
                    for p in P_set:
                        model.addConstr(
                            gp.quicksum(x[j, i, p, s] for j in N_0 if j != i)
                            == gp.quicksum(x[i, j, p, s] for j in N_star if j != i),
                            name=f"C4_flow_balance_{i}_{s}_{p}"
                        )

            # (5) t[0, p, s] == T^0_s,  forall s in S, p in P
            for s in S_set:
                for p in P_set:
                    model.addConstr(
                        t[0, p, s] == T[s],
                        name=f"C5_start_time_{s}_{p}"
                    )

            # (6) t[i,p,s] + tau[i,j,p,s] + xi[i,p,s] - t[j,p,s] <= M * (1 - x[i,j,p,s])
            #     forall i in N U {0}, j in N U {*}, i != j, s in S, p in P
            for (i, j, p, s) in x_keys:
                run_time = xi[i, p, s] if i != 0 else 0.0
                upper_i = T[s] if i == 0 else b[i, p, s]
                M_ijps = max(0.0, upper_i) + max(0.0, tau[i, j, p, s])
                model.addConstr(
                    t[i, p, s] + tau[i, j, p, s] + run_time - t[j, p, s]
                    <= M_ijps * (1 - x[i, j, p, s]),
                    name=f"C6_timing_{s}_{p}_{i}_{j}"
                )

            # (7) - (11) Time windows and lot-size bounds for i in N
            for i in N:
                for s in S_set:
                    for p in P_set:
                        outflow = gp.quicksum(x[i, j, p, s] for j in N_star if j != i)

                        # (7) a[i,p,s] * outflow <= t[i,p,s] <= b[i,p,s] * outflow
                        model.addConstr(
                            a[i, p, s] * outflow <= t[i, p, s],
                            name=f"C7a_start_lb_{i}_{s}_{p}"
                        )
                        model.addConstr(
                            t[i, p, s] <= b[i, p, s] * outflow,
                            name=f"C7b_start_ub_{i}_{s}_{p}"
                        )

                        # (8) a[i,p,s] * outflow <= t[i,p,s] + xi[i,p,s] <= b[i,p,s] * outflow
                        model.addConstr(
                            a[i, p, s] * outflow <= t[i, p, s] + xi[i, p, s],
                            name=f"C8a_end_lb_{i}_{s}_{p}"
                        )
                        model.addConstr(
                            t[i, p, s] + xi[i, p, s] <= b[i, p, s] * outflow,
                            name=f"C8b_end_ub_{i}_{s}_{p}"
                        )

                        # (9) alpha[i,p,1] * outflow <= xi[i,p,1] * Pr[i,p,1],  s = 1
                        if s == 1:
                            model.addConstr(
                                alp[i, p, 1] * outflow <= xi[i, p, 1],
                                name=f"C9_min_lot_s1_{i}_{p}"
                            )
                        # (10) alpha[i,p,s] * outflow <= xi[i,p,s] * Pr[i,p,s] + alpha[i,p,s] * x[i, "*", p, s-1]
                        else:
                            model.addConstr(
                                alp[i, p, s] * outflow
                                <= xi[i, p, s]  + alp[i, p, s] * x[i, "*", p, s - 1],
                                name=f"C10_min_lot_{i}_{s}_{p}"
                            )

                        # (11) xi[i,p,s] * Pr[i,p,s] <= beta[i,p,s] * outflow
                        model.addConstr(
                            xi[i, p, s] <= bet[i, p, s] * outflow,
                            name=f"C11_max_lot_{i}_{s}_{p}"
                        )

            # (12) c[i,s] <= sum_{p in P} xi[i,p,s] * Pr[i,p,s] + l[i, s-1],  forall i in N, s = 2..|S|
            for i in N:
                for s in range(2, S + 1):
                    prod_i_s = gp.quicksum(xi[i, p, s] * Pr[i, p, s] for p in P_set)
                    model.addConstr(
                        c[i, s] <= prod_i_s + l[i, s - 1],
                        name=f"C12_supply_limit_{i}_{s}"
                    )

            # (13) c[i,s] <= d[i,s],  forall i in N, s in S
            for i in N:
                for s in S_set:
                    model.addConstr(
                        c[i, s] <= d[i, s],
                        name=f"C13_demand_cap_{i}_{s}"
                    )

            # (14) x[j, "*", p, s] <= x[0, j, p, s+1],  forall s = 1..|S|-1, j in N, p in P
            for s in range(1, S):
                for j in N:
                    for p in P_set:
                        model.addConstr(
                            x[j, "*", p, s] <= x[0, j, p, s + 1],
                            name=f"C14_shift_carryover_{s}_{j}_{p}"
                        )

            # (15) l[i,s] == l[i, s-1] + sum_{p in P} xi[i,p,s] * Pr[i,p,s] - c[i,s],  forall i in N, s in S
            for i in N:
                for s in S_set:
                    prod_i_s = gp.quicksum(xi[i, p, s] * Pr[i, p, s] for p in P_set)
                    prev_inv = l0[i] if s == 1 else l[i, s - 1]
                    model.addConstr(
                        l[i, s] == prev_inv + prod_i_s - c[i, s],
                        name=f"C15_inv_balance_{i}_{s}"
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
    INSTANCE_LIST_TXT = "instances_list_No_dep_Lines.txt"  # .txt file with relative paths
    OUTPUT_DIR = "results"                    # Saves logs/ and gantt/
    CSV_FILENAME = "results_summary_no_dep_lines.csv"      # Saved directly in current working directory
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
            executor.submit(solve_Batch_model, fpath, OUTPUT_DIR, threads_per_worker): fpath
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
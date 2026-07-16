"""
Simulated Annealing - Multi-Objective Badminton Court Scheduling
Universiti Utara Malaysia (UUM)
================================================================
Facility:
  - 6 courts (C = 6)
  - Operating days: Sunday to Friday (Saturday CLOSED)
  - All days: 8:00 AM - 10:00 PM (14 slots each)
  - Total time slots: 84 per week (14 x 6)
  - Total court-slots: 504 per week (84 x 6)
  

Slots per day:
  Morning   : T1  - T4  (8AM  - 12PM)
  Afternoon : T5  - T9  (12PM - 5PM)
  Evening   : T10 - T14 (5PM  - 10PM)

Objectives:
  f1 = Maximize user preference satisfaction (day + session)
  f2 = Minimize cancellation penalty (unassigned customers)
  Z  = w1 * f1 - w2 * f2  (composite, maximized)

Hard Constraints:
  1. No overlapping bookings (max 1 customer per court-slot)
  2. Single assignment per customer (at most 1 court-slot)
  3. One-hour booking limit (1 slot per customer)
  4. Operating hours compliance
  5. Saturday closure (no slots)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random
import math
import time
from copy import deepcopy

# ─────────────────────────────────────────────────────────────
# 1. LOAD DATASET 
# ─────────────────────────────────────────────────────────────

FILEPATH  = "FYP_fulldatasets.xlsx"
SHEET     = "500users"
N_USERS   = 500

df_raw = pd.read_excel(FILEPATH, sheet_name=SHEET)
df_raw.columns = df_raw.columns.str.strip()
df = df_raw.head(N_USERS).reset_index(drop=True)

print("=" * 60)
print(f"  Dataset : {SHEET} — first {N_USERS} users")
print("=" * 60)
print(df.to_string(index=False))
print()

customers = [
    {
        "id":       row["Users"],
        "pref_day": row["Preferred Day"],
        "session1": row["Session1"],
        "session2": row["Session2"],
    }
    for _, row in df.iterrows()
]

# ─────────────────────────────────────────────────────────────
# 2. SCHEDULING ENVIRONMENT
# ─────────────────────────────────────────────────────────────

DAY_SLOTS = {
    "Sunday":    14,   # T1-T14  (8AM - 10PM)
    "Monday":    14,   # T1-T14  (8AM - 10PM)
    "Tuesday":   14,   # T1-T14  (8AM - 10PM)
    "Wednesday": 14,   # T1-T14  (8AM - 10PM)
    "Thursday":  14,   # T1-T14  (8AM - 10PM)
    "Friday":    14,   # T1-T14  (8AM - 10PM)
}
DAYS       = list(DAY_SLOTS.keys())
COURTS     = [f"C{i}" for i in range(1, 7)]
NUM_COURTS = 6

def get_period(slot_in_day: int) -> str:
    # slot_in_day is 0-based
    t = slot_in_day + 1   # convert to 1-based T number
    if t <= 4:  return "Morning"    # T1-T4   8AM-12PM
    if t <= 9:  return "Afternoon"  # T5-T9   12PM-5PM
    return "Evening"                # T10-T14 5PM-10PM

def build_slots() -> list:
    slots = []
    gid = 0
    for day in DAYS:
        for s in range(DAY_SLOTS[day]):
            slots.append({
                "id":     gid,
                "day":    day,
                "local":  s,
                "slot":   f"T{s+1}",
                "period": get_period(s),
            })
            gid += 1
    return slots

ALL_SLOTS         = build_slots()
TOTAL_SLOTS       = len(ALL_SLOTS)             # 84
TOTAL_COURT_SLOTS = TOTAL_SLOTS * NUM_COURTS   # 504

print(f"  Courts       : {NUM_COURTS}  ({', '.join(COURTS)})")
print(f"  Time slots   : {TOTAL_SLOTS}")
print(f"  Court-slots  : {TOTAL_COURT_SLOTS}\n")

# ─────────────────────────────────────────────────────────────
# 3. OBJECTIVE FUNCTION
# ─────────────────────────────────────────────────────────────

SCORE_MATCH    = 10
SCORE_PARTIAL  =  5
PENALTY_CANCEL = 10
W1, W2 = 1.0, 1.0

def preference_score(customer: dict, court: str, slot: dict) -> int:
    day_ok  = (slot["day"]    == customer["pref_day"])
    sess_ok = (slot["period"] in (customer["session1"], customer["session2"]))
    if day_ok and sess_ok:  return SCORE_MATCH
    if sess_ok:             return SCORE_PARTIAL
    return 0

def compute_objective(schedule: dict) -> tuple:
    f1 = sum(
        preference_score(c, *schedule[c["id"]])
        for c in customers if schedule[c["id"]] is not None
    )
    n_unassigned = sum(1 for c in customers if schedule[c["id"]] is None)
    f2 = n_unassigned * PENALTY_CANCEL
    return W1 * f1 - W2 * f2, f1, f2

# ─────────────────────────────────────────────────────────────
# 4. FEASIBILITY HELPERS
# ─────────────────────────────────────────────────────────────

def get_free_slots(schedule: dict, court: str) -> list:
    occ = {a[1]["id"] for a in schedule.values()
           if a is not None and a[0] == court}
    return [s for s in ALL_SLOTS if s["id"] not in occ]

# ─────────────────────────────────────────────────────────────
# 5. GREEDY INITIALIZATION
# ─────────────────────────────────────────────────────────────

def greedy_initialize(rng_seed: int = 42) -> dict:
    rng   = random.Random(rng_seed)
    order = customers[:]
    rng.shuffle(order)
    schedule = {c["id"]: None for c in customers}
    occupied = set()

    for cust in order:
        best_score, best = -1, None
        for court in COURTS:
            for slot in ALL_SLOTS:
                if (court, slot["id"]) not in occupied:
                    sc = preference_score(cust, court, slot)
                    if sc > best_score:
                        best_score, best = sc, (court, slot)
        if best:
            schedule[cust["id"]] = best
            occupied.add((best[0], best[1]["id"]))
    return schedule

# ─────────────────────────────────────────────────────────────
# 6. NEIGHBOURHOOD OPERATORS
# ─────────────────────────────────────────────────────────────

def op_reassign(schedule: dict, rng) -> dict:
    assigned = [c for c in customers if schedule[c["id"]] is not None]
    if not assigned: return schedule
    cust  = rng.choice(assigned)
    court = rng.choice(COURTS)
    free  = get_free_slots(schedule, court)
    if not free: return schedule
    nb = dict(schedule)
    nb[cust["id"]] = (court, rng.choice(free))
    return nb

def op_swap(schedule: dict, rng) -> dict:
    assigned = [c for c in customers if schedule[c["id"]] is not None]
    if len(assigned) < 2: return schedule
    c1, c2 = rng.sample(assigned, 2)
    nb = dict(schedule)
    nb[c1["id"]], nb[c2["id"]] = schedule[c2["id"]], schedule[c1["id"]]
    return nb

def op_insert(schedule: dict, rng) -> dict:
    unassigned = [c for c in customers if schedule[c["id"]] is None]
    if not unassigned: return schedule
    cust  = rng.choice(unassigned)
    court = rng.choice(COURTS)
    free  = get_free_slots(schedule, court)
    if not free: return schedule
    nb = dict(schedule)
    nb[cust["id"]] = (court, rng.choice(free))
    return nb

def get_neighbour(schedule: dict, rng) -> dict:
    op = rng.randint(0, 2)
    if op == 0: return op_reassign(schedule, rng)
    if op == 1: return op_swap(schedule, rng)
    return op_insert(schedule, rng)

# ─────────────────────────────────────────────────────────────
# 7. DYNAMIC T0 CALIBRATION
# ─────────────────────────────────────────────────────────────

def calibrate_T0(schedule: dict, rng, n_samples=500, target=0.80) -> float:
    Z0, _, _ = compute_objective(schedule)
    deltas = [Z0 - compute_objective(get_neighbour(schedule, rng))[0]
              for _ in range(n_samples)]
    deltas = [d for d in deltas if d > 0]
    if not deltas: return 100.0
    return -sum(deltas) / len(deltas) / math.log(target)

# ─────────────────────────────────────────────────────────────
# 8. SIMULATED ANNEALING
# ─────────────────────────────────────────────────────────────

def simulated_annealing(
    alpha:         float = 0.995,  # cooling rate
    T_min:         float = 0.01,  # minimum temperature
    iter_per_temp: int   = 150,   # iterations per temperature level
    max_iter:      int   = 50_000,   # maximum iterations
    seed:          int   = 42,  
) -> tuple:
    rng = random.Random(seed)

    S           = greedy_initialize(rng_seed=seed)
    Z, f1, f2   = compute_objective(S)
    S_best, Z_best = deepcopy(S), Z

    T0 = calibrate_T0(S, rng)
    Tk = T0

    Z_hist, T_hist, f1_hist, f2_hist = [Z], [Tk], [f1], [f2]
    total_iter = 0

    while Tk > T_min and total_iter < max_iter:
        for _ in range(iter_per_temp):
            S_new       = get_neighbour(S, rng)
            Z_new, _, _ = compute_objective(S_new)
            delta       = Z_new - Z

            if delta > 0 or rng.random() < math.exp(delta / Tk):
                S, Z = S_new, Z_new

            if Z > Z_best:
                S_best, Z_best = deepcopy(S), Z

            Zc, fc1, fc2 = compute_objective(S)
            Z_hist.append(Zc); T_hist.append(Tk)
            f1_hist.append(fc1); f2_hist.append(fc2)
            total_iter += 1
            if total_iter >= max_iter: break

        Tk *= alpha

    return S_best, Z_hist, T_hist, f1_hist, f2_hist, T0, total_iter

# ─────────────────────────────────────────────────────────────
# 9. FCFS BASELINE
# ─────────────────────────────────────────────────────────────

def fcfs_schedule() -> dict:
    schedule = {c["id"]: None for c in customers}
    occupied = set()
    for cust in customers:
        for court in COURTS:
            for slot in ALL_SLOTS:
                key = (court, slot["id"])
                if key not in occupied:
                    schedule[cust["id"]] = (court, slot)
                    occupied.add(key)
                    break
            if schedule[cust["id"]] is not None: break
    return schedule

# ─────────────────────────────────────────────────────────────
# 10. PERFORMANCE METRICS
# ─────────────────────────────────────────────────────────────

def evaluate(schedule: dict, label: str = "") -> dict:
    n          = len(customers)
    assigned   = [c for c in customers if schedule[c["id"]] is not None]
    unassigned = [c for c in customers if schedule[c["id"]] is None]
    full       = sum(1 for c in assigned
                     if preference_score(c, *schedule[c["id"]]) == SCORE_MATCH)
    partial    = sum(1 for c in assigned
                     if preference_score(c, *schedule[c["id"]]) == SCORE_PARTIAL)
    Z, f1, f2  = compute_objective(schedule)
    occ        = len({(a[0], a[1]["id"]) for a in schedule.values() if a is not None})
    return {
        "label":         label,
        "n":             n,
        "assigned":      len(assigned),
        "unassigned":    len(unassigned),
        "full_match":    full,
        "partial_match": partial,
        "pref_sat_rate": full / n * 100,
        "cancel_rate":   len(unassigned) / n * 100,
        "utilization":   occ / TOTAL_COURT_SLOTS * 100,
        "Z": Z, "f1": f1, "f2": f2,
    }

def print_metrics(m: dict):
    print(f"\n  ── {m['label']} ──")
    print(f"  Customers              : {m['n']}")
    print(f"  Assigned / Unassigned  : {m['assigned']} / {m['unassigned']}")
    print(f"  Full match (day+sess)  : {m['full_match']}  ({m['full_match']/m['n']*100:.1f}%)")
    print(f"  Partial match (sess)   : {m['partial_match']}  ({m['partial_match']/m['n']*100:.1f}%)")
    print(f"  Pref Satisfaction Rate : {m['pref_sat_rate']:.1f}%")
    print(f"  Cancellation Rate      : {m['cancel_rate']:.1f}%")
    print(f"  Court Utilization      : {m['utilization']:.2f}%")
    print(f"  f1={m['f1']}  f2={m['f2']}  Z={m['Z']}")

# ─────────────────────────────────────────────────────────────
# 11. SCHEDULE REPORT
# ─────────────────────────────────────────────────────────────

def print_schedule_sample(schedule: dict, top: int = 10):
    cmap = {c["id"]: c for c in customers}
    print(f"\n  ┌──────┬─────────────┬──────────┬──────────┬───────┬──────┬───────────┬───────┐")
    print(f"  │ User │ Day         │ S1       │ S2       │ Court │ Slot │ Session   │ Score │")
    print(f"  ├──────┼─────────────┼──────────┼──────────┼───────┼──────┼───────────┼───────┤")
    for uid, assign in list(schedule.items())[:top]:
        c = cmap[uid]
        if assign is None:
            print(f"  │{uid:<6}│{c['pref_day']:<13}│{c['session1']:<10}│{c['session2']:<10}"
                  f"│{'—':<7}│{'—':<6}│{'—':<11}│{'—':<7}│")
        else:
            court, slot = assign
            sc = preference_score(c, court, slot)
            print(f"  │{uid:<6}│{c['pref_day']:<13}│{c['session1']:<10}│{c['session2']:<10}"
                  f"│{court:<7}│{slot['slot']:<6}│{slot['period']:<11}│{sc:<7}│")
    print(f"  └──────┴─────────────┴──────────┴──────────┴───────┴──────┴───────────┴───────┘")

# ─────────────────────────────────────────────────────────────
# 12. VISUALISATION
# ─────────────────────────────────────────────────────────────

def plot_convergence(Z_hist, T_hist, f1_hist, f2_hist, T0, itr):
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    fig.suptitle(
        f"SA Convergence — {N_USERS} Users | UUM Badminton Court Scheduling\n"
        f"T₀={T0:.3f}  α=0.995  iter_per_temp=150  iterations={itr:,}",
        fontsize=12, fontweight="bold"
    )
    axes[0].plot(Z_hist,  color="steelblue",    lw=0.7, label="Composite Z")
    axes[0].axhline(max(Z_hist), color="green", ls="--", lw=1,
                    label=f"Best Z = {max(Z_hist):.0f}")
    axes[0].set_ylabel("Z (composite)"); axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(f1_hist, color="mediumseagreen", lw=0.7, label="f1 – Satisfaction Score")
    axes[1].set_ylabel("f1 Score"); axes[1].legend(); axes[1].grid(alpha=0.3)

    axes[2].plot(T_hist,  color="tomato",  lw=0.7, label="Temperature Tₖ")
    axes[2].set_ylabel("Temperature"); axes[2].set_xlabel("Iteration")
    axes[2].legend(); axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("sa_convergence_500users.png", dpi=150, bbox_inches="tight")
    print("  Plot saved → sa_convergence_500users.png")
    plt.show()

def plot_comparison(sa_m: dict, fcfs_m: dict):
    labels    = ["Pref Sat Rate (%)", "Cancel Rate (%)", "Court Util (%)"]
    sa_vals   = [sa_m["pref_sat_rate"],   sa_m["cancel_rate"],   sa_m["utilization"]]
    fcfs_vals = [fcfs_m["pref_sat_rate"], fcfs_m["cancel_rate"], fcfs_m["utilization"]]
    x, width  = range(len(labels)), 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar([i - width/2 for i in x], sa_vals,   width, label="SA (Proposed)",  color="steelblue")
    b2 = ax.bar([i + width/2 for i in x], fcfs_vals, width, label="FCFS (Baseline)", color="lightcoral")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels)
    ax.set_ylabel("Percentage (%)"); ax.set_ylim(0, 115)
    ax.set_title(f"SA vs FCFS — {N_USERS} Users | UUM Badminton Court Scheduling",
                 fontweight="bold")
    ax.legend()
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{bar.get_height():.1f}%", ha="center", fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig("sa_vs_fcfs_500users.png", dpi=150, bbox_inches="tight")
    print("  Plot saved → sa_vs_fcfs_500users.png")
    plt.show()

def plot_match_breakdown(schedule: dict):
    full    = sum(1 for c in customers if schedule[c["id"]] and
                  preference_score(c, *schedule[c["id"]]) == SCORE_MATCH)
    partial = sum(1 for c in customers if schedule[c["id"]] and
                  preference_score(c, *schedule[c["id"]]) == SCORE_PARTIAL)
    none_   = sum(1 for c in customers if schedule[c["id"]] and
                  preference_score(c, *schedule[c["id"]]) == 0)
    unas    = sum(1 for c in customers if not schedule[c["id"]])

    labels = ["Full Match\n(Day+Session)", "Partial Match\n(Session only)", "No Match", "Unassigned"]
    vals   = [full, partial, none_, unas]
    colors = ["#2ecc71", "#f39c12", "#e74c3c", "#95a5a6"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Assignment Breakdown — {N_USERS} Users After SA", fontweight="bold")

    ax1.pie(vals, labels=labels, colors=colors, explode=[0.05]*4,
            autopct="%1.1f%%", startangle=140, textprops={"fontsize": 9})
    ax1.set_title("Match Distribution")

    uids   = [c["id"] for c in customers]
    scores = []
    clrs   = []
    for c in customers:
        if schedule[c["id"]] is None:
            scores.append(0); clrs.append("#95a5a6")
        else:
            sc = preference_score(c, *schedule[c["id"]])
            scores.append(sc)
            clrs.append("#2ecc71" if sc == SCORE_MATCH else
                        "#f39c12" if sc == SCORE_PARTIAL else "#e74c3c")

    bars = ax2.bar(uids, scores, color=clrs, edgecolor="white")
    ax2.set_xlabel("User"); ax2.set_ylabel("Preference Score")
    ax2.set_title("Score per User")
    ax2.axhline(SCORE_MATCH,   color="#2ecc71", ls="--", lw=1, label=f"Full={SCORE_MATCH}")
    ax2.axhline(SCORE_PARTIAL, color="#f39c12", ls="--", lw=1, label=f"Partial={SCORE_PARTIAL}")
    ax2.legend(fontsize=8); ax2.grid(axis="y", alpha=0.3)
    for bar, sc in zip(bars, scores):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                 str(sc), ha="center", fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig("sa_match_breakdown_500users.png", dpi=150, bbox_inches="tight")
    print("  Plot saved → sa_match_breakdown_500users.png")
    plt.show()

def plot_sensitivity(results: dict, param_name: str, filename: str):
    keys   = list(results.keys())
    z_vals = [results[k]["Z"]             for k in keys]
    p_vals = [results[k]["pref_sat_rate"] for k in keys]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax2 = ax1.twinx()
    ax1.plot(keys, z_vals, "o-",  color="steelblue",  label="Composite Z")
    ax2.plot(keys, p_vals, "s--", color="darkorange",  label="Pref Sat Rate (%)")
    ax1.set_xlabel(param_name)
    ax1.set_ylabel("Composite Z",       color="steelblue")
    ax2.set_ylabel("Pref Sat Rate (%)", color="darkorange")
    ax1.set_title(f"Sensitivity Analysis — {param_name}\nUUM Badminton Court Scheduling",
                  fontweight="bold")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right")
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    print(f"  Plot saved → {filename}")
    plt.show()

# ─────────────────────────────────────────────────────────────
# 13. SENSITIVITY ANALYSIS
# ─────────────────────────────────────────────────────────────

def sensitivity_cooling(seed: int = 42):
    print("\n" + "="*60)
    print("  SENSITIVITY: Cooling Rate α (0.990 / 0.995 / 0.999)")
    print("="*60)
    results = {}
    for alpha in [0.990, 0.995, 0.999]:
        best, *_ = simulated_annealing(alpha=alpha, seed=seed)
        m = evaluate(best, label=f"α={alpha}")
        results[alpha] = m
        print_metrics(m)
    plot_sensitivity(results, "Cooling Rate α", "sensitivity_cooling_500users.png")
    return results

def sensitivity_inner_loop(seed: int = 42):
    print("\n" + "="*60)
    print("  SENSITIVITY: Iterations per Temperature (100 / 150 / 200)")
    print("="*60)
    results = {}
    for ipt in [100, 150, 200]:
        best, *_ = simulated_annealing(iter_per_temp=ipt, seed=seed)
        m = evaluate(best, label=f"ipt={ipt}")
        results[ipt] = m
        print_metrics(m)
    plot_sensitivity(results, "Iterations per Temperature",
                    "sensitivity_inner_500users.png")
    return results

# ── Convergence Graph per T₀ ────────────────────────────
    fig2, axes2 = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fig2.suptitle(f"Convergence Graph — Effect of Starting Temperature T₀\n{N_USERS} Users | UUM Badminton Court Scheduling",
                  fontweight="bold", fontsize=13)
    
    colors = ["steelblue", "mediumseagreen", "tomato"]
    
    for idx, T0_val in enumerate([500, 1000, 5000]):
        rng = random.Random(seed)
        S   = greedy_initialize(rng_seed=seed)
        Z, f1, f2 = compute_objective(S)
        S_best, Z_best = deepcopy(S), Z
        Tk = T0_val
        
        Z_track  = [Z]
        T_track  = [Tk]
        best_track = [Z]
        total_iter = 0
        
        while Tk > 0.01 and total_iter < 50_000:
            for _ in range(150):
                S_new       = get_neighbour(S, rng)
                Z_new, _, _ = compute_objective(S_new)
                delta       = Z_new - Z
                if delta > 0 or rng.random() < math.exp(delta / Tk):
                    S, Z = S_new, Z_new
                if Z > Z_best:
                    S_best, Z_best = deepcopy(S), Z
                Z_track.append(Z)
                T_track.append(Tk)
                best_track.append(Z_best)   # ← best so far, always increasing
                total_iter += 1
                if total_iter >= 50_000: break
            Tk *= 0.995
        
        color = colors[idx]
        iters = range(len(Z_track))
        
        # Current Z (noisy)
        axes2[0].plot(iters, Z_track, color=color, lw=0.5, alpha=0.4)
        # Best Z so far (always increasing = maximisation pattern)
        axes2[0].plot(iters, best_track, color=color, lw=1.8,
                      label=f"T₀={T0_val}  best Z={max(best_track):.0f}")
        
        # Temperature curve
        axes2[1].plot(iters, T_track, color=color, lw=1.5,
                      label=f"T₀={T0_val}")
        
        # Zoomed final 20% — to see fine convergence
        cut = int(len(best_track) * 0.80)
        axes2[2].plot(range(len(best_track[cut:])), best_track[cut:],
                      color=color, lw=1.8, label=f"T₀={T0_val}")
    
    # ── Axis labels ─────────────────────────────────────────
    axes2[0].set_ylabel("Objective Z", fontsize=11)
    axes2[0].set_title("Best Z Found So Far (Increasing = Maximisation ✅)", fontsize=10)
    axes2[0].legend(fontsize=9); axes2[0].grid(alpha=0.3)
    axes2[0].annotate("Algorithm improving →", xy=(0.02, 0.85),
                      xycoords="axes fraction", fontsize=9, color="gray")
    
    axes2[1].set_ylabel("Temperature Tₖ", fontsize=11)
    axes2[1].set_title("Temperature Cooling Schedule", fontsize=10)
    axes2[1].legend(fontsize=9); axes2[1].grid(alpha=0.3)
    
    axes2[2].set_ylabel("Objective Z", fontsize=11)
    axes2[2].set_xlabel("Iteration", fontsize=11)
    axes2[2].set_title("Final 20% Iterations — Fine Convergence", fontsize=10)
    axes2[2].legend(fontsize=9); axes2[2].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"convergence_T0_{N_USERS}users.png", dpi=150, bbox_inches="tight")
    print(f"  Plot saved → convergence_T0_{N_USERS}users.png")
    plt.show()
# ─────────────────────────────────────────────────────────────
# 14. MULTI-RUN EXPERIMENT
# ─────────────────────────────────────────────────────────────

def multi_run(n_runs: int = 10) -> pd.DataFrame:
    records = []
    for run in range(n_runs):
        best, *_ = simulated_annealing(seed=run * 7)
        records.append(evaluate(best, label=f"Run {run+1}"))
    df_runs = pd.DataFrame(records)
    print("\n  ── Multi-run Summary (SA, 10 runs) ──")
    for col in ["pref_sat_rate", "cancel_rate", "utilization", "Z"]:
        print(f"  {col:20s}: mean={df_runs[col].mean():.2f}  std={df_runs[col].std():.2f}")
    return df_runs

# ─────────────────────────────────────────────────────────────
# 15. MAIN
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    SEED = 42

    print("=" * 60)
    print(f"  UUM Badminton Court Scheduling — Simulated Annealing")
    print(f"  Users: {N_USERS} | Courts: {NUM_COURTS} | Slots: {TOTAL_SLOTS} | Court-slots: {TOTAL_COURT_SLOTS}")
    print("=" * 60)

    # ── SA Run ───────────────────────────────────────────────
    print(f"\n  Running SA (α=0.995, iter_per_temp=150, max_iter=50,000)...")
    t0 = time.time()
    best_sa, Z_hist, T_hist, f1_hist, f2_hist, T0, itr = simulated_annealing(
        alpha=0.995, T_min=0.01, iter_per_temp=150, max_iter=50_000, seed=SEED
    )
    elapsed = time.time() - t0

    sa_m = evaluate(best_sa, "SA (Proposed)")
    print_metrics(sa_m)
    print(f"\n  Calibrated T₀  : {T0:.4f}")
    print(f"  Total iterations: {itr:,}")
    print(f"  Runtime         : {elapsed:.2f}s")

    # ── FCFS Baseline ────────────────────────────────────────
    fcfs   = fcfs_schedule()
    fcfs_m = evaluate(fcfs, "FCFS (Baseline)")
    print_metrics(fcfs_m)

    # ── Improvement Table ────────────────────────────────────
    print("\n  ── SA Improvement over FCFS ──")
    for key, lbl in [("pref_sat_rate","Pref Sat Rate"),
                     ("cancel_rate",  "Cancel Rate"),
                     ("utilization",  "Court Util"),
                     ("Z",            "Composite Z")]:
        diff = sa_m[key] - fcfs_m[key]
        print(f"  {lbl:16s}: SA={sa_m[key]:.1f}  FCFS={fcfs_m[key]:.1f}  Δ={diff:+.1f}")

    # ── Assignment Table ─────────────────────────────────────
    print_schedule_sample(best_sa)

    # ── Plots ────────────────────────────────────────────────
    plot_convergence(Z_hist, T_hist, f1_hist, f2_hist, T0, itr)
    plot_comparison(sa_m, fcfs_m)
    plot_match_breakdown(best_sa)

    # ── Multi-run ────────────────────────────────────────────
    print("\n  Running 10 independent SA runs...")
    multi_run(n_runs=10)

    # ── Sensitivity ──────────────────────────────────────────
    sensitivity_cooling()
    sensitivity_inner_loop()

    print("\n  Done.")
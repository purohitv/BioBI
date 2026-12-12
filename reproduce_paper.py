"""reproduce_paper.py — Verifies all summary tables in main.tex (submission) directly from data/*.csv."""
import os
import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

def paired_test(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    m = len(d)
    se = d.std(ddof=1) / np.sqrt(m)
    t_val, p_val = stats.ttest_1samp(d, 0.0)
    lo, hi = stats.t.interval(0.95, m - 1, loc=d.mean(), scale=se)
    w_p = stats.wilcoxon(d).pvalue
    return d.mean(), lo, hi, p_val, w_p, int((d > 0).sum()), m

def mean_ci95(x):
    x = np.asarray(x, float)
    m = x.mean(); sd = x.std(ddof=1)
    lo, hi = stats.t.interval(0.95, len(x) - 1, loc=m, scale=sd / np.sqrt(len(x)))
    return m, sd, lo, min(1.0, hi)

def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    rmax = 0.0
    for rank, idx in enumerate(order):
        rmax = max(rmax, min(1.0, p[idx] * (m - rank)))
        adj[idx] = rmax
    return adj

def main():
    print("=== 1. STRICTLY IN-RANGE FOCAL FOLLOW-UP (Study 1, Fig 1A) ===")
    df1b = pd.read_csv(os.path.join(DATA_DIR, "master_check1b_inrange_summary.csv"))
    for col in ["ICC_targ_per_step", "ICC_targ_when_in_range", "ICC_resid_targ_when_in_range",
                "ICC_context_delta", "ICC_pre_hit_opp_delta", "ICC_nopartner_firing",
                "within_pop_rho_fire_inrange", "t0_rho_pres_vs_abs", "t0_mad_pfire_diff"]:
        vals = []
        for c in ["persistent_dyads", "reshuffled_dyads"]:
            v = df1b[df1b.condition == c][col].to_numpy()
            vals.append(f"{c[:4]}={v.mean():+.4f}")
        print(f"  {col:30s}: " + " | ".join(vals))

    print("\n=== 2. FOUNDER-BLOCK LEARNING GATE (16-ep logs, Step 0 -> 51.2k, M=8 per cond) ===")
    traj = pd.read_csv(os.path.join(DATA_DIR, "master_16ep_trajectories.csv"))
    for c in ["persistent", "reshuffled", "solo"]:
        sub = traj[(traj.cond == c) & (traj.step.isin([0, 51200]))].pivot(index="seed", columns="step", values="mean")
        d = sub[51200] - sub[0]
        t_v, p2 = stats.ttest_1samp(d, 0.0)
        w2 = stats.wilcoxon(d).pvalue
        print(f"  {c:10s} (M=8): {sub[0].mean():.3f} -> {sub[51200].mean():.3f} ({sub[51200].mean()/sub[0].mean():.2f}x), {(d>0).sum()}/8 up, 2-sided t-p={p2:.4f}, W-p={w2:.4f}")

    print("\n=== 3. TABLE 2: BALANCED M=8 48-EP PAIRED CONTRASTS ===")
    c48 = pd.read_csv(os.path.join(DATA_DIR, "master_48ep_cells.csv"))
    own = c48[(c48["is_own"]) & (c48["tr"].isin(["persistent", "reshuffled", "solo"]))]
    for step in [51200, 102400]:
        p = own[(own.tr == "persistent") & (own.step == step)].sort_values("seed")
        r = own[(own.tr == "reshuffled") & (own.step == step)].sort_values("seed")
        s = own[(own.tr == "solo")       & (own.step == step)].sort_values("seed")
        for metric in ["ICC", "mean"]:
            res = [
                ("P - R", p[metric].mean(), r[metric].mean(), *paired_test(p[metric], r[metric])),
                ("P - S", p[metric].mean(), s[metric].mean(), *paired_test(p[metric], s[metric])),
                ("S - R", s[metric].mean(), r[metric].mean(), *paired_test(s[metric], r[metric])),
            ]
            ph = holm([x[6] for x in res])
            for (lbl, ma, mb, diff, lo, hi, pv, wp, pos, m), phv in zip(res, ph):
                print(f"  step={step:6d} {metric:4s} {lbl}: A={ma:.3f} B={mb:.3f} diff={diff:+.3f} [{lo:+.3f},{hi:+.3f}] p={pv:.3f} pH={phv:.3f} ({pos}/{m})")

    print("\n=== 4. TABLE 3: ZERO-SHOT CROSS-PLAY PORTABILITY WITH 95% CI ACROSS M=8 BLOCKS ===")
    port = pd.read_csv(os.path.join(DATA_DIR, "master_48ep_portability_detail.csv"))
    for tr in ["persistent", "reshuffled", "solo"]:
        for step in [51200, 102400]:
            sub = port[(port.tr == tr) & (port.step == step)].sort_values("seed")
            diff, lo, hi, pv, _, _, _ = paired_test(sub["icc_own"], sub["icc_crs"])
            mr, sdr, lor, hir = mean_ci95(sub["rho"])
            mp, _, _, _ = mean_ci95(sub["pearson"])
            print(f"  {tr:10s} @{step:6d}: own={sub.icc_own.mean():.3f} crs={sub.icc_crs.mean():.3f} drop={diff:+.3f} [{lo:+.3f},{hi:+.3f}] p={pv:.3f} | rho={mr:.3f} [{lor:.3f},{hir:.3f}] (min={sub.rho.min():.3f}) r={mp:.3f}")

    print("\n=== 5. TABLE 4 (PRIMARY 48-EP SPEARMAN) & TABLE A2 (PEARSON) WITH HOLM p ===")
    l48 = pd.read_csv(os.path.join(DATA_DIR, "master_48ep_apples_to_apples_stability.csv"))
    conds = ["solo", "persistent", "reshuffled"]
    for label, bcol, ocol in [("Spearman", "bench_rho24", "obs_rho"), ("Pearson ", "bench_pr24", "obs_pr")]:
        rows = []
        for tr in conds:
            sub = l48[l48.tr == tr].sort_values("seed")
            rows.append((tr, sub[bcol].mean(), sub[ocol].mean(), *paired_test(sub[bcol], sub[ocol])))
        tph = holm([x[6] for x in rows]); wph = holm([x[7] for x in rows])
        for (tr, bm, om, gap, lo, hi, tp, wp, pos, m), th, wh in zip(rows, tph, wph):
            print(f"  {tr:10s} [{label}]: ref={bm:.3f} obs={om:.3f} gap={gap:+.3f} (t-p={tp:.4f} [pH={th:.4f}], W-p={wp:.4f} [pH={wh:.4f}], {pos}/{m})")

    print("\n=== 6. 24-EPISODE MATCHED-BUDGET SENSITIVITY CHECK (24-ep Disjoint & Paired Halves vs 24v24 Ref) ===")
    d24 = pd.read_csv(os.path.join(DATA_DIR, "master_24ep_matched_budget_stability.csv"))
    for label, ocol, gcol in [("Disjoint 24-ep", "obs24_disj", "gap24_disj"), ("Paired   24-ep", "obs24_same", "gap24_same")]:
        rows24 = []
        for tr in conds:
            sub = d24[d24.tr == tr].sort_values("seed")
            rows24.append((tr, sub["bench24"].mean(), sub[ocol].mean(), *paired_test(sub["bench24"], sub[ocol])))
        tph24 = holm([x[6] for x in rows24]); wph24 = holm([x[7] for x in rows24])
        for (tr, bm, om, gap, lo, hi, tp, wp, pos, m), th, wh in zip(rows24, tph24, wph24):
            print(f"  {tr:10s} [{label}]: ref24={bm:.3f} obs24={om:.3f} gap={gap:+.3f} (t-p={tp:.4f} [pH={th:.4f}], W-p={wp:.4f} [pH={wh:.4f}], {pos}/{m})")

    print("\n=== 7. TABLE A1 (SUPPORTING 16-EP LATE-WINDOW SPEARMAN) WITH HOLM p ===")
    s16 = pd.read_csv(os.path.join(DATA_DIR, "master_16ep_apples_to_apples_stability.csv"))
    rows16 = []
    for tr in conds:
        sub = s16[s16.tr == tr].sort_values("seed")
        rows16.append((tr, sub.obs_76_89.mean(), sub.bench_rho8.mean(), sub.obs_76_102.mean(), *paired_test(sub.bench_rho8, sub.obs_76_102)))
    tph16 = holm([x[7] for x in rows16]); wph16 = holm([x[8] for x in rows16])
    for (tr, r78, bm, om, gap, lo, hi, tp, wp, pos, m), th, wh in zip(rows16, tph16, wph16):
        print(f"  {tr:10s}: rho76_89={r78:.3f} ref={bm:.3f} obs={om:.3f} gap={gap:+.3f} (t-p={tp:.4f} [pH={th:.4f}], W-p={wp:.4f} [pH={wh:.4f}], {pos}/{m})")

    print("\n=== 8. TABLE A3 (CROSS-FITTED COMPETENCE-ICC CELL SENSITIVITY) ===")
    cs = pd.read_csv(os.path.join(DATA_DIR, "master_competence_icc_cell_sensitivity.csv"))
    print(cs.round(3).to_string(index=False))

    print("\n=== 9. TABLE A4 (DEPENDENCE, CLUSTER BOOTSTRAP & 24-EP BUDGET SENSITIVITY) ===")
    a4 = pd.read_csv(os.path.join(DATA_DIR, "master_dependence_and_bootstrap_sensitivity.csv"))
    print(a4.to_string(index=False))

if __name__ == "__main__":
    main()

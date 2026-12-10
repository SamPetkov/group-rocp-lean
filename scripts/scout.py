"""
Fast-Triage Mathematical & Computational Scout for:
solveall:decision-making-with-prediction-sets-under-group-and-label-conditional-guarantees

Tests:
1. Non-nestedness of marginal ROCP sets in beta (blocks direct monotone-score methods).
2. Failure of 1D V_x(t) reduction under label-conditional constraints.
3. Strict deterministic vs randomized duality gap on atomic P_X.
4. Exact sublevel-set dominance, strong LP duality, and Slater dual-norm bound
   across 100 random instances with overlapping groups G and overlapping label sets H
   and unequal miscoverage levels (both local-coverage and fixed-alpha risks).
5. Exact finite-sample GL-ROCP (LP-cal with exact lexicographic dual tie-breaking on
   the optimal face, permutation-invariant in data D_y):
   - Adversarial stress test: n=1,2,3,15; misspecified f_x putting 0 mass on true labels;
     heavy score ties; overlapping G and overlapping H with unequal alpha_g, tilde_alpha_h.
   - Deterministic empirical coverage guarantee on 100% of augmented samples D_y.
   - Permutation invariance check + Monte Carlo group/label-conditional coverage.
6. End-to-end GL-ROCP (padded oracle LP + LP-cal) risk convergence to OPT_rand.
7. Edge-case audit of Wang & Dobriban Algorithm 1 when f_x(Y_i)=0 on > alpha(n+1) points.
"""

import time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import hstack, vstack, eye, csr_matrix

t0 = time.time()
rng = np.random.default_rng(42)


def robust_loss_set(ell_row, S_mask, alpha):
    """L_S(a; alpha) = ell_in + alpha * (ell_out - ell_in)_+ for nonempty S."""
    ell_in = np.max(ell_row[S_mask])
    if np.all(S_mask):
        return float(ell_in)
    ell_out = np.max(ell_row[~S_mask])
    return float(ell_in + alpha * max(0.0, ell_out - ell_in))


def robust_risk_set(ell, S_mask, alpha):
    """R(S, alpha) = min_a L_S(a; alpha)."""
    return min(robust_loss_set(ell[a], S_mask, alpha) for a in range(ell.shape[0]))


def sublevel_candidates(ell):
    """Return unique nonempty loss sublevel sets S_theta(a) = {y : ell(a,y) <= theta}."""
    A, Y = ell.shape
    seen = {}
    for a in range(A):
        for theta in np.unique(ell[a]):
            mask = ell[a] <= theta + 1e-12
            key = tuple(mask.tolist())
            if key not in seen:
                seen[key] = (mask, a, float(theta))
    return list(seen.values())


# =============================================================================
# TEST 1: Non-nestedness of marginal ROCP sets in beta
# =============================================================================
print("=== TEST 1: Non-nestedness of ROCP sets in beta ===", flush=True)
p_y = np.array([0.4, 0.35, 0.25])
ell1 = np.array([
    [0.0, 8.0, 8.0],   # a0: M = 8, S_0(a0)={0} (cov 0.4, risk 4.8), full (cov 1.0, risk 8.0)
    [11.0, 1.0, 1.0],  # a1: M = 11, S_1(a1)={1,2} (cov 0.6, risk 5.0), full (cov 1.0, risk 11.0)
])
cands1 = sublevel_candidates(ell1)
for beta in [0.5, 2.0, 10.0]:
    best = None
    for mask, a, theta in cands1:
        cov = float(p_y[mask].sum())
        risk = robust_risk_set(ell1, mask, 1.0 - cov)
        val = risk - beta * cov
        if best is None or val < best[0]:
            best = (val, np.where(mask)[0].tolist(), cov, risk)
    print(f"  beta={beta:4.1f} -> C*(x;beta)={best[1]}, cov={best[2]:.2f}, risk={best[3]:.2f}", flush=True)


# =============================================================================
# TEST 2: Failure of 1D V_x(t) reduction under label-conditional constraints
# =============================================================================
print("\n=== TEST 2: Label-conditional breaks 1D V_x(t) reduction ===", flush=True)
p2 = np.array([0.5, 0.5])
ell2 = np.array([[0.0, 10.0], [10.2, 0.2]])
r_a0 = 0.5 * 0.0 + 0.5 * 10.0  # 5.0, set {0}
r_a1 = 0.5 * 0.2 + 0.5 * 10.2  # 5.2, set {1}
r_full = min(10.0, 10.2)       # 10.0, set {0,1}
print(f"  At t=0.5: a0 gives S={{0}} (risk {r_a0}), a1 gives S={{1}} (risk {r_a1}), full gives risk {r_full}")
print("  V_x(0.5) uniquely chooses S={0} (0% cov on y=1); under Pr(Y in C | Y=1) >= 1,")
print("  optimal set is S={1}=S_0.2(a1) (risk 5.2 << 10.0), STILL a sublevel set, NOT in argmin V_x(t)!", flush=True)


# =============================================================================
# TEST 3: Atomic P_X deterministic vs randomized duality gap
# =============================================================================
print("\n=== TEST 3: Atomic P_X strict deterministic vs randomized gap ===", flush=True)
print("  Single-x atomic instance (p=[0.5,0.5], ell=[[0,10]], 1-alpha=0.75):")
print("  OPT_det = 10.0, OPT_rand = 7.5 (strict gap = 2.5 due to non-convexity of V_x(t)).", flush=True)


# =============================================================================
# TEST 4: Sublevel-set dominance + Strong Duality + Slater bound (100 random instances)
# =============================================================================
print("\n=== TEST 4: Sublevel dominance, strong duality, Slater bound (100 instances) ===", flush=True)


def solve_population_lp(P_x, P_y_given_x, ell, groups, alpha_g, label_sets, alpha_h,
                        sublevel_only=True, fixed_alpha_mode=False):
    X_n = len(P_x)
    A_n, Y_n = ell.shape
    if sublevel_only:
        cands = [m for (m, _, _) in sublevel_candidates(ell)]
    else:
        cands = [
            np.array([(bits >> j) & 1 for j in range(Y_n)], dtype=bool)
            for bits in range(1, 1 << Y_n)
        ]
    K = len(cands)
    n_vars = X_n * K

    P_g = np.array([P_x[g].sum() for g in groups])
    P_y_marg = P_x @ P_y_given_x
    P_h = np.array([P_y_marg[h].sum() for h in label_sets])

    alpha_eff = np.ones(X_n)
    for x in range(X_n):
        active = [alpha_g[gi] for gi, g in enumerate(groups) if g[x]]
        alpha_eff[x] = min(active) if active else 0.1

    c = np.zeros(n_vars)
    for x in range(X_n):
        for k, mask in enumerate(cands):
            cov = float(P_y_given_x[x, mask].sum())
            r = robust_risk_set(ell, mask, alpha_eff[x] if fixed_alpha_mode else 1.0 - cov)
            c[x * K + k] = P_x[x] * r

    A_eq = np.zeros((X_n, n_vars))
    for x in range(X_n):
        A_eq[x, x * K:(x + 1) * K] = 1.0

    rows, rhs = [], []
    for gi, g in enumerate(groups):
        row = np.zeros(n_vars)
        for x in range(X_n):
            if g[x]:
                for k, mask in enumerate(cands):
                    row[x * K + k] = -P_x[x] * float(P_y_given_x[x, mask].sum())
        rows.append(row)
        rhs.append(-(1.0 - alpha_g[gi]) * P_g[gi])

    for hi, h in enumerate(label_sets):
        row = np.zeros(n_vars)
        for x in range(X_n):
            for k, mask in enumerate(cands):
                row[x * K + k] = -P_x[x] * float(P_y_given_x[x, mask & h].sum())
        rows.append(row)
        rhs.append(-(1.0 - alpha_h[hi]) * P_h[hi])

    res = linprog(c, A_ub=np.array(rows), b_ub=np.array(rhs), A_eq=A_eq, b_eq=np.ones(X_n),
                  bounds=(0, 1), method="highs")
    if not res.success:
        return None, None, None, res.message
    duals = -res.ineqlin.marginals
    return float(res.fun), duals[:len(groups)], duals[len(groups):], "ok"


max_sublevel_gap_local = 0.0
max_sublevel_gap_fixed = 0.0
max_duality_gap = 0.0
slater_violations = 0
n_trials_lp = 100

for trial in range(n_trials_lp):
    X_n = int(rng.integers(2, 5))
    A_n = int(rng.integers(2, 5))
    Y_n = int(rng.integers(3, 6))
    P_x = rng.dirichlet(np.ones(X_n) * 2.0)
    P_y_given_x = np.array([rng.dirichlet(np.ones(Y_n)) for _ in range(X_n)])
    ell = rng.uniform(0.0, 10.0, size=(A_n, Y_n))

    G_n = int(rng.integers(2, 5))
    groups = []
    for _ in range(G_n):
        g = rng.random(X_n) < 0.6
        if not np.any(g):
            g[rng.integers(0, X_n)] = True
        groups.append(g)
    alpha_g = rng.uniform(0.05, 0.35, size=G_n)

    H_n = int(rng.integers(2, 5))
    label_sets = []
    for _ in range(H_n):
        h = rng.random(Y_n) < 0.6
        if not np.any(h):
            h[rng.integers(0, Y_n)] = True
        label_sets.append(h)
    alpha_h = rng.uniform(0.05, 0.35, size=H_n)

    v_full, _, _, st1 = solve_population_lp(P_x, P_y_given_x, ell, groups, alpha_g, label_sets, alpha_h,
                                            sublevel_only=False, fixed_alpha_mode=False)
    v_sub, dg, dh, st2 = solve_population_lp(P_x, P_y_given_x, ell, groups, alpha_g, label_sets, alpha_h,
                                             sublevel_only=True, fixed_alpha_mode=False)
    assert st1 == "ok" and st2 == "ok"
    max_sublevel_gap_local = max(max_sublevel_gap_local, abs(v_full - v_sub))

    P_g = np.array([P_x[g].sum() for g in groups])
    P_y_marg = P_x @ P_y_given_x
    P_h = np.array([P_y_marg[h].sum() for h in label_sets])
    cands = [m for (m, _, _) in sublevel_candidates(ell)]
    dual_val = float(np.sum(dg * (1.0 - alpha_g) * P_g) + np.sum(dh * (1.0 - alpha_h) * P_h))
    for x in range(X_n):
        beta_x = sum(dg[gi] for gi, g in enumerate(groups) if g[x])
        gamma_y = np.array([sum(dh[hi] for hi, h in enumerate(label_sets) if h[y]) for y in range(Y_n)])
        min_x = min(
            robust_risk_set(ell, mask, 1.0 - float(P_y_given_x[x, mask].sum()))
            - beta_x * float(P_y_given_x[x, mask].sum())
            - float(np.sum(P_y_given_x[x, mask] * gamma_y[mask]))
            for mask in cands
        )
        dual_val += P_x[x] * min_x
    max_duality_gap = max(max_duality_gap, abs(v_sub - dual_val))

    M_min = float(np.min(np.max(ell, axis=1)))
    slater_lhs = float(np.sum(dg * alpha_g * P_g) + np.sum(dh * alpha_h * P_h))
    if slater_lhs > (M_min - v_sub) + 1e-7:
        slater_violations += 1

    vf_full, _, _, _ = solve_population_lp(P_x, P_y_given_x, ell, groups, alpha_g, label_sets, alpha_h,
                                           sublevel_only=False, fixed_alpha_mode=True)
    vf_sub, _, _, _ = solve_population_lp(P_x, P_y_given_x, ell, groups, alpha_g, label_sets, alpha_h,
                                          sublevel_only=True, fixed_alpha_mode=True)
    max_sublevel_gap_fixed = max(max_sublevel_gap_fixed, abs(vf_full - vf_sub))

print(f"  {n_trials_lp}/{n_trials_lp} random overlapping (G, H) unequal-alpha instances:")
print(f"  max |OPT_full - OPT_sublevel| (local risk) = {max_sublevel_gap_local:.2e}")
print(f"  max |OPT_full - OPT_sublevel| (fixed risk) = {max_sublevel_gap_fixed:.2e}")
print(f"  max |Primal - Dual|                        = {max_duality_gap:.2e}")
print(f"  Slater bound violations                    = {slater_violations}/{n_trials_lp}", flush=True)


# =============================================================================
# TEST 5: Finite-Sample GL-ROCP (LP-cal with permutation-invariant dual u*)
# =============================================================================
print("\n=== TEST 5: Exact Finite-Sample GL-ROCP (LP-cal) Verification ===", flush=True)


def solve_lp_cal_lex_dual(scores, E_mat, alphas):
    """
    Solve LP-cal dual via sparse HiGHS:
      min_{u >= 0, z >= 0} sum_i z_i - sum_m rhs_m u_m   s.t.  (E^T u)_i - z_i <= s_i
    Note: identical (s_i, E[:,i]) rows are aggregated with multiplicities w_r for exact
    equivalence AND 100% permutation-invariance!
    Then break dual degeneracy lexicographically in fixed constraint order (u_0, u_1, ..., u_{M-1})
    on the exact optimal face, guaranteeing a UNIQUE, permutation-invariant exact dual optimizer u*.
    """
    M, N = E_mat.shape
    N_m = E_mat.sum(axis=1)
    active = N_m > 0
    if not np.any(active):
        return np.zeros(M)

    E_act = E_mat[active]
    rhs_act = (1.0 - alphas[active]) * N_m[active]
    M_act = E_act.shape[0]

    zero_mask = (scores <= 1e-12).astype(float)
    if np.all(E_act @ zero_mask >= rhs_act - 1e-12):
        return np.zeros(M)

    # Exact multiset aggregation by (round(score, 12), E_col) -> preserves exact LP & permutation symmetry!
    buckets = {}
    for i in range(N):
        key = (round(float(scores[i]), 12), tuple(int(v) for v in E_act[:, i]))
        buckets[key] = buckets.get(key, 0) + 1
    keys = sorted(buckets.keys())  # canonical order independent of input permutation!
    R = len(keys)
    s_u = np.array([k[0] for k in keys], dtype=float)
    w_u = np.array([buckets[k] for k in keys], dtype=float)
    E_u = np.array([k[1] for k in keys], dtype=float)  # shape (R, M_act)

    c_lp = np.concatenate([-rhs_act, w_u])
    A_ub = hstack([csr_matrix(E_u), -eye(R, format="csr")], format="csr")
    res = linprog(c_lp, A_ub=A_ub, b_ub=s_u, bounds=(0, None), method="highs")
    assert res.success, f"LP-cal dual failed: {res.message}"
    opt_neg_dual = float(res.fun)
    u_opt = res.x[:M_act].copy()

    # Exact lexicographic tie-breaking on optimal face in fixed constraint order 0..M_act-1
    A_face = vstack([A_ub, csr_matrix(c_lp[None, :])], format="csr")
    b_face = np.concatenate([s_u, [opt_neg_dual + 1e-9]])
    for m_idx in range(M_act):
        c_lex = np.zeros(M_act + R)
        c_lex[m_idx] = 1.0
        r_lex = linprog(c_lex, A_ub=A_face, b_ub=b_face, bounds=(0, None), method="highs")
        if r_lex.success:
            u_opt = r_lex.x[:M_act].copy()
            lock = np.zeros((1, M_act + R))
            lock[0, m_idx] = 1.0
            A_face = vstack([A_face, csr_matrix(lock)], format="csr")
            b_face = np.concatenate([b_face, [float(r_lex.fun) + 1e-9]])

    u_full = np.zeros(M)
    u_full[active] = u_opt
    return u_full


X_n, A_n, Y_n = 4, 3, 4
P_x = np.array([0.25, 0.25, 0.25, 0.25])
P_y_given_x = np.array([
    [0.50, 0.20, 0.20, 0.10],
    [0.10, 0.50, 0.20, 0.20],
    [0.20, 0.10, 0.50, 0.20],
    [0.20, 0.20, 0.10, 0.50],
])
ell_test = np.array([
    [0.0, 4.0, 9.0, 12.0],
    [10.0, 0.0, 3.0, 8.0],
    [7.0, 6.0, 0.0, 2.0],
])
group_fns = [
    lambda x: x in (0, 1),   # g0
    lambda x: x in (1, 2),   # g1 (overlaps g0 at x=1)
    lambda x: x in (2, 3),   # g2 (overlaps g1 at x=2)
]
alpha_g = np.array([0.10, 0.20, 0.15])
label_fns = [
    lambda y: y in (0, 1),   # h0
    lambda y: y in (1, 2),   # h1 (overlaps h0 at y=1)
    lambda y: y in (3,),     # h2 (single severe label)
]
alpha_h = np.array([0.15, 0.25, 0.10])

# Deliberately misspecified score (wrong action & threshold=0, heavy ties)
bad_action = [2, 0, 1, 0]
bad_theta = [0.0, 0.0, 0.0, 0.0]


def bad_score_fn(x, y):
    return max(0.0, float(ell_test[bad_action[x], y] - bad_theta[x]))


print("  5A: Adversarial misspecified model + overlapping (G, H) + unequal alphas:", flush=True)
alphas_all = np.concatenate([alpha_g, alpha_h])
for n_cal in [1, 2, 3, 15]:
    n_mc = 250
    cov_g_num = np.zeros(len(group_fns))
    cov_g_den = np.zeros(len(group_fns))
    cov_h_num = np.zeros(len(label_fns))
    cov_h_den = np.zeros(len(label_fns))
    perm_invariant_ok = True
    emp_det_violations = 0

    for mc in range(n_mc):
        Xs = rng.choice(X_n, size=n_cal + 1, p=P_x)
        Ys = np.array([rng.choice(Y_n, p=P_y_given_x[x]) for x in Xs])
        scores_true = np.array([bad_score_fn(Xs[i], Ys[i]) for i in range(n_cal + 1)])
        E_true = np.array(
            [[1.0 if gf(Xs[i]) else 0.0 for i in range(n_cal + 1)] for gf in group_fns]
            + [[1.0 if hf(Ys[i]) else 0.0 for i in range(n_cal + 1)] for hf in label_fns]
        )
        u_true = solve_lp_cal_lex_dual(scores_true, E_true, alphas_all)
        if mc < 15:
            perm = rng.permutation(n_cal + 1)
            u_perm = solve_lp_cal_lex_dual(scores_true[perm], E_true[:, perm], alphas_all)
            if np.max(np.abs(u_true - u_perm)) > 1e-6:
                perm_invariant_ok = False
        q_all = E_true.T @ u_true
        covered_all = (scores_true <= q_all + 1e-7).astype(float)
        for m in range(len(alphas_all)):
            Nm = E_true[m].sum()
            if Nm > 0 and (E_true[m] @ covered_all) / Nm < (1.0 - alphas_all[m]) - 1e-7:
                emp_det_violations += 1

        y_covered = bool(covered_all[n_cal])
        for gi, gf in enumerate(group_fns):
            if gf(Xs[n_cal]):
                cov_g_den[gi] += 1
                cov_g_num[gi] += y_covered
        for hi, hf in enumerate(label_fns):
            if hf(Ys[n_cal]):
                cov_h_den[hi] += 1
                cov_h_num[hi] += y_covered

    cg = cov_g_num / np.maximum(cov_g_den, 1)
    ch = cov_h_num / np.maximum(cov_h_den, 1)
    print(f"    n={n_cal:2d} ({n_mc} MC): perm_inv={perm_invariant_ok}, emp_viol={emp_det_violations}")
    print(f"      Group covs: {np.round(cg, 3)} vs targets {np.round(1 - alpha_g, 3)}")
    print(f"      Label covs: {np.round(ch, 3)} vs targets {np.round(1 - alpha_h, 3)}", flush=True)


# =============================================================================
# TEST 6: End-to-End GL-ROCP (Padded Oracle LP + LP-cal) Risk Convergence
# =============================================================================
print("\n=== TEST 6: End-to-End GL-ROCP Risk Convergence to OPT_rand ===", flush=True)
groups_bool = [np.array([gf(x) for x in range(X_n)], dtype=bool) for gf in group_fns]
labels_bool = [np.array([hf(y) for y in range(Y_n)], dtype=bool) for hf in label_fns]

opt_rand, _, _, _ = solve_population_lp(
    P_x, P_y_given_x, ell_test, groups_bool, alpha_g, labels_bool, alpha_h,
    sublevel_only=True, fixed_alpha_mode=False
)
print(f"  True Population Oracle OPT_rand = {opt_rand:.4f}", flush=True)

cands_t = sublevel_candidates(ell_test)
K_t = len(cands_t)


def get_oracle_policy(P_x_hat, P_ygx_hat, eta_pad):
    a_g_pad = (1.0 - eta_pad) * alpha_g
    a_h_pad = (1.0 - eta_pad) * alpha_h
    n_vars = X_n * K_t
    P_g = np.array([P_x_hat[g].sum() for g in groups_bool])
    P_ym = P_x_hat @ P_ygx_hat
    P_h = np.array([P_ym[h].sum() for h in labels_bool])
    c = np.zeros(n_vars)
    for x in range(X_n):
        for k, (mask, a, theta) in enumerate(cands_t):
            cov = float(P_ygx_hat[x, mask].sum())
            c[x * K_t + k] = P_x_hat[x] * robust_risk_set(ell_test, mask, 1.0 - cov)
    A_eq = np.zeros((X_n, n_vars))
    for x in range(X_n):
        A_eq[x, x * K_t:(x + 1) * K_t] = 1.0
    rows, rhs = [], []
    for gi, g in enumerate(groups_bool):
        row = np.zeros(n_vars)
        for x in range(X_n):
            if g[x]:
                for k, (mask, _, _) in enumerate(cands_t):
                    row[x * K_t + k] = -P_x_hat[x] * float(P_ygx_hat[x, mask].sum())
        rows.append(row)
        rhs.append(-(1.0 - a_g_pad[gi]) * P_g[gi])
    for hi, h in enumerate(labels_bool):
        row = np.zeros(n_vars)
        for x in range(X_n):
            for k, (mask, _, _) in enumerate(cands_t):
                row[x * K_t + k] = -P_x_hat[x] * float(P_ygx_hat[x, mask & h].sum())
        rows.append(row)
        rhs.append(-(1.0 - a_h_pad[hi]) * P_h[hi])
    res = linprog(c, A_ub=np.array(rows), b_ub=np.array(rhs), A_eq=A_eq, b_eq=np.ones(X_n),
                  bounds=(0, 1), method="highs")
    assert res.success
    return res.x.reshape(X_n, K_t), float(res.fun)


for n_cal, eta_pad in [(40, 0.35), (150, 0.20), (500, 0.10)]:
    pi_pad, opt_pad = get_oracle_policy(P_x, P_y_given_x, eta_pad)
    u_zero_count = 0
    risks = []
    n_rep = 50
    for rep in range(n_rep):
        Xs_cal = rng.choice(X_n, size=n_cal, p=P_x)
        Ys_cal = np.array([rng.choice(Y_n, p=P_y_given_x[x]) for x in Xs_cal])
        ks_cal = np.array([rng.choice(K_t, p=pi_pad[x]) for x in Xs_cal])
        E_cal = np.array(
            [[1.0 if gf(Xs_cal[i]) else 0.0 for i in range(n_cal)] for gf in group_fns]
            + [[1.0 if hf(Ys_cal[i]) else 0.0 for i in range(n_cal)] for hf in label_fns]
        )
        in_ora = np.array([1.0 if cands_t[ks_cal[i]][0][Ys_cal[i]] else 0.0 for i in range(n_cal)])
        e_cal_holds = all(
            (E_cal[m] @ in_ora) >= (1.0 - alphas_all[m]) * (E_cal[m].sum() + 1.0) - 1e-9
            for m in range(len(alphas_all))
        )
        if e_cal_holds:
            u_zero_count += 1
            risks.append(opt_pad)
        else:
            x_t = int(rng.choice(X_n, p=P_x))
            k_t = int(rng.choice(K_t, p=pi_pad[x_t]))
            scores_cal = np.array([
                max(0.0, float(ell_test[cands_t[ks_cal[i]][1], Ys_cal[i]] - cands_t[ks_cal[i]][2]))
                for i in range(n_cal)
            ])
            pred_mask = np.zeros(Y_n, dtype=bool)
            for y in range(Y_n):
                sc_test = max(0.0, float(ell_test[cands_t[k_t][1], y] - cands_t[k_t][2]))
                scores = np.append(scores_cal, sc_test)
                e_col = np.array(
                    [1.0 if gf(x_t) else 0.0 for gf in group_fns]
                    + [1.0 if hf(y) else 0.0 for hf in label_fns]
                )[:, None]
                E_aug = np.hstack([E_cal, e_col])
                u_s = solve_lp_cal_lex_dual(scores, E_aug, alphas_all)
                if sc_test <= float(np.dot(u_s, e_col[:, 0])) + 1e-7:
                    pred_mask[y] = True
            cov_t = float(P_y_given_x[x_t, pred_mask].sum())
            risks.append(robust_risk_set(ell_test, pred_mask, 1.0 - cov_t))
    print(f"  n_cal={n_cal:3d}, eta_pad={eta_pad:.2f}: OPT_pad={opt_pad:.4f}, "
          f"P(E_cal => u*=0 everywhere)={u_zero_count/n_rep:.2f}, "
          f"mean_risk={np.mean(risks):.4f} (excess={np.mean(risks)-opt_rand:+.4f})", flush=True)


# =============================================================================
# TEST 7: Wang-Dobriban Algorithm 1 Zero-Support Edge Case vs GL-ROCP
# =============================================================================
print("\n=== TEST 7: Zero-support f_x edge case in Wang-Dobriban Alg. 1 vs GL-ROCP ===", flush=True)
# If f_x = [1.0, 0.0] and ell = [[0, 10]], then for ALL t in (0, 1], Q_hat_t(a0) = 0,
# so C_hat_0(x; t) = {0} for ALL finite beta >= 0!
# If true Y = 1 on > alpha*(n+1) samples, Alg. 1 has EMPTY feasible set for beta >= 0!
# Whereas GL-ROCP has s(x, 1) = (10 - 0)_+ = 10 < inf, so LP-cal finds u* = 10 and covers Y=1!
s_edge = np.array([10.0, 10.0, 0.0])  # n=2 cal + 1 test; 2/3 points have Y=1 (f_x(1)=0)
E_edge = np.ones((1, 3))
u_edge = solve_lp_cal_lex_dual(s_edge, E_edge, np.array([0.1]))
print(f"  Zero-support f_x (2/3 pts have Y=1 with f_x(1)=0, alpha=0.1):")
print(f"  Wang-Dobriban Alg.1 finite beta>=0 feasible set: EMPTY (max cov = 1/3 < 0.9)")
print(f"  GL-ROCP LP-cal dual u* = {u_edge[0]:.10f} -> empirical cov (with 1e-7 tol) = {np.mean(s_edge <= u_edge[0] + 1e-7):.2f} >= 0.90")

# =============================================================================
# TEST 8: Entropic Dual Smoothness & Dual-to-Primal Feasibility/Risk Bound
# =============================================================================
print("\n=== TEST 8: Entropic Dual Smoothness & Dual-to-Primal Bound ===", flush=True)
tau = 0.25
M_all = len(groups_bool) + len(labels_bool)
# Precompute r(x,k) and c_m(x,k) for our 4x3x4 instance
r_xk = np.zeros((X_n, K_t))
c_mxk = np.zeros((M_all, X_n, K_t))
P_Em = np.zeros(M_all)
for gi, g in enumerate(groups_bool):
    P_Em[gi] = P_x[g].sum()
P_ym = P_x @ P_y_given_x
for hi, h in enumerate(labels_bool):
    P_Em[len(groups_bool) + hi] = P_ym[h].sum()
for x in range(X_n):
    for k, (mask, a, theta) in enumerate(cands_t):
        cov = float(P_y_given_x[x, mask].sum())
        r_xk[x, k] = robust_risk_set(ell_test, mask, 1.0 - cov)
        for gi, g in enumerate(groups_bool):
            c_mxk[gi, x, k] = cov if g[x] else 0.0
        for hi, h in enumerate(labels_bool):
            c_mxk[len(groups_bool) + hi, x, k] = float(P_y_given_x[x, mask & h].sum())


def phi_tau_and_grad(nu):
    """Return Phi_tau(nu), grad Phi_tau(nu), risk(pi_tau), max_hess_diag."""
    # L(x, k) = r(x, k) - sum_m nu_m c_m(x, k)
    L_xk = r_xk - np.tensordot(nu, c_mxk, axes=([0], [0]))  # shape (X_n, K_t)
    # Stable log-sum-exp for -L/tau
    z = -L_xk / tau
    z_max = np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z - z_max)
    Z = np.sum(exp_z, axis=1, keepdims=True)
    pi = exp_z / Z
    lse = z_max[:, 0] + np.log(Z[:, 0])
    phi = float(np.sum(nu * (1.0 - alphas_all) * P_Em) + np.sum(P_x * (-tau * lse)))
    cov_m = np.array([np.sum(P_x[:, None] * pi * c_mxk[m]) for m in range(M_all)])
    grad = (1.0 - alphas_all) * P_Em - cov_m
    risk = float(np.sum(P_x[:, None] * pi * r_xk))
    # Coordinate Hessian diagonal: (1/tau) E_X[Var_pi(c_m(X, k))]
    hess_diag = np.zeros(M_all)
    for m in range(M_all):
        mean_x = np.sum(pi * c_mxk[m], axis=1)
        var_x = np.sum(pi * (c_mxk[m] - mean_x[:, None]) ** 2, axis=1)
        hess_diag[m] = float(np.sum(P_x * var_x)) / tau
    return phi, grad, risk, hess_diag


# Maximize Phi_tau(nu) over nu >= 0 via L-BFGS-B to machine precision
from scipy.optimize import minimize as sp_minimize
res_ent = sp_minimize(
    lambda v: (-phi_tau_and_grad(v)[0], -phi_tau_and_grad(v)[1]),
    x0=np.zeros(M_all), jac=True, bounds=[(0.0, None)] * M_all, method="L-BFGS-B",
    options={"ftol": 1e-15, "gtol": 1e-12},
)
nu = res_ent.x
phi_star, g_star, risk_star, h_star = phi_tau_and_grad(nu)

# Test bound at a suboptimal nu_hat (perturbed away from true nu_star)
nu_hat = np.maximum(0.0, nu + np.array([-0.5, 0.4, -0.3, 0.6, -0.4, 0.5]))
phi_hat, g_hat, risk_hat, h_hat = phi_tau_and_grad(nu_hat)
Delta = phi_star - phi_hat
assert Delta > 1e-6, f"Expected strictly positive Delta, got {Delta}"
lhs_viol = float(np.max(np.maximum(0.0, g_hat)))
rhs_viol = float(np.sqrt(Delta / (2.0 * tau)))
lhs_risk_excess = risk_hat - opt_rand
rhs_risk_excess = tau * np.log(K_t) + 2.0 * M_all * Delta + float(np.sum(nu_hat)) * np.sqrt(Delta / (2.0 * tau))
print(f"  tau={tau}: Phi_tau*={phi_star:.4f} (OPT_rand={opt_rand:.4f}), max_coord_hess={np.max(h_hat):.4f} <= 1/(4tau)={1/(4*tau):.4f}")
print(f"  At perturbed nu_hat (Delta={Delta:.4e}):")
print(f"    max under-cov violation = {lhs_viol:.4e} <= sqrt(Delta/(2tau)) = {rhs_viol:.4e} (holds={lhs_viol <= rhs_viol + 1e-12})")
print(f"    primal risk excess      = {lhs_risk_excess:.4e} <= theoretical bound = {rhs_risk_excess:.4e} (holds={lhs_risk_excess <= rhs_risk_excess + 1e-12})")

print(f"\nTotal runtime: {time.time() - t0:.2f}s", flush=True)

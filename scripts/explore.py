"""
Computational Exploration & Adversarial Stress-Testing for:
solveall:decision-making-with-prediction-sets-under-group-and-label-conditional-guarantees
(Decision-Optimal Prediction Sets with Group/Label-Conditional Guarantees)

Tests and probes:
1. Lemma 2.1 (Minimax robust loss L_S(a; alpha)) vs direct distribution LP across
   all nonempty subsets, degenerate |Y| in {1,2,3,5}, boundary alpha in {0, 1},
   ell_out < ell_in, all-zero/constant losses, Wang-Dobriban Lambda_0/Lambda_1,
   and empty-set S = empty edge case.
2. Sublevel-set dominance, strong LP duality, Slater bound, vertex sparsity
   (at most M randomized covariates on finite X), deterministic rounding gap
   OPT_det - OPT_rand <= M * p_max * M_min, and explicit counterexample showing
   Slater dual-norm blowup at alpha_m = 0.
3. EXACT (non-MC, full-enumeration over all |X x Y|^(n+1) realizations!) finite-sample
   coverage audit of LP-cal (Theorem 3) for n in {0, 1, 2, 3}, comparing
   lexicographic vs min-L2 dual tie-breaking, checking:
   - exact group + label conditional coverage under severe misspecification & ties,
   - boundary cases n=0, alpha_m=0, alpha_m=1,
   - non-sublevelness of C_GL-ROCP when u*(D_y) varies with y,
   - nonnegative localization kernels w_m(x) >= 0 (exact & MC),
   - explicit counterexample when w_m can be negative (signed weights break coverage).
4. Adversarial audit of Theorem 4 (Step 1 & Step 2):
   - Explicit counterexample: naive empirical dual using empirical P_hat_Y(h) with
     misspecified f_hat_x is UNBOUNDED ABOVE (+infinity); model-consistent
     P_tilde_Y(h) = mean(f_hat_x(h)) restores Slater boundedness!
   - Verification of sharper coordinate smoothness -d^2 Phi_tau / d nu_m^2 <= P(E_m)/(4 tau)
     and sharper risk/shortfall bounds across 200 random & boundary (Case B) perturbations.
   - Explicit witness for anchor-action deduplication bug (shared sublevel mask with
     different out-of-set losses).
5. End-to-end finite-sample study on CONTINUOUS X = [0, 1]^2 with Wang-Dobriban
   high-stakes medical matrix Lambda_1, overlapping (G, H), unequal (alpha_g, alpha_h),
   comparing:
   - Entropic-smoothed dual + LP-cal,
   - Averaged Dual-Subgradient Mixture Policy (1/T sum delta_{k_t}) + LP-cal
     (O(m^{-1/2} + n^{-1/2} + eps_est) rate without margin assumptions),
   - Marginal ROCP baseline (showing severe subgroup coverage violation!).
"""

import itertools
import time
import numpy as np
from scipy.optimize import linprog, minimize
from scipy.sparse import csr_matrix, eye, hstack, vstack

t_start = time.time()
rng = np.random.default_rng(20261130)


# =============================================================================
# CORE HELPERS
# =============================================================================

def robust_loss_formula(ell_row, S_mask, alpha):
    """Closed-form L_S(a; alpha) = ell_in + alpha * (ell_out - ell_in)_+ for nonempty S."""
    assert np.any(S_mask), "S must be nonempty for formula with alpha < 1"
    ell_in = float(np.max(ell_row[S_mask]))
    if np.all(S_mask):
        return ell_in
    ell_out = float(np.max(ell_row[~S_mask]))
    return ell_in + alpha * max(0.0, ell_out - ell_in)


def robust_loss_direct_lp(ell_row, S_mask, alpha):
    """Directly solve max_{Q in Delta(Y): Q(S) >= 1-alpha} E_Q[ell(a, Y)]."""
    Y_n = len(ell_row)
    c = -np.asarray(ell_row, dtype=float)
    A_ub = -np.asarray(S_mask, dtype=float)[None, :]
    b_ub = np.array([-(1.0 - alpha)], dtype=float)
    A_eq = np.ones((1, Y_n), dtype=float)
    b_eq = np.array([1.0], dtype=float)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
    if not res.success:
        return None, res.message
    return float(-res.fun), "ok"


def robust_risk_set(ell, S_mask, alpha):
    """R(S, alpha) = min_a L_S(a; alpha)."""
    return min(robust_loss_formula(ell[a], S_mask, alpha) for a in range(ell.shape[0]))


def sublevel_candidates_all_pairs(ell):
    """
    Return all distinct (mask, a, theta) sublevel pairs, AND unique masks indexed by
    best-action-per-mask if desired. Here we return unique masks with ALL (a, theta)
    pairs realizing them, plus flat list of unique masks.
    """
    A_n, Y_n = ell.shape
    by_mask = {}
    for a in range(A_n):
        for theta in np.unique(ell[a]):
            mask = ell[a] <= theta + 1e-12
            key = tuple(mask.tolist())
            by_mask.setdefault(key, []).append((a, float(theta)))
    masks = [np.array(k, dtype=bool) for k in by_mask.keys()]
    pairs = list(by_mask.values())
    return masks, pairs


def solve_population_lp(P_x, P_y_given_x, ell, groups, alpha_g, label_sets, alpha_h,
                        sublevel_only=True, fixed_alpha_mode=False):
    X_n = len(P_x)
    A_n, Y_n = ell.shape
    if sublevel_only:
        cands, _ = sublevel_candidates_all_pairs(ell)
    else:
        cands = [
            np.array([(bits >> j) & 1 for j in range(Y_n)], dtype=bool)
            for bits in range(1, 1 << Y_n)
        ]
    K = len(cands)
    n_vars = X_n * K

    P_g = np.array([P_x[g].sum() for g in groups], dtype=float)
    P_y_marg = P_x @ P_y_given_x
    P_h = np.array([P_y_marg[h].sum() for h in label_sets], dtype=float)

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

    res = linprog(
        c,
        A_ub=np.array(rows) if rows else None,
        b_ub=np.array(rhs) if rhs else None,
        A_eq=A_eq,
        b_eq=np.ones(X_n),
        bounds=(0.0, 1.0),
        method="highs",
    )
    if not res.success:
        return None, None, None, None, cands, res.message
    duals = -res.ineqlin.marginals if rows else np.array([])
    pi = res.x.reshape(X_n, K)
    return float(res.fun), pi, duals[:len(groups)], duals[len(groups):], cands, "ok"


def solve_lp_cal_dual(scores, W_mat, alphas, tie_break="lex"):
    """
    Permutation-invariant exact dual solver for weighted LP-cal:
      Primal: min_{eta in [0,1]^N} sum_i s_i eta_i  s.t.  W eta >= (1 - alpha) * (W 1)
      Dual:   max_{u >= 0} sum_m rhs_m u_m - sum_i ((W^T u)_i - s_i)_+
    Works for ANY nonnegative weight matrix W_mat of shape (M, N) (groups, labels, kernels).
    tie_break in {"lex", "min_l2"} selects the unique canonical dual optimizer on U*.
    """
    M, N = W_mat.shape
    W_tot = W_mat.sum(axis=1)
    # Active constraints: total weight > 0 and alpha < 1 (alpha == 1 is vacuous: rhs = 0)
    active = (W_tot > 1e-15) & (alphas < 1.0 - 1e-15)
    if not np.any(active):
        return np.zeros(M)

    W_act = W_mat[active]
    rhs_act = (1.0 - alphas[active]) * W_tot[active]
    M_act = W_act.shape[0]

    # Fast exact check: if eta_i = 1{s_i == 0} is primal feasible, u* = 0 uniquely!
    zero_mask = (scores <= 1e-12).astype(float)
    if np.all(W_act @ zero_mask >= rhs_act - 1e-12):
        return np.zeros(M)

    # Canonical multiset aggregation -> exact LP equivalence & 100% permutation invariance
    buckets = {}
    for i in range(N):
        key = (round(float(scores[i]), 12), tuple(round(float(v), 12) for v in W_act[:, i]))
        buckets[key] = buckets.get(key, 0) + 1
    keys = sorted(buckets.keys())
    R = len(keys)
    s_u = np.array([k[0] for k in keys], dtype=float)
    w_u = np.array([buckets[k] for k in keys], dtype=float)
    W_u = np.array([k[1] for k in keys], dtype=float)  # (R, M_act)

    c_lp = np.concatenate([-rhs_act, w_u])
    A_ub = hstack([csr_matrix(W_u), -eye(R, format="csr")], format="csr")
    res = linprog(c_lp, A_ub=A_ub, b_ub=s_u, bounds=(0.0, None), method="highs")
    assert res.success, f"LP-cal dual failed: {res.message}"
    opt_neg_dual = float(res.fun)
    u_opt = res.x[:M_act].copy()

    if tie_break == "lex":
        A_face = vstack([A_ub, csr_matrix(c_lp[None, :])], format="csr")
        b_face = np.concatenate([s_u, [opt_neg_dual + 1e-9]])
        for m_idx in range(M_act):
            c_lex = np.zeros(M_act + R)
            c_lex[m_idx] = 1.0
            r_lex = linprog(c_lex, A_ub=A_face, b_ub=b_face, bounds=(0.0, None), method="highs")
            if r_lex.success:
                u_opt = r_lex.x[:M_act].copy()
                lock = np.zeros((1, M_act + R))
                lock[0, m_idx] = 1.0
                A_face = vstack([A_face, csr_matrix(lock)], format="csr")
                b_face = np.concatenate([b_face, [float(r_lex.fun) + 1e-9]])
    elif tie_break == "min_l2":
        # Minimize 0.5 * ||u||_2^2 + eps_z * sum z_r over exact optimal face via SLSQP
        # Parameterize purely in u >= 0 since z_r = max(0, (W_u @ u)_r - s_u[r]):
        # psi(u) = rhs_act @ u - w_u @ max(0, W_u @ u - s_u) >= -opt_neg_dual - 1e-9
        def obj(u):
            return 0.5 * float(np.dot(u, u))

        def grad_obj(u):
            return u

        def face_constr(u):
            z = np.maximum(0.0, W_u @ u - s_u)
            return float(np.dot(rhs_act, u) - np.dot(w_u, z)) - (-opt_neg_dual - 1e-8)

        r_qp = minimize(
            obj, u_opt, jac=grad_obj, method="SLSQP",
            bounds=[(0.0, None)] * M_act,
            constraints=[{"type": "ineq", "fun": face_constr}],
            options={"ftol": 1e-12, "maxiter": 500},
        )
        if r_qp.success and face_constr(r_qp.x) >= -1e-6:
            u_opt = np.maximum(0.0, r_qp.x)
    else:
        raise ValueError(f"Unknown tie_break: {tie_break}")

    u_full = np.zeros(M)
    u_full[active] = u_opt
    return u_full


# =============================================================================
# TEST 1: Exhaustive Verification of Lemma 2.1 & Degenerate Edge Cases
# =============================================================================
print("=== TEST 1: Lemma 2.1 Minimax Loss Identity & Degenerate Edge Cases ===", flush=True)

# Wang & Dobriban medical diagnosis loss matrices (transposed to A x Y)
Lambda_0 = np.array([
    [0, 8, 8, 6],
    [10, 0, 7, 3],
    [10, 7, 0, 2],
    [9, 6, 6, 0],
], dtype=float).T
Lambda_1 = np.array([
    [0, 8, 8, 6],
    [100, 0, 70, 3],
    [100, 70, 0, 2],
    [90, 60, 60, 0],
], dtype=float).T

loss_cases = [
    ("Y=1 zero", np.array([[0.0]])),
    ("Y=1 nonzero", np.array([[7.5]])),
    ("Y=2 zero", np.array([[0.0, 0.0]])),
    ("Y=2 const", np.array([[3.3, 3.3]])),
    ("Y=2 ell_out<ell_in", np.array([[10.0, 0.0], [10.0, 2.0]])),
    ("Y=3 ties+extreme", np.array([[0.0, 0.0, 1e6], [5.0, 5.0, 5.0], [100.0, 1.0, 0.0]])),
    ("Y=4 Lambda_0", Lambda_0),
    ("Y=4 Lambda_1", Lambda_1),
    ("Y=5 random", rng.uniform(0.0, 50.0, size=(3, 5))),
]

alpha_grid = [0.0, 1e-6, 0.1, 0.5, 1.0 - 1e-6, 1.0]
max_lemma21_err = 0.0
total_checks_t1 = 0

for name, ell_mat in loss_cases:
    A_n, Y_n = ell_mat.shape
    for bits in range(1, 1 << Y_n):
        S_mask = np.array([(bits >> j) & 1 for j in range(Y_n)], dtype=bool)
        for a in range(A_n):
            for alpha in alpha_grid:
                f_val = robust_loss_formula(ell_mat[a], S_mask, alpha)
                lp_val, st = robust_loss_direct_lp(ell_mat[a], S_mask, alpha)
                assert st == "ok", f"Direct LP failed on {name}, S={S_mask}, alpha={alpha}"
                max_lemma21_err = max(max_lemma21_err, abs(f_val - lp_val))
                total_checks_t1 += 1

# Empty set edge case S = empty
empty_infeas_lt1 = True
for alpha in [0.0, 0.1, 0.5, 0.999999]:
    lp_val, _ = robust_loss_direct_lp(np.array([1.0, 10.0]), np.array([False, False]), alpha)
    if lp_val is not None:
        empty_infeas_lt1 = False
lp_empty_a1, st_empty_a1 = robust_loss_direct_lp(np.array([1.0, 10.0]), np.array([False, False]), 1.0)
assert st_empty_a1 == "ok" and abs(lp_empty_a1 - 10.0) < 1e-12

print(f"  Verified {total_checks_t1} (loss, nonempty S, a, alpha) tuples: max |Formula - DirectLP| = {max_lemma21_err:.2e}")
print(f"  Empty set S=empty: infeasible for all alpha<1 ({empty_infeas_lt1}); at alpha=1 equals M(a)={lp_empty_a1:.1f}", flush=True)


# =============================================================================
# TEST 2: Vertex Sparsity, Deterministic Rounding Bound & alpha_m = 0 Blowup
# =============================================================================
print("\n=== TEST 2: Vertex Sparsity, Deterministic Rounding Bound & Boundary alpha=0 ===", flush=True)

n_inst_t2 = 200
max_sub_gap = 0.0
max_dual_gap = 0.0
vertex_sparsity_viols = 0
rounding_bound_viols = 0
max_rounding_ratio = 0.0
slater_viols = 0

for trial in range(n_inst_t2):
    X_n = int(rng.integers(1, 7))
    A_n = int(rng.integers(1, 5))
    Y_n = int(rng.integers(1, 6))
    P_x = rng.dirichlet(np.ones(X_n) * 1.5)
    P_y_given_x = np.array([rng.dirichlet(np.ones(Y_n)) for _ in range(X_n)])
    ell = rng.uniform(0.0, 10.0, size=(A_n, Y_n))

    G_n = int(rng.integers(1, 5))
    groups = []
    for _ in range(G_n):
        g = rng.random(X_n) < 0.6
        if trial % 20 == 0 and len(groups) == 0:
            g[:] = False  # deliberately test null group P_X(g) = 0!
        elif not np.any(g):
            g[rng.integers(0, X_n)] = True
        groups.append(g)
    alpha_g = rng.uniform(0.05, 0.4, size=G_n)
    if trial % 25 == 0:
        alpha_g[0] = 1.0  # vacuous boundary constraint

    H_n = int(rng.integers(1, 5))
    label_sets = []
    for _ in range(H_n):
        h = rng.random(Y_n) < 0.6
        if not np.any(h):
            h[rng.integers(0, Y_n)] = True
        label_sets.append(h)
    alpha_h = rng.uniform(0.05, 0.4, size=H_n)

    v_full, _, _, _, _, st1 = solve_population_lp(
        P_x, P_y_given_x, ell, groups, alpha_g, label_sets, alpha_h, sublevel_only=False
    )
    v_sub, pi_opt, dg, dh, cands, st2 = solve_population_lp(
        P_x, P_y_given_x, ell, groups, alpha_g, label_sets, alpha_h, sublevel_only=True
    )
    assert st1 == "ok" and st2 == "ok"
    max_sub_gap = max(max_sub_gap, abs(v_full - v_sub))

    # Vertex sparsity: sum_x (|supp(pi_x)| - 1) <= M = G_n + H_n
    M_tot = G_n + H_n
    extra_supp = sum(max(0, int(np.sum(pi_opt[x] > 1e-8)) - 1) for x in range(X_n))
    rand_x_idx = [x for x in range(X_n) if np.sum(pi_opt[x] > 1e-8) >= 2]
    if extra_supp > M_tot:
        vertex_sparsity_viols += 1

    # Deterministic rounding: replace every randomized x with full set Y
    M_min = float(np.min(np.max(ell, axis=1)))
    det_risk = 0.0
    det_cov_g = np.zeros(G_n)
    det_cov_h = np.zeros(H_n)
    full_mask = np.ones(Y_n, dtype=bool)
    for x in range(X_n):
        if x in rand_x_idx:
            mask = full_mask
        else:
            k_best = int(np.argmax(pi_opt[x]))
            mask = cands[k_best]
        cov_x = float(P_y_given_x[x, mask].sum())
        det_risk += P_x[x] * robust_risk_set(ell, mask, 1.0 - cov_x)
        for gi, g in enumerate(groups):
            if g[x]:
                det_cov_g[gi] += P_x[x] * cov_x
        for hi, h in enumerate(label_sets):
            det_cov_h[hi] += P_x[x] * float(P_y_given_x[x, mask & h].sum())

    P_g = np.array([P_x[g].sum() for g in groups])
    P_y_marg = P_x @ P_y_given_x
    P_h = np.array([P_y_marg[h].sum() for h in label_sets])
    assert np.all(det_cov_g >= (1.0 - alpha_g) * P_g - 1e-8)
    assert np.all(det_cov_h >= (1.0 - alpha_h) * P_h - 1e-8)

    p_max = float(np.max(P_x))
    bound = M_tot * p_max * M_min
    gap_det = det_risk - v_sub
    if gap_det > bound + 1e-8:
        rounding_bound_viols += 1
    if bound > 1e-12:
        max_rounding_ratio = max(max_rounding_ratio, gap_det / bound)

    # Dual & Slater check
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
    max_dual_gap = max(max_dual_gap, abs(v_sub - dual_val))
    slater_lhs = float(np.sum(dg * alpha_g * P_g) + np.sum(dh * alpha_h * P_h))
    if slater_lhs > (M_min - v_sub) + 1e-7:
        slater_viols += 1

print(f"  {n_inst_t2}/{n_inst_t2} instances (incl. |X|,|A|,|Y|=1, null groups, alpha=1):")
print(f"    max |OPT_full - OPT_sublevel| = {max_sub_gap:.2e}")
print(f"    max |Primal - Dual|           = {max_dual_gap:.2e}")
print(f"    Slater bound violations       = {slater_viols}/{n_inst_t2}")
print(f"    Vertex sparsity violations    = {vertex_sparsity_viols}/{n_inst_t2} (extra_supp <= M)")
print(f"    Det-rounding bound violations = {rounding_bound_viols}/{n_inst_t2} (max gap/(M*p_max*M_min)={max_rounding_ratio:.3f})")

# Explicit witness for alpha_m = 0 Slater dual-norm blowup
print("  Boundary alpha_m = 0 dual-norm blowup witness (|X|=1, |A|=1, |Y|=2, ell=[[0,10]], p=[1-eps, eps]):")
for eps in [0.1, 0.01, 0.001]:
    # Minimum dual optimum nu* solving max_{nu >= 0} min(10*eps + eps*nu, 10) = 10 is nu* = 10*(1-eps)/eps
    _, _, dg0, _, _, _ = solve_population_lp(
        np.array([1.0]), np.array([[1.0 - eps, eps]]), np.array([[0.0, 10.0]]),
        [np.array([True])], np.array([0.0]), [], np.array([]), sublevel_only=True
    )
    print(f"    eps={eps:5.3f}: theoretical min nu* = {10.0*(1.0-eps)/eps:8.2f}, HiGHS dual = {dg0[0]:8.2f}")


# =============================================================================
# TEST 3: EXACT (Full Enumeration, Zero MC Noise!) Verification of LP-cal (Theorem 3)
#         + Non-Sublevel Witness + Localized Kernels + Signed-Weight Counterexample
# =============================================================================
print("\n=== TEST 3: EXACT Distribution-Free LP-cal Verification (Full Enumeration) ===", flush=True)

# 3A: Exact enumeration on |X|=2, |Y|=2 (4 joint atoms) for n = 0, 1, 2, 3
# Overlapping covariate groups g0={0}, g1={0,1} and label sets h0={0}, h1={1} with UNEQUAL alphas!
X3, Y3 = 2, 2
# Skewed joint distribution P(x, y)
P_joint_3 = np.array([
    [0.35, 0.10],  # x=0: y=0 (0.35), y=1 (0.10)
    [0.15, 0.40],  # x=1: y=0 (0.15), y=1 (0.40)
])
atoms_3 = [(x, y) for x in range(X3) for y in range(Y3)]  # 4 atoms
probs_3 = np.array([P_joint_3[x, y] for (x, y) in atoms_3])

# Deliberately terrible misspecified scores with ties!
scores_atom_3 = np.array([0.0, 5.0, 5.0, 10.0])  # heavy tie at 5.0!
# Events: g0=(x==0), g1=(x in {0,1}), h0=(y==0), h1=(y==1)
E_atom_3 = np.array([
    [1.0 if x == 0 else 0.0 for (x, y) in atoms_3],  # g0
    [1.0 for (x, y) in atoms_3],                     # g1 (marginal, overlaps g0)
    [1.0 if y == 0 else 0.0 for (x, y) in atoms_3],  # h0
    [1.0 if y == 1 else 0.0 for (x, y) in atoms_3],  # h1
])
alphas_3 = np.array([0.15, 0.25, 0.10, 0.20])
targets_3 = 1.0 - alphas_3

for tie_mode in ["lex", "min_l2"]:
    print(f"  3A ({tie_mode} tie-breaking): EXACT probabilities over all 4^(n+1) datasets:", flush=True)
    for n_cal in [0, 1, 2, 3]:
        N = n_cal + 1
        # Enumerate sorted multisets (combinations_with_replacement) for speed & exactness!
        # Since LP-cal is permutation invariant, we can ALSO verify permutation invariance on samples,
        # AND compute exact probability via multinomial weights!
        cov_num = np.zeros(len(alphas_3))
        cov_den = np.zeros(len(alphas_3))
        det_emp_viols = 0
        total_prob = 0.0

        # Full Cartesian product over all 4^(n+1) ordered tuples (<= 256 tuples for n=3!)
        for tup in itertools.product(range(len(atoms_3)), repeat=N):
            p_tup = float(np.prod(probs_3[list(tup)]))
            total_prob += p_tup
            sc = scores_atom_3[list(tup)]
            Em = E_atom_3[:, list(tup)]
            u_star = solve_lp_cal_dual(sc, Em, alphas_3, tie_break=tie_mode)
            q_all = Em.T @ u_star
            inc = (sc <= q_all + 1e-7).astype(float)
            for m in range(len(alphas_3)):
                Nm = Em[m].sum()
                if Nm > 0 and (Em[m] @ inc) / Nm < targets_3[m] - 1e-7:
                    det_emp_viols += 1
            last_cov = inc[-1]
            for m in range(len(alphas_3)):
                if Em[m, -1] > 0.5:
                    cov_den[m] += p_tup
                    cov_num[m] += p_tup * last_cov

        assert abs(total_prob - 1.0) < 1e-12
        exact_covs = cov_num / cov_den
        min_margin = float(np.min(exact_covs - targets_3))
        assert det_emp_viols == 0 and min_margin >= -1e-9, f"VIOLATION! {exact_covs} vs {targets_3}"
        print(f"    n={n_cal} ({len(atoms_3)**N:3d} exact tuples): det_viols={det_emp_viols}, "
              f"exact_cov={np.round(exact_covs, 4)} >= {np.round(targets_3, 4)} (min_margin={min_margin:+.4f})")

# 3B: Exact boundary test at alpha_m = 0 (100% coverage) and alpha_m = 1 (0% coverage) for n=2
alphas_bd = np.array([0.0, 1.0, 0.0, 0.2])
cov_num_bd = np.zeros(4)
cov_den_bd = np.zeros(4)
for tup in itertools.product(range(len(atoms_3)), repeat=3):
    p_tup = float(np.prod(probs_3[list(tup)]))
    sc = scores_atom_3[list(tup)]
    Em = E_atom_3[:, list(tup)]
    u_star = solve_lp_cal_dual(sc, Em, alphas_bd, tie_break="lex")
    last_cov = float(sc[-1] <= float(Em[:, -1] @ u_star) + 1e-7)
    for m in range(4):
        if Em[m, -1] > 0.5:
            cov_den_bd[m] += p_tup
            cov_num_bd[m] += p_tup * last_cov
exact_bd = cov_num_bd / cov_den_bd
print(f"  3B Boundary alphas={alphas_bd.tolist()} (n=2 exact): exact_cov={np.round(exact_bd, 4)} >= {np.round(1 - alphas_bd, 4)}")
assert np.all(exact_bd >= (1.0 - alphas_bd) - 1e-9)

# 3C: Check whether C_GL-ROCP(x) can be NON-SUBLEVEL in y due to D_y dependence or label constraints
print("  3C Checking non-sublevelness of C_GL-ROCP(x) when u*(D_y) varies with y:", flush=True)
# Test 1: With label constraint h1={2} requiring high coverage while h0={1} has low coverage:
# Scores at x_test: s(y=0)=0, s(y=1)=4, s(y=2)=9 (increasing in loss!),
# Cal points: 3 points in h0={1} with s=0, 3 points in h1={2} with s=9.
# Then for y=1 (in h0), u_h0* = 0 < 4 (excluded!), while for y=2 (in h1), u_h1* = 9 >= 9 (included!)
# Result: C_GL-ROCP(x_test) = {0, 2}, skipping y=1 even though ell(a, 1)=4 < 9=ell(a, 2)!
s_cal_ns = np.array([0.0, 0.0, 0.0, 9.0, 9.0, 9.0])
E_cal_ns = np.array([
    [1, 1, 1, 0, 0, 0],  # h0 = {1}
    [0, 0, 0, 1, 1, 1],  # h1 = {2}
], dtype=float)
alphas_ns = np.array([0.25, 0.10])
included_ns = []
for y, sc_y, e_y in [(0, 0.0, [0.0, 0.0]), (1, 4.0, [1.0, 0.0]), (2, 9.0, [0.0, 1.0])]:
    u_y = solve_lp_cal_dual(np.append(s_cal_ns, sc_y), np.hstack([E_cal_ns, np.array(e_y)[:, None]]), alphas_ns)
    if sc_y <= float(np.dot(u_y, e_y)) + 1e-7:
        included_ns.append(y)
print(f"    Label-conditional witness (losses [0, 4, 9]): C_GL-ROCP = {included_ns} (NON-SUBLEVEL: includes 2, excludes 1!)")
# Test 2: Group-ONLY (no label constraints!) — can C_GL-ROCP(x) be non-sublevel even with ONLY group constraints?!
# Wait: for fixed x_test, E_col(x_test, y) is INDEPENDENT of y!
# Let's test if s(y1) < s(y2) can EVER have y2 in C and y1 not in C under group-only constraints!
non_monotone_group_only = 0
for _ in range(500):
    n_c = int(rng.integers(2, 12))
    M_g = int(rng.integers(2, 5))
    s_c = rng.uniform(0.0, 10.0, size=n_c)
    E_c = (rng.random((M_g, n_c)) < 0.6).astype(float)
    e_t = (rng.random(M_g) < 0.6).astype(float)
    a_g = rng.uniform(0.05, 0.45, size=M_g)
    # Check 6 sorted test scores
    test_s = np.sort(rng.uniform(0.0, 10.0, size=6))
    inc_flags = []
    for st_val in test_s:
        u_t = solve_lp_cal_dual(np.append(s_c, st_val), np.hstack([E_c, e_t[:, None]]), a_g, tie_break="lex")
        inc_flags.append(st_val <= float(np.dot(u_t, e_t)) + 1e-7)
    # Monotone decreasing in test_s means once False, never True again
    seen_false = False
    for fl in inc_flags:
        if not fl:
            seen_false = True
        elif seen_false:
            non_monotone_group_only += 1
            break
print(f"    Group-only monotonicity check (500 random multi-group trials): non-monotone witnesses = {non_monotone_group_only}/500")

# 3D: Nonnegative Localization Kernels w_m(x) >= 0 (EXACT enumeration for n=2 + MC for n=30)
print("  3D Localized Coverage with Nonnegative Gaussian Kernels w_m(x) >= 0:", flush=True)
x_grid_loc = np.array([0.0, 0.5, 1.0])
centers_loc = np.array([0.0, 0.5, 1.0])
bw = 0.35
W_loc_atoms = []
sc_loc_atoms = []
p_loc_atoms = []
for xi, xv in enumerate(x_grid_loc):
    for yv, py in [(0, 0.6 if xi != 2 else 0.2), (1, 0.4 if xi != 2 else 0.8)]:
        p_loc_atoms.append((1.0 / 3.0) * py)
        sc_loc_atoms.append(float(abs(xv - yv) * 5.0))
        W_loc_atoms.append([float(np.exp(-0.5 * ((xv - c) / bw) ** 2)) for c in centers_loc])
p_loc_atoms = np.array(p_loc_atoms)
sc_loc_atoms = np.array(sc_loc_atoms)
W_loc_atoms = np.array(W_loc_atoms).T  # shape (3, 6)
alphas_loc = np.array([0.10, 0.15, 0.20])

w_num_loc = np.zeros(3)
w_den_loc = np.zeros(3)
for tup in itertools.product(range(6), repeat=3):  # n=2 -> 216 exact tuples
    p_tup = float(np.prod(p_loc_atoms[list(tup)]))
    sc = sc_loc_atoms[list(tup)]
    Wm = W_loc_atoms[:, list(tup)]
    u_star = solve_lp_cal_dual(sc, Wm, alphas_loc, tie_break="lex")
    inc_last = float(sc[-1] <= float(Wm[:, -1] @ u_star) + 1e-7)
    w_den_loc += p_tup * Wm[:, -1]
    w_num_loc += p_tup * Wm[:, -1] * inc_last
exact_loc_cov = w_num_loc / w_den_loc
print(f"    n=2 EXACT localized weighted cov (216 tuples): {np.round(exact_loc_cov, 4)} >= {np.round(1 - alphas_loc, 4)}")
assert np.all(exact_loc_cov >= (1.0 - alphas_loc) - 1e-9)

# 3E: Counterexample showing SIGNED weights w_m(x) < 0 BREAK LP-cal coverage!
print("  3E Counterexample when signed weights w_m(x) < 0 are allowed in LP-cal:", flush=True)
# 2 atoms: z0 has w=+1, s=0; z1 has w=-0.5, s=10. Alpha = 0.2 -> target 0.8.
# At N=2 with tuple (z0, z1): W_tot = 1 - 0.5 = 0.5, rhs = 0.8 * 0.5 = 0.4.
# Primal min 0*eta_0 + 10*eta_1 s.t. 1*eta_0 - 0.5*eta_1 >= 0.4 has opt eta=(0.4, 0), obj=0!
# Dual opt u* = 0!
# Then I = 1{s <= u* w} = (1{0 <= 0}, 1{10 <= 0}) = (1, 0) -> sum w_i I_i = 1.0 >= 0.4 (ok here).
# Now swap scores: z0 has w=+1, s=10; z1 has w=-0.5, s=0!
# Primal min 10*eta_0 + 0*eta_1 s.t. eta_0 - 0.5*eta_1 >= 0.4 has opt eta=(0.4, 0), obj=4!
# Wait: at eta=(0.4, 0), u*=10! Then q = u* w = (+10, -5)!
# For z1: s_1 = 0 > -5 = q_1 -> I_1 = 0! Wait: what if z1 has s_1 = 0 and w_1 = -2, z0 has s_0 = 1, w_0 = 3?
# Let's test directly! Suppose z0: (w=+3, s=1), z1: (w=-2, s=0), alpha=0.5 -> W_tot = 1, rhs = 0.5.
# Wait: if eta_1 = 0 (since s_1=0, negative weight hurts!), optimal eta_0 = 0.5/3, eta_1 = 0.
# Dual constraint for i=1: s_1 - w_1 u + z_1 >= 0 => 0 - (-2)u + z_1 = 2u + z_1 >= 0, strict for u>0 => eta_1=0.
# What if instead s_1 = 0, w_1 = -2, and we include z1 because s_1 <= 0 at u=0?!
# At z0: (w=+3, s=0), z1: (w=-2, s=0) -> BOTH have s=0, u*=0, I=(1, 1) -> sum w_i I_i = 1 >= 0.5.
# Now try: z0: (w=+2, s=1), z1: (w=-1, s=-5) -- wait s >= 0!
# Try s_0 = 1, w_0 = +2; s_1 = 0, w_1 = -1; alpha = 0.1 -> W_tot = 1, rhs = 0.9.
# Primal: min 1*eta_0 + 0*eta_1 s.t. 2*eta_0 - 1*eta_1 >= 0.9 -> opt eta_0 = 0.45, eta_1 = 0!
# Dual: u* = 0.5 (since 2*u = 1 = s_0). Then q_0 = 1, q_1 = -0.5.
# Wait: s_1 = 0 > -0.5 = q_1 -> I_1 = 0! That STILL satisfies sum w_i I_i = 2 >= 0.9!
# Why? Because when w_i < 0 and u >= 0, (w_i u) <= 0 <= s_i!
# WAIT A SECOND! What if s_1 = 0 AND u* = 0?!
# Take z0: (w=+1, s=0), z1: (w=-1, s=0), z2: (w=+1, s=10), alpha=0.1!
# W_tot = 1, rhs = 0.9.
# Primal: min 10*eta_2 s.t. eta_0 - eta_1 + eta_2 >= 0.9 -> opt eta = (1, 0, 0), obj = 0!!
# Dual opt: u* = 0!!
# Now check I_i = 1{s_i <= u* w_i} = 1{s_i <= 0}!!
# I = (1, 1, 0)!! Because s_1 = 0 <= 0!!
# Compute sum w_i I_i = (+1)*1 + (-1)*1 + (+1)*0 = 0 < 0.9 = rhs!!
# BOOM!! COUNTEREXAMPLE FOUND BY ALGEBRA! LET'S VERIFY IT NUMERICALLY!
s_signed = np.array([0.0, 0.0, 10.0])
W_signed = np.array([[1.0, -1.0, 1.0]])
alpha_signed = np.array([0.1])
# Primal opt is eta=(1,0,0), obj=0, dual opt is u*=0:
rhs_signed = (1.0 - alpha_signed[0]) * W_signed.sum()
u_signed = 0.0
I_signed = (s_signed <= u_signed * W_signed[0]).astype(float)
lhs_signed = float(W_signed[0] @ I_signed)
print(f"    Signed-weight counterexample: s={s_signed.tolist()}, w={W_signed[0].tolist()}, alpha=0.1:")
print(f"    Primal opt eta=(1,0,0) (obj=0), unique dual opt u*=0 -> I={I_signed.tolist()}")
print(f"    Realized sum(w_i * I_i) = {lhs_signed:.2f} < (1-alpha)*sum(w_i) = {rhs_signed:.2f} -> VIOLATION!")
assert lhs_signed < rhs_signed - 0.5


# =============================================================================
# TEST 4: Adversarial Audit of Theorem 4 (Empirical Dual Bug, Sharper Smoothness,
#         Anchor-Action Deduplication Bug)
# =============================================================================
print("\n=== TEST 4: Adversarial Audit of Theorem 4 ===", flush=True)

# 4A: Counterexample showing naive empirical dual (empirical P_hat_Y(h) + misspecified f_hat_x)
#     is UNBOUNDED ABOVE (+infinity), whereas model-consistent P_tilde_Y(h) is bounded!
print("  4A Misspecified empirical dual unboundedness witness:", flush=True)
ell_4a = np.array([[0.0, 10.0], [10.0, 0.0]])
cands_4a, _ = sublevel_candidates_all_pairs(ell_4a)  # {0}, {1}, {0,1}
# True data has Y=1 on 60% of training points (P_hat_Y(h={1}) = 0.6), target alpha_h = 0.2 -> rhs = 0.48
# Misspecified model f_hat_x predicts f_hat(Y=1 | x) = 0.2 for all x!
f_hat_4a = np.array([0.8, 0.2])
tau_4a = 0.5
P_hat_h = 0.6
P_tilde_h = float(f_hat_4a[1])  # 0.2 (model-consistent)
alpha_h_4a = 0.2
r_4a = np.array([robust_risk_set(ell_4a, m, 1.0 - float(f_hat_4a[m].sum())) for m in cands_4a])
c_4a = np.array([float(f_hat_4a[1]) if m[1] else 0.0 for m in cands_4a])


def eval_dual_4a(nu, P_h_used):
    L = r_4a - nu * c_4a
    z = -L / tau_4a
    zm = np.max(z)
    lse = zm + np.log(np.sum(np.exp(z - zm)))
    return float(nu * (1.0 - alpha_h_4a) * P_h_used - tau_4a * lse)


vals_naive = [eval_dual_4a(nu, P_hat_h) for nu in [0.0, 10.0, 100.0, 1000.0]]
vals_fixed = [eval_dual_4a(nu, P_tilde_h) for nu in [0.0, 10.0, 100.0, 1000.0]]
print(f"    Naive empirical P_hat_Y(h)=0.6 vs f_hat(h)=0.2: Phi_tau(nu) at nu=[0,10,100,1000] = {[round(v, 2) for v in vals_naive]} -> +INF!")
print(f"    Model-consistent P_tilde_Y(h)=0.2:              Phi_tau(nu) at nu=[0,10,100,1000] = {[round(v, 2) for v in vals_fixed]} -> BOUNDED!")
assert vals_naive[-1] > 200.0 and vals_fixed[-1] < -20.0

# 4B: Sharper coordinate smoothness -d^2 Phi_tau / d nu_m^2 <= P(E_m)/(4*tau) + sharper risk/shortfall bounds
#     across 200 random + boundary Case B perturbations!
print("  4B Sharper coordinate smoothness & dual-to-primal bounds (200 perturbations incl. Case B):", flush=True)
X_4b, A_4b, Y_4b = 5, 4, 4
P_x_4b = np.array([0.05, 0.15, 0.25, 0.25, 0.30])  # includes rare x=0 (5% mass!)
P_ygx_4b = np.array([rng.dirichlet(np.ones(Y_4b)) for _ in range(X_4b)])
ell_4b = Lambda_1.copy()
groups_4b = [
    np.array([True, False, False, False, False]),   # rare group (5% mass!)
    np.array([True, True, True, False, False]),     # 45%
    np.array([False, False, True, True, True]),     # 80%
]
labels_4b = [
    np.array([True, False, False, False]),
    np.array([False, True, True, False]),
    np.array([False, False, False, True]),
]
alphas_4b = np.array([0.10, 0.15, 0.20, 0.12, 0.18, 0.08])
M_4b = len(alphas_4b)
cands_4b, _ = sublevel_candidates_all_pairs(ell_4b)
K_4b = len(cands_4b)
opt_4b, _, _, _, _, _ = solve_population_lp(
    P_x_4b, P_ygx_4b, ell_4b, groups_4b, alphas_4b[:3], labels_4b, alphas_4b[3:], sublevel_only=True
)
P_Em_4b = np.array(
    [P_x_4b[g].sum() for g in groups_4b]
    + [(P_x_4b @ P_ygx_4b)[h].sum() for h in labels_4b]
)
r_xk_4b = np.zeros((X_4b, K_4b))
c_mxk_4b = np.zeros((M_4b, X_4b, K_4b))
for x in range(X_4b):
    for k, mask in enumerate(cands_4b):
        cov = float(P_ygx_4b[x, mask].sum())
        r_xk_4b[x, k] = robust_risk_set(ell_4b, mask, 1.0 - cov)
        for gi, g in enumerate(groups_4b):
            c_mxk_4b[gi, x, k] = cov if g[x] else 0.0
        for hi, h in enumerate(labels_4b):
            c_mxk_4b[3 + hi, x, k] = float(P_ygx_4b[x, mask & h].sum())

tau_4b = 1.0


def eval_phi_4b(nu):
    L_xk = r_xk_4b - np.tensordot(nu, c_mxk_4b, axes=([0], [0]))
    z = -L_xk / tau_4b
    zm = np.max(z, axis=1, keepdims=True)
    ez = np.exp(z - zm)
    Z = np.sum(ez, axis=1, keepdims=True)
    pi = ez / Z
    lse = zm[:, 0] + np.log(Z[:, 0])
    phi = float(np.sum(nu * (1.0 - alphas_4b) * P_Em_4b) + np.sum(P_x_4b * (-tau_4b * lse)))
    cov_m = np.array([np.sum(P_x_4b[:, None] * pi * c_mxk_4b[m]) for m in range(M_4b)])
    grad = (1.0 - alphas_4b) * P_Em_4b - cov_m
    risk = float(np.sum(P_x_4b[:, None] * pi * r_xk_4b))
    hess_diag = np.zeros(M_4b)
    for m in range(M_4b):
        mean_x = np.sum(pi * c_mxk_4b[m], axis=1)
        var_x = np.sum(pi * (c_mxk_4b[m] - mean_x[:, None]) ** 2, axis=1)
        hess_diag[m] = float(np.sum(P_x_4b * var_x)) / tau_4b
    return phi, grad, risk, hess_diag


res_4b = minimize(
    lambda v: (-eval_phi_4b(v)[0], -eval_phi_4b(v)[1]),
    x0=np.zeros(M_4b), jac=True, bounds=[(0.0, None)] * M_4b, method="L-BFGS-B",
    options={"ftol": 1e-15, "gtol": 1e-12},
)
nu_star_4b = res_4b.x
phi_star_4b, _, _, _ = eval_phi_4b(nu_star_4b)

smooth_viols = 0
shortfall_viols = 0
risk_viols = 0
case_b_hits = 0
max_hess_ratio = 0.0

for pt in range(200):
    if pt < 100:
        # Random perturbations around nu_star
        nu_hat = np.maximum(0.0, nu_star_4b + rng.normal(0.0, 5.0, size=M_4b))
    else:
        # Deliberate small positive nu_hat to trigger Case B (-g_m / L_m > nu_hat_m)
        nu_hat = rng.uniform(0.0, 1.0, size=M_4b) * (nu_star_4b + 0.5)
    phi_h, g_h, risk_h, h_diag = eval_phi_4b(nu_hat)
    Delta = max(0.0, phi_star_4b - phi_h)
    L_sharp = P_Em_4b / (4.0 * tau_4b)
    if np.any(h_diag > L_sharp + 1e-10):
        smooth_viols += 1
    max_hess_ratio = max(max_hess_ratio, float(np.max(h_diag / L_sharp)))

    # Check sharper shortfall bound: (g_m)_+ <= sqrt(P(E_m)*Delta / (2*tau))
    shortfall_rhs = np.sqrt(P_Em_4b * Delta / (2.0 * tau_4b))
    if np.any(np.maximum(0.0, g_h) > shortfall_rhs + 1e-9):
        shortfall_viols += 1

    # Check Case B occurrences
    for m in range(M_4b):
        if g_h[m] < -1e-9 and nu_hat[m] > 1e-9 and (-g_h[m] / L_sharp[m]) > nu_hat[m]:
            case_b_hits += 1

    # Check sharper risk excess bound:
    # Risk(pi_tau(nu_hat)) - OPT_rand <= tau*log(K) + (2*M - 1)*Delta + sum_m nu_hat_m * sqrt(P(E_m)*Delta/(2*tau))
    # Even sharper: sum_m max(2*Delta, nu_hat_m * sqrt(P(E_m)*Delta/(2*tau))) - Delta
    risk_rhs = (
        tau_4b * np.log(K_4b)
        - Delta
        + float(np.sum(np.maximum(2.0 * Delta, nu_hat * np.sqrt(P_Em_4b * Delta / (2.0 * tau_4b)))))
    )
    if (risk_h - opt_4b) > risk_rhs + 1e-8:
        risk_viols += 1

print(f"    Sharper smoothness -d^2Phi/dnu_m^2 <= P(E_m)/(4tau): viols={smooth_viols}/200 (max ratio={max_hess_ratio:.4f})")
print(f"    Sharper shortfall (g_m)_+ <= sqrt(P(E_m)*Delta/(2tau)): viols={shortfall_viols}/200")
print(f"    Sharper risk bound (incl. {case_b_hits} Case-B boundary hits): viols={risk_viols}/200")
assert smooth_viols == 0 and shortfall_viols == 0 and risk_viols == 0

# 4C: Anchor-action deduplication witness
print("  4C Shared-mask anchor-action bug witness:", flush=True)
ell_4c = np.array([
    [0.0, 100.0, 5.0],   # a0: S_0(a0) = {0}, out-of-set y=1 has HUGE loss 100!
    [1.0, 2.0, 50.0],    # a1: S_1(a1) = {0}, out-of-set y=1 has SMALL loss 2!
])
# Both (a0, 0) and (a1, 1) give mask S = {0}!
# Under alpha=0.2, L_{0}(a0; 0.2) = 20.0 >> L_{0}(a1; 0.2) = 1.0 + 0.2*(50-1) = 10.8 (a1 is optimal!).
# If we use a0 as excess-score anchor, expanding S={0} adds y=2 (score 5) before y=1 (score 100),
# giving S={0,2} with risk min(L(a0)=24, L(a1)=50) = 24.0;
# whereas using optimal anchor a1 adds y=1 (score 1) before y=2 (score 49),
# giving S={0,1} with risk L(a1)=2 + 0.2*(50-2) = 11.6!
r_02 = robust_risk_set(ell_4c, np.array([True, False, True]), 0.2)
r_01 = robust_risk_set(ell_4c, np.array([True, True, False]), 0.2)
print(f"    S={{0}} realized by both (a0,0) and (a1,1): a0-expansion -> {{0,2}} (risk={r_02:.2f}), "
      f"optimal a1-expansion -> {{0,1}} (risk={r_01:.2f} << {r_02:.2f})")
assert r_01 < r_02


# =============================================================================
# TEST 5: End-to-End Continuous-X Experiment (Wang-Dobriban Lambda_1)
#         Comparing: Entropic-Dual GL-ROCP vs Averaged-Subgradient Mixture GL-ROCP
#         vs Marginal ROCP baseline
# =============================================================================
print("\n=== TEST 5: Continuous-X = [0,1]^2 End-to-End GL-ROCP (Lambda_1, Overlapping G & H) ===", flush=True)

# Continuous covariate X ~ Unif([0, 1]^2), Y in {0, 1, 2, 3} with smooth logits
Y_5 = 4
ell_5 = Lambda_1.copy()  # 4 x 4 safety-critical loss matrix (max loss 100)
cands_5, pairs_5 = sublevel_candidates_all_pairs(ell_5)
K_5 = len(cands_5)
M_max_5 = float(np.max(ell_5))
M_min_5 = float(np.min(np.max(ell_5, axis=1)))


def true_p_y_given_x(X_arr):
    """X_arr: shape (N, 2) -> probabilities shape (N, 4)."""
    x1, x2 = X_arr[:, 0], X_arr[:, 1]
    logits = np.column_stack([
        2.5 * (1.0 - x1) + 0.5 * (1.0 - x2),
        2.0 * x1 - 1.5 * x2 + 0.4,
        -1.0 * x1 + 2.5 * x2 + 0.2,
        1.8 * x1 + 1.8 * x2 - 1.2,
    ])
    logits -= np.max(logits, axis=1, keepdims=True)
    ex = np.exp(logits)
    return ex / np.sum(ex, axis=1, keepdims=True)


def noisy_f_hat(X_arr, eps_noise=0.0):
    p = true_p_y_given_x(X_arr)
    if eps_noise <= 0.0:
        return p
    # Deterministic smooth misspecification (temperature distortion + shift)
    x1, x2 = X_arr[:, 0], X_arr[:, 1]
    bias = eps_noise * np.column_stack([
        np.sin(3.0 * x1), np.cos(3.0 * x2), -np.sin(2.0 * (x1 + x2)), np.cos(2.0 * x1 - x2)
    ])
    q = np.clip(p + bias, 1e-4, None)
    return q / np.sum(q, axis=1, keepdims=True)


# 3 overlapping covariate groups + 2 overlapping label subsets, unequal alphas
def eval_groups_5(X_arr):
    x1, x2 = X_arr[:, 0], X_arr[:, 1]
    return np.vstack([
        (x1 <= 0.6).astype(float),                 # g0: left 60%
        (x1 >= 0.4).astype(float),                 # g1: right 60% (overlaps g0 on [0.4, 0.6])
        ((x1 + x2) >= 1.1).astype(float),          # g2: high-risk corner (~40.5%)
    ])


def eval_labels_5(Y_arr):
    return np.vstack([
        np.isin(Y_arr, [1, 2]).astype(float),      # h0: Pneumonia or COVID
        np.isin(Y_arr, [2, 3]).astype(float),      # h1: COVID or Lung Opacity (overlaps h0 at y=2)
    ])


alphas_5 = np.array([0.15, 0.10, 0.08, 0.12, 0.08])  # unequal targets!
M_5 = len(alphas_5)

# Precompute best (a, theta) anchor for every (p_vec, candidate mask)
def compute_rc_tables(X_arr, P_arr):
    """Return r_xk (N, K), c_mxk (M, N, K), best_a_xk (N, K), best_th_xk (N, K)."""
    N = len(X_arr)
    G_mat = eval_groups_5(X_arr)  # (3, N)
    r_xk = np.zeros((N, K_5))
    c_mxk = np.zeros((M_5, N, K_5))
    best_a = np.zeros((N, K_5), dtype=int)
    best_th = np.zeros((N, K_5))
    h_masks = [np.array([False, True, True, False]), np.array([False, False, True, True])]

    for k, mask in enumerate(cands_5):
        cov = P_arr[:, mask].sum(axis=1)  # (N,)
        # Evaluate L_mask(a; 1 - cov) for all a in A
        losses_a = np.zeros((ell_5.shape[0], N))
        for a in range(ell_5.shape[0]):
            lin = float(np.max(ell_5[a, mask]))
            lout = lin if np.all(mask) else float(np.max(ell_5[a, ~mask]))
            losses_a[a] = lin + (1.0 - cov) * max(0.0, lout - lin)
        a_star = np.argmin(losses_a, axis=0)
        r_xk[:, k] = losses_a[a_star, np.arange(N)]
        best_a[:, k] = a_star
        for a in range(ell_5.shape[0]):
            sel = a_star == a
            if np.any(sel):
                best_th[sel, k] = float(np.max(ell_5[a, mask]))
        for gi in range(3):
            c_mxk[gi, :, k] = G_mat[gi] * cov
        for hi in range(2):
            c_mxk[3 + hi, :, k] = P_arr[:, mask & h_masks[hi]].sum(axis=1)
    return r_xk, c_mxk, best_a, best_th


# Estimate Population Oracle OPT_rand on a large validation pool of N_pop = 4000 points
X_pop = rng.uniform(0.0, 1.0, size=(4000, 2))
P_pop = true_p_y_given_x(X_pop)
r_pop, c_pop, _, _ = compute_rc_tables(X_pop, P_pop)
P_Em_pop = np.concatenate([
    eval_groups_5(X_pop).mean(axis=1),
    [P_pop[:, [1, 2]].sum(axis=1).mean(), P_pop[:, [2, 3]].sum(axis=1).mean()],
])


def pop_dual_val(nu, alphas_use):
    L = r_pop - np.tensordot(nu, c_pop, axes=([0], [0]))  # (N_pop, K)
    return float(np.sum(nu * (1.0 - alphas_use) * P_Em_pop) + np.mean(np.min(L, axis=1)))


# Maximize pop_dual_val via subgradient / Powell + Nelder-Mead on exact dual
res_pop_dual = minimize(
    lambda v: -pop_dual_val(np.maximum(0.0, v), alphas_5),
    x0=np.ones(M_5) * 2.0, method="Powell", bounds=[(0.0, 500.0)] * M_5,
    options={"ftol": 1e-8, "xtol": 1e-8},
)
OPT_pop_5 = float(-res_pop_dual.fun)
print(f"  Continuous-X Population Oracle OPT_rand (4000-pt dual) = {OPT_pop_5:.4f} (M_min={M_min_5:.1f}, M_max={M_max_5:.1f})")
print(f"  Subgroup masses P(E_m) = {np.round(P_Em_pop, 3)}, targets = {np.round(1 - alphas_5, 3)}", flush=True)


def train_entropic_dual(X_tr, f_hat_tr, alphas_pad, tau):
    r_tr, c_tr, _, _ = compute_rc_tables(X_tr, f_hat_tr)
    # Model-consistent marginal weights P_tilde(E_m)!
    P_tilde = np.concatenate([
        eval_groups_5(X_tr).mean(axis=1),
        [f_hat_tr[:, [1, 2]].sum(axis=1).mean(), f_hat_tr[:, [2, 3]].sum(axis=1).mean()],
    ])
    # Slater box bound B_m = M_min / (alpha_pad_m * P_tilde_m)
    B_box = M_min_5 / np.maximum(alphas_pad * P_tilde, 1e-4)

    def neg_phi_and_grad(nu):
        L = r_tr - np.tensordot(nu, c_tr, axes=([0], [0]))
        z = -L / tau
        zm = np.max(z, axis=1, keepdims=True)
        ez = np.exp(z - zm)
        Z = np.sum(ez, axis=1, keepdims=True)
        pi = ez / Z
        lse = zm[:, 0] + np.log(Z[:, 0])
        phi = float(np.sum(nu * (1.0 - alphas_pad) * P_tilde) + np.mean(-tau * lse))
        cov_m = np.array([np.mean(np.sum(pi * c_tr[m], axis=1)) for m in range(M_5)])
        grad = (1.0 - alphas_pad) * P_tilde - cov_m
        return -phi, -grad

    res = minimize(
        neg_phi_and_grad, x0=np.zeros(M_5), jac=True,
        bounds=[(0.0, float(b)) for b in B_box], method="L-BFGS-B",
    )
    return res.x


def train_avg_subgrad_dual(X_tr, f_hat_tr, alphas_pad, T=600):
    """
    Averaged Dual-Subgradient Mixture Policy:
      Run T steps of projected subgradient ascent on unsmoothed empirical dual Phi_0(nu)
      over 2 * Slater box, returning the sequence of dual iterates {nu^(t)}_{t=1}^T.
      At test time, pick t ~ Unif{1..T} via auxiliary U ~ Unif[0,1] and output
      k*(x; nu^(t)) = argmin_k { r_hat(x,k) - sum_m nu_m^(t) c_hat_m(x,k) }.
    """
    r_tr, c_tr, _, _ = compute_rc_tables(X_tr, f_hat_tr)
    P_tilde = np.concatenate([
        eval_groups_5(X_tr).mean(axis=1),
        [f_hat_tr[:, [1, 2]].sum(axis=1).mean(), f_hat_tr[:, [2, 3]].sum(axis=1).mean()],
    ])
    B_box = 2.0 * M_min_5 / np.maximum(alphas_pad * P_tilde, 1e-4)
    nu = np.zeros(M_5)
    nu_hist = np.zeros((T, M_5))
    # Coordinate-scaled step size proportional to B_box / sqrt(T)
    step_base = B_box / np.sqrt(T)
    for t in range(T):
        nu_hist[t] = nu
        L = r_tr - np.tensordot(nu, c_tr, axes=([0], [0]))  # (m, K)
        k_opt = np.argmin(L, axis=1)
        idx = np.arange(len(X_tr))
        cov_m = np.array([np.mean(c_tr[m, idx, k_opt]) for m in range(M_5)])
        g = (1.0 - alphas_pad) * P_tilde - cov_m
        nu = np.clip(nu + step_base * g / np.maximum(P_tilde, 1e-3), 0.0, B_box)
    return nu_hist


def sample_anchor_from_entropic(X_arr, f_hat_arr, nu_hat, tau):
    r_xk, c_mxk, best_a, best_th = compute_rc_tables(X_arr, f_hat_arr)
    L = r_xk - np.tensordot(nu_hat, c_mxk, axes=([0], [0]))
    z = -L / tau
    z -= np.max(z, axis=1, keepdims=True)
    pi = np.exp(z)
    pi /= np.sum(pi, axis=1, keepdims=True)
    # Sample k_i ~ pi[i]
    u_rand = rng.random(len(X_arr))
    cdf = np.cumsum(pi, axis=1)
    ks = np.array([int(np.searchsorted(cdf[i], u_rand[i])) for i in range(len(X_arr))])
    ks = np.minimum(ks, K_5 - 1)
    idx = np.arange(len(X_arr))
    return ks, best_a[idx, ks], best_th[idx, ks]


def sample_anchor_from_mixture(X_arr, f_hat_arr, nu_hist):
    r_xk, c_mxk, best_a, best_th = compute_rc_tables(X_arr, f_hat_arr)
    T = len(nu_hist)
    ts = rng.integers(0, T, size=len(X_arr))
    ks = np.zeros(len(X_arr), dtype=int)
    for i in range(len(X_arr)):
        L_i = r_xk[i] - nu_hist[ts[i]] @ c_mxk[:, i, :]
        ks[i] = int(np.argmin(L_i))
    idx = np.arange(len(X_arr))
    return ks, best_a[idx, ks], best_th[idx, ks]


# Run scaling sweep over (m_train, n_cal) with well-specified (eps=0) and misspecified (eps=0.10) f_hat
for eps_noise in [0.0, 0.10]:
    eps_tv = float(0.5 * np.mean(np.sum(np.abs(noisy_f_hat(X_pop, eps_noise) - P_pop), axis=1)))
    print(f"\n  --- Regime eps_noise={eps_noise:.2f} (true mean TV error eps_est={eps_tv:.4f}) ---", flush=True)
    for m_tr, n_cal, eta_pad, tau in [(300, 300, 0.30, 1.5), (1000, 1000, 0.18, 0.8)]:
        alphas_pad = (1.0 - eta_pad) * alphas_5
        # Single training split, evaluated across 60 calibration/test splits for clean statistics
        X_tr = rng.uniform(0.0, 1.0, size=(m_tr, 2))
        f_tr = noisy_f_hat(X_tr, eps_noise)
        nu_ent = train_entropic_dual(X_tr, f_tr, alphas_pad, tau)
        nu_mix = train_avg_subgrad_dual(X_tr, f_tr, alphas_pad, T=500)

        for method_name in ["Entropic+LP-cal", "AvgSubgradMix+LP-cal"]:
            n_rep = 80
            cov_num = np.zeros(M_5)
            cov_den = np.zeros(M_5)
            risks_local = []
            e_cal_hits = 0
            for rep in range(n_rep):
                X_all = rng.uniform(0.0, 1.0, size=(n_cal + 1, 2))
                P_all = true_p_y_given_x(X_all)
                Y_all = np.array([int(rng.choice(Y_5, p=P_all[i])) for i in range(n_cal + 1)])
                f_all = noisy_f_hat(X_all, eps_noise)
                if method_name.startswith("Entropic"):
                    ks, a_anc, th_anc = sample_anchor_from_entropic(X_all, f_all, nu_ent, tau)
                else:
                    ks, a_anc, th_anc = sample_anchor_from_mixture(X_all, f_all, nu_mix)

                scores_all = np.maximum(0.0, ell_5[a_anc, Y_all] - th_anc)
                E_all = np.vstack([eval_groups_5(X_all), eval_labels_5(Y_all)])

                # Check E_cal on first n_cal points
                zero_cal = (scores_all[:n_cal] <= 1e-12).astype(float)
                e_cal_ok = all(
                    (E_all[m, :n_cal] @ zero_cal) >= (1.0 - alphas_5[m]) * (E_all[m, :n_cal].sum() + 1.0) - 1e-9
                    for m in range(M_5)
                )
                if e_cal_ok:
                    e_cal_hits += 1
                    pred_mask = cands_5[ks[-1]]
                else:
                    pred_mask = np.zeros(Y_5, dtype=bool)
                    for y in range(Y_5):
                        sc_y = max(0.0, float(ell_5[a_anc[-1], y] - th_anc[-1]))
                        sc_aug = np.append(scores_all[:n_cal], sc_y)
                        e_col = np.concatenate([
                            eval_groups_5(X_all[-1:])[:, 0],
                            eval_labels_5(np.array([y]))[:, 0],
                        ])[:, None]
                        E_aug = np.hstack([E_all[:, :n_cal], e_col])
                        u_y = solve_lp_cal_dual(sc_aug, E_aug, alphas_5, tie_break="lex")
                        if sc_y <= float(np.dot(u_y, e_col[:, 0])) + 1e-7:
                            pred_mask[y] = True

                y_cov = float(pred_mask[Y_all[-1]])
                for m in range(M_5):
                    if E_all[m, -1] > 0.5:
                        cov_den[m] += 1
                        cov_num[m] += y_cov
                cov_true_x = float(P_all[-1, pred_mask].sum())
                risks_local.append(robust_risk_set(ell_5, pred_mask, 1.0 - cov_true_x))

            emp_covs = cov_num / np.maximum(cov_den, 1.0)
            mean_r = float(np.mean(risks_local))
            print(f"    {method_name:21s} (m={m_tr:4d}, n={n_cal:4d}, eta={eta_pad:.2f}): "
                  f"risk={mean_r:6.3f} (excess={mean_r - OPT_pop_5:+6.3f}), "
                  f"P(E_cal)={e_cal_hits/n_rep:.2f}, min_cov_gap={np.min(emp_covs - (1-alphas_5)):+.3f}")

# Compare against Marginal-Only ROCP (single constraint alpha = mean(alphas_5) = 0.106)
# to verify that marginal ROCP severely violates subgroup coverage on g2 & h1!
X_tr_m = rng.uniform(0.0, 1.0, size=(1000, 2))
f_tr_m = true_p_y_given_x(X_tr_m)
r_tr_m, _, _, _ = compute_rc_tables(X_tr_m, f_tr_m)
cov_tr_m = np.column_stack([f_tr_m[:, mask].sum(axis=1) for mask in cands_5])
alpha_marg = 0.10
res_marg = minimize(
    lambda b: -(b[0] * (1.0 - alpha_marg) + np.mean(np.min(r_tr_m - b[0] * cov_tr_m, axis=1))),
    x0=np.array([5.0]), bounds=[(0.0, 500.0)], method="Nelder-Mead",
)
beta_marg = float(res_marg.x[0])
cov_pop_m = np.column_stack([P_pop[:, mask].sum(axis=1) for mask in cands_5])
k_marg = np.argmin(r_pop - beta_marg * cov_pop_m, axis=1)
G_pop = eval_groups_5(X_pop)
marg_sub_cov = []
for gi in range(3):
    sel = G_pop[gi] > 0.5
    marg_sub_cov.append(float(np.mean([P_pop[i, cands_5[k_marg[i]]].sum() for i in np.where(sel)[0]])))
for h_idx in [[1, 2], [2, 3]]:
    num = sum(P_pop[i, [y for y in h_idx if cands_5[k_marg[i]][y]]].sum() for i in range(len(X_pop)))
    den = P_pop[:, h_idx].sum()
    marg_sub_cov.append(float(num / den))
print(f"\n  Marginal-only ROCP baseline (alpha=0.10, exact f): subgroup covs = {np.round(marg_sub_cov, 3)} vs targets {np.round(1 - alphas_5, 3)}")
print(f"    Max subgroup coverage shortfall of marginal ROCP = {np.max((1 - alphas_5) - np.array(marg_sub_cov)):+.3f}")

print(f"\nAll tests completed in {time.time() - t_start:.2f}s", flush=True)

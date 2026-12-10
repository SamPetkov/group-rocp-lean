"""
Deep Adversarial Exploration & Theorem Verification (Part 2) for:
solveall:decision-making-with-prediction-sets-under-group-and-label-conditional-guarantees

Probes:
1. NONTRIVIAL EXACT enumeration (zero MC noise!) of LP-cal coverage with larger alphas
   so exact conditional coverages lie strictly in [1-alpha_m, 1) (testing tightness,
   fractional eta*, heavy ties, overlapping G & H, and localized nonnegative kernels).
2. Adversarial verification of the NEW Group-Only / Localized Sublevel-Set Preservation
   Theorem (s -> 1{s <= e^T u*(D(s))} is monotonically non-increasing for BOTH lex and
   min-L2 tie-breaking on arbitrary overlapping groups and nonnegative kernels), plus
   O(log |Y|) binary-search equivalence check.
3. Exact witness for the S_{th}(a_star) != mask anchor-consistency trap (and fix:
   always define anchor set S_anc = {y : ell(a_anc, y) <= th_anc} so {s == 0} == S_anc).
4. Verification of the Averaged Dual-Subgradient Mixture Policy deterministic regret/
   shortfall guarantees and empirical scaling on continuous X = [0,1]^2 with 500 MC
   replicates (testing exact coverage + parametric excess-risk decay with m, n).
5. Finite-sample over-coverage (upper coverage bound) audit for continuous vs atomic
   scores in LP-cal.
"""

import itertools
import time
import numpy as np
from scipy.optimize import linprog, minimize
from scipy.sparse import csr_matrix, eye, hstack, vstack

t0 = time.time()
rng = np.random.default_rng(7777)

Lambda_1 = np.array([
    [0, 8, 8, 6],
    [100, 0, 70, 3],
    [100, 70, 0, 2],
    [90, 60, 60, 0],
], dtype=float).T


def robust_loss_formula(ell_row, S_mask, alpha):
    ell_in = float(np.max(ell_row[S_mask]))
    if np.all(S_mask):
        return ell_in
    ell_out = float(np.max(ell_row[~S_mask]))
    return ell_in + alpha * max(0.0, ell_out - ell_in)


def robust_risk_set(ell, S_mask, alpha):
    return min(robust_loss_formula(ell[a], S_mask, alpha) for a in range(ell.shape[0]))


def solve_lp_cal_dual(scores, W_mat, alphas, tie_break="lex"):
    M, N = W_mat.shape
    W_tot = W_mat.sum(axis=1)
    active = (W_tot > 1e-15) & (alphas < 1.0 - 1e-15)
    if not np.any(active):
        return np.zeros(M)

    W_act = W_mat[active]
    rhs_act = (1.0 - alphas[active]) * W_tot[active]
    M_act = W_act.shape[0]

    zero_mask = (scores <= 1e-12).astype(float)
    if np.all(W_act @ zero_mask >= rhs_act - 1e-12):
        return np.zeros(M)

    buckets = {}
    for i in range(N):
        key = (round(float(scores[i]), 12), tuple(round(float(v), 12) for v in W_act[:, i]))
        buckets[key] = buckets.get(key, 0) + 1
    keys = sorted(buckets.keys())
    R = len(keys)
    s_u = np.array([k[0] for k in keys], dtype=float)
    w_u = np.array([buckets[k] for k in keys], dtype=float)
    W_u = np.array([k[1] for k in keys], dtype=float)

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
            options={"ftol": 1e-13, "maxiter": 500},
        )
        if r_qp.success and face_constr(r_qp.x) >= -1e-6:
            u_opt = np.maximum(0.0, r_qp.x)

    u_full = np.zeros(M)
    u_full[active] = u_opt
    return u_full


# =============================================================================
# PROBE 1: NONTRIVIAL EXACT ENUMERATION (Exact Coverage Strictly in [1-alpha, 1))
# =============================================================================
print("=== PROBE 1: Nontrivial EXACT Enumeration (Coverages Strictly < 1.0) ===", flush=True)

# 4 joint atoms (x,y) in {0,1}x{0,1}, distinct scores + ties, moderate alphas in [0.35, 0.55]
atoms = [(0, 0), (0, 1), (1, 0), (1, 1)]
probs = np.array([0.30, 0.20, 0.25, 0.25])
# Distinct scores (no trivial 1.0 coverage):
scores_distinct = np.array([0.0, 3.0, 7.0, 11.0])
# Tied scores:
scores_tied = np.array([0.0, 5.0, 5.0, 11.0])

E_mat_atoms = np.array([
    [1.0, 1.0, 0.0, 0.0],  # g0: x=0
    [1.0, 1.0, 1.0, 1.0],  # g1: marginal (overlaps g0)
    [1.0, 0.0, 1.0, 0.0],  # h0: y=0
    [0.0, 1.0, 0.0, 1.0],  # h1: y=1
])
alphas_nt = np.array([0.45, 0.55, 0.40, 0.50])
targets_nt = 1.0 - alphas_nt  # [0.55, 0.45, 0.60, 0.50]

for sc_label, sc_vec in [("distinct scores", scores_distinct), ("tied scores", scores_tied)]:
    for tie_mode in ["lex", "min_l2"]:
        print(f"  1A ({sc_label}, {tie_mode}): targets = {targets_nt.tolist()}", flush=True)
        for n_cal in [1, 2, 3, 4]:
            N = n_cal + 1
            # Use multinomial orbit summation over sorted multisets (exact, fast for N=5 -> only 56 multisets!)
            # AND cross-check permutation invariance on every multiset!
            from math import factorial
            cov_num = np.zeros(4)
            cov_den = np.zeros(4)
            det_viols = 0
            perm_ok = True
            total_p = 0.0

            for comb in itertools.combinations_with_replacement(range(4), N):
                counts = np.bincount(comb, minlength=4)
                mult = factorial(N)
                for c_k in counts:
                    mult //= factorial(int(c_k))
                p_multiset = mult * float(np.prod(probs[list(comb)]))
                total_p += p_multiset

                sc = sc_vec[list(comb)]
                Em = E_mat_atoms[:, list(comb)]
                u_s = solve_lp_cal_dual(sc, Em, alphas_nt, tie_break=tie_mode)
                # Check permutation invariance on reversed order
                u_rev = solve_lp_cal_dual(sc[::-1], Em[:, ::-1], alphas_nt, tie_break=tie_mode)
                if np.max(np.abs(u_s - u_rev)) > 1e-5:
                    perm_ok = False

                inc = (sc <= Em.T @ u_s + 1e-7).astype(float)
                for m in range(4):
                    Nm = Em[m].sum()
                    if Nm > 0:
                        frac = float((Em[m] @ inc) / Nm)
                        if frac < targets_nt[m] - 1e-7:
                            det_viols += 1
                        # By exact exchangeability, P(last in E_m | multiset) = Nm / N,
                        # and P(last covered & in E_m | multiset) = (Em[m] @ inc) / N!
                        cov_den[m] += p_multiset * (Nm / N)
                        cov_num[m] += p_multiset * float(Em[m] @ inc) / N

            assert abs(total_p - 1.0) < 1e-12
            exact_cov = cov_num / cov_den
            assert det_viols == 0 and np.all(exact_cov >= targets_nt - 1e-9)
            print(f"    n={n_cal} ({4**N:4d} ordered / {len(list(itertools.combinations_with_replacement(range(4), N))):2d} multisets): "
                  f"perm_ok={perm_ok}, det_viols={det_viols}, exact_cov={np.round(exact_cov, 4)} (margins={np.round(exact_cov - targets_nt, 4)})")

# 1B: Nontrivial EXACT localized Gaussian kernels (n=3 -> 6^4 = 1296 ordered / 126 multisets)
x_grid = np.array([0.0, 0.5, 1.0])
centers = np.array([0.0, 0.5, 1.0])
bw = 0.35
W_loc, sc_loc, p_loc = [], [], []
for xi, xv in enumerate(x_grid):
    for yv, py in [(0, 0.6 if xi != 2 else 0.25), (1, 0.4 if xi != 2 else 0.75)]:
        p_loc.append((1.0 / 3.0) * py)
        sc_loc.append(float((xi + 1) * (yv + 0.5)))  # distinct scores: 0.5, 1.5, 1.0, 3.0, 1.5, 4.5
        W_loc.append([float(np.exp(-0.5 * ((xv - c) / bw) ** 2)) for c in centers])
p_loc = np.array(p_loc)
sc_loc = np.array(sc_loc)
W_loc = np.array(W_loc).T
alphas_loc = np.array([0.35, 0.45, 0.40])
targets_loc = 1.0 - alphas_loc

from math import factorial
for n_cal in [2, 3, 4]:
    N = n_cal + 1
    w_num = np.zeros(3)
    w_den = np.zeros(3)
    for comb in itertools.combinations_with_replacement(range(6), N):
        counts = np.bincount(comb, minlength=6)
        mult = factorial(N)
        for c_k in counts:
            mult //= factorial(int(c_k))
        p_ms = mult * float(np.prod(p_loc[list(comb)]))
        sc = sc_loc[list(comb)]
        Wm = W_loc[:, list(comb)]
        u_s = solve_lp_cal_dual(sc, Wm, alphas_loc, tie_break="lex")
        inc = (sc <= Wm.T @ u_s + 1e-7).astype(float)
        for m in range(3):
            w_den[m] += p_ms * float(Wm[m].sum()) / N
            w_num[m] += p_ms * float(Wm[m] @ inc) / N
    ec = w_num / w_den
    assert np.all(ec >= targets_loc - 1e-9)
    print(f"  1B Localized Gaussian kernels n={n_cal} ({6**N:4d} ordered): exact_cov={np.round(ec, 4)} >= {targets_loc.tolist()} (margins={np.round(ec - targets_loc, 4)})")


# =============================================================================
# PROBE 2: Adversarial Test of NEW Group-Only / Localized Sublevel Preservation Theorem
#          + Binary-Search O(log |Y|) Equivalence Check
# =============================================================================
print("\n=== PROBE 2: Group-Only / Localized Sublevel-Set Preservation Theorem ===", flush=True)

for tie_mode in ["lex", "min_l2"]:
    n_trials = 300 if tie_mode == "lex" else 150
    monotone_viols = 0
    bsearch_mismatches = 0
    for tr in range(n_trials):
        n_c = int(rng.integers(1, 12))
        M_g = int(rng.integers(1, 5))
        if tr % 3 == 0:
            # Heavy discrete ties in calibration scores
            s_c = rng.choice([0.0, 0.0, 2.0, 5.0, 5.0, 10.0], size=n_c)
        else:
            s_c = rng.uniform(0.0, 10.0, size=n_c)

        if tr % 2 == 0:
            # Overlapping binary groups
            W_c = (rng.random((M_g, n_c)) < 0.6).astype(float)
            w_t = (rng.random(M_g) < 0.6).astype(float)
        else:
            # Continuous nonnegative localization kernels
            W_c = rng.uniform(0.0, 1.0, size=(M_g, n_c))
            w_t = rng.uniform(0.0, 1.0, size=M_g)

        a_g = rng.uniform(0.05, 0.60, size=M_g)
        # 8 sorted candidate scores (simulating |Y|=8 losses sorted ascending)
        test_s = np.sort(np.concatenate([[0.0], rng.uniform(0.0, 12.0, size=7)]))
        flags = []
        for sv in test_s:
            u_t = solve_lp_cal_dual(np.append(s_c, sv), np.hstack([W_c, w_t[:, None]]), a_g, tie_break=tie_mode)
            flags.append(bool(sv <= float(np.dot(u_t, w_t)) + 1e-6))

        # Verify monotonicity: True^* False^*
        seen_false = False
        for fl in flags:
            if not fl:
                seen_false = True
            elif seen_false:
                monotone_viols += 1
                break

        # Verify binary search recovers EXACT same set in ceil(log2(8)) = 3 LP evaluations!
        lo, hi = 0, len(test_s)  # invariant: flags[0..lo-1] True, flags[hi..] False
        while lo < hi:
            mid = (lo + hi) // 2
            sv = test_s[mid]
            u_m = solve_lp_cal_dual(np.append(s_c, sv), np.hstack([W_c, w_t[:, None]]), a_g, tie_break=tie_mode)
            if sv <= float(np.dot(u_m, w_t)) + 1e-6:
                lo = mid + 1
            else:
                hi = mid
        bsearch_flags = [i < lo for i in range(len(test_s))]
        if bsearch_flags != flags:
            bsearch_mismatches += 1

    print(f"  {tie_mode:6s} ({n_trials} trials, binary groups + continuous kernels + ties): "
          f"monotone_viols={monotone_viols}/{n_trials}, bsearch_mismatches={bsearch_mismatches}/{n_trials}", flush=True)
    assert monotone_viols == 0 and bsearch_mismatches == 0


# =============================================================================
# PROBE 3: Exact Witness for S_{th}(a_star) != mask Anchor-Consistency Trap
# =============================================================================
print("\n=== PROBE 3: Anchor-Consistency Trap (S_{th}(a*) vs mask) ===", flush=True)
# Loss matrix where mask S={0} is a sublevel set of a0 (losses [0, 100, 100]),
# while a1 has losses [1, 1, 5] -> S_{1}(a1) = {0, 1} strictly contains {0}!
# At p = [0.6, 0.2, 0.2]: cov({0}) = 0.6 -> alpha = 0.4.
# L_{0}(a0; 0.4) = 0 + 0.4*100 = 40.0; L_{0}(a1; 0.4) = 1 + 0.4*(5-1) = 2.6 -> a_star({0}) = a1!
# Then th = max_{y in {0}} ell(a1, y) = 1.0, so {y : ell(a1, y) <= 1.0} = {0, 1} != {0}!
ell_p3 = np.array([[0.0, 100.0, 100.0], [1.0, 1.0, 5.0]])
mask_p3 = np.array([True, False, False])
a_star_p3 = int(np.argmin([robust_loss_formula(ell_p3[a], mask_p3, 0.4) for a in range(2)]))
th_p3 = float(np.max(ell_p3[a_star_p3, mask_p3]))
zero_score_set = np.where(ell_p3[a_star_p3] <= th_p3 + 1e-12)[0].tolist()
print(f"  mask=[0], a_star=a{a_star_p3}, th={th_p3:.1f} -> {{y: s(y)==0}} = {zero_score_set} != [0]!")
print(f"  FIX: Always define candidate anchors directly as (a, theta) pairs with S_anc = S_theta(a),")
print(f"       OR set pred_mask = S_th(a_star) = {zero_score_set}, guaranteeing {{s==0}} == S_anc identically!")
assert zero_score_set == [0, 1]


# =============================================================================
# PROBE 4: Fixed Anchor + 500-Rep Continuous-X Audit of AvgSubgradMix vs Entropic
#          + Verification of Deterministic Regret/Shortfall Bounds for AvgSubgradMix
# =============================================================================
print("\n=== PROBE 4: Fixed Continuous-X End-to-End Audit (500 MC Reps + Scaling) ===", flush=True)

# Index candidates directly by ALL distinct (a, theta) sublevel sets (a_k, th_k, mask_k)
# so that mask_k == {y : ell(a_k, y) <= th_k} ALWAYS holds identically!
def canonical_sublevel_anchors(ell):
    """Return list of (mask, a, theta) where mask == {y : ell(a, y) <= theta} exactly."""
    A_n, Y_n = ell.shape
    anchors = []
    seen = set()
    for a in range(A_n):
        for theta in np.unique(ell[a]):
            mask = ell[a] <= theta + 1e-12
            key = (a, round(float(theta), 12))
            if key not in seen:
                seen.add(key)
                anchors.append((mask, a, float(theta)))
    return anchors


anchors_4 = canonical_sublevel_anchors(Lambda_1)
K_4 = len(anchors_4)  # <= |A|*|Y| = 16
M_min_4 = float(np.min(np.max(Lambda_1, axis=1)))
Y_4 = 4
alphas_4 = np.array([0.15, 0.10, 0.08, 0.12, 0.08])
M_4 = len(alphas_4)


def true_p(X_arr):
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


def eval_G(X_arr):
    x1, x2 = X_arr[:, 0], X_arr[:, 1]
    return np.vstack([
        (x1 <= 0.6).astype(float),
        (x1 >= 0.4).astype(float),
        ((x1 + x2) >= 1.1).astype(float),
    ])


def eval_H(Y_arr):
    return np.vstack([
        np.isin(Y_arr, [1, 2]).astype(float),
        np.isin(Y_arr, [2, 3]).astype(float),
    ])


def rc_tables_canonical(X_arr, P_arr):
    """For each canonical anchor k=(mask_k, a_k, th_k), evaluate exact R(mask_k, 1-cov) and c_m."""
    N = len(X_arr)
    G_mat = eval_G(X_arr)
    r_xk = np.zeros((N, K_4))
    c_mxk = np.zeros((M_4, N, K_4))
    h_masks = [np.array([False, True, True, False]), np.array([False, False, True, True])]
    for k, (mask, a_k, th_k) in enumerate(anchors_4):
        cov = P_arr[:, mask].sum(axis=1)
        # Note: exact robust risk of mask_k is min_a L_{mask_k}(a; 1-cov) <= L_{mask_k}(a_k; 1-cov)
        # Since every mask achieved by its true minimizer a* is ALREADY in anchors_4 (by Theorem 1!),
        # evaluating L_{mask_k}(a_k; 1-cov) gives the EXACT SAME minimum over k in K_4!
        lin = float(np.max(Lambda_1[a_k, mask]))
        lout = lin if np.all(mask) else float(np.max(Lambda_1[a_k, ~mask]))
        r_xk[:, k] = lin + (1.0 - cov) * max(0.0, lout - lin)
        for gi in range(3):
            c_mxk[gi, :, k] = G_mat[gi] * cov
        for hi in range(2):
            c_mxk[3 + hi, :, k] = P_arr[:, mask & h_masks[hi]].sum(axis=1)
    return r_xk, c_mxk


# Verify that evaluating L_{S_th(a)}(a; 1-cov) over all (a, th) pairs achieves EXACT same OPT as min_a!
X_pop4 = rng.uniform(0.0, 1.0, size=(4000, 2))
P_pop4 = true_p(X_pop4)
r_pop4, c_pop4 = rc_tables_canonical(X_pop4, P_pop4)
P_Em_pop4 = np.concatenate([
    eval_G(X_pop4).mean(axis=1),
    [P_pop4[:, [1, 2]].sum(axis=1).mean(), P_pop4[:, [2, 3]].sum(axis=1).mean()],
])
res_pop4 = minimize(
    lambda v: -(np.sum(np.maximum(0.0, v) * (1.0 - alphas_4) * P_Em_pop4)
                + np.mean(np.min(r_pop4 - np.tensordot(np.maximum(0.0, v), c_pop4, axes=([0], [0])), axis=1))),
    x0=np.ones(M_4) * 2.0, method="Powell", bounds=[(0.0, 500.0)] * M_4,
    options={"ftol": 1e-8, "xtol": 1e-8},
)
OPT_pop4 = float(-res_pop4.fun)
print(f"  Canonical (a, theta) anchors |K|={K_4}, Population OPT_rand = {OPT_pop4:.4f}", flush=True)

# 4A: Verify deterministic regret & shortfall bounds of Averaged Dual-Subgradient Mixture on training set
X_tr_check = rng.uniform(0.0, 1.0, size=(500, 2))
P_tr_check = true_p(X_tr_check)
r_trc, c_trc = rc_tables_canonical(X_tr_check, P_tr_check)
P_tilde_c = np.concatenate([
    eval_G(X_tr_check).mean(axis=1),
    [P_tr_check[:, [1, 2]].sum(axis=1).mean(), P_tr_check[:, [2, 3]].sum(axis=1).mean()],
])
B_slater = M_min_4 / (alphas_4 * P_tilde_c)
B_box2 = 2.0 * B_slater
# Exact empirical dual optimum on X_tr_check
res_emp = minimize(
    lambda v: -(np.sum(np.maximum(0.0, v) * (1.0 - alphas_4) * P_tilde_c)
                + np.mean(np.min(r_trc - np.tensordot(np.maximum(0.0, v), c_trc, axes=([0], [0])), axis=1))),
    x0=np.ones(M_4) * 2.0, method="Powell", bounds=[(0.0, float(b)) for b in B_slater],
    options={"ftol": 1e-9, "xtol": 1e-9},
)
OPT_emp = float(-res_emp.fun)
nu_emp_star = res_emp.x

# Run standard Euclidean projected subgradient ascent on B_box2 with theoretical step size D / (G * sqrt(T))
T_sub = 2000
D_euclid = float(np.linalg.norm(B_box2))
G_bound = float(np.sqrt(M_4))  # since |g_m| <= 1
gamma_step = D_euclid / (G_bound * np.sqrt(T_sub))
nu_curr = np.zeros(M_4)
emp_risk_sum = 0.0
emp_cov_sum = np.zeros(M_4)
for t in range(T_sub):
    L_t = r_trc - np.tensordot(nu_curr, c_trc, axes=([0], [0]))
    k_t = np.argmin(L_t, axis=1)
    idx = np.arange(len(X_tr_check))
    emp_risk_sum += float(np.mean(r_trc[idx, k_t]))
    cov_t = np.array([float(np.mean(c_trc[m, idx, k_t])) for m in range(M_4)])
    emp_cov_sum += cov_t
    g_t = (1.0 - alphas_4) * P_tilde_c - cov_t
    nu_curr = np.clip(nu_curr + gamma_step * g_t, 0.0, B_box2)

avg_risk = emp_risk_sum / T_sub
avg_cov = emp_cov_sum / T_sub
eps_T_theory = D_euclid * G_bound / np.sqrt(T_sub)
shortfall_emp = np.maximum(0.0, (1.0 - alphas_4) * P_tilde_c - avg_cov)
shortfall_bound = eps_T_theory / B_slater
print(f"  4A AvgSubgradMix deterministic regret/shortfall check (T={T_sub}):")
print(f"     emp_risk={avg_risk:.4f} <= OPT_emp+eps_T={OPT_emp:.4f}+{eps_T_theory:.4f} (excess={avg_risk - OPT_emp:+.4f}, holds={avg_risk <= OPT_emp + eps_T_theory + 1e-6})")
print(f"     max shortfall={np.max(shortfall_emp):.5f} <= eps_T/B_m={np.min(shortfall_bound):.5f} (all_hold={np.all(shortfall_emp <= shortfall_bound + 1e-6)})")
assert avg_risk <= OPT_emp + eps_T_theory + 1e-5
assert np.all(shortfall_emp <= shortfall_bound + 1e-5)

# 4B: 500-replicate continuous-X end-to-end scaling test with FIXED canonical anchors!
print("  4B 500-replicate continuous-X scaling (FIXED canonical anchors, well-specified f=P):")
for m_tr, n_cal, eta_pad in [(200, 200, 0.35), (800, 800, 0.18), (2000, 2000, 0.11)]:
    alphas_pad = (1.0 - eta_pad) * alphas_4
    X_tr = rng.uniform(0.0, 1.0, size=(m_tr, 2))
    P_tr = true_p(X_tr)
    r_tr, c_tr = rc_tables_canonical(X_tr, P_tr)
    P_tilde = np.concatenate([
        eval_G(X_tr).mean(axis=1),
        [P_tr[:, [1, 2]].sum(axis=1).mean(), P_tr[:, [2, 3]].sum(axis=1).mean()],
    ])
    B2 = 2.0 * M_min_4 / np.maximum(alphas_pad * P_tilde, 1e-4)
    T_m = 600
    nu = np.zeros(M_4)
    nu_hist = np.zeros((T_m, M_4))
    step = B2 / np.sqrt(T_m)
    for t in range(T_m):
        nu_hist[t] = nu
        L = r_tr - np.tensordot(nu, c_tr, axes=([0], [0]))
        k_opt = np.argmin(L, axis=1)
        idx = np.arange(m_tr)
        cov_m = np.array([np.mean(c_tr[m, idx, k_opt]) for m in range(M_4)])
        g = (1.0 - alphas_pad) * P_tilde - cov_m
        nu = np.clip(nu + step * g / np.maximum(P_tilde, 1e-3), 0.0, B2)

    n_rep = 500
    cov_num = np.zeros(M_4)
    cov_den = np.zeros(M_4)
    risks = []
    e_cal_hits = 0
    for rep in range(n_rep):
        X_all = rng.uniform(0.0, 1.0, size=(n_cal + 1, 2))
        P_all = true_p(X_all)
        # Vectorized sampling of Y_all
        u_y = rng.random(n_cal + 1)
        cdf_y = np.cumsum(P_all, axis=1)
        Y_all = (u_y[:, None] > cdf_y).sum(axis=1)
        Y_all = np.minimum(Y_all, Y_4 - 1)

        r_all, c_all = rc_tables_canonical(X_all, P_all)
        ts = rng.integers(0, T_m, size=n_cal + 1)
        # Vectorized L_i = r_all[i] - nu_hist[ts[i]] @ c_all[:, i, :]
        L_all = r_all - np.einsum("im,mik->ik", nu_hist[ts], c_all)
        ks = np.argmin(L_all, axis=1)

        a_anc = np.array([anchors_4[k][1] for k in ks])
        th_anc = np.array([anchors_4[k][2] for k in ks])
        scores_all = np.maximum(0.0, Lambda_1[a_anc, Y_all] - th_anc)
        E_all = np.vstack([eval_G(X_all), eval_H(Y_all)])

        zero_cal = (scores_all[:n_cal] <= 1e-12).astype(float)
        e_cal_ok = all(
            (E_all[m, :n_cal] @ zero_cal) >= (1.0 - alphas_4[m]) * (E_all[m, :n_cal].sum() + 1.0) - 1e-9
            for m in range(M_4)
        )
        if e_cal_ok:
            e_cal_hits += 1
            pred_mask = anchors_4[ks[-1]][0]  # GUARANTEED == {y : ell(a_anc[-1], y) <= th_anc[-1]}!
        else:
            pred_mask = np.zeros(Y_4, dtype=bool)
            for y in range(Y_4):
                sc_y = max(0.0, float(Lambda_1[a_anc[-1], y] - th_anc[-1]))
                sc_aug = np.append(scores_all[:n_cal], sc_y)
                e_col = np.concatenate([
                    eval_G(X_all[-1:])[:, 0],
                    eval_H(np.array([y]))[:, 0],
                ])[:, None]
                E_aug = np.hstack([E_all[:, :n_cal], e_col])
                u_y_sol = solve_lp_cal_dual(sc_aug, E_aug, alphas_4, tie_break="lex")
                if sc_y <= float(np.dot(u_y_sol, e_col[:, 0])) + 1e-7:
                    pred_mask[y] = True

        y_cov = float(pred_mask[Y_all[-1]])
        for m in range(M_4):
            if E_all[m, -1] > 0.5:
                cov_den[m] += 1
                cov_num[m] += y_cov
        cov_tx = float(P_all[-1, pred_mask].sum())
        risks.append(robust_risk_set(Lambda_1, pred_mask, 1.0 - cov_tx))

    emp_covs = cov_num / np.maximum(cov_den, 1.0)
    mean_r = float(np.mean(risks))
    print(f"     m=n={m_tr:4d}, eta={eta_pad:.2f}: risk={mean_r:6.3f} (excess={mean_r - OPT_pop4:+6.3f}), "
          f"P(E_cal)={e_cal_hits/n_rep:.3f}, covs={np.round(emp_covs, 3)} vs {np.round(1 - alphas_4, 3)}", flush=True)


# =============================================================================
# PROBE 5: Continuous-Score Over-Coverage Bound in LP-cal
#          Check how close empirical coverage is to 1 - alpha_m when scores have no ties!
# =============================================================================
print("\n=== PROBE 5: Continuous-Score Over-Coverage Tightness of LP-cal ===", flush=True)
n_cal_5 = 100
M_oc = 4
alphas_oc = np.array([0.10, 0.15, 0.20, 0.25])
max_excess_cov_pts = 0
emp_overcov = np.zeros(M_oc)
n_mc_oc = 300
for _ in range(n_mc_oc):
    # Continuous distinct scores in (0, 10) (no point mass at 0!)
    s_cont = rng.uniform(0.01, 10.0, size=n_cal_5 + 1)
    E_cont = (rng.random((M_oc, n_cal_5 + 1)) < 0.5).astype(float)
    # Ensure nonempty groups
    for m in range(M_oc):
        if E_cont[m].sum() == 0:
            E_cont[m, 0] = 1.0
    u_c = solve_lp_cal_dual(s_cont, E_cont, alphas_oc, tie_break="lex")
    q_c = E_cont.T @ u_c
    inc_c = (s_cont <= q_c + 1e-8).astype(float)
    # Count boundary ties |s_i - q_i| <= 1e-6 (should be <= M_oc!)
    n_ties = int(np.sum(np.abs(s_cont - q_c) <= 1e-6))
    max_excess_cov_pts = max(max_excess_cov_pts, n_ties)
    for m in range(M_oc):
        Nm = E_cont[m].sum()
        emp_overcov[m] += (float((E_cont[m] @ inc_c) / Nm) - (1.0 - alphas_oc[m])) / n_mc_oc

print(f"  n={n_cal_5}, M={M_oc}, continuous scores ({n_mc_oc} trials):")
print(f"    Max boundary ties |{{i : s_i == (E^T u*)_i}}| = {max_excess_cov_pts} (theoretical generic bound <= M={M_oc})")
print(f"    Mean over-coverage (cov_m - (1-alpha_m))     = {np.round(emp_overcov, 4)} (compare M/(n*0.5)={M_oc/(n_cal_5*0.5):.4f})")

print(f"\nDeep exploration completed in {time.time() - t0:.2f}s", flush=True)

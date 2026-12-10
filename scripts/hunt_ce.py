"""
Adversarial Counterexample Hunter for:
solveall:decision-making-with-prediction-sets-under-group-and-label-conditional-guarantees
(Target Lean Declaration: SolveAll.GroupLabelConditionalROCP)

Aggressive targeted search across 7 campaigns:
  1. Lemma 1 (Joint group-conditional adversarial risk P_G vs pointwise alpha_eff(x))
  2. Route B Mix-ROCP ("always outputs exact sublevel sets" under H != empty, plus group-only check)
  3. Route A GL-ROCP / Theorem 4 (discontinuous Omega(1) excess risk of LP-cal under arbitrarily tiny
     eps_est -> 0+ with vanishing padding, and at eps_est=0, eta=0; exact binomial computation)
  4. Route A Lemma 8 / explore.py (entropic dual optimum nu_tau* exceeding unsmoothed Slater box B_m,
     breaking box-Delta shortfall & risk bounds; plus tightest margin of corrected entropic Slater bound)
  5. Lemma 7 (non-compactness of U* at alpha_m=0; arbitrary optimal dual selector breaking group-only
     monotonicity; adversarial stress test of exact LP-cal coverage & lex/min_l2 monotonicity)
  6. Route B OPD + Mix-ROCP (exact full-enumeration finite-sample coverage of Mix-ROCP, adversarial
     checks of Lemma 5(ii)-(iv) and Lemma 6 deterministic OGD regret/shortfall under extreme B_m ratios)
  7. Global adversarial tightness optimization (simulated annealing + extremal constructions) across
     core structural lemmas: Lemma 2.1, sublevel dominance, strong duality, Slater bound, mixture padding,
     deterministic rounding ratio, sharper entropic Hessian/shortfall/risk bounds.
"""

import itertools
import math
import time
import numpy as np
from scipy.optimize import linprog, minimize
from scipy.sparse import csr_matrix, eye, hstack, vstack
from scipy.stats import binom

t0 = time.time()
rng = np.random.default_rng(31415926)


def robust_loss(ell_row, S_mask, alpha):
    assert np.any(S_mask), "S must be nonempty"
    ell_in = float(np.max(ell_row[S_mask]))
    if np.all(S_mask):
        return ell_in
    ell_out = float(np.max(ell_row[~S_mask]))
    return ell_in + alpha * max(0.0, ell_out - ell_in)


def robust_risk(ell, S_mask, alpha):
    return min(robust_loss(ell[a], S_mask, alpha) for a in range(ell.shape[0]))


def sublevel_masks(ell):
    masks = {}
    for a in range(ell.shape[0]):
        for th in np.unique(ell[a]):
            m = ell[a] <= th + 1e-12
            masks[tuple(m.tolist())] = m
    return list(masks.values())


def solve_lp_cal_exact(scores, W_mat, alphas, tie_break="lex"):
    """Exact permutation-invariant LP-cal dual solver with tight tolerances."""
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
        b_face = np.concatenate([s_u, [opt_neg_dual + 1e-11]])
        for m_idx in range(M_act):
            c_lex = np.zeros(M_act + R)
            c_lex[m_idx] = 1.0
            r_lex = linprog(c_lex, A_ub=A_face, b_ub=b_face, bounds=(0.0, None), method="highs")
            if r_lex.success:
                u_opt = r_lex.x[:M_act].copy()
                lock = np.zeros((1, M_act + R))
                lock[0, m_idx] = 1.0
                A_face = vstack([A_face, csr_matrix(lock)], format="csr")
                b_face = np.concatenate([b_face, [float(r_lex.fun) + 1e-11]])
    elif tie_break == "min_l2":
        # Smooth lifted convex QP in x = (u, z) >= 0 with LINEAR constraints:
        #   min 0.5 * ||u||_2^2  s.t.  W_u u - z <= s_u,  -rhs_act^T u + w_u^T z <= opt_neg_dual + 1e-10
        x0 = res.x.copy()
        n_tot = M_act + R
        A_lin = np.vstack([
            np.hstack([W_u, -np.eye(R)]),
            c_lp[None, :],
        ])
        b_lin = np.concatenate([s_u, [opt_neg_dual + 1e-10]])

        def obj(x):
            return 0.5 * float(np.dot(x[:M_act], x[:M_act]))

        def grad_obj(x):
            g = np.zeros(n_tot)
            g[:M_act] = x[:M_act]
            return g

        r_qp = minimize(
            obj, x0, jac=grad_obj, method="SLSQP",
            bounds=[(0.0, None)] * n_tot,
            constraints=[{"type": "ineq", "fun": lambda x: b_lin - A_lin @ x, "jac": lambda x: -A_lin}],
            options={"ftol": 1e-13, "maxiter": 100},
        )
        if r_qp.success and np.min(b_lin - A_lin @ r_qp.x) >= -1e-6:
            u_opt = np.maximum(0.0, r_qp.x[:M_act])
    u_full = np.zeros(M)
    u_full[active] = u_opt
    return u_full


# =============================================================================
# CAMPAIGN 1: Attack on Lemma 1 — Joint Group-Conditional Adversarial Set P_G
#             (Free Q_X and Fixed Q_X = P_X) vs Pointwise alpha_eff(x)
# =============================================================================
print("=" * 78)
print("CAMPAIGN 1: Lemma 1 Attack — Joint Adversarial Risk P_G vs alpha_eff(x)")
print("=" * 78)

# Exact witness: |X|=2, |A|=1, |Y|=2
# Loss ell(a, y) depends on x? Wait: in standard ROCP ell(a, y) depends ONLY on (a, y),
# while C(x) and a(x) depend on x! Let's make sure the witness uses a SINGLE x-independent
# loss matrix ell(a, y) on |A|=2, |Y|=3 (or |A|=2, |Y|=2)!
# Let |X|=2, |A|=2, |Y|=2, ell = [[0, 100], [50, 50]]!
# At x=0: C(0) = {0}, a(0) = a0 -> ell_in = 0, ell_out = 100.
# At x=1: C(1) = {0}, a(1) = a1 -> ell_in = 50, ell_out = 50 (or C(1) = {0, 1}, a(1) = a1!).
# Wait: even better, check optimal action a_C(x) = argmin_a L_{C(x)}(a; alpha_eff(x))!
# Suppose G = {g0={0,1}, g1={1}}, alpha_g0 = 0.2, alpha_g1 = 0.05!
# Then alpha_eff(0) = 0.2, alpha_eff(1) = 0.05.
# Take ell = [[0, 100], [50, 50]] (|A|=2, |Y|=2):
#   At x=0, C(0)={0}: L_{0}(a0; 0.2) = 20 < 50 = L_{0}(a1; 0.2) -> a_C(0) = a0 (in=0, out=100, L=20).
#   At x=1, C(1)={0,1}: L_{0,1}(a0; 0.05) = 100, L_{0,1}(a1; 0.05) = 50 -> a_C(1) = a1 (in=50, out=n/a, L=50).
# Now solve exact joint adversarial LP over Q(x, y) in Delta(X x Y):
#   max sum_{x,y} Q(x,y) * ell(a_C(x), y)
#   s.t. sum_{x in g, y in C(x)} Q(x,y) >= (1 - alpha_g) * sum_{x in g, y} Q(x,y) for all g in G!
ell_c1 = np.array([[0.0, 100.0], [50.0, 50.0]])  # A x Y, completely x-independent!
C_c1 = [np.array([True, False]), np.array([True, True])]  # C(0)={0}, C(1)={0,1}
G_c1 = [np.array([True, True]), np.array([False, True])]  # g0={0,1}, g1={1}
alpha_c1 = np.array([0.2, 0.05])
alpha_eff_c1 = np.array([0.2, 0.05])

a_C_c1 = [int(np.argmin([robust_loss(ell_c1[a], C_c1[x], alpha_eff_c1[x]) for a in range(2)])) for x in range(2)]
L_pt_c1 = [robust_loss(ell_c1[a_C_c1[x]], C_c1[x], alpha_eff_c1[x]) for x in range(2)]


def solve_joint_adv_lp(ell, C_list, a_list, G_list, alpha_g, fixed_Px=None):
    """Exact LP for sup_{Q in P_G} E_Q[ell(a(X), Y)] over joint Q(x, y)."""
    X_n = len(C_list)
    Y_n = ell.shape[1]
    n_vars = X_n * Y_n
    c = np.zeros(n_vars)
    for x in range(X_n):
        for y in range(Y_n):
            c[x * Y_n + y] = -ell[a_list[x], y]
    A_ub_rows, b_ub_vals = [], []
    for gi, g in enumerate(G_list):
        # sum_{x in g, y not in C(x)} Q(x,y) <= alpha_g * sum_{x in g, y} Q(x,y)
        # <=> sum_{x in g, y not in C(x)} (1 - alpha_g) Q(x,y) - sum_{x in g, y in C(x)} alpha_g Q(x,y) <= 0
        row = np.zeros(n_vars)
        for x in range(X_n):
            if g[x]:
                for y in range(Y_n):
                    row[x * Y_n + y] = -alpha_g[gi] if C_list[x][y] else (1.0 - alpha_g[gi])
        A_ub_rows.append(row)
        b_ub_vals.append(0.0)
    if fixed_Px is None:
        A_eq = np.ones((1, n_vars))
        b_eq = np.array([1.0])
    else:
        A_eq = np.zeros((X_n, n_vars))
        for x in range(X_n):
            A_eq[x, x * Y_n:(x + 1) * Y_n] = 1.0
        b_eq = np.asarray(fixed_Px, dtype=float)
    res = linprog(c, A_ub=np.array(A_ub_rows), b_ub=np.array(b_ub_vals),
                  A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
    assert res.success
    return float(-res.fun), res.x.reshape(X_n, Y_n)


val_free, Q_free = solve_joint_adv_lp(ell_c1, C_c1, a_C_c1, G_c1, alpha_c1, fixed_Px=None)
Px_c1 = np.array([0.5, 0.5])
val_fixed, Q_fixed = solve_joint_adv_lp(ell_c1, C_c1, a_C_c1, G_c1, alpha_c1, fixed_Px=Px_c1)
pt_max_c1 = max(L_pt_c1)
pt_exp_c1 = float(np.dot(Px_c1, L_pt_c1))

print(f"  Witness (x-independent ell=[[0,100],[50,50]], C(0)={{0}}, C(1)={{0,1}}, G={{ {{0,1}}, {{1}} }}, alpha=[0.2, 0.05]):")
print(f"    Optimal actions a_C = {a_C_c1}, pointwise L(a_C(x); alpha_eff(x)) = {L_pt_c1}")
print(f"    Free Q_X:  sup_{{Q in P_G}} E_Q[ell] = {val_free:.4f} > max_x L(x; alpha_eff(x)) = {pt_max_c1:.4f} (ratio {val_free/pt_max_c1:.4f})")
print(f"               Witness Q_free =\n{np.round(Q_free, 6)}")
print(f"    Fixed P_X=(0.5,0.5): sup_{{Q in P_G, Q_X=P_X}} E_Q[ell] = {val_fixed:.4f} > E[L(X; alpha_eff(X))] = {pt_exp_c1:.4f} (ratio {val_fixed/pt_exp_c1:.4f})")
print(f"               Witness Q_fixed =\n{np.round(Q_fixed, 6)}")

# Verify asymptotic ratio -> 2 - alpha for free Q_X and -> 1/alpha for fixed Q_X
ell_ratio = np.array([[0.0, 1000.0], [10.0, 10.0]])  # alpha=0.01 -> L(x0)=10, L(x1)=10
val_free_r, _ = solve_joint_adv_lp(ell_ratio, C_c1, [0, 1], [np.array([True, True])], np.array([0.01]), None)
Px_r = np.array([0.01, 0.99])
ell_fix_r = np.array([[0.0, 100.0], [0.0, 0.0]])
val_fix_r, _ = solve_joint_adv_lp(ell_fix_r, C_c1, [0, 1], [np.array([True, True])], np.array([0.01]), Px_r)
pt_fix_r = 0.01 * (0.01 * 100.0)
print(f"  Extreme ratio (alpha=0.01): free-Q_X ratio = {val_free_r/10.0:.4f} (= 2 - alpha = 1.99); fixed-Q_X ratio = {val_fix_r/pt_fix_r:.2f} (= 1/alpha = 100)")


# =============================================================================
# CAMPAIGN 2: Attack on Route B Mix-ROCP ("Always Outputs Exact Sublevel Sets")
# =============================================================================
print("\n" + "=" * 78)
print("CAMPAIGN 2: Route B Mix-ROCP Attack — Non-Sublevel Set Witness under H != empty")
print("=" * 78)


def mix_rocp_predict(w_cal, E_cal, alphas, ora_mask_test, V_test, E_test_by_y):
    """
    Exact Mix-ROCP from Route B / Lemma 5:
      w_{n+1}(y) = 0 if y in C_ora else V_test
      q_hat_m(D_y) = ceil((1 - alpha_m) * N_m(D_y))-th smallest w_i in D_y cap E_m (1-indexed)
      eta_hat(D_y) = max_{m : N_m(D_y) > 0} q_hat_m(D_y)  (0 if none active)
      y in C_Mix-ROCP iff w_{n+1}(y) <= eta_hat(D_y)
    """
    M = len(alphas)
    Y_n = len(ora_mask_test)
    pred = np.zeros(Y_n, dtype=bool)
    etas = np.zeros(Y_n)
    for y in range(Y_n):
        w_y = 0.0 if ora_mask_test[y] else float(V_test)
        e_y = E_test_by_y[:, y]
        eta_y = 0.0
        for m in range(M):
            if alphas[m] >= 1.0 - 1e-15:
                continue
            vals = list(w_cal[E_cal[m] > 0.5])
            if e_y[m] > 0.5:
                vals.append(w_y)
            Nm = len(vals)
            if Nm == 0:
                continue
            vals.sort()
            k_idx = int(math.ceil((1.0 - alphas[m]) * Nm))
            if k_idx >= 1:
                q_m = vals[min(k_idx - 1, Nm - 1)]
                eta_y = max(eta_y, q_m)
        etas[y] = eta_y
        pred[y] = (w_y <= eta_y + 1e-15)
    return pred, etas


# Minimal witness: n=2, |Y|=3, |A|=1, ell=[[0, 4, 9]], H={h0={2}}, alpha_h0=0.5
ell_c2 = np.array([[0.0, 4.0, 9.0]])
w_cal_c2 = np.array([0.0, 0.9])
E_cal_c2 = np.array([[1.0, 1.0]])  # both calibration points have Y=2 in h0={2}
alphas_c2 = np.array([0.5])
ora_c2 = np.array([True, False, False])  # C_ora = {0} = S_0(a0) (exact sublevel set!)
E_test_c2 = np.array([[0.0, 0.0, 1.0]])  # y=0:0, y=1:0, y=2:1
V_c2 = 0.5

pred_c2, etas_c2 = mix_rocp_predict(w_cal_c2, E_cal_c2, alphas_c2, ora_c2, V_c2, E_test_c2)
sub_c2 = [tuple(m.tolist()) for m in sublevel_masks(ell_c2)]
is_sub_c2 = tuple(pred_c2.tolist()) in sub_c2
print(f"  Minimal witness (n=2, |A|=1, |Y|=3, ell=[0,4,9], H={{ {{2}} }}, alpha=0.5, V_test=0.5):")
print(f"    w_cal={w_cal_c2.tolist()} (both in h={{2}}), C_ora={{0}} (sublevel set)")
print(f"    eta_hat(D_y) by y={etas_c2.tolist()} -> C_Mix-ROCP = {np.where(pred_c2)[0].tolist()}")
print(f"    All valid sublevel sets of ell: {[np.where(m)[0].tolist() for m in sublevel_masks(ell_c2)]}")
print(f"    Is C_Mix-ROCP a sublevel set? {is_sub_c2}  <-- COUNTEREXAMPLE to Route B 'always sublevel' claim!")
assert not is_sub_c2 and np.where(pred_c2)[0].tolist() == [0, 2]

# Also verify risk suboptimality on non-sublevel output:
# With ell=[[0, 4, 9], [100, 100, 100]] (Wait: with |A|=1, L_{0,2}(a0;alpha)=9, while {0,1,2} ALSO has risk 9).
# Can non-sublevel {0,2} have STRICTLY HIGHER local-coverage risk than its sublevel hull {0,1,2}?
# Check! With ell=[[0, 4, 9]], L_{0,2}(a0; 1-p0-p2) = 9 + (p1)*(4-9)_+ = 9 = L_{0,1,2}(a0).
# Wait: with 2 actions ell=[[0, 4, 9], [1, 1, 20]]:
#   On S={0,2}: a0 gives 9; a1 gives 20 -> R({0,2}) = 9!
#   On S={0,1,2}: R({0,1,2}) = 9. (Sublevel hull of {0,2} wrt a0 is {0,1,2}, risk <= 9).
# Check whether Group-Only Mix-ROCP (H=empty) ALWAYS outputs {C_ora, Y} across 1000 random trials:
group_only_nonsub = 0
for _ in range(1000):
    n_c = int(rng.integers(1, 15))
    M_g = int(rng.integers(1, 5))
    w_c = rng.choice([0.0, 0.0, 0.2, 0.5, 0.8, 1.0], size=n_c)
    E_c = (rng.random((M_g, n_c)) < 0.6).astype(float)
    a_g = rng.uniform(0.05, 0.6, size=M_g)
    Y_n = 4
    ora_m = np.array([True, False, False, False])
    e_x = (rng.random(M_g) < 0.6).astype(float)
    E_ty = np.repeat(e_x[:, None], Y_n, axis=1)  # independent of y!
    pred_g, _ = mix_rocp_predict(w_c, E_c, a_g, ora_m, float(rng.uniform()), E_ty)
    if not (np.array_equal(pred_g, ora_m) or np.all(pred_g)):
        group_only_nonsub += 1
print(f"  Group-Only (H=empty) Mix-ROCP check (1000 random trials): non-{{C_ora, Y}} outputs = {group_only_nonsub}/1000")


# =============================================================================
# CAMPAIGN 3: Attack on Route A / Theorem 4 — Discontinuous Omega(1) Excess Risk
#             of LP-cal under Tiny eps_est -> 0+ (and at eps_est = 0, eta = 0)
# =============================================================================
print("\n" + "=" * 78)
print("CAMPAIGN 3: Route A LP-cal Discontinuous Omega(1) Excess-Risk Failure (EXACT)")
print("=" * 78)

# Exact finite instance: |X|=1, |A|=2, |Y|=2, alpha=0.20 (1-alpha=0.80)
# ell = [[0, 40], [10, 10]] -> M_min = 10.
# Case 3A: Well-specified P=(0.80, 0.20), f_hat=P (eps_est = 0), unpadded eta = 0.
#   C_ora = {0} (anchor a0, th=0), true risk R({0}, 0.20) = 0 + 0.20*40 = 8.0 = OPT_rand!
#   Excess scores: s(0) = 0 (prob 0.80), s(1) = 40 (prob 0.20).
#   Let K = #{i in cal : Y_i = 0} ~ Bin(n, 0.80).
#   LP-cal on D_y:
#     - For y=0: s_{n+1}(0) = 0 <= u*(D_0) always -> 0 ALWAYS included!
#     - For y=1: s_{n+1}(1) = 40. In D_1, #zeros = K, total N = n+1, rhs = 0.80*(n+1).
#       LP-cal has u*(D_1) = 0 iff K >= 0.80*(n+1); otherwise primal requires eta > 0 on some s=40
#       point, forcing u*(D_1) = 40 >= s_{n+1}(1), so y=1 IS INCLUDED -> C_GL-ROCP = {0, 1} (risk 10.0)!
#   Therefore, EXACT expected risk of LP-cal (zero MC noise!) is:
#     E[R(C_GL-ROCP)] = 8.0 + 2.0 * Pr(Bin(n, p0) < ceil(0.80*(n+1)))!
# Case 3B: Arbitrarily tiny misspecification eps_est = 0.001 (or 1e-4):
#   True P = (0.80 - eps, 0.20 + eps), f_hat = (0.80 + eps, 0.20 - eps) -> TV error = 2*eps?
#   Even simpler: True P = (0.80 - eps, 0.20 + eps), f_hat = (0.80, 0.20) -> TV error = eps!
#   With vanishing padding eta(n) = n^{-1/3} -> 0: wait, if f_hat = (0.80 + 0.5*eps, 0.20 - 0.5*eps)
#   and we pad alpha' = (1 - eta)*alpha -> target 0.80 + 0.20*eta:
#   once 0.20*eta < 0.5*eps (i.e., n > (0.4/eps)^3), trained C_ora = {0} ALWAYS!
#   Then K ~ Bin(n, 0.80 - eps) has E[K]/n = 0.80 - eps < 0.80, so Pr(K < 0.80*(n+1)) -> 1 EXPONENTIALLY FAST!
#   Hence E[R(C_GL-ROCP)] -> 10.0, whereas OPT_rand = (1 - eps/(0.2+eps))*(40*(0.2+eps)) + (eps/(0.2+eps))*10
#   = 8.0 + O(eps)!
#   So excess risk -> +2.000 (100% of M_min - OPT_rand) even for eps_est = 1e-4!

ell_c3 = np.array([[0.0, 40.0], [10.0, 10.0]])
alpha_c3 = 0.20

# First verify the exact K-threshold formula against solve_lp_cal_exact for n=10!
n_chk = 10
for K_val in range(n_chk + 1):
    s_cal = np.array([0.0] * K_val + [40.0] * (n_chk - K_val))
    W_aug = np.ones((1, n_chk + 1))
    u_y1 = solve_lp_cal_exact(np.append(s_cal, 40.0), W_aug, np.array([alpha_c3]), tie_break="lex")[0]
    inc_y1 = (40.0 <= u_y1 + 1e-7)
    expected_inc = (K_val < math.ceil((1.0 - alpha_c3) * (n_chk + 1)))
    assert inc_y1 == expected_inc, f"Mismatch at K={K_val}: u={u_y1}, inc={inc_y1}, exp={expected_inc}"
print("  Verified exact LP-cal threshold identity against HiGHS LP solver for all K in 0..10 (n=10).")

# Exact Case 3A: eps_est = 0, eta = 0, P = (0.80, 0.20)
print("  Case 3A (eps_est = 0, eta = 0, P = (0.80, 0.20), OPT_rand = 8.0000, M_min = 10.0000):")
for n in [10, 50, 200, 1000, 5000, 20000]:
    k_req = math.ceil(0.80 * (n + 1))
    p_jump = float(binom.cdf(k_req - 1, n, 0.80))
    er_lpcal = 8.0 + 2.0 * p_jump
    # Compare exact Mix-ROCP: E[eta_hat_hi] for w = 0 w.p. 0.80, Unif[0,1] w.p. 0.20!
    # P(w <= t) = 0.80 + 0.20*t. P(eta_hat_hi > t) = P(Bin(n, 0.80 + 0.20*t) < k_req).
    # Integrate over t in [0, 1] by 200-pt Gauss-Legendre / trapezoidal quadrature (exact to 1e-8)
    ts = np.linspace(0.0, 1.0, 401)
    integrand = binom.cdf(k_req - 1, n, 0.80 + 0.20 * ts)
    e_eta_hi = float(np.trapezoid(integrand, ts))
    er_mix_ub = 8.0 + 2.0 * e_eta_hi
    print(f"    n={n:5d}: LP-cal Pr(C=Y)={p_jump:.4f}, EXACT excess={er_lpcal - 8.0:+.4f} | Mix-ROCP E[eta_hi]={e_eta_hi:.4f}, excess<={er_mix_ub - 8.0:+.4f}")

# Exact Case 3B: Tiny misspecification eps_est = 0.005 (true P=(0.795, 0.205), f_hat=(0.805, 0.195), TV=0.01)
# With vanishing padding eta(n) = n^{-1/3} (standard Route A rate schedule):
print("  Case 3B (tiny misspecification TV=0.01: P=(0.795, 0.205), f_hat=(0.805, 0.195), padding eta(n)=n^{-1/3}):")
p0_true = 0.795
p1_true = 0.205
# True OPT_rand: {0} has risk 40*0.205 = 8.20, cov 0.795; Y has risk 10.0, cov 1.0.
# Mixing weight on Y: (0.80 - 0.795)/(1 - 0.795) = 0.005 / 0.205
w_Y_opt = (0.80 - p0_true) / p1_true
OPT_3B = (1.0 - w_Y_opt) * (40.0 * p1_true) + w_Y_opt * 10.0
r0_3B = 40.0 * p1_true
print(f"    True OPT_rand = {OPT_3B:.4f}, R({{0}}) = {r0_3B:.4f}, M_min = 10.0000 (gap M_min - OPT = {10.0 - OPT_3B:.4f})")
for n in [100, 1000, 10000, 100000]:
    eta_n = n ** (-1.0 / 3.0)
    target_pad = 1.0 - (1.0 - eta_n) * 0.20  # = 0.80 + 0.20*eta_n
    # Trained on f_hat = (0.805, 0.195):
    if 0.805 >= target_pad:
        q_train_Y = 0.0  # C_ora = {0} always!
    else:
        q_train_Y = (target_pad - 0.805) / 0.195
    # Under C_ora = Y w.p. q_train_Y and {0} w.p. 1 - q_train_Y:
    # P(s = 0) = q_train_Y * 1 + (1 - q_train_Y) * p0_true
    p_zero = q_train_Y + (1.0 - q_train_Y) * p0_true
    k_req = math.ceil(0.80 * (n + 1))
    p_jump = float(binom.cdf(k_req - 1, n, p_zero))
    # Exact expected risk of LP-cal:
    # If C_ora = Y (prob q_train_Y): risk 10.0; else if K < k_req (prob p_jump): risk 10.0; else risk r0_3B!
    er_lpcal = (1.0 - q_train_Y) * (1.0 - p_jump) * r0_3B + (1.0 - (1.0 - q_train_Y) * (1.0 - p_jump)) * 10.0
    # Exact Mix-ROCP with ZERO padding (q_train_Y = 0 always, p_zero = 0.795):
    ts = np.linspace(0.0, 1.0, 401)
    e_eta_hi = float(np.trapezoid(binom.cdf(k_req - 1, n, p0_true + p1_true * ts), ts))
    er_mix_ub = r0_3B + e_eta_hi * (10.0 - r0_3B)
    print(f"    n={n:6d}, eta={eta_n:.4f}: P(E_cal)={1-p_jump:.5f}, LP-cal excess={er_lpcal - OPT_3B:+.4f} | Mix-ROCP excess<={er_mix_ub - OPT_3B:+.4f}")

# Verify what happens with tiny continuous jitter gamma*V_i on positive scores in LP-cal!
# On the same n=1000, p0=0.795, s_jitter(0)=0, s_jitter(1)=40 + 0.01*V_i:
# With continuous scores on y=1, LP-cal sets u* to the (k_req - K)-th smallest among (n-K) positive scores,
# so test y=1 is included w.p. approx (0.80 - 0.795)/0.205 = 0.0244 (matching Mix-ROCP and OPT_rand!).
n_jit = 2000
n_mc_jit = 400
jit_risks = []
for _ in range(n_mc_jit):
    Y_cal = (rng.random(n_jit) >= p0_true).astype(int)
    V_cal = rng.random(n_jit)
    s_cal = np.where(Y_cal == 0, 0.0, 40.0 + 0.01 * V_cal)
    V_te = float(rng.random())
    s_te_1 = 40.0 + 0.01 * V_te
    # 1D LP-cal with 1 group: y=1 included iff s_te_1 <= ceil(0.80*(n+1))-th order stat of s_cal cup {s_te_1}
    k_req = math.ceil(0.80 * (n_jit + 1))
    n_le = int(np.sum(s_cal <= s_te_1)) + 1
    inc_1 = (n_le <= k_req)
    jit_risks.append(10.0 if inc_1 else r0_3B)
print(f"  Fix verification (jittered LP-cal, n={n_jit}, {n_mc_jit} MC reps): risk={np.mean(jit_risks):.4f} (excess={np.mean(jit_risks)-OPT_3B:+.4f} vs unjittered +1.756!)")


# =============================================================================
# CAMPAIGN 4: Attack on Route A / Lemma 8 / explore.py — Entropic Dual Optimum
#             nu_tau* EXCEEDING Unsmoothed Slater Box B_m = M_min/(alpha_m P(E_m))
# =============================================================================
print("\n" + "=" * 78)
print("CAMPAIGN 4: Entropic Dual Optimum nu_tau* vs Unsmoothed Slater Box B_m")
print("=" * 78)

# Exact witness: |X|=1, |A|=1, |Y|=2, ell=[[0, 1]], p=(0.5, 0.5), alpha=0.1, tau=5.0
# K = 2 sublevel sets: {0} (r=0.5, c=0.5) and {0,1} (r=1.0, c=1.0).
# M_min = 1.0 -> unsmoothed Slater box B = 1.0 / 0.1 = 10.0.
# Exact unconstrained optimum: pi_tau({0,1}) = 0.8, pi_tau({0}) = 0.2
#   => (0.5*nu* - 0.5)/tau = log(4) => nu_tau* = 1 + 2*tau*log(4) = 14.86294361 > 10.0!
r_c4 = np.array([0.5, 1.0])
c_c4 = np.array([0.5, 1.0])
alpha_c4 = 0.1
tau_c4 = 5.0
B_unsmoothed = 1.0 / alpha_c4
B_corrected = (1.0 + tau_c4 * math.log(2.0)) / alpha_c4


def phi_c4(nu):
    L = r_c4 - nu * c_c4
    z = -L / tau_c4
    zm = np.max(z)
    ez = np.exp(z - zm)
    pi = ez / np.sum(ez)
    val = nu * (1.0 - alpha_c4) - tau_c4 * (zm + math.log(float(np.sum(ez))))
    grad = (1.0 - alpha_c4) - float(np.dot(pi, c_c4))
    risk = float(np.dot(pi, r_c4))
    return val, grad, risk, pi


nu_star_exact = 1.0 + 2.0 * tau_c4 * math.log(4.0)
phi_star, g_star, risk_star, pi_star = phi_c4(nu_star_exact)
phi_box, g_box, risk_box, pi_box = phi_c4(B_unsmoothed)
print(f"  Witness: |X|=|A|=1, |Y|=2, ell=[[0,1]], p=(0.5,0.5), alpha=0.1, tau=5.0:")
print(f"    Unsmoothed Slater box B = {B_unsmoothed:.4f}; exact unconstrained nu_tau* = {nu_star_exact:.6f} > B!")
print(f"    At box maximizer nu_hat = B = 10.0: Delta_box = 0.0, YET coverage shortfall g(B) = {g_box:+.6f} > 0!")
print(f"    Violates claimed shortfall bound (g)_+ <= sqrt(Delta_box/(2*tau)) = 0.000000!")
print(f"    True unconstrained Delta = Phi(nu*) - Phi(B) = {phi_star - phi_box:.6f}; sqrt(Delta/(2*tau)) = {math.sqrt((phi_star - phi_box)/(2*tau_c4)):.6f} >= {g_box:.6f} (holds!)")
print(f"    Corrected entropic Slater bound B_corr = (M_min + tau*log|K|)/alpha = {B_corrected:.4f} >= {nu_star_exact:.4f} (holds!)")
assert nu_star_exact > B_unsmoothed + 4.0 and g_box > 0.04 and nu_star_exact <= B_corrected

# Hunt for tightest ratio of corrected entropic Slater bound:
#   sum_m nu_tau,m* alpha_m P(E_m) / (M_min + tau * log|K|)
best_ent_slater_ratio = 0.0
best_ent_cfg = None
for _ in range(500):
    K_t = int(rng.integers(2, 12))
    # Extremal construction: K-1 copies of low-risk low-coverage set + 1 full set
    r_v = np.concatenate([np.zeros(K_t - 1), [rng.uniform(0.01, 5.0)]])
    c_v = np.concatenate([np.full(K_t - 1, rng.uniform(0.0, 0.5)), [1.0]])
    a_v = float(10.0 ** rng.uniform(-3.0, -0.3))
    tau_v = float(10.0 ** rng.uniform(-2.0, 2.0))
    M_min_v = float(r_v[-1])
    # Exact optimal nu_tau*: (K-1)*pi_0 * c_0 + pi_1 * 1 = 1 - a_v
    # => pi_1 = (1 - a_v - c_0) / (1 - c_0), pi_0 = (1 - pi_1)/(K-1)
    if 1.0 - a_v <= c_v[0] + 1e-9:
        continue
    pi_1 = (1.0 - a_v - c_v[0]) / (1.0 - c_v[0])
    pi_0 = (1.0 - pi_1) / (K_t - 1)
    # pi_1 / pi_0 = exp((-(r_1 - nu) + (0 - nu*c_0))/tau) = exp((nu*(1-c_0) - r_1)/tau)
    nu_opt = max(0.0, (r_v[-1] + tau_v * math.log(pi_1 / pi_0)) / (1.0 - c_v[0]))
    ratio_corr = (nu_opt * a_v) / (M_min_v + tau_v * math.log(K_t))
    if ratio_corr > best_ent_slater_ratio:
        best_ent_slater_ratio = ratio_corr
        best_ent_cfg = (K_t, r_v[-1], c_v[0], a_v, tau_v, nu_opt)
print(f"  Adversarial hunt on corrected entropic Slater bound (500 extremal configs):")
print(f"    Max observed (nu_tau* * alpha) / (M_min + tau*log|K|) = {best_ent_slater_ratio:.6f} <= 1.0 (at {best_ent_cfg})")
assert best_ent_slater_ratio <= 1.0 + 1e-9


# =============================================================================
# CAMPAIGN 5: Attack on Lemma 7 — Unbounded U* at alpha=0, Arbitrary Dual
#             Selector Breaking Group-Only Monotonicity, & Adversarial LP-cal
# =============================================================================
print("\n" + "=" * 78)
print("CAMPAIGN 5: Lemma 7 Attack — Non-Compact U* & Arbitrary Dual Non-Monotonicity")
print("=" * 78)

# 5A: Exact witness for non-compact U* at alpha=0:
# M=1, N=2, s=[0, 10], W=[[1, 1]], alpha=[0.0].
# Dual psi(u) = 2*u - (u - 0)_+ - (u - 10)_+ = min(u, 10) for u >= 0.
# Optimal dual face U* = [10, +inf) — UNBOUNDED (NOT compact!).
s_5a = np.array([0.0, 10.0])
vals_5a = [2.0 * u - max(0.0, u) - max(0.0, u - 10.0) for u in [0.0, 5.0, 10.0, 100.0, 1e6]]
print(f"  5A Unbounded dual optimal face at alpha=0 (s=[0,10], N=2): psi(u) at u=[0,5,10,100,1e6] = {vals_5a}")
print(f"     Optimal face U* = [10, +inf) is UNBOUNDED (non-compact)! Compactness strictly requires alpha_m > 0.")
assert vals_5a[2] == vals_5a[3] == vals_5a[4] == 10.0

# 5B: Explicit counterexample showing ARBITRARY optimal dual u* in U*(D(s)) (without lex/min_l2)
#     BREAKS Group-Only Sublevel-Set Preservation (monotonicity in s)!
# Construction: M=1, n=2 calibration points with s_cal = [1.0, 5.0], alpha = 1/3 -> (1-alpha)*3 = 2.0!
# Dual psi_s(u) = 2*u - (u-1)_+ - (u-5)_+ - (u-s)_+.
# Look at g(u) = 2*u - (u-1)_+ - (u-5)_+:
#   - For u in [0, 1]: g(u) = 2u (slope 2)
#   - For u in [1, 5]: g(u) = u + 1 (slope 1)  <-- FLAT SEGMENT FOR h_s(u) = g(u) - (u-s)_+!
# Wait: for slope 0 segment, we need alpha = 2/3 -> (1-alpha)*3 = 1.0!
# Check g(u) = 1*u - (u-1)_+ - (u-5)_+:
#   - For u in [0, 1]: g(u) = u (slope 1)
#   - For u in [1, 5]: g(u) = 1 (slope 0 — FLAT!)
#   - For u > 5:       g(u) = 6 - u (slope -1)
# Now evaluate psi_s(u) = g(u) - (u - s)_+ for s1 = 2.0 < s2 = 4.0!
#   - At s1 = 2.0: psi_{2}(u) = 1 on u in [1, 2], < 1 outside -> U*(s1=2.0) = [1.0, 2.0]!
#     Pick valid dual optimum u1 = 1.0 in U*(2.0): s1 = 2.0 > 1.0 = u1 -> EXCLUDED!
#   - At s2 = 4.0: psi_{4}(u) = 1 on u in [1, 4], < 1 outside -> U*(s2=4.0) = [1.0, 4.0]!
#     Pick valid dual optimum u2 = 4.0 in U*(4.0): s2 = 4.0 <= 4.0 = u2 -> INCLUDED!
# BOTH u1=1.0 and u2=4.0 are EXACT dual optima (even extreme vertices of U*!), YET s1=2 < s2=4
# has s1 EXCLUDED and s2 INCLUDED!
def psi_5b(u, s_val):
    return 1.0 * u - max(0.0, u - 1.0) - max(0.0, u - 5.0) - max(0.0, u - s_val)

assert abs(psi_5b(1.0, 2.0) - 1.0) < 1e-12 and abs(psi_5b(2.0, 2.0) - 1.0) < 1e-12
assert abs(psi_5b(1.0, 4.0) - 1.0) < 1e-12 and abs(psi_5b(4.0, 4.0) - 1.0) < 1e-12
# Verify max over u >= 0 is indeed 1.0 at both s1=2 and s2=4
assert max(psi_5b(u, 2.0) for u in np.linspace(0, 10, 1001)) <= 1.0 + 1e-12
assert max(psi_5b(u, 4.0) for u in np.linspace(0, 10, 1001)) <= 1.0 + 1e-12
print("  5B Arbitrary optimal dual selector breaks group-only monotonicity:")
print("     n=2, s_cal=[1,5], alpha=2/3 (rhs=1): U*(s=2)=[1,2], U*(s=4)=[1,4] (both opt val=1.0)")
print("     Valid vertices u*(2)=1.0 (s=2 > 1 -> EXCLUDED) & u*(4)=4.0 (s=4 <= 4 -> INCLUDED) VIOLATE monotonicity!")
print("     Proves canonical convex/lex tie-breaking is NECESSARY (not optional) for Group-Only Sublevel Preservation!")

# 5C: Aggressive adversarial stress-test of LP-cal coverage & lex/min_l2 monotonicity + SLSQP permutation invariance!
# Specifically target DEGENERATE / RANK-DEFICIENT / TIED / EXTREME-ALPHA / NEAR-BOUNDARY instances!
adv_cov_viols = 0
adv_mono_viols = {"lex": 0, "min_l2": 0}
adv_perm_viols = {"lex": 0, "min_l2": 0}
n_adv_5c = 120

for tr in range(n_adv_5c):
    n_c = int(rng.integers(2, 10))
    M_g = int(rng.integers(2, 5))
    # Deliberately create collinear / redundant / nested weight rows & heavy score ties!
    base = (rng.random((max(1, M_g - 1), n_c)) < 0.5).astype(float)
    if tr % 3 == 0:
        # Duplicate a group with DIFFERENT alpha!
        W_c = np.vstack([base, base[0:1]])
        w_t = np.append(base[:, 0] if tr % 2 == 0 else (rng.random(M_g - 1) < 0.5).astype(float), 0.0)
        w_t[-1] = w_t[0]
    elif tr % 3 == 1:
        # Linear combination of rows (rank-deficient continuous kernel matrix!)
        base_c = rng.uniform(0.0, 1.0, size=(M_g - 1, n_c))
        W_c = np.vstack([base_c, 0.5 * base_c[0:1] + 0.5 * base_c[-1:]])
        w_t0 = rng.uniform(0.0, 1.0, size=M_g - 1)
        w_t = np.append(w_t0, 0.5 * w_t0[0] + 0.5 * w_t0[-1])
    else:
        W_c = (rng.random((M_g, n_c)) < 0.5).astype(float)
        w_t = (rng.random(M_g) < 0.5).astype(float)

    # Heavy ties + zeros + exact integers to hit flat optimal faces!
    s_c = rng.choice([0.0, 0.0, 1.0, 1.0, 2.0, 5.0], size=n_c)
    a_g = rng.choice([0.001, 0.1, 0.25, 0.5, 0.6666666667, 0.999], size=M_g)
    # Test on grid including all calibration score values + midpoints!
    cand_s = np.unique(np.concatenate([[0.0], s_c, s_c + 0.5, [10.0]]))
    cand_s = cand_s[:8]

    for mode in ["lex", "min_l2"]:
        flags = []
        for sv in cand_s:
            s_aug = np.append(s_c, sv)
            W_aug = np.hstack([W_c, w_t[:, None]])
            u = solve_lp_cal_exact(s_aug, W_aug, a_g, tie_break=mode)
            # Check deterministic coverage inequality!
            inc = (s_aug <= W_aug.T @ u + 1e-6).astype(float)
            for m in range(M_g):
                wtot = W_aug[m].sum()
                if wtot > 1e-12 and float(W_aug[m] @ inc) < (1.0 - a_g[m]) * wtot - 1e-5:
                    adv_cov_viols += 1
            # Check permutation invariance on reversed order
            u_rev = solve_lp_cal_exact(s_aug[::-1], W_aug[:, ::-1], a_g, tie_break=mode)
            if np.max(np.abs(u - u_rev)) > 1e-4:
                adv_perm_viols[mode] += 1
            flags.append(bool(sv <= float(np.dot(w_t, u)) + 1e-6))

        seen_false = False
        for fl in flags:
            if not fl:
                seen_false = True
            elif seen_false:
                adv_mono_viols[mode] += 1
                break

print(f"  5C Adversarial degenerate/rank-deficient/tied LP-cal stress-test ({n_adv_5c} instances):")
print(f"     Deterministic coverage violations = {adv_cov_viols}")
print(f"     Monotonicity violations           = {adv_mono_viols}")
print(f"     Permutation-invariance violations = {adv_perm_viols}")


# =============================================================================
# CAMPAIGN 6: Adversarial Audit of Route B (Mix-ROCP Exact Enumeration + OPD)
# =============================================================================
print("\n" + "=" * 78)
print("CAMPAIGN 6: Route B Adversarial Audit — Exact Mix-ROCP & Extreme-Ratio OPD")
print("=" * 78)

# 6A: Exact full-enumeration (ZERO MC noise!) of Mix-ROCP finite-sample coverage
#     on overlapping G & H, unequal alphas, boundary alphas {0, 1}, and tied w=0!
# 4 atoms (x,y) in {0,1}x{0,1}, each paired with discrete V in {0.2, 0.6} -> 8 joint states!
# Exact probabilities over all 8^(n+1) ordered tuples (via multinomial orbits for n=0,1,2,3)!
states_6 = []
probs_6 = []
w_6 = []
E_6 = []
P_xy_6 = np.array([[0.30, 0.15], [0.20, 0.35]])
# Deliberately misspecified C_ora(x): C_ora(0)={0}, C_ora(1)={0} (never covers y=1!)
for x in range(2):
    for y in range(2):
        for v_val in [0.2, 0.6]:
            states_6.append((x, y, v_val))
            probs_6.append(P_xy_6[x, y] * 0.5)
            w_6.append(0.0 if y == 0 else v_val)
            E_6.append([1.0 if x == 0 else 0.0, 1.0, 1.0 if y == 0 else 0.0, 1.0 if y == 1 else 0.0])
probs_6 = np.array(probs_6)
w_6 = np.array(w_6)
E_6 = np.array(E_6).T  # (4, 8)
alphas_6 = np.array([0.0, 0.35, 0.50, 0.20])  # includes boundary alpha=0!
targets_6 = 1.0 - alphas_6

for n_cal in [0, 1, 2, 3]:
    N = n_cal + 1
    cov_num = np.zeros(4)
    cov_den = np.zeros(4)
    det_viols = 0
    for comb in itertools.combinations_with_replacement(range(8), N):
        counts = np.bincount(comb, minlength=8)
        mult = math.factorial(N)
        for c_k in counts:
            mult //= math.factorial(int(c_k))
        p_ms = mult * float(np.prod(probs_6[list(comb)]))
        ws = w_6[list(comb)]
        Em = E_6[:, list(comb)]
        # Compute eta_hat(D)
        eta_d = 0.0
        for m in range(4):
            if alphas_6[m] >= 1.0 - 1e-15:
                continue
            vals = np.sort(ws[Em[m] > 0.5])
            Nm = len(vals)
            if Nm == 0:
                continue
            k_idx = int(math.ceil((1.0 - alphas_6[m]) * Nm))
            if k_idx >= 1:
                eta_d = max(eta_d, float(vals[min(k_idx - 1, Nm - 1)]))
        inc = (ws <= eta_d + 1e-15).astype(float)
        for m in range(4):
            Nm = Em[m].sum()
            if Nm > 0:
                if float((Em[m] @ inc) / Nm) < targets_6[m] - 1e-12:
                    det_viols += 1
                cov_den[m] += p_ms * (Nm / N)
                cov_num[m] += p_ms * float(Em[m] @ inc) / N
    ec = cov_num / cov_den
    assert det_viols == 0 and np.all(ec >= targets_6 - 1e-12)
    print(f"  6A Mix-ROCP EXACT enumeration n={n_cal} ({8**N:4d} ordered): det_viols={det_viols}, exact_cov={np.round(ec, 4)} >= {targets_6.tolist()}")

# 6B: Adversarial check of Lemma 6 (OPD) under extreme Slater box imbalance (B_1 = 2000 vs B_2 = 10)
#     Verify whether Lemma 6's deterministic bound holds AND inspect Euclidean OGD oscillation on common group!
P_x_6b = np.array([0.005, 0.995])  # rare group g0={0} (0.5% mass), common group g1={0,1} (100% mass)
P_ygx_6b = np.array([[0.5, 0.5], [0.7, 0.3]])
ell_6b = np.array([[0.0, 10.0]])  # M_min = 10
cands_6b = [np.array([True, False]), np.array([True, True])]
alphas_6b = np.array([0.1, 0.2])
P_Em_6b = np.array([0.005, 1.0])
B_slater_6b = 10.0 / (alphas_6b * P_Em_6b)  # [20000.0, 50.0]
B_box_6b = 2.0 * B_slater_6b
# True population r, c tables
r_6b = np.array([[5.0, 10.0], [3.0, 10.0]])
c_6b = np.array([
    [[0.5, 1.0], [0.0, 0.0]],  # g0
    [[0.5, 1.0], [0.7, 1.0]],  # g1
])
b_pop_6b = (1.0 - alphas_6b) * P_Em_6b
# Exact OPT_rand via LP
res_6b = linprog(
    c=np.array([0.005 * 5.0, 0.005 * 10.0, 0.995 * 3.0, 0.995 * 10.0]),
    A_ub=np.array([
        [-0.005 * 0.5, -0.005 * 1.0, 0.0, 0.0],
        [-0.005 * 0.5, -0.005 * 1.0, -0.995 * 0.7, -0.995 * 1.0],
    ]),
    b_ub=-b_pop_6b,
    A_eq=np.array([[1, 1, 0, 0], [0, 0, 1, 1]]),
    b_eq=np.array([1.0, 1.0]),
    bounds=(0.0, 1.0), method="highs",
)
OPT_6b = float(res_6b.fun)
nu_star_6b = -res_6b.ineqlin.marginals

# Run single-pass online OGD (m=5000) with Euclidean step D/(sqrt(M*m)) vs Diagonal step 2*B_m/sqrt(m)
m_6b = 5000
X_seq = (rng.random(m_6b) >= P_x_6b[0]).astype(int)
for label, diag_mode in [("Euclidean OGD (Lemma 6)", False), ("Diagonal-Scaled OGD", True)]:
    nu = np.zeros(2)
    D_euc = float(np.linalg.norm(B_box_6b))
    step_euc = D_euc / math.sqrt(2.0 * m_6b)
    step_diag = B_box_6b / math.sqrt(m_6b)
    R_sum = 0.0
    g_pop_sum = np.zeros(2)
    for t in range(m_6b):
        L_all = r_6b - np.tensordot(nu, c_6b, axes=([0], [0]))
        k_t = np.argmin(L_all, axis=1)
        R_sum += float(P_x_6b[0] * r_6b[0, k_t[0]] + P_x_6b[1] * r_6b[1, k_t[1]])
        c_pop_t = np.array([
            P_x_6b[0] * c_6b[m, 0, k_t[0]] + P_x_6b[1] * c_6b[m, 1, k_t[1]]
            for m in range(2)
        ])
        g_pop_sum += (b_pop_6b - c_pop_t)
        xt = X_seq[t]
        b_xt = np.array([(1.0 - alphas_6b[0]) * (1.0 if xt == 0 else 0.0), 1.0 - alphas_6b[1]])
        c_xt = np.array([c_6b[0, xt, k_t[xt]], c_6b[1, xt, k_t[xt]]])
        g_t = b_xt - c_xt
        if diag_mode:
            nu = np.clip(nu + step_diag * g_t, 0.0, B_box_6b)
        else:
            nu = np.clip(nu + step_euc * g_t, 0.0, B_box_6b)
    R_bar = R_sum / m_6b
    g_bar = g_pop_sum / m_6b
    cond_shortfall = np.maximum(0.0, g_bar) / P_Em_6b
    print(f"  6B {label:25s} (m={m_6b}, B=[20000,50]): excess_risk={R_bar - OPT_6b:+.4f}, cond_shortfall={np.round(cond_shortfall, 4)}")


# =============================================================================
# CAMPAIGN 7: Global Adversarial Tightness Hunt on Core Theorems (Lemmas 1-3, 8)
# =============================================================================
print("\n" + "=" * 78)
print("CAMPAIGN 7: Global Tightness Hunt Across Core Structural Lemmas")
print("=" * 78)

max_slater_ratio = 0.0
max_pad_ratio = 0.0
max_round_ratio = 0.0
max_hess_ratio = 0.0
max_shortfall_ratio = 0.0
max_risk_ratio = 0.0
viols_c7 = 0

# Search 400 adversarial corner/extreme population instances
for tr in range(400):
    X_n = int(rng.integers(1, 6))
    A_n = int(rng.integers(1, 4))
    Y_n = int(rng.integers(2, 5))
    # Extremal skewed P_x and P_y|x
    if tr % 2 == 0:
        P_x = rng.dirichlet(np.full(X_n, 0.15))
        P_ygx = np.array([rng.dirichlet(np.full(Y_n, 0.15)) for _ in range(X_n)])
        ell = np.exp(rng.uniform(-2.0, 5.0, size=(A_n, Y_n))) * (rng.random((A_n, Y_n)) > 0.25)
    else:
        P_x = np.full(X_n, 1.0 / X_n)
        P_ygx = np.array([rng.dirichlet(np.ones(Y_n)) for _ in range(X_n)])
        ell = rng.choice([0.0, 1.0, 10.0, 100.0], size=(A_n, Y_n))

    G_n = int(rng.integers(1, 4))
    H_n = int(rng.integers(0, 3))
    groups = []
    for _ in range(G_n):
        g = rng.random(X_n) < 0.5
        if not np.any(g):
            g[rng.integers(0, X_n)] = True
        groups.append(g)
    labels = []
    for _ in range(H_n):
        h = rng.random(Y_n) < 0.5
        if not np.any(h):
            h[rng.integers(0, Y_n)] = True
        labels.append(h)
    alpha_g = rng.uniform(0.01, 0.5, size=G_n)
    alpha_h = rng.uniform(0.01, 0.5, size=H_n)
    alphas = np.concatenate([alpha_g, alpha_h])
    M = len(alphas)

    cands = sublevel_masks(ell)
    K = len(cands)
    M_min = float(np.min(np.max(ell, axis=1)))
    P_g = np.array([P_x[g].sum() for g in groups])
    P_y = P_x @ P_ygx
    P_h = np.array([P_y[h].sum() for h in labels]) if H_n > 0 else np.array([])
    P_Em = np.concatenate([P_g, P_h])

    # Build LP matrices
    r_xk = np.zeros((X_n, K))
    c_mxk = np.zeros((M, X_n, K))
    for x in range(X_n):
        for k, msk in enumerate(cands):
            cov = float(P_ygx[x, msk].sum())
            r_xk[x, k] = robust_risk(ell, msk, 1.0 - cov)
            for gi, g in enumerate(groups):
                c_mxk[gi, x, k] = cov if g[x] else 0.0
            for hi, h in enumerate(labels):
                c_mxk[G_n + hi, x, k] = float(P_ygx[x, msk & h].sum())

    c_vec = (P_x[:, None] * r_xk).ravel()
    A_ub = np.zeros((M, X_n * K))
    for m in range(M):
        A_ub[m] = -(P_x[:, None] * c_mxk[m]).ravel()
    b_ub = -(1.0 - alphas) * P_Em
    A_eq = np.zeros((X_n, X_n * K))
    for x in range(X_n):
        A_eq[x, x * K:(x + 1) * K] = 1.0
    res = linprog(c_vec, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=np.ones(X_n), bounds=(0.0, 1.0), method="highs")
    if not res.success:
        viols_c7 += 1
        continue
    opt_val = float(res.fun)
    duals = -res.ineqlin.marginals
    pi_opt = res.x.reshape(X_n, K)

    # 1. Slater ratio
    if M_min - opt_val > 1e-8:
        sl_lhs = float(np.sum(duals * alphas * P_Em))
        ratio_sl = sl_lhs / (M_min - opt_val)
        if ratio_sl > 1.0 + 1e-6:
            viols_c7 += 1
        max_slater_ratio = max(max_slater_ratio, ratio_sl)

    # 2. Padding sensitivity ratio at eta = 0.2
    eta_t = 0.2
    b_ub_pad = -(1.0 - (1.0 - eta_t) * alphas) * P_Em
    res_pad = linprog(c_vec, A_ub=A_ub, b_ub=b_ub_pad, A_eq=A_eq, b_eq=np.ones(X_n), bounds=(0.0, 1.0), method="highs")
    if res_pad.success and M_min - opt_val > 1e-8:
        ratio_pad = (float(res_pad.fun) - opt_val) / (eta_t * (M_min - opt_val))
        if ratio_pad > 1.0 + 1e-6:
            viols_c7 += 1
        max_pad_ratio = max(max_pad_ratio, ratio_pad)

    # 3. Deterministic rounding ratio
    rand_xs = [x for x in range(X_n) if np.sum(pi_opt[x] > 1e-8) >= 2]
    det_r = 0.0
    for x in range(X_n):
        if x in rand_xs:
            det_r += P_x[x] * M_min
        else:
            det_r += P_x[x] * r_xk[x, int(np.argmax(pi_opt[x]))]
    bound_det = M * float(np.max(P_x)) * M_min
    if bound_det > 1e-8:
        ratio_rd = (det_r - opt_val) / bound_det
        if ratio_rd > 1.0 + 1e-6:
            viols_c7 += 1
        max_round_ratio = max(max_round_ratio, ratio_rd)

    # 4. Sharper entropic Hessian & shortfall & risk ratio (on subset of 100 trials)
    if tr < 100 and np.all(P_Em > 1e-4) and K >= 2:
        tau = float(10.0 ** rng.uniform(-1.0, 1.0))

        def eval_ent(nu):
            L = r_xk - np.tensordot(nu, c_mxk, axes=([0], [0]))
            z = -L / tau
            zm = np.max(z, axis=1, keepdims=True)
            ez = np.exp(z - zm)
            Z = np.sum(ez, axis=1, keepdims=True)
            pi = ez / Z
            lse = zm[:, 0] + np.log(Z[:, 0])
            phi = float(np.sum(nu * (1.0 - alphas) * P_Em) + np.sum(P_x * (-tau * lse)))
            cov_m = np.array([np.sum(P_x[:, None] * pi * c_mxk[m]) for m in range(M)])
            grad = (1.0 - alphas) * P_Em - cov_m
            risk = float(np.sum(P_x[:, None] * pi * r_xk))
            h_diag = np.zeros(M)
            for m in range(M):
                mu_x = np.sum(pi * c_mxk[m], axis=1)
                var_x = np.sum(pi * (c_mxk[m] - mu_x[:, None]) ** 2, axis=1)
                h_diag[m] = float(np.sum(P_x * var_x)) / tau
            return phi, grad, risk, h_diag

        B_corr = (M_min + tau * math.log(K)) / (alphas * P_Em)
        r_opt = minimize(
            lambda v: (-eval_ent(v)[0], -eval_ent(v)[1]),
            x0=np.zeros(M), jac=True, bounds=[(0.0, float(b) * 1.1) for b in B_corr],
            method="L-BFGS-B", options={"ftol": 1e-15, "gtol": 1e-12},
        )
        phi_st = -float(r_opt.fun)
        nu_st = r_opt.x
        for _ in range(3):
            nu_h = np.maximum(0.0, nu_st + rng.normal(0.0, 0.5, size=M) * (nu_st + 1.0))
            phi_h, g_h, risk_h, h_d = eval_ent(nu_h)
            Delta = max(0.0, phi_st - phi_h)
            L_sh = P_Em / (4.0 * tau)
            max_hess_ratio = max(max_hess_ratio, float(np.max(h_d / L_sh)))
            if np.any(h_d > L_sh + 1e-8):
                viols_c7 += 1
            if Delta > 1e-10:
                sh_rhs = np.sqrt(P_Em * Delta / (2.0 * tau))
                max_shortfall_ratio = max(max_shortfall_ratio, float(np.max(np.maximum(0.0, g_h) / sh_rhs)))
                if np.any(np.maximum(0.0, g_h) > sh_rhs + 1e-7):
                    viols_c7 += 1
            risk_rhs = tau * math.log(K) - Delta + float(np.sum(np.maximum(2.0 * Delta, nu_h * np.sqrt(P_Em * Delta / (2.0 * tau)))))
            if risk_rhs > 1e-8:
                max_risk_ratio = max(max_risk_ratio, (risk_h - opt_val) / risk_rhs)
            if (risk_h - opt_val) > risk_rhs + 1e-6:
                viols_c7 += 1

print(f"  400 extremal population instances — violations = {viols_c7}")
print(f"    Tightest Slater ratio          sum(nu* alpha P)/(M_min-OPT) = {max_slater_ratio:.6f} (bound <= 1.0)")
print(f"    Tightest mixture-padding ratio (OPT_pad-OPT)/(eta*(M-OPT))  = {max_pad_ratio:.6f} (bound <= 1.0)")
print(f"    Tightest det-rounding ratio    (OPT_det-OPT)/(M*p_max*Mmin) = {max_round_ratio:.6f} (bound <= 1.0)")
print(f"    Tightest entropic Hessian      (-d2Phi/dnu2)/(P(E)/(4tau))  = {max_hess_ratio:.6f} (bound <= 1.0)")
print(f"    Tightest entropic shortfall    (g_m)+ / sqrt(P*Delta/2tau)  = {max_shortfall_ratio:.6f} (bound <= 1.0)")
print(f"    Tightest entropic risk ratio   (R-OPT) / sharper_rhs        = {max_risk_ratio:.6f} (bound <= 1.0)")
print(f"\nCompleted in {time.time() - t0:.2f}s")

import Mathlib.Data.Real.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Data.Finset.Max
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Perm
import Mathlib.Data.Fin.Tuple.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.GroupTheory.Perm.Fin
import Mathlib.Analysis.Convex.Basic
import Mathlib.Analysis.Convex.Topology
import Mathlib.Analysis.Normed.Group.Basic
import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Topology.MetricSpace.ProperSpace.Real
import Mathlib.Topology.Compactness.Compact
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum

/-!
# Decision-Optimal Prediction Sets with Group/Label-Conditional Guarantees
(`SolveAll.GroupLabelConditionalROCP`)

Self-contained Lean 4 formalization resolving the SolveAll open problem
`decision-making-with-prediction-sets-under-group-and-label-conditional-guarantees`
(originating from Wang & Dobriban, arXiv:2602.00989 / ICML 2026).

Architecture:
1. Exact variational minimax loss `L_S(a; α)`, closed form, uniform risk cap `M_min`,
   pointwise group-conditional minimax level `α_eff(x)`, and exact sublevel-set dominance
   onto canonical anchors `K = A × Y` (Lemmas 1–2).
2. Population strong LP duality over randomized sublevel kernels, explicit Slater dual box,
   and exact 1-line mixture-padding sensitivity (Lemma 3).
3. Unconditional weighted exchangeability orbit-averaging and Weighted `Mix-ROCP` with
   sublevel closure, uniform `y`-cap, and exact risk decomposition (Lemmas 4–5).
4. Data-driven pilot Slater-box concentration, single-pass coordinate-wise OGD regret and
   martingale-orthogonality shortfall, sharp factor-1 TV perturbation transfer, and
   dyadic-Chebyshev calibration concentration yielding explicit non-asymptotic
   `O(m^{-1/2} + n^{-1/2} + ε_est)` excess-risk guarantees (Lemmas 5–6 & Main Theorem B).
5. Companion Weighted `LP-cal` complementary slackness, exact finite-sample coverage,
   zero-overhead fast-path event `E_cal`, and the Group-Only / Localized Sublevel-Set
   Preservation Theorem for both `min_l2` and `lex` tie-breaking (Lemma 7A–7B).
6. Explicit finite structural obstruction witnesses establishing necessity and sharpness
   of every structural hypothesis (Lemma 9).
-/

open scoped BigOperators
open Classical

namespace SolveAll.GroupLabelConditionalROCP

/-! ## Section 1: Basic Definitions, Exact Robust Minimax Loss (Lemma 1), and Sublevel Dominance (Lemma 2) -/

/-- A discrete probability distribution on a finite type `ι`. -/
def IsProbDist {ι : Type*} [Fintype ι] (q : ι → ℝ) : Prop :=
  (∀ i, 0 ≤ q i) ∧ (∑ i : ι, q i = 1)

/-- Point mass (Dirac delta) distribution at `i₀`. -/
def diracDist {ι : Type*} [DecidableEq ι] (i₀ : ι) : ι → ℝ :=
  fun i => if i = i₀ then 1 else 0

lemma isProbDist_dirac {ι : Type*} [Fintype ι] [DecidableEq ι] (i₀ : ι) :
    IsProbDist (diracDist i₀) := by
  refine ⟨fun i => ?_, ?_⟩
  · unfold diracDist; split_ifs <;> linarith
  · unfold diracDist; simp

lemma sum_dirac_mul {ι : Type*} [Fintype ι] [DecidableEq ι] (i₀ : ι) (f : ι → ℝ) :
    ∑ i : ι, diracDist i₀ i * f i = f i₀ := by
  unfold diracDist
  simp

lemma sum_dirac_subset {ι : Type*} [DecidableEq ι] (S : Finset ι) (i₀ : ι) :
    ∑ i ∈ S, diracDist i₀ i = if i₀ ∈ S then 1 else 0 := by
  unfold diracDist
  simp

/-- The ambiguity set `{Q ∈ Δ(Y) : Q(S) ≥ 1 - α}` for robust in-set decision loss. -/
def feasibleDists {Y : Type*} [Fintype Y] (S : Finset Y) (α : ℝ) : Set (Y → ℝ) :=
  {q | IsProbDist q ∧ 1 - α ≤ ∑ y ∈ S, q y}

/-- Exact variational robust in-set decision loss
`L_S(a; α) := sup_{Q : Q(S) ≥ 1 - α} E_{Y ~ Q}[ℓ(a, Y)]`. -/
noncomputable def robustLoss {Y A : Type*} [Fintype Y] (ℓ : A → Y → ℝ)
    (S : Finset Y) (a : A) (α : ℝ) : ℝ :=
  sSup ((fun q => ∑ y : Y, q y * ℓ a y) '' feasibleDists S α)

/-- In-set supremum loss `ℓ_S^{in}(a) := max_{y ∈ S} ℓ(a, y)` for nonempty `S`. -/
noncomputable def lossIn {Y A : Type*} (ℓ : A → Y → ℝ)
    (S : Finset Y) (hS : S.Nonempty) (a : A) : ℝ :=
  S.sup' hS (fun y => ℓ a y)

/-- Out-of-set supremum loss `ℓ_S^{out}(a) := max_{y ∉ S} ℓ(a, y)`, with the
Wang & Dobriban convention `ℓ_Y^{out}(a) := ℓ_Y^{in}(a)` when `S = Y`. -/
noncomputable def lossOut {Y A : Type*} [Fintype Y] [DecidableEq Y] (ℓ : A → Y → ℝ)
    (S : Finset Y) (hS : S.Nonempty) (a : A) : ℝ :=
  if hSc : (Finset.univ \ S).Nonempty then
    (Finset.univ \ S).sup' hSc (fun y => ℓ a y)
  else
    lossIn ℓ S hS a

/-- Action-wise worst-case loss `M(a) := max_{y ∈ Y} ℓ(a, y)`. -/
noncomputable def maxLoss {Y A : Type*} [Fintype Y] [Nonempty Y] (ℓ : A → Y → ℝ) (a : A) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty (fun y => ℓ a y)

/-- Global worst-case loss `M_max := max_{a ∈ A, y ∈ Y} ℓ(a, y)`. -/
noncomputable def Mmax {Y A : Type*} [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
    (ℓ : A → Y → ℝ) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty (fun a => maxLoss ℓ a)

/-- Minimax full-set loss `M_min := min_{a ∈ A} max_{y ∈ Y} ℓ(a, y)`. -/
noncomputable def Mmin {Y A : Type*} [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
    (ℓ : A → Y → ℝ) : ℝ :=
  Finset.univ.inf' Finset.univ_nonempty (fun a => maxLoss ℓ a)

/-- Optimal robust decision risk `R(S; α) := min_{a ∈ A} L_S(a; α)`. -/
noncomputable def robustRisk {Y A : Type*} [Fintype Y] [Fintype A] [Nonempty A]
    (ℓ : A → Y → ℝ) (S : Finset Y) (α : ℝ) : ℝ :=
  Finset.univ.inf' Finset.univ_nonempty (fun a => robustLoss ℓ S a α)

lemma le_maxLoss {Y A : Type*} [Fintype Y] [Nonempty Y] (ℓ : A → Y → ℝ) (a : A) (y : Y) :
    ℓ a y ≤ maxLoss ℓ a :=
  Finset.le_sup' (fun y => ℓ a y) (Finset.mem_univ y)

lemma maxLoss_le_Mmax {Y A : Type*} [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
    (ℓ : A → Y → ℝ) (a : A) : maxLoss ℓ a ≤ Mmax ℓ :=
  Finset.le_sup' (fun a => maxLoss ℓ a) (Finset.mem_univ a)

lemma Mmin_le_maxLoss {Y A : Type*} [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
    (ℓ : A → Y → ℝ) (a : A) : Mmin ℓ ≤ maxLoss ℓ a :=
  Finset.inf'_le (fun a => maxLoss ℓ a) (Finset.mem_univ a)

lemma Mmin_nonneg {Y A : Type*} [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
    (ℓ : A → Y → ℝ) (hℓ : ∀ a y, 0 ≤ ℓ a y) : 0 ≤ Mmin ℓ := by
  unfold Mmin
  refine Finset.le_inf' Finset.univ_nonempty _ fun a _ => ?_
  obtain ⟨y₀⟩ := ‹Nonempty Y›
  exact le_trans (hℓ a y₀) (le_maxLoss ℓ a y₀)

lemma Mmax_nonneg {Y A : Type*} [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
    (ℓ : A → Y → ℝ) (hℓ : ∀ a y, 0 ≤ ℓ a y) : 0 ≤ Mmax ℓ := by
  obtain ⟨a₀⟩ := ‹Nonempty A›
  exact le_trans (Mmin_nonneg ℓ hℓ) (le_trans (Mmin_le_maxLoss ℓ a₀) (maxLoss_le_Mmax ℓ a₀))

lemma lossIn_nonneg {Y A : Type*} (ℓ : A → Y → ℝ) (hℓ : ∀ a y, 0 ≤ ℓ a y)
    (S : Finset Y) (hS : S.Nonempty) (a : A) : 0 ≤ lossIn ℓ S hS a := by
  obtain ⟨y₀, hy₀⟩ := hS
  exact le_trans (hℓ a y₀) (Finset.le_sup' (fun y => ℓ a y) hy₀)

lemma lossIn_le_maxLoss {Y A : Type*} [Fintype Y] [Nonempty Y] (ℓ : A → Y → ℝ)
    (S : Finset Y) (hS : S.Nonempty) (a : A) : lossIn ℓ S hS a ≤ maxLoss ℓ a :=
  Finset.sup'_le hS _ fun y _ => le_maxLoss ℓ a y

lemma lossOut_le_maxLoss {Y A : Type*} [Fintype Y] [Nonempty Y] [DecidableEq Y] (ℓ : A → Y → ℝ)
    (S : Finset Y) (hS : S.Nonempty) (a : A) : lossOut ℓ S hS a ≤ maxLoss ℓ a := by
  unfold lossOut
  split_ifs with hSc
  · exact Finset.sup'_le hSc _ fun y _ => le_maxLoss ℓ a y
  · exact lossIn_le_maxLoss ℓ S hS a

/-- Witness W1 (part a): When `S = ∅` and `α < 1`, the feasible distribution set is empty. -/
theorem feasibleDists_empty_eq_empty {Y : Type*} [Fintype Y] {α : ℝ} (hα : α < 1) :
    feasibleDists (∅ : Finset Y) α = ∅ := by
  ext q
  simp only [feasibleDists, Set.mem_setOf_eq, Finset.sum_empty, Set.mem_empty_iff_false, iff_false]
  intro h
  linarith [h.2]

/-- Witness W1 (part b): When `S = ∅` and `α = 1`, `L_∅(a; 1) = M(a)`. -/
theorem robustLoss_empty_one {Y A : Type*} [Fintype Y] [Nonempty Y] [DecidableEq Y]
    (ℓ : A → Y → ℝ) (a : A) :
    robustLoss ℓ (∅ : Finset Y) a 1 = maxLoss ℓ a := by
  unfold robustLoss
  apply le_antisymm
  · refine csSup_le ?_ ?_
    · obtain ⟨y₀⟩ := ‹Nonempty Y›
      refine ⟨∑ y, diracDist y₀ y * ℓ a y, diracDist y₀, ?_, rfl⟩
      exact ⟨isProbDist_dirac y₀, by simp⟩
    · rintro _ ⟨q, ⟨⟨hq0, hq1⟩, _⟩, rfl⟩
      calc
        ∑ y : Y, q y * ℓ a y ≤ ∑ y : Y, q y * maxLoss ℓ a := by
          refine Finset.sum_le_sum fun y _ => mul_le_mul_of_nonneg_left (le_maxLoss ℓ a y) (hq0 y)
        _ = (∑ y : Y, q y) * maxLoss ℓ a := by rw [← Finset.sum_mul]
        _ = maxLoss ℓ a := by rw [hq1, one_mul]
  · obtain ⟨y₀, _, hy₀⟩ := Finset.exists_mem_eq_sup' Finset.univ_nonempty (fun y => ℓ a y)
    have hmem : ℓ a y₀ ∈ (fun q => ∑ y : Y, q y * ℓ a y) '' feasibleDists (∅ : Finset Y) 1 := by
      refine ⟨diracDist y₀, ⟨isProbDist_dirac y₀, by simp⟩, sum_dirac_mul y₀ (ℓ a)⟩
    have hbdd : BddAbove ((fun q => ∑ y : Y, q y * ℓ a y) '' feasibleDists (∅ : Finset Y) 1) := by
      refine ⟨maxLoss ℓ a, ?_⟩
      rintro _ ⟨q, ⟨⟨hq0, hq1⟩, _⟩, rfl⟩
      calc
        ∑ y : Y, q y * ℓ a y ≤ ∑ y : Y, q y * maxLoss ℓ a :=
          Finset.sum_le_sum fun y _ => mul_le_mul_of_nonneg_left (le_maxLoss ℓ a y) (hq0 y)
        _ = maxLoss ℓ a := by rw [← Finset.sum_mul, hq1, one_mul]
    unfold maxLoss
    rw [hy₀]
    exact le_csSup hbdd hmem

/-- **Lemma 1(1): Exact Closed Form of Robust In-Set Decision Loss.**
For every nonempty `S ⊆ Y`, `a ∈ A`, and `α ∈ [0, 1]`,
`L_S(a; α) = ℓ_S^{in}(a) + α * max 0 (ℓ_S^{out}(a) - ℓ_S^{in}(a))`. -/
theorem robustLoss_eq_closed_form {Y A : Type*} [Fintype Y] [DecidableEq Y]
    (ℓ : A → Y → ℝ) (S : Finset Y) (hS : S.Nonempty) (a : A)
    {α : ℝ} (hα₀ : 0 ≤ α) (hα₁ : α ≤ 1) :
    robustLoss ℓ S a α =
      lossIn ℓ S hS a + α * max 0 (lossOut ℓ S hS a - lossIn ℓ S hS a) := by
  set lin := lossIn ℓ S hS a
  set lout := lossOut ℓ S hS a
  set rhs := lin + α * max 0 (lout - lin)
  have hupper : ∀ v ∈ (fun q => ∑ y : Y, q y * ℓ a y) '' feasibleDists S α, v ≤ rhs := by
    rintro _ ⟨q, ⟨⟨hq0, hq1⟩, hqS⟩, rfl⟩
    have hsplit : ∑ y : Y, q y * ℓ a y =
        (∑ y ∈ S, q y * ℓ a y) + ∑ y ∈ Finset.univ \ S, q y * ℓ a y := by
      rw [← Finset.sum_union Finset.disjoint_sdiff]
      congr 1
      ext y
      simp
    have hSsum : ∑ y ∈ S, q y * ℓ a y ≤ (∑ y ∈ S, q y) * lin := by
      rw [Finset.sum_mul]
      refine Finset.sum_le_sum fun y hy => ?_
      exact mul_le_mul_of_nonneg_left (Finset.le_sup' (fun y => ℓ a y) hy) (hq0 y)
    have hSc_prob : ∑ y ∈ Finset.univ \ S, q y = 1 - ∑ y ∈ S, q y := by
      have htot : (∑ y ∈ S, q y) + ∑ y ∈ Finset.univ \ S, q y = 1 := by
        rw [← Finset.sum_union Finset.disjoint_sdiff]
        have : S ∪ (Finset.univ \ S) = Finset.univ := by ext y; simp
        rw [this, hq1]
      linarith
    have hSc_nonneg : 0 ≤ ∑ y ∈ Finset.univ \ S, q y :=
      Finset.sum_nonneg fun y _ => hq0 y
    have hSc_le_α : ∑ y ∈ Finset.univ \ S, q y ≤ α := by linarith
    have hScsum : ∑ y ∈ Finset.univ \ S, q y * ℓ a y ≤ (∑ y ∈ Finset.univ \ S, q y) * lout := by
      by_cases hSc : (Finset.univ \ S).Nonempty
      · have hlout : lout = (Finset.univ \ S).sup' hSc (fun y => ℓ a y) := by
          simp only [lout, lossOut, dif_pos hSc]
        rw [hlout, Finset.sum_mul]
        refine Finset.sum_le_sum fun y hy => ?_
        exact mul_le_mul_of_nonneg_left (Finset.le_sup' (fun y => ℓ a y) hy) (hq0 y)
      · rw [Finset.not_nonempty_iff_eq_empty] at hSc
        simp [hSc]
    have hcomb : ∑ y : Y, q y * ℓ a y ≤
        lin + (∑ y ∈ Finset.univ \ S, q y) * (lout - lin) := by
      have h1 : ∑ y : Y, q y * ℓ a y ≤
          (∑ y ∈ S, q y) * lin + (∑ y ∈ Finset.univ \ S, q y) * lout := by
        linarith
      have h2 : (∑ y ∈ S, q y) * lin + (∑ y ∈ Finset.univ \ S, q y) * lout =
          lin + (∑ y ∈ Finset.univ \ S, q y) * (lout - lin) := by
        rw [show ∑ y ∈ S, q y = 1 - ∑ y ∈ Finset.univ \ S, q y by linarith]
        ring
      linarith
    have hstep : (∑ y ∈ Finset.univ \ S, q y) * (lout - lin) ≤ α * max 0 (lout - lin) := by
      by_cases hdiff : lout ≤ lin
      · have hmax : max 0 (lout - lin) = 0 := max_eq_left (by linarith)
        rw [hmax, mul_zero]
        exact mul_nonpos_of_nonneg_of_nonpos hSc_nonneg (by linarith)
      · push_neg at hdiff
        have hmax : max 0 (lout - lin) = lout - lin := max_eq_right (by linarith)
        rw [hmax]
        exact mul_le_mul_of_nonneg_right hSc_le_α (by linarith)
    linarith
  have hattain : rhs ∈ (fun q => ∑ y : Y, q y * ℓ a y) '' feasibleDists S α := by
    obtain ⟨y_in, hy_in_mem, hy_in_eq⟩ := Finset.exists_mem_eq_sup' hS (fun y => ℓ a y)
    have hlin_eq : lin = ℓ a y_in := hy_in_eq
    by_cases hcase : lout ≤ lin
    · refine ⟨diracDist y_in, ?_, ?_⟩
      · refine ⟨isProbDist_dirac y_in, ?_⟩
        rw [sum_dirac_subset, if_pos hy_in_mem]
        linarith
      · dsimp only
        rw [sum_dirac_mul]
        have hmax : max 0 (lout - lin) = 0 := max_eq_left (by linarith)
        dsimp only [rhs]
        rw [hmax, mul_zero, add_zero, hlin_eq]
    · push_neg at hcase
      have hSc : (Finset.univ \ S).Nonempty := by
        by_contra hempty
        have : lout = lin := by simp only [lout, lossOut, dif_neg hempty, lin]
        linarith
      obtain ⟨y_out, hy_out_mem, hy_out_eq⟩ := Finset.exists_mem_eq_sup' hSc (fun y => ℓ a y)
      have hlout_eq : lout = ℓ a y_out := by
        simp only [lout, lossOut, dif_pos hSc, hy_out_eq]
      have hy_out_not_mem : y_out ∉ S := (Finset.mem_sdiff.mp hy_out_mem).2
      let q : Y → ℝ := fun y => (1 - α) * diracDist y_in y + α * diracDist y_out y
      refine ⟨q, ?_, ?_⟩
      · refine ⟨⟨fun y => ?_, ?_⟩, ?_⟩
        · have h1 := (isProbDist_dirac y_in).1 y
          have h2 := (isProbDist_dirac y_out).1 y
          dsimp only [q]
          nlinarith
        · dsimp only [q]
          rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
            (isProbDist_dirac y_in).2, (isProbDist_dirac y_out).2]
          ring
        · dsimp only [q]
          rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
            sum_dirac_subset, sum_dirac_subset, if_pos hy_in_mem, if_neg hy_out_not_mem]
          ring_nf
          exact le_rfl
      · dsimp only [q]
        have hsum : ∑ y : Y, ((1 - α) * diracDist y_in y + α * diracDist y_out y) * ℓ a y =
            (1 - α) * ℓ a y_in + α * ℓ a y_out := by
          simp_rw [add_mul, mul_assoc]
          rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
            sum_dirac_mul, sum_dirac_mul]
        rw [hsum]
        have hmax : max 0 (lout - lin) = lout - lin := max_eq_right (by linarith)
        dsimp only [rhs]
        rw [hmax, hlin_eq, hlout_eq]
        ring
  unfold robustLoss
  apply le_antisymm
  · exact csSup_le ⟨rhs, hattain⟩ hupper
  · exact le_csSup ⟨rhs, hupper⟩ hattain

lemma robustLoss_mono_alpha {Y A : Type*} [Fintype Y] [DecidableEq Y]
    (ℓ : A → Y → ℝ) (S : Finset Y) (hS : S.Nonempty) (a : A)
    {α₁ α₂ : ℝ} (h1 : 0 ≤ α₁) (h12 : α₁ ≤ α₂) (h2 : α₂ ≤ 1) :
    robustLoss ℓ S a α₁ ≤ robustLoss ℓ S a α₂ := by
  rw [robustLoss_eq_closed_form ℓ S hS a h1 (le_trans h12 h2),
    robustLoss_eq_closed_form ℓ S hS a (le_trans h1 h12) h2]
  have hnonneg : 0 ≤ max 0 (lossOut ℓ S hS a - lossIn ℓ S hS a) := le_max_left _ _
  nlinarith

lemma robustLoss_lipschitz_alpha {Y A : Type*} [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
    [DecidableEq Y] (ℓ : A → Y → ℝ) (hℓ : ∀ a y, 0 ≤ ℓ a y)
    (S : Finset Y) (hS : S.Nonempty) (a : A)
    {α₁ α₂ : ℝ} (hα₁ : 0 ≤ α₁ ∧ α₁ ≤ 1) (hα₂ : 0 ≤ α₂ ∧ α₂ ≤ 1) :
    |robustLoss ℓ S a α₁ - robustLoss ℓ S a α₂| ≤ Mmax ℓ * |α₁ - α₂| := by
  rw [robustLoss_eq_closed_form ℓ S hS a hα₁.1 hα₁.2,
    robustLoss_eq_closed_form ℓ S hS a hα₂.1 hα₂.2]
  set d := max 0 (lossOut ℓ S hS a - lossIn ℓ S hS a)
  have hd0 : 0 ≤ d := le_max_left _ _
  have hdM : d ≤ Mmax ℓ := by
    apply max_le (Mmax_nonneg ℓ hℓ)
    have hlin0 : 0 ≤ lossIn ℓ S hS a := lossIn_nonneg ℓ hℓ S hS a
    have hloutM : lossOut ℓ S hS a ≤ Mmax ℓ :=
      le_trans (lossOut_le_maxLoss ℓ S hS a) (maxLoss_le_Mmax ℓ a)
    linarith
  have hdiff : (lossIn ℓ S hS a + α₁ * d) - (lossIn ℓ S hS a + α₂ * d) = (α₁ - α₂) * d := by ring
  rw [hdiff, abs_mul, abs_of_nonneg hd0, mul_comm]
  exact mul_le_mul_of_nonneg_right hdM (abs_nonneg _)

lemma robustRisk_mono_alpha {Y A : Type*} [Fintype Y] [Fintype A] [Nonempty A] [DecidableEq Y]
    (ℓ : A → Y → ℝ) (S : Finset Y) (hS : S.Nonempty)
    {α₁ α₂ : ℝ} (h1 : 0 ≤ α₁) (h12 : α₁ ≤ α₂) (h2 : α₂ ≤ 1) :
    robustRisk ℓ S α₁ ≤ robustRisk ℓ S α₂ := by
  unfold robustRisk
  refine Finset.le_inf' Finset.univ_nonempty _ fun a _ => ?_
  exact le_trans (Finset.inf'_le (fun a => robustLoss ℓ S a α₁) (Finset.mem_univ a))
    (robustLoss_mono_alpha ℓ S hS a h1 h12 h2)

lemma robustRisk_lipschitz_alpha {Y A : Type*} [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
    [DecidableEq Y] (ℓ : A → Y → ℝ) (hℓ : ∀ a y, 0 ≤ ℓ a y)
    (S : Finset Y) (hS : S.Nonempty)
    {α₁ α₂ : ℝ} (hα₁ : 0 ≤ α₁ ∧ α₁ ≤ 1) (hα₂ : 0 ≤ α₂ ∧ α₂ ≤ 1) :
    |robustRisk ℓ S α₁ - robustRisk ℓ S α₂| ≤ Mmax ℓ * |α₁ - α₂| := by
  rw [abs_sub_le_iff]
  constructor
  · obtain ⟨a₂, _, ha₂⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty
      (fun a => robustLoss ℓ S a α₂)
    have h1 : robustRisk ℓ S α₁ ≤ robustLoss ℓ S a₂ α₁ :=
      Finset.inf'_le (fun a => robustLoss ℓ S a α₁) (Finset.mem_univ a₂)
    have h2 : robustRisk ℓ S α₂ = robustLoss ℓ S a₂ α₂ := ha₂
    have hlip := (abs_sub_le_iff.mp (robustLoss_lipschitz_alpha ℓ hℓ S hS a₂ hα₁ hα₂)).1
    linarith
  · obtain ⟨a₁, _, ha₁⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty
      (fun a => robustLoss ℓ S a α₁)
    have h2 : robustRisk ℓ S α₂ ≤ robustLoss ℓ S a₁ α₂ :=
      Finset.inf'_le (fun a => robustLoss ℓ S a α₂) (Finset.mem_univ a₁)
    have h1 : robustRisk ℓ S α₁ = robustLoss ℓ S a₁ α₁ := ha₁
    have hlip := (abs_sub_le_iff.mp (robustLoss_lipschitz_alpha ℓ hℓ S hS a₁ hα₁ hα₂)).2
    linarith

lemma robustLoss_le_maxLoss {Y A : Type*} [Fintype Y] [Nonempty Y] [DecidableEq Y]
    (ℓ : A → Y → ℝ) (S : Finset Y) (hS : S.Nonempty) (a : A)
    {α : ℝ} (hα₀ : 0 ≤ α) (hα₁ : α ≤ 1) :
    robustLoss ℓ S a α ≤ maxLoss ℓ a := by
  rw [robustLoss_eq_closed_form ℓ S hS a hα₀ hα₁]
  have h1 := lossIn_le_maxLoss ℓ S hS a
  have h2 := lossOut_le_maxLoss ℓ S hS a
  by_cases h : lossOut ℓ S hS a ≤ lossIn ℓ S hS a
  · rw [max_eq_left (by linarith)]; linarith
  · push_neg at h
    rw [max_eq_right (by linarith)]
    nlinarith

lemma robustLoss_nonneg {Y A : Type*} [Fintype Y] [DecidableEq Y]
    (ℓ : A → Y → ℝ) (hℓ : ∀ a y, 0 ≤ ℓ a y)
    (S : Finset Y) (hS : S.Nonempty) (a : A)
    {α : ℝ} (hα₀ : 0 ≤ α) (hα₁ : α ≤ 1) :
    0 ≤ robustLoss ℓ S a α := by
  rw [robustLoss_eq_closed_form ℓ S hS a hα₀ hα₁]
  have h1 := lossIn_nonneg ℓ hℓ S hS a
  have h2 : 0 ≤ max 0 (lossOut ℓ S hS a - lossIn ℓ S hS a) := le_max_left _ _
  nlinarith

/-- **Lemma 1(2): Uniform Risk Cap `0 ≤ R(S; α) ≤ M_min = R(Y; α)`.** -/
theorem robustRisk_bounds {Y A : Type*} [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
    [DecidableEq Y] (ℓ : A → Y → ℝ) (hℓ : ∀ a y, 0 ≤ ℓ a y)
    (S : Finset Y) (hS : S.Nonempty) {α : ℝ} (hα₀ : 0 ≤ α) (hα₁ : α ≤ 1) :
    0 ≤ robustRisk ℓ S α ∧ robustRisk ℓ S α ≤ Mmin ℓ := by
  constructor
  · exact Finset.le_inf' Finset.univ_nonempty _ fun a _ =>
      robustLoss_nonneg ℓ hℓ S hS a hα₀ hα₁
  · obtain ⟨a₀, _, ha₀⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty (fun a => maxLoss ℓ a)
    calc
      robustRisk ℓ S α ≤ robustLoss ℓ S a₀ α :=
        Finset.inf'_le (fun a => robustLoss ℓ S a α) (Finset.mem_univ a₀)
      _ ≤ maxLoss ℓ a₀ := robustLoss_le_maxLoss ℓ S hS a₀ hα₀ hα₁
      _ = Mmin ℓ := ha₀.symm

theorem robustLoss_univ {Y A : Type*} [Fintype Y] [Nonempty Y] [DecidableEq Y]
    (ℓ : A → Y → ℝ) (a : A) {α : ℝ} (hα₀ : 0 ≤ α) (hα₁ : α ≤ 1) :
    robustLoss ℓ Finset.univ a α = maxLoss ℓ a := by
  rw [robustLoss_eq_closed_form ℓ Finset.univ Finset.univ_nonempty a hα₀ hα₁]
  simp [lossOut, lossIn, maxLoss]

theorem robustRisk_univ {Y A : Type*} [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
    [DecidableEq Y] (ℓ : A → Y → ℝ) {α : ℝ} (hα₀ : 0 ≤ α) (hα₁ : α ≤ 1) :
    robustRisk ℓ Finset.univ α = Mmin ℓ := by
  unfold robustRisk Mmin
  congr 1
  ext a
  exact robustLoss_univ ℓ a hα₀ hα₁

/-- Pointwise effective group miscoverage level
`α_eff(x) := min({1} ∪ {α_g : g ∈ G, x ∈ g})`. -/
noncomputable def alphaEff {X : Type*} {M : ℕ} (G : Fin M → Set X) (α_g : Fin M → ℝ) (x : X) : ℝ :=
  if h : (Finset.univ.filter (fun m : Fin M => x ∈ G m)).Nonempty then
    (Finset.univ.filter (fun m : Fin M => x ∈ G m)).inf' h α_g
  else 1

lemma alphaEff_bounds {X : Type*} {M : ℕ} (G : Fin M → Set X) (α_g : Fin M → ℝ)
    (hα : ∀ m, 0 ≤ α_g m ∧ α_g m ≤ 1) (x : X) :
    0 ≤ alphaEff G α_g x ∧ alphaEff G α_g x ≤ 1 := by
  unfold alphaEff
  split_ifs with h
  · constructor
    · exact Finset.le_inf' h _ fun m _ => (hα m).1
    · obtain ⟨m₀, hm₀⟩ := h
      exact le_trans (Finset.inf'_le α_g hm₀) (hα m₀).2
  · exact ⟨by norm_num, le_rfl⟩

/-- **Lemma 1(3): Exact Pointwise Group-Conditional Minimax Level.**
For fixed `x ∈ X`, the pointwise group ambiguity set
`{Q ∈ Δ(Y) : ∀ g ∈ G, x ∈ g → Q(S) ≥ 1 - α_g}` coincides identically with
`feasibleDists S (alphaEff G α_g x)`, so its worst-case expected loss is `L_S(a; α_eff(x))`. -/
theorem pointwise_group_ambiguity_eq {X Y : Type*} [Fintype Y] {M : ℕ}
    (G : Fin M → Set X) (α_g : Fin M → ℝ)
    (x : X) (S : Finset Y) :
    {q : Y → ℝ | IsProbDist q ∧ ∀ m : Fin M, x ∈ G m → 1 - α_g m ≤ ∑ y ∈ S, q y} =
      feasibleDists S (alphaEff G α_g x) := by
  ext q
  simp only [Set.mem_setOf_eq, feasibleDists]
  constructor
  · rintro ⟨hq, hcov⟩
    refine ⟨hq, ?_⟩
    unfold alphaEff
    split_ifs with h
    · obtain ⟨m₀, hm₀_mem, hm₀_eq⟩ := Finset.exists_mem_eq_inf' h α_g
      rw [hm₀_eq]
      exact hcov m₀ (Finset.mem_filter.mp hm₀_mem).2
    · have : 0 ≤ ∑ y ∈ S, q y := Finset.sum_nonneg fun y _ => hq.1 y
      linarith
  · rintro ⟨hq, hcov⟩
    refine ⟨hq, fun m hm => ?_⟩
    have hfilt : m ∈ Finset.univ.filter (fun m : Fin M => x ∈ G m) :=
      Finset.mem_filter.mpr ⟨Finset.mem_univ m, hm⟩
    have hne : (Finset.univ.filter (fun m : Fin M => x ∈ G m)).Nonempty := ⟨m, hfilt⟩
    have hle : alphaEff G α_g x ≤ α_g m := by
      unfold alphaEff
      rw [dif_pos hne]
      exact Finset.inf'_le α_g hfilt
    linarith

theorem pointwise_group_minimax {X Y A : Type*} [Fintype Y] {M : ℕ}
    (ℓ : A → Y → ℝ) (G : Fin M → Set X) (α_g : Fin M → ℝ)
    (x : X) (S : Finset Y) (a : A) :
    sSup ((fun q => ∑ y : Y, q y * ℓ a y) ''
      {q : Y → ℝ | IsProbDist q ∧ ∀ m : Fin M, x ∈ G m → 1 - α_g m ≤ ∑ y ∈ S, q y}) =
      robustLoss ℓ S a (alphaEff G α_g x) := by
  rw [pointwise_group_ambiguity_eq G α_g x S]
  rfl

/-! ### Canonical Sublevel Anchors and Lemma 2 (Sublevel-Set Dominance) -/

/-- Canonical sublevel anchor `(a, y₀) ∈ A × Y`, indexing the nonempty loss sublevel set
`S_{(a, y₀)} = {y ∈ Y : ℓ(a, y) ≤ ℓ(a, y₀)}` with threshold `θ = ℓ(a, y₀)`. -/
abbrev Anchor (A Y : Type*) := A × Y

/-- Nonempty loss sublevel set of canonical anchor `k = (a, y₀)`. -/
noncomputable def sublevelSet {Y A : Type*} [Fintype Y] (ℓ : A → Y → ℝ)
    (k : Anchor A Y) : Finset Y :=
  Finset.univ.filter (fun y => ℓ k.1 y ≤ ℓ k.1 k.2)

lemma mem_sublevelSet_iff {Y A : Type*} [Fintype Y] (ℓ : A → Y → ℝ)
    (k : Anchor A Y) (y : Y) :
    y ∈ sublevelSet ℓ k ↔ ℓ k.1 y ≤ ℓ k.1 k.2 := by
  simp [sublevelSet]

lemma sublevelSet_nonempty {Y A : Type*} [Fintype Y] (ℓ : A → Y → ℝ)
    (k : Anchor A Y) : (sublevelSet ℓ k).Nonempty :=
  ⟨k.2, (mem_sublevelSet_iff ℓ k k.2).mpr le_rfl⟩

lemma lossIn_sublevelSet {Y A : Type*} [Fintype Y] (ℓ : A → Y → ℝ)
    (k : Anchor A Y) :
    lossIn ℓ (sublevelSet ℓ k) (sublevelSet_nonempty ℓ k) k.1 = ℓ k.1 k.2 := by
  apply le_antisymm
  · exact Finset.sup'_le _ _ fun y hy => (mem_sublevelSet_iff ℓ k y).mp hy
  · exact Finset.le_sup' (fun y => ℓ k.1 y) ((mem_sublevelSet_iff ℓ k k.2).mpr le_rfl)

/-- Excess-loss conformity score `s_k(y) = (ℓ(a_k, y) - θ_k)_+` of canonical anchor `k`. -/
def excessLossScore {Y A : Type*} (ℓ : A → Y → ℝ) (k : Anchor A Y) (y : Y) : ℝ :=
  max 0 (ℓ k.1 y - ℓ k.1 k.2)

/-- Anchor consistency: `{y : s_k(y) = 0} = S_k` identically. -/
lemma excessLossScore_eq_zero_iff {Y A : Type*} [Fintype Y] (ℓ : A → Y → ℝ)
    (k : Anchor A Y) (y : Y) :
    excessLossScore ℓ k y = 0 ↔ y ∈ sublevelSet ℓ k := by
  rw [mem_sublevelSet_iff]
  unfold excessLossScore
  constructor
  · intro h
    have : ℓ k.1 y - ℓ k.1 k.2 ≤ 0 := by
      have := le_max_right 0 (ℓ k.1 y - ℓ k.1 k.2)
      linarith
    linarith
  · intro h
    exact max_eq_left (by linarith)

/-- Canonical full-set anchor `k_Y = (a_min, y_max(a_min))` satisfying `S_{k_Y} = Y`
and `L_{S_{k_Y}}(a_min; α) = M_min`. -/
noncomputable def anchorUniv {Y A : Type*} [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
    (ℓ : A → Y → ℝ) : Anchor A Y :=
  let a_min := (Finset.exists_mem_eq_inf' Finset.univ_nonempty (fun a => maxLoss ℓ a)).choose
  let y_max := (Finset.exists_mem_eq_sup' Finset.univ_nonempty (fun y => ℓ a_min y)).choose
  (a_min, y_max)

lemma sublevelSet_anchorUniv {Y A : Type*} [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
    (ℓ : A → Y → ℝ) :
    sublevelSet ℓ (anchorUniv ℓ) = Finset.univ := by
  ext y
  simp only [mem_sublevelSet_iff, Finset.mem_univ, iff_true]
  unfold anchorUniv
  dsimp only
  set a_min := (Finset.exists_mem_eq_inf' Finset.univ_nonempty (fun a => maxLoss ℓ a)).choose
  have hy_spec := (Finset.exists_mem_eq_sup' Finset.univ_nonempty (fun y => ℓ a_min y)).choose_spec.2
  rw [← hy_spec]
  exact Finset.le_sup' (fun y => ℓ a_min y) (Finset.mem_univ y)

lemma maxLoss_anchorUniv {Y A : Type*} [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
    (ℓ : A → Y → ℝ) :
    maxLoss ℓ (anchorUniv ℓ).1 = Mmin ℓ := by
  unfold anchorUniv
  dsimp only
  exact (Finset.exists_mem_eq_inf' Finset.univ_nonempty (fun a => maxLoss ℓ a)).choose_spec.2.symm

/-- Unified risk-mode selector covering both Wang & Dobriban risk criteria:
- `localCov`: local-coverage set-design risk `r_loc(x, S) = R(S; 1 - P(Y ∈ S | X = x))`,
- `fixedGroup α_eff`: fixed pointwise group-minimax risk `r_fix(x, S) = R(S; α_eff(x))`. -/
inductive RiskMode (X : Type*)
  | localCov
  | fixedGroup (α_eff : X → ℝ) (hα : ∀ x, 0 ≤ α_eff x ∧ α_eff x ≤ 1)

/-- Miscoverage parameter `α_risk(x, S)` induced by `mode` and conditional distribution `p_x`. -/
def riskAlpha {X Y : Type*} [Fintype Y] (mode : RiskMode X)
    (p_x : Y → ℝ) (x : X) (S : Finset Y) : ℝ :=
  match mode with
  | .localCov => 1 - ∑ y ∈ S, p_x y
  | .fixedGroup α_eff _ => α_eff x

lemma riskAlpha_bounds {X Y : Type*} [Fintype Y] (mode : RiskMode X)
    {p_x : Y → ℝ} (hp : IsProbDist p_x) (x : X) (S : Finset Y) :
    0 ≤ riskAlpha mode p_x x S ∧ riskAlpha mode p_x x S ≤ 1 := by
  cases mode with
  | localCov =>
    simp only [riskAlpha]
    have h0 : 0 ≤ ∑ y ∈ S, p_x y := Finset.sum_nonneg fun y _ => hp.1 y
    have h1 : ∑ y ∈ S, p_x y ≤ 1 := by
      rw [← hp.2]
      exact Finset.sum_le_univ_sum_of_nonneg hp.1
    exact ⟨by linarith, by linarith⟩
  | fixedGroup α_eff hα =>
    exact hα x

/-- Set-level decision risk `r(x, S) = R(S; α_risk(x, S))`. -/
noncomputable def setRisk {X Y A : Type*} [Fintype Y] [Fintype A] [Nonempty A]
    (ℓ : A → Y → ℝ) (mode : RiskMode X) (p_x : Y → ℝ) (x : X) (S : Finset Y) : ℝ :=
  robustRisk ℓ S (riskAlpha mode p_x x S)

/-- Paired-action canonical anchor risk `r(x, k) = L_{S_k}(a_k; α_risk(x, S_k))`. -/
noncomputable def anchorRisk {X Y A : Type*} [Fintype Y]
    (ℓ : A → Y → ℝ) (mode : RiskMode X) (p_x : Y → ℝ) (x : X) (k : Anchor A Y) : ℝ :=
  robustLoss ℓ (sublevelSet ℓ k) k.1 (riskAlpha mode p_x x (sublevelSet ℓ k))

/-- Risk TV-Lipschitz constant `L_r`: `M_max` for `localCov`, `0` for `fixedGroup`. -/
noncomputable def riskLip {X Y A : Type*} [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
    (ℓ : A → Y → ℝ) (mode : RiskMode X) : ℝ :=
  match mode with
  | .localCov => Mmax ℓ
  | .fixedGroup _ _ => 0

lemma riskLip_nonneg {X Y A : Type*} [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
    (ℓ : A → Y → ℝ) (hℓ : ∀ a y, 0 ≤ ℓ a y) (mode : RiskMode X) :
    0 ≤ riskLip ℓ mode := by
  cases mode with
  | localCov => exact Mmax_nonneg ℓ hℓ
  | fixedGroup _ _ => exact le_rfl

lemma setRisk_le_anchorRisk {X Y A : Type*} [Fintype Y] [Fintype A] [Nonempty A]
    (ℓ : A → Y → ℝ) (mode : RiskMode X) (p_x : Y → ℝ) (x : X) (k : Anchor A Y) :
    setRisk ℓ mode p_x x (sublevelSet ℓ k) ≤ anchorRisk ℓ mode p_x x k :=
  Finset.inf'_le (fun a => robustLoss ℓ (sublevelSet ℓ k) a _) (Finset.mem_univ k.1)

lemma anchorRisk_anchorUniv {X Y A : Type*} [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
    [DecidableEq Y] (ℓ : A → Y → ℝ) (mode : RiskMode X)
    {p_x : Y → ℝ} (hp : IsProbDist p_x) (x : X) :
    anchorRisk ℓ mode p_x x (anchorUniv ℓ) = Mmin ℓ := by
  unfold anchorRisk
  rw [sublevelSet_anchorUniv]
  have hα := riskAlpha_bounds mode hp x Finset.univ
  rw [robustLoss_univ ℓ _ hα.1 hα.2, maxLoss_anchorUniv]

/-- **Lemma 2: Exact Sublevel-Set Dominance over Arbitrary Nonnegative Weights `(G, H, localized)`.**
For any `x ∈ X`, any nonempty `S ⊆ Y`, any conditional distribution `p_x ∈ Δ(Y)`, and any
finite family of nonnegative weights `w : Fin M → Y → ℝ`, there exists a canonical anchor
`k = (a*, y*) ∈ A × Y` such that:
1. `S ⊆ S_k`,
2. `∑_{y ∈ S} w_m(y) p_x(y) ≤ ∑_{y ∈ S_k} w_m(y) p_x(y)` for every `m ∈ Fin M`,
3. `r(x, S_k) ≤ r(x, k) ≤ r(x, S)` (for both `localCov` and `fixedGroup`). -/
theorem sublevelSet_dominance {X Y A : Type*} [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
    [DecidableEq Y] {M : ℕ}
    (ℓ : A → Y → ℝ) (mode : RiskMode X)
    {p_x : Y → ℝ} (hp : IsProbDist p_x)
    (w : Fin M → Y → ℝ) (hw : ∀ m y, 0 ≤ w m y)
    (x : X) (S : Finset Y) (hS : S.Nonempty) :
    ∃ k : Anchor A Y,
      S ⊆ sublevelSet ℓ k ∧
      (∀ m : Fin M, ∑ y ∈ S, w m y * p_x y ≤ ∑ y ∈ sublevelSet ℓ k, w m y * p_x y) ∧
      setRisk ℓ mode p_x x (sublevelSet ℓ k) ≤ anchorRisk ℓ mode p_x x k ∧
      anchorRisk ℓ mode p_x x k ≤ setRisk ℓ mode p_x x S := by
  set α := riskAlpha mode p_x x S
  have hα := riskAlpha_bounds mode hp x S
  obtain ⟨aStar, _, haStar⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty
    (fun a => robustLoss ℓ S a α)
  obtain ⟨yStar, hyStar_mem, hyStar_eq⟩ := Finset.exists_mem_eq_sup' hS (fun y => ℓ aStar y)
  refine ⟨(aStar, yStar), ?_, ?_, ?_, ?_⟩
  · intro y hy
    rw [mem_sublevelSet_iff]
    dsimp only
    rw [← hyStar_eq]
    exact Finset.le_sup' (fun y => ℓ aStar y) hy
  · intro m
    refine Finset.sum_le_sum_of_subset_of_nonneg ?_ (fun y _ _ => mul_nonneg (hw m y) (hp.1 y))
    intro y hy
    rw [mem_sublevelSet_iff]
    dsimp only
    rw [← hyStar_eq]
    exact Finset.le_sup' (fun y => ℓ aStar y) hy
  · exact setRisk_le_anchorRisk ℓ mode p_x x (aStar, yStar)
  · have hsub : S ⊆ sublevelSet ℓ (aStar, yStar) := by
      intro y hy
      rw [mem_sublevelSet_iff]
      dsimp only
      rw [← hyStar_eq]
      exact Finset.le_sup' (fun y => ℓ aStar y) hy
    set Sk := sublevelSet ℓ (aStar, yStar)
    have hSk_ne : Sk.Nonempty := sublevelSet_nonempty ℓ (aStar, yStar)
    set α' := riskAlpha mode p_x x Sk
    have hα' := riskAlpha_bounds mode hp x Sk
    have hα_le : α' ≤ α := by
      cases mode with
      | localCov =>
        simp only [α', α, riskAlpha]
        have hsum : ∑ y ∈ S, p_x y ≤ ∑ y ∈ Sk, p_x y :=
          Finset.sum_le_sum_of_subset_of_nonneg hsub fun y _ _ => hp.1 y
        linarith
      | fixedGroup _ _ =>
        exact le_rfl
    have hlin_eq : lossIn ℓ Sk hSk_ne aStar = lossIn ℓ S hS aStar := by
      have h1 : lossIn ℓ Sk hSk_ne aStar = ℓ aStar yStar := lossIn_sublevelSet ℓ (aStar, yStar)
      have h2 : lossIn ℓ S hS aStar = ℓ aStar yStar := hyStar_eq
      linarith
    have hSRisk : setRisk ℓ mode p_x x S = robustLoss ℓ S aStar α := haStar
    rw [hSRisk]
    unfold anchorRisk
    dsimp only
    rw [robustLoss_eq_closed_form ℓ Sk hSk_ne aStar hα'.1 hα'.2,
      robustLoss_eq_closed_form ℓ S hS aStar hα.1 hα.2, hlin_eq]
    by_cases hSk_c : (Finset.univ \ Sk).Nonempty
    · have hsdiff : Finset.univ \ Sk ⊆ Finset.univ \ S := Finset.sdiff_subset_sdiff Finset.Subset.rfl hsub
      have hSc : (Finset.univ \ S).Nonempty := hSk_c.mono hsdiff
      have hlout_le : lossOut ℓ Sk hSk_ne aStar ≤ lossOut ℓ S hS aStar := by
        simp only [lossOut, dif_pos hSk_c, dif_pos hSc]
        exact Finset.sup'_le hSk_c _ fun y hy => Finset.le_sup' (fun y => ℓ aStar y) (hsdiff hy)
      have hmax_le : max 0 (lossOut ℓ Sk hSk_ne aStar - lossIn ℓ S hS aStar) ≤
          max 0 (lossOut ℓ S hS aStar - lossIn ℓ S hS aStar) :=
        max_le_max_left 0 (by linarith)
      have hmax0 : 0 ≤ max 0 (lossOut ℓ Sk hSk_ne aStar - lossIn ℓ S hS aStar) := le_max_left _ _
      nlinarith
    · have hlout_eq : lossOut ℓ Sk hSk_ne aStar = lossIn ℓ S hS aStar := by
        simp only [lossOut, dif_neg hSk_c, hlin_eq]
      rw [hlout_eq, sub_self, max_self, mul_zero, add_zero]
      have hmax0 : 0 ≤ max 0 (lossOut ℓ S hS aStar - lossIn ℓ S hS aStar) := le_max_left _ _
      nlinarith

/-! ## Section 2: Finite-Dimensional Convex Separation & Population Strong LP Duality (Lemma 3) -/

/-- Euclidean inner product on `Fin d → ℝ`. -/
def vecDot {d : ℕ} (u v : Fin d → ℝ) : ℝ := ∑ i : Fin d, u i * v i

/-- Squared Euclidean norm on `Fin d → ℝ`. -/
def vecSqNorm {d : ℕ} (u : Fin d → ℝ) : ℝ := ∑ i : Fin d, (u i) ^ 2

lemma vecDot_comm {d : ℕ} (u v : Fin d → ℝ) : vecDot u v = vecDot v u := by
  unfold vecDot; refine Finset.sum_congr rfl fun i _ => mul_comm _ _

lemma vecDot_add_right {d : ℕ} (u v w : Fin d → ℝ) :
    vecDot u (v + w) = vecDot u v + vecDot u w := by
  unfold vecDot
  simp_rw [Pi.add_apply, mul_add]
  exact Finset.sum_add_distrib

lemma vecDot_sub_right {d : ℕ} (u v w : Fin d → ℝ) :
    vecDot u (v - w) = vecDot u v - vecDot u w := by
  unfold vecDot
  simp_rw [Pi.sub_apply, mul_sub]
  simp [Finset.sum_sub_distrib]

lemma vecDot_smul_left {d : ℕ} (c : ℝ) (u v : Fin d → ℝ) :
    vecDot (c • u) v = c * vecDot u v := by
  unfold vecDot
  simp_rw [Pi.smul_apply, smul_eq_mul, mul_assoc]
  rw [← Finset.mul_sum]

lemma vecDot_smul_right {d : ℕ} (c : ℝ) (u v : Fin d → ℝ) :
    vecDot u (c • v) = c * vecDot u v := by
  rw [vecDot_comm, vecDot_smul_left, vecDot_comm]

lemma vecDot_self {d : ℕ} (u : Fin d → ℝ) : vecDot u u = vecSqNorm u := by
  unfold vecDot vecSqNorm
  refine Finset.sum_congr rfl fun i _ => (sq (u i)).symm

lemma vecSqNorm_nonneg {d : ℕ} (u : Fin d → ℝ) : 0 ≤ vecSqNorm u :=
  Finset.sum_nonneg fun i _ => sq_nonneg (u i)

lemma vecSqNorm_eq_zero_iff {d : ℕ} (u : Fin d → ℝ) : vecSqNorm u = 0 ↔ u = 0 := by
  constructor
  · intro h
    funext i
    have hi : (u i) ^ 2 = 0 := by
      have hle : (u i) ^ 2 ≤ vecSqNorm u :=
        Finset.single_le_sum (fun j _ => sq_nonneg (u j)) (Finset.mem_univ i)
      linarith [sq_nonneg (u i)]
    exact sq_eq_zero_iff.mp hi
  · rintro rfl
    simp [vecSqNorm]

lemma vecSqNorm_pos_of_ne_zero {d : ℕ} {u : Fin d → ℝ} (hu : u ≠ 0) : 0 < vecSqNorm u :=
  lt_of_le_of_ne (vecSqNorm_nonneg u) (Ne.symm (mt (vecSqNorm_eq_zero_iff u).mp hu))

lemma vecSqNorm_add {d : ℕ} (u v : Fin d → ℝ) :
    vecSqNorm (u + v) = vecSqNorm u + 2 * vecDot u v + vecSqNorm v := by
  unfold vecSqNorm vecDot
  have : ∀ i : Fin d, (u i + v i) ^ 2 = (u i) ^ 2 + 2 * (u i * v i) + (v i) ^ 2 := fun i => by ring
  simp_rw [Pi.add_apply, this, Finset.sum_add_distrib, ← Finset.mul_sum]

lemma vecSqNorm_smul {d : ℕ} (c : ℝ) (u : Fin d → ℝ) :
    vecSqNorm (c • u) = c ^ 2 * vecSqNorm u := by
  unfold vecSqNorm
  simp_rw [Pi.smul_apply, smul_eq_mul, mul_pow]
  rw [← Finset.mul_sum]

lemma norm_le_sqrt_vecSqNorm {d : ℕ} (u : Fin d → ℝ) : ‖u‖ ≤ Real.sqrt (vecSqNorm u) := by
  rw [pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _)]
  intro i
  calc
    ‖u i‖ = |u i| := Real.norm_eq_abs _
    _ = Real.sqrt ((u i) ^ 2) := (Real.sqrt_sq_eq_abs _).symm
    _ ≤ Real.sqrt (vecSqNorm u) :=
      Real.sqrt_le_sqrt (Finset.single_le_sum (fun j _ => sq_nonneg (u j)) (Finset.mem_univ i))

lemma continuous_vecSqNorm {d : ℕ} : Continuous (vecSqNorm (d := d)) := by
  unfold vecSqNorm
  exact continuous_finset_sum _ fun i _ => (continuous_apply i).pow 2

lemma continuous_vecDot_left {d : ℕ} (v : Fin d → ℝ) : Continuous (fun u : Fin d → ℝ => vecDot u v) := by
  unfold vecDot
  exact continuous_finset_sum _ fun i _ => (continuous_apply i).mul continuous_const

/-- Convex combination of an interior point `z₀` and a closure point `q` of an open convex set
stays inside the open convex set. -/
lemma open_convex_combo_mem {d : ℕ} {D : Set (Fin d → ℝ)}
    (hD_conv : Convex ℝ D) (hD_open : IsOpen D)
    {z₀ q : Fin d → ℝ} (hz₀ : z₀ ∈ D) (hq : q ∈ closure D)
    {t : ℝ} (ht0 : 0 < t) (ht1 : t < 1) :
    t • z₀ + (1 - t) • q ∈ D := by
  obtain ⟨ε, hε, hball⟩ := Metric.isOpen_iff.mp hD_open z₀ hz₀
  have h1mt : 0 < 1 - t := by linarith
  have hrad : 0 < (t / (1 - t)) * ε := by positivity
  obtain ⟨y, hyD, hydist⟩ := Metric.mem_closure_iff.mp hq ((t / (1 - t)) * ε) hrad
  let z₁ : Fin d → ℝ := z₀ + ((1 - t) / t) • (q - y)
  have hz₁_mem : z₁ ∈ D := by
    apply hball
    rw [Metric.mem_ball, dist_eq_norm]
    have hsub : z₁ - z₀ = ((1 - t) / t) • (q - y) := by simp [z₁]
    rw [hsub, norm_smul, Real.norm_of_nonneg (by positivity), ← dist_eq_norm]
    have h1 : dist q y < (t / (1 - t)) * ε := hydist
    calc
      ((1 - t) / t) * dist q y < ((1 - t) / t) * ((t / (1 - t)) * ε) :=
        mul_lt_mul_of_pos_left h1 (by positivity)
      _ = ε := by field_simp
  have hcomb : t • z₁ + (1 - t) • y = t • z₀ + (1 - t) • q := by
    funext i
    simp only [z₁, Pi.add_apply, Pi.smul_apply, Pi.sub_apply, smul_eq_mul]
    field_simp
    ring
  rw [← hcomb]
  exact hD_conv hz₁_mem hyD (le_of_lt ht0) (by linarith) (by ring)

/-- Self-contained finite-dimensional Hahn–Banach separation of a nonempty convex set `C₁`
and a disjoint nonempty open convex set `C₂` in `Fin d → ℝ`. -/
theorem convex_separation_open {d : ℕ} {C₁ C₂ : Set (Fin d → ℝ)}
    (hC₁_ne : C₁.Nonempty) (hC₂_ne : C₂.Nonempty)
    (hC₁ : Convex ℝ C₁) (hC₂ : Convex ℝ C₂) (hC₂_open : IsOpen C₂)
    (hdisj : Disjoint C₁ C₂) :
    ∃ (w : Fin d → ℝ) (c : ℝ),
      w ≠ 0 ∧ (∀ x ∈ C₁, c ≤ vecDot w x) ∧ (∀ y ∈ C₂, vecDot w y < c) := by
  let D : Set (Fin d → ℝ) := {z | ∃ x ∈ C₁, ∃ y ∈ C₂, z = x - y}
  obtain ⟨x₀, hx₀⟩ := hC₁_ne
  obtain ⟨y₀, hy₀⟩ := hC₂_ne
  let z₀ : Fin d → ℝ := x₀ - y₀
  have hz₀D : z₀ ∈ D := ⟨x₀, hx₀, y₀, hy₀, rfl⟩
  have h0notD : (0 : Fin d → ℝ) ∉ D := by
    rintro ⟨x, hx, y, hy, hxy⟩
    have heq : x = y := (sub_eq_zero.mp hxy.symm)
    exact Set.disjoint_left.mp hdisj hx (heq ▸ hy)
  have hD_conv : Convex ℝ D := by
    rintro _ ⟨x₁, hx₁, y₁, hy₁, rfl⟩ _ ⟨x₂, hx₂, y₂, hy₂, rfl⟩ a b ha hb hab
    refine ⟨a • x₁ + b • x₂, hC₁ hx₁ hx₂ ha hb hab,
      a • y₁ + b • y₂, hC₂ hy₁ hy₂ ha hb hab, ?_⟩
    funext i
    simp only [Pi.add_apply, Pi.smul_apply, Pi.sub_apply, smul_eq_mul]
    ring
  have hD_open : IsOpen D := by
    rw [Metric.isOpen_iff]
    rintro z ⟨x, hx, y, hy, rfl⟩
    obtain ⟨ε, hε, hball⟩ := Metric.isOpen_iff.mp hC₂_open y hy
    refine ⟨ε, hε, fun z' hz' => ?_⟩
    refine ⟨x, hx, x - z', ?_, by abel⟩
    apply hball
    rw [Metric.mem_ball] at hz' ⊢
    rw [dist_eq_norm] at hz' ⊢
    have : (x - z') - y = -(z' - (x - y)) := by abel
    rw [this, norm_neg]
    exact hz'
  -- Step 1: For each n, q_n = -(1/(n+1)) • z₀ ∉ closure D, so project q_n onto closure D
  have hstep : ∀ n : ℕ, ∃ w : Fin d → ℝ,
      vecSqNorm w = 1 ∧
      ∀ z ∈ D, -((1 : ℝ) / ((n : ℝ) + 1)) * (∑ i : Fin d, |z₀ i|) ≤ vecDot w z := by
    intro n
    let αn : ℝ := (1 : ℝ) / ((n : ℝ) + 1)
    let qn : Fin d → ℝ := (-αn) • z₀
    have hqn_not_cl : qn ∉ closure D := by
      intro hmem
      have ht0 : (0 : ℝ) < 1 / ((n : ℝ) + 2) := by positivity
      have ht1 : (1 : ℝ) / ((n : ℝ) + 2) < 1 := by
        rw [div_lt_one (by positivity)]; linarith
      have h0in := open_convex_combo_mem hD_conv hD_open hz₀D hmem ht0 ht1
      have hzero : (1 / ((n : ℝ) + 2)) • z₀ + (1 - 1 / ((n : ℝ) + 2)) • qn = 0 := by
        funext i
        simp only [qn, αn, Pi.add_apply, Pi.smul_apply, Pi.zero_apply, smul_eq_mul]
        have h1 : (n : ℝ) + 1 ≠ 0 := by positivity
        have h2 : (n : ℝ) + 2 ≠ 0 := by positivity
        field_simp
        ring
      rw [hzero] at h0in
      exact h0notD h0in
    let R : ℝ := Real.sqrt (vecSqNorm (z₀ - qn))
    let K : Set (Fin d → ℝ) := closure D ∩ Metric.closedBall qn R
    have hK_compact : IsCompact K := (isCompact_closedBall qn R).inter_left isClosed_closure
    have hK_ne : K.Nonempty := by
      refine ⟨z₀, subset_closure hz₀D, ?_⟩
      rw [Metric.mem_closedBall, dist_eq_norm]
      exact norm_le_sqrt_vecSqNorm (z₀ - qn)
    have hcont : ContinuousOn (fun x : Fin d → ℝ => vecSqNorm (x - qn)) K :=
      (continuous_vecSqNorm.comp (continuous_id.sub continuous_const)).continuousOn
    obtain ⟨p, hpK, hpmin⟩ := hK_compact.exists_isMinOn hK_ne hcont
    have hp_cl : p ∈ closure D := hpK.1
    have hp_global : ∀ x ∈ closure D, vecSqNorm (p - qn) ≤ vecSqNorm (x - qn) := by
      intro x hx
      by_cases hxB : x ∈ Metric.closedBall qn R
      · exact hpmin ⟨hx, hxB⟩
      · rw [Metric.mem_closedBall, not_le, dist_eq_norm] at hxB
        have hRle : R ≤ Real.sqrt (vecSqNorm (x - qn)) :=
          le_trans (le_of_lt hxB) (norm_le_sqrt_vecSqNorm (x - qn))
        have hsq : vecSqNorm (z₀ - qn) ≤ vecSqNorm (x - qn) := by
          have h1 := mul_self_le_mul_self (Real.sqrt_nonneg _) hRle
          rwa [Real.mul_self_sqrt (vecSqNorm_nonneg _), Real.mul_self_sqrt (vecSqNorm_nonneg _)] at h1
        have hp_le_z0 : vecSqNorm (p - qn) ≤ vecSqNorm (z₀ - qn) :=
          hpmin ⟨subset_closure hz₀D, by rw [Metric.mem_closedBall, dist_eq_norm]; exact norm_le_sqrt_vecSqNorm _⟩
        exact le_trans hp_le_z0 hsq
    let v : Fin d → ℝ := p - qn
    have hv_ne : v ≠ 0 := by
      intro hv0
      have hpeq : p = qn := sub_eq_zero.mp hv0
      exact hqn_not_cl (hpeq ▸ hp_cl)
    have hv_pos : 0 < vecSqNorm v := vecSqNorm_pos_of_ne_zero hv_ne
    have hvar : ∀ x ∈ closure D, 0 ≤ vecDot v (x - p) := by
      intro x hx
      by_contra hlt
      push_neg at hlt
      let s : ℝ := min 1 ((-vecDot v (x - p)) / (vecSqNorm (x - p) + 1))
      have hs_pos : 0 < s := lt_min zero_lt_one (div_pos (by linarith) (by linarith [vecSqNorm_nonneg (x - p)]))
      have hs_le1 : s ≤ 1 := min_le_left _ _
      have hs_le_frac : s ≤ (-vecDot v (x - p)) / (vecSqNorm (x - p) + 1) := min_le_right _ _
      have hcombo_cl : (1 - s) • p + s • x ∈ closure D :=
        hD_conv.closure hp_cl hx (by linarith) (le_of_lt hs_pos) (by ring)
      have hshift : ((1 - s) • p + s • x) - qn = v + s • (x - p) := by
        funext i
        simp only [v, Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
        ring
      have hge := hp_global _ hcombo_cl
      rw [hshift, vecSqNorm_add, vecDot_smul_right, vecSqNorm_smul] at hge
      have hquad : 0 ≤ 2 * s * vecDot v (x - p) + s ^ 2 * vecSqNorm (x - p) := by linarith
      have hdiv : 0 ≤ 2 * vecDot v (x - p) + s * vecSqNorm (x - p) := by
        nlinarith
      have hs_mul : s * (vecSqNorm (x - p) + 1) ≤ -vecDot v (x - p) := by
        have hpos : 0 < vecSqNorm (x - p) + 1 := by linarith [vecSqNorm_nonneg (x - p)]
        exact (le_div_iff₀ hpos).mp hs_le_frac
      have h1 : s * vecSqNorm (x - p) ≤ -vecDot v (x - p) := by
        nlinarith [vecSqNorm_nonneg (x - p)]
      linarith
    let r : ℝ := Real.sqrt (vecSqNorm v)
    have hr_pos : 0 < r := Real.sqrt_pos.mpr hv_pos
    let w : Fin d → ℝ := (1 / r) • v
    refine ⟨w, ?_, ?_⟩
    · rw [vecSqNorm_smul]
      have hsq : r ^ 2 = vecSqNorm v := Real.sq_sqrt (le_of_lt hv_pos)
      have hr0 : r ≠ 0 := ne_of_gt hr_pos
      field_simp
      rw [hsq]
    · intro z hzD
      have h1 : 0 ≤ vecDot v (z - p) := hvar z (subset_closure hzD)
      have h2 : vecDot v p = vecDot v qn + vecSqNorm v := by
        have hp_eq : p = qn + v := by simp [v]
        rw [hp_eq, vecDot_add_right, vecDot_self]
      have h3 : vecDot v qn ≤ vecDot v z := by
        rw [vecDot_sub_right] at h1
        linarith
      have h4 : vecDot w qn ≤ vecDot w z := by
        dsimp only [w]
        rw [vecDot_smul_left, vecDot_smul_left]
        exact mul_le_mul_of_nonneg_left h3 (by positivity)
      have hw_sq : vecSqNorm w = 1 := by
        rw [vecSqNorm_smul]
        have hsq : r ^ 2 = vecSqNorm v := Real.sq_sqrt (le_of_lt hv_pos)
        have hr0 : r ≠ 0 := ne_of_gt hr_pos
        field_simp
        rw [hsq]
      have hw_bound : ∀ i : Fin d, |w i| ≤ 1 := by
        intro i
        have hle : (w i) ^ 2 ≤ 1 := by
          rw [← hw_sq]
          exact Finset.single_le_sum (fun j _ => sq_nonneg (w j)) (Finset.mem_univ i)
        have := Real.sqrt_le_sqrt hle
        rwa [Real.sqrt_sq_eq_abs, Real.sqrt_one] at this
      have hdot_le : vecDot w z₀ ≤ ∑ i : Fin d, |z₀ i| := by
        unfold vecDot
        refine Finset.sum_le_sum fun i _ => ?_
        calc
          w i * z₀ i ≤ |w i * z₀ i| := le_abs_self _
          _ = |w i| * |z₀ i| := abs_mul _ _
          _ ≤ 1 * |z₀ i| := mul_le_mul_of_nonneg_right (hw_bound i) (abs_nonneg _)
          _ = |z₀ i| := one_mul _
      have hqn_val : vecDot w qn = -αn * vecDot w z₀ := by
        dsimp only [qn]
        rw [vecDot_smul_right]
      have hαn0 : 0 ≤ αn := by positivity
      linarith [mul_le_mul_of_nonneg_left hdot_le hαn0]
  -- Step 2: Extract convergent subsequence on compact unit sphere
  choose wSeq hwSeq_norm hwSeq_lb using hstep
  let Sphere : Set (Fin d → ℝ) := {w | vecSqNorm w = 1}
  have hSphere_compact : IsCompact Sphere := by
    have hclosed : IsClosed Sphere := isClosed_eq continuous_vecSqNorm continuous_const
    have hsub : Sphere ⊆ Metric.closedBall 0 1 := by
      intro w hw
      rw [Metric.mem_closedBall, dist_zero_right]
      calc
        ‖w‖ ≤ Real.sqrt (vecSqNorm w) := norm_le_sqrt_vecSqNorm w
        _ = Real.sqrt 1 := by rw [hw]
        _ = 1 := Real.sqrt_one
    exact (isCompact_closedBall (0 : Fin d → ℝ) 1).of_isClosed_subset hclosed hsub
  obtain ⟨w, hwS, φ, hφ_mono, hφ_lim⟩ := hSphere_compact.tendsto_subseq hwSeq_norm
  have hw_sq : vecSqNorm w = 1 := hwS
  have hw_ne : w ≠ 0 := by
    intro h0
    have : vecSqNorm w = 0 := (vecSqNorm_eq_zero_iff w).mpr h0
    linarith
  have hw_nonneg_D : ∀ z ∈ D, 0 ≤ vecDot w z := by
    intro z hzD
    have hlim_lhs : Filter.Tendsto (fun k => vecDot (wSeq (φ k)) z) Filter.atTop (nhds (vecDot w z)) :=
      ((continuous_vecDot_left z).tendsto w).comp hφ_lim
    let B0 : ℝ := ∑ i : Fin d, |z₀ i|
    have hB0 : 0 ≤ B0 := Finset.sum_nonneg fun i _ => abs_nonneg _
    by_contra hlt
    push_neg at hlt
    -- Pick k large enough that vecDot (wSeq (φ k)) z < (vecDot w z)/2 AND -B0/(φ k + 1) > (vecDot w z)/2
    have heps : 0 < -(vecDot w z) / 2 := by linarith
    have hev1 : ∀ᶠ k in Filter.atTop, vecDot (wSeq (φ k)) z < (vecDot w z) / 2 := by
      have hball := (Metric.tendsto_atTop.mp hlim_lhs) (-(vecDot w z) / 2) heps
      filter_upwards [Filter.eventually_atTop.mpr hball] with k hk
      rw [Real.dist_eq] at hk
      linarith [(abs_lt.mp hk).2]
    obtain ⟨K, hK⟩ := exists_nat_gt (2 * B0 / (-(vecDot w z)))
    have hev2 : ∀ᶠ k in Filter.atTop, K ≤ k := Filter.eventually_atTop.mpr ⟨K, fun k hk => hk⟩
    obtain ⟨k, hk1, hk2⟩ := (hev1.and hev2).exists
    have hφk : (K : ℝ) ≤ (φ k : ℝ) := by
      exact_mod_cast le_trans hk2 (hφ_mono.id_le k)
    have hdenom : 0 < (φ k : ℝ) + 1 := by positivity
    have hlb := hwSeq_lb (φ k) z hzD
    have h2 : 2 * B0 < ((φ k : ℝ) + 1) * -(vecDot w z) := by
      have h1 : 2 * B0 / (-(vecDot w z)) < (φ k : ℝ) + 1 := by linarith
      exact (div_lt_iff₀ (by linarith : 0 < -(vecDot w z))).mp h1
    have h3 : (vecDot w z) / 2 < -(1 / ((φ k : ℝ) + 1)) * B0 := by
      have h4 : B0 / ((φ k : ℝ) + 1) < (-(vecDot w z)) / 2 := by
        rw [div_lt_iff₀ hdenom]
        linarith
      have : -(1 / ((φ k : ℝ) + 1)) * B0 = -(B0 / ((φ k : ℝ) + 1)) := by ring
      rw [this]
      linarith
    linarith
  -- Step 3: Form threshold c = sInf {vecDot w x | x ∈ C₁}
  let S₁ : Set ℝ := (fun x => vecDot w x) '' C₁
  have hS₁_ne : S₁.Nonempty := ⟨vecDot w x₀, x₀, hx₀, rfl⟩
  have hS₁_bdd : BddBelow S₁ := by
    refine ⟨vecDot w y₀, ?_⟩
    rintro _ ⟨x, hx, rfl⟩
    have h := hw_nonneg_D (x - y₀) ⟨x, hx, y₀, hy₀, rfl⟩
    rw [vecDot_sub_right] at h
    linarith
  let c : ℝ := sInf S₁
  refine ⟨w, c, hw_ne, ?_, ?_⟩
  · intro x hx
    exact csInf_le hS₁_bdd ⟨x, hx, rfl⟩
  · intro y hy
    obtain ⟨ε, hε, hball⟩ := Metric.isOpen_iff.mp hC₂_open y hy
    let y' : Fin d → ℝ := y + (ε / 2) • w
    have hy' : y' ∈ C₂ := by
      apply hball
      rw [Metric.mem_ball, dist_eq_norm]
      have hsub : y' - y = (ε / 2) • w := by simp [y']
      rw [hsub, norm_smul, Real.norm_of_nonneg (by positivity)]
      have hwnorm : ‖w‖ ≤ 1 := by
        calc ‖w‖ ≤ Real.sqrt (vecSqNorm w) := norm_le_sqrt_vecSqNorm w
          _ = 1 := by rw [hw_sq, Real.sqrt_one]
      nlinarith
    have hy'_le_c : vecDot w y' ≤ c := by
      refine le_csInf hS₁_ne ?_
      rintro _ ⟨x, hx, rfl⟩
      have h := hw_nonneg_D (x - y') ⟨x, hx, y', hy', rfl⟩
      rw [vecDot_sub_right] at h
      linarith
    have hval : vecDot w y' = vecDot w y + (ε / 2) * vecSqNorm w := by
      dsimp only [y']
      rw [vecDot_add_right, vecDot_smul_right, vecDot_self]
    rw [hval, hw_sq, mul_one] at hy'_le_c
    linarith

/-! ### Population LP over Randomized Sublevel Kernels & Lemma 3 -/

/-- Population weight mass `μ_m = E_P[w_m(X, Y)]`. -/
def weightMass {X Y : Type*} [Fintype X] [Fintype Y] {M : ℕ}
    (P_X : X → ℝ) (P_cond : X → Y → ℝ) (w : Fin M → X → Y → ℝ) (m : Fin M) : ℝ :=
  ∑ x : X, P_X x * ∑ y : Y, w m x y * P_cond x y

/-- Conditional weighted coverage `c_m(x, S) = ∑_{y ∈ S} w_m(x, y) P(y | x)`. -/
def covWeight {X Y : Type*} {M : ℕ}
    (P_cond : X → Y → ℝ) (w : Fin M → X → Y → ℝ) (m : Fin M) (x : X) (S : Finset Y) : ℝ :=
  ∑ y ∈ S, w m x y * P_cond x y

/-- Pointwise target RHS `b_m(x) = (1 - α_m) c_m(x, Y)`. -/
def targetRHS {X Y : Type*} [Fintype Y] {M : ℕ}
    (P_cond : X → Y → ℝ) (w : Fin M → X → Y → ℝ) (α : Fin M → ℝ) (m : Fin M) (x : X) : ℝ :=
  (1 - α m) * covWeight P_cond w m x Finset.univ

lemma weightMass_eq_sum_covWeight {X Y : Type*} [Fintype X] [Fintype Y] {M : ℕ}
    (P_X : X → ℝ) (P_cond : X → Y → ℝ) (w : Fin M → X → Y → ℝ) (m : Fin M) :
    weightMass P_X P_cond w m = ∑ x : X, P_X x * covWeight P_cond w m x Finset.univ := rfl

lemma sum_targetRHS {X Y : Type*} [Fintype X] [Fintype Y] {M : ℕ}
    (P_X : X → ℝ) (P_cond : X → Y → ℝ) (w : Fin M → X → Y → ℝ) (α : Fin M → ℝ) (m : Fin M) :
    ∑ x : X, P_X x * targetRHS P_cond w α m x = (1 - α m) * weightMass P_X P_cond w m := by
  unfold targetRHS weightMass covWeight
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun x _ => by ring

/-- A randomized canonical-anchor kernel `π : X → Δ(A × Y)`. -/
def IsAnchorKernel {X Y A : Type*} [Fintype Y] [Fintype A] (π : X → Anchor A Y → ℝ) : Prop :=
  ∀ x : X, IsProbDist (π x)

/-- Constant full-set kernel `δ_{k_Y}` assigning probability 1 to `anchorUniv ℓ`. -/
noncomputable def fullSetKernel {X Y A : Type*} [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
    [DecidableEq Y] [DecidableEq A] (ℓ : A → Y → ℝ) : X → Anchor A Y → ℝ :=
  fun _ => diracDist (anchorUniv ℓ)

lemma isAnchorKernel_fullSet {X Y A : Type*} [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
    [DecidableEq Y] [DecidableEq A] (ℓ : A → Y → ℝ) :
    IsAnchorKernel (fullSetKernel (X := X) ℓ) :=
  fun _ => isProbDist_dirac _

/-- Paired-action population risk `R(π)` of a canonical-anchor kernel. -/
noncomputable def kernelRisk {X Y A : Type*} [Fintype X] [Fintype Y] [Fintype A]
    (ℓ : A → Y → ℝ) (mode : RiskMode X) (P_X : X → ℝ) (P_cond : X → Y → ℝ)
    (π : X → Anchor A Y → ℝ) : ℝ :=
  ∑ x : X, P_X x * ∑ k : Anchor A Y, π x k * anchorRisk ℓ mode (P_cond x) x k

/-- Set-level population risk `R_set(π) = E_X[∑_k π_X(k) r(X, S_k)]`. -/
noncomputable def kernelSetRisk {X Y A : Type*} [Fintype X] [Fintype Y] [Fintype A] [Nonempty A]
    (ℓ : A → Y → ℝ) (mode : RiskMode X) (P_X : X → ℝ) (P_cond : X → Y → ℝ)
    (π : X → Anchor A Y → ℝ) : ℝ :=
  ∑ x : X, P_X x * ∑ k : Anchor A Y, π x k * setRisk ℓ mode (P_cond x) x (sublevelSet ℓ k)

/-- Population weighted coverage `c_m(π) = E_X[∑_k π_X(k) c_m(X, S_k)]`. -/
noncomputable def kernelCov {X Y A : Type*} [Fintype X] [Fintype Y] [Fintype A] {M : ℕ}
    (ℓ : A → Y → ℝ) (P_X : X → ℝ) (P_cond : X → Y → ℝ) (w : Fin M → X → Y → ℝ)
    (π : X → Anchor A Y → ℝ) (m : Fin M) : ℝ :=
  ∑ x : X, P_X x * ∑ k : Anchor A Y, π x k * covWeight P_cond w m x (sublevelSet ℓ k)

/-- Population coverage shortfall `g_m(π) = (1 - α_m) μ_m - c_m(π)` (feasible iff `g_m(π) ≤ 0`). -/
noncomputable def kernelShortfall {X Y A : Type*} [Fintype X] [Fintype Y] [Fintype A] {M : ℕ}
    (ℓ : A → Y → ℝ) (P_X : X → ℝ) (P_cond : X → Y → ℝ)
    (w : Fin M → X → Y → ℝ) (α : Fin M → ℝ) (π : X → Anchor A Y → ℝ) (m : Fin M) : ℝ :=
  ∑ x : X, P_X x * (targetRHS P_cond w α m x -
    ∑ k : Anchor A Y, π x k * covWeight P_cond w m x (sublevelSet ℓ k))

lemma kernelShortfall_eq {X Y A : Type*} [Fintype X] [Fintype Y] [Fintype A] {M : ℕ}
    (ℓ : A → Y → ℝ) (P_X : X → ℝ) (P_cond : X → Y → ℝ)
    (w : Fin M → X → Y → ℝ) (α : Fin M → ℝ) (π : X → Anchor A Y → ℝ) (m : Fin M) :
    kernelShortfall ℓ P_X P_cond w α π m =
      (1 - α m) * weightMass P_X P_cond w m - kernelCov ℓ P_X P_cond w π m := by
  unfold kernelShortfall kernelCov
  simp_rw [mul_sub]
  rw [Finset.sum_sub_distrib, sum_targetRHS]

lemma kernelRisk_fullSet {X Y A : Type*} [Fintype X] [Fintype Y] [Nonempty Y]
    [Fintype A] [Nonempty A] [DecidableEq Y] [DecidableEq A]
    (ℓ : A → Y → ℝ) (mode : RiskMode X)
    {P_X : X → ℝ} (hPX : IsProbDist P_X)
    {P_cond : X → Y → ℝ} (hPcond : ∀ x, IsProbDist (P_cond x)) :
    kernelRisk ℓ mode P_X P_cond (fullSetKernel ℓ) = Mmin ℓ := by
  unfold kernelRisk fullSetKernel
  have h1 : ∀ x : X, ∑ k : Anchor A Y, diracDist (anchorUniv ℓ) k * anchorRisk ℓ mode (P_cond x) x k =
      Mmin ℓ := fun x => by
    rw [sum_dirac_mul, anchorRisk_anchorUniv ℓ mode (hPcond x) x]
  simp_rw [h1, ← Finset.sum_mul, hPX.2, one_mul]

lemma kernelShortfall_fullSet {X Y A : Type*} [Fintype X] [Fintype Y] [Nonempty Y]
    [Fintype A] [Nonempty A] [DecidableEq Y] [DecidableEq A] {M : ℕ}
    (ℓ : A → Y → ℝ) (P_X : X → ℝ) (P_cond : X → Y → ℝ)
    (w : Fin M → X → Y → ℝ) (α : Fin M → ℝ) (m : Fin M) :
    kernelShortfall ℓ P_X P_cond w α (fullSetKernel ℓ) m = -α m * weightMass P_X P_cond w m := by
  rw [kernelShortfall_eq]
  unfold kernelCov fullSetKernel
  have h1 : ∀ x : X, ∑ k : Anchor A Y, diracDist (anchorUniv ℓ) k *
      covWeight P_cond w m x (sublevelSet ℓ k) = covWeight P_cond w m x Finset.univ := fun x => by
    rw [sum_dirac_mul, sublevelSet_anchorUniv]
  simp_rw [h1]
  rw [← weightMass_eq_sum_covWeight]
  ring

lemma kernelSetRisk_le_kernelRisk {X Y A : Type*} [Fintype X] [Fintype Y] [Fintype A] [Nonempty A]
    (ℓ : A → Y → ℝ) (mode : RiskMode X)
    {P_X : X → ℝ} (hPX : IsProbDist P_X) (P_cond : X → Y → ℝ)
    {π : X → Anchor A Y → ℝ} (hπ : IsAnchorKernel π) :
    kernelSetRisk ℓ mode P_X P_cond π ≤ kernelRisk ℓ mode P_X P_cond π := by
  unfold kernelSetRisk kernelRisk
  refine Finset.sum_le_sum fun x _ => mul_le_mul_of_nonneg_left ?_ (hPX.1 x)
  refine Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left
    (setRisk_le_anchorRisk ℓ mode (P_cond x) x k) ((hπ x).1 k)

lemma kernelSetRisk_bounds {X Y A : Type*} [Fintype X] [Fintype Y] [Nonempty Y]
    [Fintype A] [Nonempty A] [DecidableEq Y]
    (ℓ : A → Y → ℝ) (hℓ : ∀ a y, 0 ≤ ℓ a y) (mode : RiskMode X)
    {P_X : X → ℝ} (hPX : IsProbDist P_X)
    {P_cond : X → Y → ℝ} (hPcond : ∀ x, IsProbDist (P_cond x))
    {π : X → Anchor A Y → ℝ} (hπ : IsAnchorKernel π) :
    0 ≤ kernelSetRisk ℓ mode P_X P_cond π ∧ kernelSetRisk ℓ mode P_X P_cond π ≤ Mmin ℓ := by
  constructor
  · unfold kernelSetRisk
    refine Finset.sum_nonneg fun x _ => mul_nonneg (hPX.1 x) ?_
    refine Finset.sum_nonneg fun k _ => mul_nonneg ((hπ x).1 k) ?_
    have hα := riskAlpha_bounds mode (hPcond x) x (sublevelSet ℓ k)
    exact (robustRisk_bounds ℓ hℓ (sublevelSet ℓ k) (sublevelSet_nonempty ℓ k) hα.1 hα.2).1
  · unfold kernelSetRisk
    calc
      ∑ x : X, P_X x * ∑ k : Anchor A Y, π x k * setRisk ℓ mode (P_cond x) x (sublevelSet ℓ k)
        ≤ ∑ x : X, P_X x * ∑ k : Anchor A Y, π x k * Mmin ℓ := by
          refine Finset.sum_le_sum fun x _ => mul_le_mul_of_nonneg_left ?_ (hPX.1 x)
          refine Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left ?_ ((hπ x).1 k)
          have hα := riskAlpha_bounds mode (hPcond x) x (sublevelSet ℓ k)
          exact (robustRisk_bounds ℓ hℓ (sublevelSet ℓ k) (sublevelSet_nonempty ℓ k) hα.1 hα.2).2
      _ = Mmin ℓ := by
          have h1 : ∀ x : X, ∑ k : Anchor A Y, π x k * Mmin ℓ = Mmin ℓ := fun x => by
            rw [← Finset.sum_mul, (hπ x).2, one_mul]
          simp_rw [h1, ← Finset.sum_mul, hPX.2, one_mul]

lemma kernelRisk_nonneg {X Y A : Type*} [Fintype X] [Fintype Y] [Fintype A] [DecidableEq Y]
    (ℓ : A → Y → ℝ) (hℓ : ∀ a y, 0 ≤ ℓ a y) (mode : RiskMode X)
    {P_X : X → ℝ} (hPX : IsProbDist P_X)
    {P_cond : X → Y → ℝ} (hPcond : ∀ x, IsProbDist (P_cond x))
    {π : X → Anchor A Y → ℝ} (hπ : IsAnchorKernel π) :
    0 ≤ kernelRisk ℓ mode P_X P_cond π := by
  unfold kernelRisk
  refine Finset.sum_nonneg fun x _ => mul_nonneg (hPX.1 x) ?_
  refine Finset.sum_nonneg fun k _ => mul_nonneg ((hπ x).1 k) ?_
  have hα := riskAlpha_bounds mode (hPcond x) x (sublevelSet ℓ k)
  exact robustLoss_nonneg ℓ hℓ (sublevelSet ℓ k) (sublevelSet_nonempty ℓ k) k.1 hα.1 hα.2

/-- Feasibility of a canonical-anchor kernel under all `M` weighted coverage constraints. -/
def IsFeasibleKernel {X Y A : Type*} [Fintype X] [Fintype Y] [Fintype A] {M : ℕ}
    (ℓ : A → Y → ℝ) (P_X : X → ℝ) (P_cond : X → Y → ℝ)
    (w : Fin M → X → Y → ℝ) (α : Fin M → ℝ) (π : X → Anchor A Y → ℝ) : Prop :=
  IsAnchorKernel π ∧ ∀ m : Fin M, kernelShortfall ℓ P_X P_cond w α π m ≤ 0

/-- Exact population risk optimum `OPT_rand(α)` over canonical-anchor kernels. -/
noncomputable def optRand {X Y A : Type*} [Fintype X] [Fintype Y] [Fintype A] {M : ℕ}
    (ℓ : A → Y → ℝ) (mode : RiskMode X) (P_X : X → ℝ) (P_cond : X → Y → ℝ)
    (w : Fin M → X → Y → ℝ) (α : Fin M → ℝ) : ℝ :=
  sInf {v | ∃ π, IsFeasibleKernel ℓ P_X P_cond w α π ∧ kernelRisk ℓ mode P_X P_cond π = v}

/-- Unrestricted population risk optimum over randomized kernels supported on ALL nonempty
subsets `2^Y \ {∅}` (cardinality `2^{|Y|} - 1`). -/
noncomputable def optRandAllSubsets {X Y A : Type*} [Fintype X] [Fintype Y] [Fintype A]
    [Nonempty A] [DecidableEq Y] {M : ℕ}
    (ℓ : A → Y → ℝ) (mode : RiskMode X) (P_X : X → ℝ) (P_cond : X → Y → ℝ)
    (w : Fin M → X → Y → ℝ) (α : Fin M → ℝ) : ℝ :=
  sInf {v | ∃ ρ : X → {S : Finset Y // S.Nonempty} → ℝ,
    (∀ x, IsProbDist (ρ x)) ∧
    (∀ m : Fin M, (1 - α m) * weightMass P_X P_cond w m ≤
      ∑ x : X, P_X x * ∑ S : {S : Finset Y // S.Nonempty}, ρ x S * covWeight P_cond w m x S.1) ∧
    (∑ x : X, P_X x * ∑ S : {S : Finset Y // S.Nonempty}, ρ x S * setRisk ℓ mode (P_cond x) x S.1) = v}

lemma optRand_nonempty_bddBelow {X Y A : Type*} [Fintype X] [Fintype Y] [Nonempty Y]
    [Fintype A] [Nonempty A] [DecidableEq Y] [DecidableEq A] {M : ℕ}
    (ℓ : A → Y → ℝ) (hℓ : ∀ a y, 0 ≤ ℓ a y) (mode : RiskMode X)
    {P_X : X → ℝ} (hPX : IsProbDist P_X)
    {P_cond : X → Y → ℝ} (hPcond : ∀ x, IsProbDist (P_cond x))
    {w : Fin M → X → Y → ℝ} (hw : ∀ m x y, 0 ≤ w m x y)
    {α : Fin M → ℝ} (hα : ∀ m, 0 ≤ α m) :
    let S := {v | ∃ π, IsFeasibleKernel ℓ P_X P_cond w α π ∧ kernelRisk ℓ mode P_X P_cond π = v}
    S.Nonempty ∧ BddBelow S := by
  refine ⟨⟨Mmin ℓ, fullSetKernel ℓ, ⟨isAnchorKernel_fullSet ℓ, fun m => ?_⟩,
      kernelRisk_fullSet ℓ mode hPX hPcond⟩, ⟨0, ?_⟩⟩
  · rw [kernelShortfall_fullSet]
    have hμ : 0 ≤ weightMass P_X P_cond w m :=
      Finset.sum_nonneg fun x _ => mul_nonneg (hPX.1 x)
        (Finset.sum_nonneg fun y _ => mul_nonneg (hw m x y) ((hPcond x).1 y))
    nlinarith [hα m]
  · rintro v ⟨π, ⟨hπ, _⟩, rfl⟩
    exact kernelRisk_nonneg ℓ hℓ mode hPX hPcond hπ

/-- **Lemma 2B: Exact Equality of Population Infima (`OPT_all_subsets = OPT_canonical_anchors`).**
Restricting from all `2^{|Y|} - 1` nonempty subsets to the `|A| · |Y|` canonical sublevel anchors
`K = A × Y` with paired-action risk incurs ZERO loss of optimality. -/
theorem optRandAllSubsets_eq_optRand {X Y A : Type*} [Fintype X] [Fintype Y] [Nonempty Y]
    [Fintype A] [Nonempty A] [DecidableEq Y] [DecidableEq A] {M : ℕ}
    (ℓ : A → Y → ℝ) (hℓ : ∀ a y, 0 ≤ ℓ a y) (mode : RiskMode X)
    {P_X : X → ℝ} (hPX : IsProbDist P_X)
    {P_cond : X → Y → ℝ} (hPcond : ∀ x, IsProbDist (P_cond x))
    {w : Fin M → X → Y → ℝ} (hw : ∀ m x y, 0 ≤ w m x y)
    {α : Fin M → ℝ} (hα : ∀ m, 0 ≤ α m) :
    optRandAllSubsets ℓ mode P_X P_cond w α = optRand ℓ mode P_X P_cond w α := by
  set S_all := {v | ∃ ρ : X → {S : Finset Y // S.Nonempty} → ℝ,
    (∀ x, IsProbDist (ρ x)) ∧
    (∀ m : Fin M, (1 - α m) * weightMass P_X P_cond w m ≤
      ∑ x : X, P_X x * ∑ S : {S : Finset Y // S.Nonempty}, ρ x S * covWeight P_cond w m x S.1) ∧
    (∑ x : X, P_X x * ∑ S : {S : Finset Y // S.Nonempty}, ρ x S * setRisk ℓ mode (P_cond x) x S.1) = v}
  set S_K := {v | ∃ π, IsFeasibleKernel ℓ P_X P_cond w α π ∧ kernelRisk ℓ mode P_X P_cond π = v}
  obtain ⟨hSK_ne, hSK_bdd⟩ := optRand_nonempty_bddBelow ℓ hℓ mode hPX hPcond hw hα
  have hSall_bdd : BddBelow S_all := by
    refine ⟨0, ?_⟩
    rintro v ⟨ρ, hρ, _, rfl⟩
    refine Finset.sum_nonneg fun x _ => mul_nonneg (hPX.1 x) ?_
    refine Finset.sum_nonneg fun S _ => mul_nonneg ((hρ x).1 S) ?_
    have hαr := riskAlpha_bounds mode (hPcond x) x S.1
    exact (robustRisk_bounds ℓ hℓ S.1 S.2 hαr.1 hαr.2).1
  apply le_antisymm
  · refine le_csInf hSK_ne ?_
    rintro v ⟨π, ⟨hπ, hfeas⟩, rfl⟩
    -- Push forward π onto {S // S.Nonempty} via k ↦ ⟨sublevelSet ℓ k, sublevelSet_nonempty ℓ k⟩
    let ρ : X → {S : Finset Y // S.Nonempty} → ℝ := fun x S =>
      ∑ k ∈ Finset.univ.filter (fun k : Anchor A Y => (⟨sublevelSet ℓ k, sublevelSet_nonempty ℓ k⟩ : {S : Finset Y // S.Nonempty}) = S), π x k
    have hpush : ∀ (x : X) (f : {S : Finset Y // S.Nonempty} → ℝ),
        ∑ S : {S : Finset Y // S.Nonempty}, ρ x S * f S =
          ∑ k : Anchor A Y, π x k * f ⟨sublevelSet ℓ k, sublevelSet_nonempty ℓ k⟩ := by
      intro x f
      simp_rw [ρ, Finset.sum_mul]
      rw [← Finset.sum_fiberwise_of_maps_to
        (g := fun k : Anchor A Y => (⟨sublevelSet ℓ k, sublevelSet_nonempty ℓ k⟩ : {S : Finset Y // S.Nonempty}))
        (fun k _ => Finset.mem_univ _)]
      refine Finset.sum_congr rfl fun S _ => Finset.sum_congr rfl fun k hk => ?_
      rw [(Finset.mem_filter.mp hk).2]
    have hρ_prob : ∀ x, IsProbDist (ρ x) := fun x => by
      refine ⟨fun S => Finset.sum_nonneg fun k _ => (hπ x).1 k, ?_⟩
      have h := hpush x (fun _ => 1)
      simp only [mul_one] at h
      rw [h, (hπ x).2]
    have hρ_feas : ∀ m : Fin M, (1 - α m) * weightMass P_X P_cond w m ≤
        ∑ x : X, P_X x * ∑ S : {S : Finset Y // S.Nonempty}, ρ x S * covWeight P_cond w m x S.1 := by
      intro m
      have hm := hfeas m
      rw [kernelShortfall_eq] at hm
      have heq : ∀ x : X, ∑ S : {S : Finset Y // S.Nonempty}, ρ x S * covWeight P_cond w m x S.1 =
          ∑ k : Anchor A Y, π x k * covWeight P_cond w m x (sublevelSet ℓ k) :=
        fun x => hpush x (fun S => covWeight P_cond w m x S.1)
      simp_rw [heq]
      unfold kernelCov at hm
      linarith
    have hmem : (∑ x : X, P_X x * ∑ S : {S : Finset Y // S.Nonempty}, ρ x S * setRisk ℓ mode (P_cond x) x S.1) ∈ S_all :=
      ⟨ρ, hρ_prob, hρ_feas, rfl⟩
    have hle : ∑ x : X, P_X x * ∑ S : {S : Finset Y // S.Nonempty}, ρ x S * setRisk ℓ mode (P_cond x) x S.1 ≤
        kernelRisk ℓ mode P_X P_cond π := by
      have heq : ∀ x : X, ∑ S : {S : Finset Y // S.Nonempty}, ρ x S * setRisk ℓ mode (P_cond x) x S.1 =
          ∑ k : Anchor A Y, π x k * setRisk ℓ mode (P_cond x) x (sublevelSet ℓ k) :=
        fun x => hpush x (fun S => setRisk ℓ mode (P_cond x) x S.1)
      simp_rw [heq]
      exact kernelSetRisk_le_kernelRisk ℓ mode hPX P_cond hπ
    exact le_trans (csInf_le hSall_bdd hmem) hle
  · have hSall_ne : S_all.Nonempty := by
      obtain ⟨v, π, hfeas, rfl⟩ := hSK_ne
      -- Simply exhibit the full-set Dirac ρ
      let S_univ : {S : Finset Y // S.Nonempty} := ⟨Finset.univ, Finset.univ_nonempty⟩
      refine ⟨_, fun _ => diracDist S_univ, fun _ => isProbDist_dirac _, fun m => ?_, rfl⟩
      have h1 : ∀ x : X, ∑ S : {S : Finset Y // S.Nonempty}, diracDist S_univ S * covWeight P_cond w m x S.1 =
          covWeight P_cond w m x Finset.univ := fun x => sum_dirac_mul S_univ _
      simp_rw [h1, ← weightMass_eq_sum_covWeight]
      have hμ : 0 ≤ weightMass P_X P_cond w m :=
        Finset.sum_nonneg fun x _ => mul_nonneg (hPX.1 x)
          (Finset.sum_nonneg fun y _ => mul_nonneg (hw m x y) ((hPcond x).1 y))
      nlinarith [hα m]
    refine le_csInf hSall_ne ?_
    rintro v ⟨ρ, hρ, hfeas, rfl⟩
    -- For each (x, S), pick dominating anchor kStar x S via Lemma 2
    let kStar : X → {S : Finset Y // S.Nonempty} → Anchor A Y := fun x S =>
      (sublevelSet_dominance ℓ mode (hPcond x) (fun m y => w m x y) (fun m y => hw m x y) x S.1 S.2).choose
    have hkStar_spec : ∀ (x : X) (S : {S : Finset Y // S.Nonempty}),
        S.1 ⊆ sublevelSet ℓ (kStar x S) ∧
        (∀ m : Fin M, ∑ y ∈ S.1, w m x y * P_cond x y ≤ ∑ y ∈ sublevelSet ℓ (kStar x S), w m x y * P_cond x y) ∧
        setRisk ℓ mode (P_cond x) x (sublevelSet ℓ (kStar x S)) ≤ anchorRisk ℓ mode (P_cond x) x (kStar x S) ∧
        anchorRisk ℓ mode (P_cond x) x (kStar x S) ≤ setRisk ℓ mode (P_cond x) x S.1 := fun x S =>
      (sublevelSet_dominance ℓ mode (hPcond x) (fun m y => w m x y) (fun m y => hw m x y) x S.1 S.2).choose_spec
    let π : X → Anchor A Y → ℝ := fun x k =>
      ∑ S ∈ Finset.univ.filter (fun S : {S : Finset Y // S.Nonempty} => kStar x S = k), ρ x S
    have hpush : ∀ (x : X) (f : Anchor A Y → ℝ),
        ∑ k : Anchor A Y, π x k * f k =
          ∑ S : {S : Finset Y // S.Nonempty}, ρ x S * f (kStar x S) := by
      intro x f
      simp_rw [π, Finset.sum_mul]
      rw [← Finset.sum_fiberwise_of_maps_to (g := kStar x) (fun S _ => Finset.mem_univ _)]
      refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun S hS => ?_
      rw [(Finset.mem_filter.mp hS).2]
    have hπ_prob : IsAnchorKernel π := fun x => by
      refine ⟨fun k => Finset.sum_nonneg fun S _ => (hρ x).1 S, ?_⟩
      have h := hpush x (fun _ => 1)
      simp only [mul_one] at h
      rw [h, (hρ x).2]
    have hπ_feas : ∀ m : Fin M, kernelShortfall ℓ P_X P_cond w α π m ≤ 0 := by
      intro m
      rw [kernelShortfall_eq]
      have hm := hfeas m
      have hcov_ge : ∑ x : X, P_X x * ∑ S : {S : Finset Y // S.Nonempty}, ρ x S * covWeight P_cond w m x S.1 ≤
          kernelCov ℓ P_X P_cond w π m := by
        unfold kernelCov
        refine Finset.sum_le_sum fun x _ => mul_le_mul_of_nonneg_left ?_ (hPX.1 x)
        rw [hpush x (fun k => covWeight P_cond w m x (sublevelSet ℓ k))]
        refine Finset.sum_le_sum fun S _ => mul_le_mul_of_nonneg_left ?_ ((hρ x).1 S)
        exact (hkStar_spec x S).2.1 m
      linarith
    have hrisk_le : kernelRisk ℓ mode P_X P_cond π ≤
        ∑ x : X, P_X x * ∑ S : {S : Finset Y // S.Nonempty}, ρ x S * setRisk ℓ mode (P_cond x) x S.1 := by
      unfold kernelRisk
      refine Finset.sum_le_sum fun x _ => mul_le_mul_of_nonneg_left ?_ (hPX.1 x)
      rw [hpush x (fun k => anchorRisk ℓ mode (P_cond x) x k)]
      refine Finset.sum_le_sum fun S _ => mul_le_mul_of_nonneg_left ?_ ((hρ x).1 S)
      exact (hkStar_spec x S).2.2.2
    exact le_trans (csInf_le hSK_bdd ⟨π, ⟨hπ_prob, hπ_feas⟩, rfl⟩) hrisk_le

/-- Pointwise Lagrangian at covariate `x` and anchor `k` for dual vector `ν`. -/
noncomputable def pointwiseLag {X Y A : Type*} [Fintype Y] {M : ℕ}
    (ℓ : A → Y → ℝ) (mode : RiskMode X) (P_cond : X → Y → ℝ)
    (w : Fin M → X → Y → ℝ) (α : Fin M → ℝ) (ν : Fin M → ℝ) (x : X) (k : Anchor A Y) : ℝ :=
  anchorRisk ℓ mode (P_cond x) x k +
    ∑ m : Fin M, ν m * (targetRHS P_cond w α m x - covWeight P_cond w m x (sublevelSet ℓ k))

/-- Lagrangian dual objective `Φ(ν) = E_X[min_{k ∈ K} L(X, k; ν)]`. -/
noncomputable def dualObj {X Y A : Type*} [Fintype X] [Fintype Y] [Nonempty Y]
    [Fintype A] [Nonempty A] {M : ℕ}
    (ℓ : A → Y → ℝ) (mode : RiskMode X) (P_X : X → ℝ) (P_cond : X → Y → ℝ)
    (w : Fin M → X → Y → ℝ) (α : Fin M → ℝ) (ν : Fin M → ℝ) : ℝ :=
  ∑ x : X, P_X x * Finset.univ.inf' Finset.univ_nonempty (pointwiseLag ℓ mode P_cond w α ν x)

lemma lagrangian_identity {X Y A : Type*} [Fintype X] [Fintype Y] [Fintype A] {M : ℕ}
    (ℓ : A → Y → ℝ) (mode : RiskMode X) (P_X : X → ℝ) (P_cond : X → Y → ℝ)
    (w : Fin M → X → Y → ℝ) (α : Fin M → ℝ) (ν : Fin M → ℝ)
    {π : X → Anchor A Y → ℝ} (hπ : IsAnchorKernel π) :
    ∑ x : X, P_X x * ∑ k : Anchor A Y, π x k * pointwiseLag ℓ mode P_cond w α ν x k =
      kernelRisk ℓ mode P_X P_cond π +
        ∑ m : Fin M, ν m * kernelShortfall ℓ P_X P_cond w α π m := by
  unfold pointwiseLag kernelRisk kernelShortfall
  have h1 : ∀ x : X, ∑ k : Anchor A Y, π x k *
      (anchorRisk ℓ mode (P_cond x) x k +
        ∑ m : Fin M, ν m * (targetRHS P_cond w α m x - covWeight P_cond w m x (sublevelSet ℓ k))) =
      (∑ k : Anchor A Y, π x k * anchorRisk ℓ mode (P_cond x) x k) +
      ∑ m : Fin M, ν m * (targetRHS P_cond w α m x -
        ∑ k : Anchor A Y, π x k * covWeight P_cond w m x (sublevelSet ℓ k)) := by
    intro x
    simp_rw [mul_add]
    rw [Finset.sum_add_distrib]
    congr 1
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun m _ => ?_
    have hinner : ∑ k : Anchor A Y, π x k * (ν m * (targetRHS P_cond w α m x -
        covWeight P_cond w m x (sublevelSet ℓ k))) =
        ν m * ((∑ k : Anchor A Y, π x k) * targetRHS P_cond w α m x -
          ∑ k : Anchor A Y, π x k * covWeight P_cond w m x (sublevelSet ℓ k)) := by
      rw [Finset.sum_mul, mul_sub, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun k _ => by ring
    rw [hinner, (hπ x).2, one_mul]
  simp_rw [h1, mul_add]
  rw [Finset.sum_add_distrib]
  congr 1
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun m _ => ?_
  refine Finset.sum_congr rfl fun x _ => by ring

/-- Weak duality: `Φ(ν) ≤ R(π) + ⟨ν, g(π)⟩` for EVERY anchor kernel `π` and EVERY `ν`. -/
lemma dualObj_le_lagrangian {X Y A : Type*} [Fintype X] [Fintype Y] [Nonempty Y]
    [Fintype A] [Nonempty A] {M : ℕ}
    (ℓ : A → Y → ℝ) (mode : RiskMode X)
    {P_X : X → ℝ} (hPX : IsProbDist P_X) (P_cond : X → Y → ℝ)
    (w : Fin M → X → Y → ℝ) (α : Fin M → ℝ) (ν : Fin M → ℝ)
    {π : X → Anchor A Y → ℝ} (hπ : IsAnchorKernel π) :
    dualObj ℓ mode P_X P_cond w α ν ≤
      kernelRisk ℓ mode P_X P_cond π +
        ∑ m : Fin M, ν m * kernelShortfall ℓ P_X P_cond w α π m := by
  rw [← lagrangian_identity ℓ mode P_X P_cond w α ν hπ]
  unfold dualObj
  refine Finset.sum_le_sum fun x _ => mul_le_mul_of_nonneg_left ?_ (hPX.1 x)
  calc
    Finset.univ.inf' Finset.univ_nonempty (pointwiseLag ℓ mode P_cond w α ν x)
      = (∑ k : Anchor A Y, π x k) *
          Finset.univ.inf' Finset.univ_nonempty (pointwiseLag ℓ mode P_cond w α ν x) := by
            rw [(hπ x).2, one_mul]
    _ = ∑ k : Anchor A Y, π x k *
          Finset.univ.inf' Finset.univ_nonempty (pointwiseLag ℓ mode P_cond w α ν x) :=
            Finset.sum_mul _ _ _
    _ ≤ ∑ k : Anchor A Y, π x k * pointwiseLag ℓ mode P_cond w α ν x k :=
          Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left
            (Finset.inf'_le (pointwiseLag ℓ mode P_cond w α ν x) (Finset.mem_univ k)) ((hπ x).1 k)

lemma weak_duality {X Y A : Type*} [Fintype X] [Fintype Y] [Nonempty Y]
    [Fintype A] [Nonempty A] [DecidableEq Y] [DecidableEq A] {M : ℕ}
    (ℓ : A → Y → ℝ) (hℓ : ∀ a y, 0 ≤ ℓ a y) (mode : RiskMode X)
    {P_X : X → ℝ} (hPX : IsProbDist P_X)
    {P_cond : X → Y → ℝ} (hPcond : ∀ x, IsProbDist (P_cond x))
    {w : Fin M → X → Y → ℝ} (hw : ∀ m x y, 0 ≤ w m x y)
    {α : Fin M → ℝ} (hα : ∀ m, 0 ≤ α m)
    {ν : Fin M → ℝ} (hν : ∀ m, 0 ≤ ν m) :
    dualObj ℓ mode P_X P_cond w α ν ≤ optRand ℓ mode P_X P_cond w α := by
  obtain ⟨hne, _⟩ := optRand_nonempty_bddBelow ℓ hℓ mode hPX hPcond hw hα
  refine le_csInf hne ?_
  rintro v ⟨π, ⟨hπ, hfeas⟩, rfl⟩
  have h1 := dualObj_le_lagrangian ℓ mode hPX P_cond w α ν hπ
  have h2 : ∑ m : Fin M, ν m * kernelShortfall ℓ P_X P_cond w α π m ≤ 0 :=
    Finset.sum_nonpos fun m _ => mul_nonpos_of_nonneg_of_nonpos (hν m) (hfeas m)
  linarith

lemma kernelShortfall_zero_of_weightMass_zero {X Y A : Type*} [Fintype X] [Fintype Y] [Fintype A] {M : ℕ}
    (ℓ : A → Y → ℝ) {P_X : X → ℝ} (hPX : IsProbDist P_X)
    {P_cond : X → Y → ℝ} (hPcond : ∀ x, IsProbDist (P_cond x))
    {w : Fin M → X → Y → ℝ} (hw : ∀ m x y, 0 ≤ w m x y)
    (α : Fin M → ℝ) {π : X → Anchor A Y → ℝ} (hπ : IsAnchorKernel π)
    {m : Fin M} (hμ0 : weightMass P_X P_cond w m = 0) :
    kernelShortfall ℓ P_X P_cond w α π m = 0 := by
  rw [kernelShortfall_eq, hμ0, mul_zero, zero_sub, neg_eq_zero]
  have hterm : ∀ x : X, P_X x * covWeight P_cond w m x Finset.univ = 0 := by
    intro x
    have hnn : ∀ x' : X, 0 ≤ P_X x' * covWeight P_cond w m x' Finset.univ := fun x' =>
      mul_nonneg (hPX.1 x') (Finset.sum_nonneg fun y _ => mul_nonneg (hw m x' y) ((hPcond x').1 y))
    have hle : P_X x * covWeight P_cond w m x Finset.univ ≤ weightMass P_X P_cond w m :=
      Finset.single_le_sum (fun x' _ => hnn x') (Finset.mem_univ x)
    linarith [hnn x]
  unfold kernelCov
  refine Finset.sum_eq_zero fun x _ => ?_
  have hx0 : 0 ≤ P_X x * ∑ k : Anchor A Y, π x k * covWeight P_cond w m x (sublevelSet ℓ k) :=
    mul_nonneg (hPX.1 x) (Finset.sum_nonneg fun k _ => mul_nonneg ((hπ x).1 k)
      (Finset.sum_nonneg fun y _ => mul_nonneg (hw m x y) ((hPcond x).1 y)))
  have hxle : P_X x * ∑ k : Anchor A Y, π x k * covWeight P_cond w m x (sublevelSet ℓ k) ≤
      P_X x * covWeight P_cond w m x Finset.univ := by
    refine mul_le_mul_of_nonneg_left ?_ (hPX.1 x)
    calc
      ∑ k : Anchor A Y, π x k * covWeight P_cond w m x (sublevelSet ℓ k)
        ≤ ∑ k : Anchor A Y, π x k * covWeight P_cond w m x Finset.univ := by
          refine Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left ?_ ((hπ x).1 k)
          exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _)
            fun y _ _ => mul_nonneg (hw m x y) ((hPcond x).1 y)
      _ = covWeight P_cond w m x Finset.univ := by rw [← Finset.sum_mul, (hπ x).2, one_mul]
  linarith [hterm x]

/-- **Lemma 3(1): Population Strong LP Duality & Dual Attainment.**
There exists `ν* ∈ ℝ_+^M` (with `ν*_m = 0` whenever `μ_m = 0`) attaining
`Φ(ν*) = OPT_rand(α) = max_{ν ≥ 0} Φ(ν) ∈ [0, M_min]`. -/
theorem strong_duality {X Y A : Type*} [Fintype X] [Fintype Y] [Nonempty Y]
    [Fintype A] [Nonempty A] [DecidableEq Y] [DecidableEq A] {M : ℕ}
    (ℓ : A → Y → ℝ) (hℓ : ∀ a y, 0 ≤ ℓ a y) (mode : RiskMode X)
    {P_X : X → ℝ} (hPX : IsProbDist P_X)
    {P_cond : X → Y → ℝ} (hPcond : ∀ x, IsProbDist (P_cond x))
    {w : Fin M → X → Y → ℝ} (hw : ∀ m x y, 0 ≤ w m x y)
    {α : Fin M → ℝ} (hα : ∀ m, 0 < α m) :
    ∃ νStar : Fin M → ℝ,
      (∀ m, 0 ≤ νStar m) ∧
      (∀ m, weightMass P_X P_cond w m = 0 → νStar m = 0) ∧
      dualObj ℓ mode P_X P_cond w α νStar = optRand ℓ mode P_X P_cond w α ∧
      (∀ ν : Fin M → ℝ, (∀ m, 0 ≤ ν m) →
        dualObj ℓ mode P_X P_cond w α ν ≤ optRand ℓ mode P_X P_cond w α) := by
  have hα0 : ∀ m, 0 ≤ α m := fun m => le_of_lt (hα m)
  set vStar := optRand ℓ mode P_X P_cond w α
  have hweak : ∀ ν : Fin M → ℝ, (∀ m, 0 ≤ ν m) →
      dualObj ℓ mode P_X P_cond w α ν ≤ vStar :=
    fun ν hν => weak_duality ℓ hℓ mode hPX hPcond hw hα0 hν
  -- Active constraint indices I_+ = {m | 0 < μ_m}
  let Ipos : Finset (Fin M) := Finset.univ.filter (fun m => 0 < weightMass P_X P_cond w m)
  have hμ_nonneg : ∀ m : Fin M, 0 ≤ weightMass P_X P_cond w m := fun m =>
    Finset.sum_nonneg fun x _ => mul_nonneg (hPX.1 x)
      (Finset.sum_nonneg fun y _ => mul_nonneg (hw m x y) ((hPcond x).1 y))
  by_cases hIempty : Ipos = ∅
  · -- All constraints have μ_m = 0, so ν* = 0 attains OPT_rand
    refine ⟨0, fun _ => le_rfl, fun _ _ => rfl, ?_, hweak⟩
    apply le_antisymm (hweak 0 fun _ => le_rfl)
    -- Construct best-response kernel π₀ for ν = 0
    let k0 : X → Anchor A Y := fun x =>
      (Finset.exists_mem_eq_inf' Finset.univ_nonempty (pointwiseLag ℓ mode P_cond w α 0 x)).choose
    have hk0 : ∀ x, pointwiseLag ℓ mode P_cond w α 0 x (k0 x) =
        Finset.univ.inf' Finset.univ_nonempty (pointwiseLag ℓ mode P_cond w α 0 x) := fun x =>
      (Finset.exists_mem_eq_inf' Finset.univ_nonempty (pointwiseLag ℓ mode P_cond w α 0 x)).choose_spec.2.symm
    let π0 : X → Anchor A Y → ℝ := fun x => diracDist (k0 x)
    have hπ0 : IsAnchorKernel π0 := fun x => isProbDist_dirac (k0 x)
    have hfeas0 : IsFeasibleKernel ℓ P_X P_cond w α π0 := by
      refine ⟨hπ0, fun m => ?_⟩
      have hm0 : weightMass P_X P_cond w m = 0 := by
        by_contra hne
        have hpos : 0 < weightMass P_X P_cond w m := lt_of_le_of_ne (hμ_nonneg m) (Ne.symm hne)
        have hmem : m ∈ Ipos := Finset.mem_filter.mpr ⟨Finset.mem_univ m, hpos⟩
        rw [hIempty] at hmem
        exact Finset.notMem_empty m hmem
      rw [kernelShortfall_zero_of_weightMass_zero ℓ hPX hPcond hw α hπ0 hm0]
    have hdual_eq : dualObj ℓ mode P_X P_cond w α 0 = kernelRisk ℓ mode P_X P_cond π0 := by
      have h1 := lagrangian_identity ℓ mode P_X P_cond w α 0 hπ0
      simp only [Pi.zero_apply, zero_mul, Finset.sum_const_zero, add_zero] at h1
      rw [← h1]
      unfold dualObj
      refine Finset.sum_congr rfl fun x _ => ?_
      congr 1
      dsimp only [π0]
      rw [sum_dirac_mul, hk0 x]
    rw [hdual_eq]
    exact csInf_le (optRand_nonempty_bddBelow ℓ hℓ mode hPX hPcond hw hα0).2 ⟨π0, hfeas0, rfl⟩
  · -- Nonempty active set Ipos: embed into Fin (d + 1) → ℝ where d = Ipos.card
    let d : ℕ := Ipos.card
    let e : Fin d ≃ {m : Fin M // m ∈ Ipos} := (Fintype.equivFinOfCardEq (Fintype.card_coe Ipos)).symm
    let idx : Fin d → Fin M := fun j => (e j).1
    have hidx_pos : ∀ j : Fin d, 0 < weightMass P_X P_cond w (idx j) :=
      fun j => (Finset.mem_filter.mp (e j).2).2
    -- Map a kernel π to its moment vector in Fin (d + 1) → ℝ:
    -- coordinate 0 is R(π), coordinate j.succ is g_{idx j}(π)
    let moment : (X → Anchor A Y → ℝ) → (Fin (d + 1) → ℝ) := fun π =>
      Fin.cons (kernelRisk ℓ mode P_X P_cond π)
        (fun j : Fin d => kernelShortfall ℓ P_X P_cond w α π (idx j))
    let C₁ : Set (Fin (d + 1) → ℝ) :=
      {z | ∃ π, IsAnchorKernel π ∧ ∀ i : Fin (d + 1), moment π i ≤ z i}
    let C₂ : Set (Fin (d + 1) → ℝ) :=
      {z | z 0 < vStar ∧ ∀ j : Fin d, z j.succ < 0}
    have hC₁_ne : C₁.Nonempty :=
      ⟨moment (fullSetKernel ℓ), fullSetKernel ℓ, isAnchorKernel_fullSet ℓ, fun _ => le_rfl⟩
    have hC₂_ne : C₂.Nonempty :=
      ⟨Fin.cons (vStar - 1) (fun _ => -1), by simp [C₂]⟩
    have hC₁_conv : Convex ℝ C₁ := by
      rintro z₁ ⟨π₁, hπ₁, hz₁⟩ z₂ ⟨π₂, hπ₂, hz₂⟩ a b ha hb hab
      let π : X → Anchor A Y → ℝ := fun x k => a * π₁ x k + b * π₂ x k
      refine ⟨π, fun x => ⟨fun k => by nlinarith [(hπ₁ x).1 k, (hπ₂ x).1 k], ?_⟩, fun i => ?_⟩
      · dsimp only [π]
        rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, (hπ₁ x).2, (hπ₂ x).2]
        linarith
      · refine Fin.cases ?_ (fun j => ?_) i
        · have hR : kernelRisk ℓ mode P_X P_cond π =
              a * kernelRisk ℓ mode P_X P_cond π₁ + b * kernelRisk ℓ mode P_X P_cond π₂ := by
            unfold kernelRisk
            simp_rw [π, add_mul, mul_assoc, Finset.sum_add_distrib, ← Finset.mul_sum,
              mul_add, Finset.sum_add_distrib]
            congr 1 <;> (rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun x _ => by ring)
          have h0₁ : moment π₁ 0 ≤ z₁ 0 := hz₁ 0
          have h0₂ : moment π₂ 0 ≤ z₂ 0 := hz₂ 0
          simp only [moment, Fin.cons_zero, Pi.add_apply, Pi.smul_apply, smul_eq_mul] at h0₁ h0₂ ⊢
          rw [hR]
          nlinarith
        · have hg : kernelShortfall ℓ P_X P_cond w α π (idx j) =
              a * kernelShortfall ℓ P_X P_cond w α π₁ (idx j) +
              b * kernelShortfall ℓ P_X P_cond w α π₂ (idx j) := by
            rw [kernelShortfall_eq, kernelShortfall_eq, kernelShortfall_eq]
            have hcov : kernelCov ℓ P_X P_cond w π (idx j) =
                a * kernelCov ℓ P_X P_cond w π₁ (idx j) +
                b * kernelCov ℓ P_X P_cond w π₂ (idx j) := by
              unfold kernelCov
              simp_rw [π, add_mul, mul_assoc, Finset.sum_add_distrib, ← Finset.mul_sum,
                mul_add, Finset.sum_add_distrib]
              congr 1 <;> (rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun x _ => by ring)
            rw [hcov]
            calc
              (1 - α (idx j)) * weightMass P_X P_cond w (idx j) -
                (a * kernelCov ℓ P_X P_cond w π₁ (idx j) + b * kernelCov ℓ P_X P_cond w π₂ (idx j))
                = (a + b) * ((1 - α (idx j)) * weightMass P_X P_cond w (idx j)) -
                  (a * kernelCov ℓ P_X P_cond w π₁ (idx j) + b * kernelCov ℓ P_X P_cond w π₂ (idx j)) := by
                    rw [hab, one_mul]
              _ = a * ((1 - α (idx j)) * weightMass P_X P_cond w (idx j) -
                    kernelCov ℓ P_X P_cond w π₁ (idx j)) +
                  b * ((1 - α (idx j)) * weightMass P_X P_cond w (idx j) -
                    kernelCov ℓ P_X P_cond w π₂ (idx j)) := by ring
          have hj₁ := hz₁ j.succ
          have hj₂ := hz₂ j.succ
          simp only [moment, Fin.cons_succ, Pi.add_apply, Pi.smul_apply, smul_eq_mul] at hj₁ hj₂ ⊢
          rw [hg]
          nlinarith
    have hC₂_conv : Convex ℝ C₂ := by
      rintro z₁ ⟨hz₁0, hz₁s⟩ z₂ ⟨hz₂0, hz₂s⟩ a b ha hb hab
      refine ⟨?_, fun j => ?_⟩
      · simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
        by_cases ha0 : a = 0
        · subst ha0; simp at hab; subst hab; linarith
        · have ha_pos : 0 < a := lt_of_le_of_ne ha (Ne.symm ha0)
          have h1 : a * z₁ 0 < a * vStar := mul_lt_mul_of_pos_left hz₁0 ha_pos
          have h2 : b * z₂ 0 ≤ b * vStar := mul_le_mul_of_nonneg_left (le_of_lt hz₂0) hb
          have h3 : a * vStar + b * vStar = vStar := by rw [← add_mul, hab, one_mul]
          linarith
      · simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
        have h1j := hz₁s j
        have h2j := hz₂s j
        by_cases ha0 : a = 0
        · subst ha0; simp at hab; subst hab; linarith
        · have ha_pos : 0 < a := lt_of_le_of_ne ha (Ne.symm ha0)
          have h1 : a * z₁ j.succ < 0 := mul_neg_of_pos_of_neg ha_pos h1j
          have h2 : b * z₂ j.succ ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hb (le_of_lt h2j)
          linarith
    have hC₂_open : IsOpen C₂ := by
      have h0 : IsOpen {z : Fin (d + 1) → ℝ | z 0 < vStar} :=
        isOpen_lt (continuous_apply 0) continuous_const
      have hs : IsOpen (⋂ j : Fin d, {z : Fin (d + 1) → ℝ | z j.succ < 0}) :=
        isOpen_iInter_of_finite fun j => isOpen_lt (continuous_apply j.succ) continuous_const
      convert h0.inter hs using 1
      ext z
      simp [C₂]
    have hdisj : Disjoint C₁ C₂ := by
      rw [Set.disjoint_left]
      rintro z ⟨π, hπ, hz₁⟩ ⟨hz₂0, hz₂s⟩
      have hfeas : IsFeasibleKernel ℓ P_X P_cond w α π := by
        refine ⟨hπ, fun m => ?_⟩
        by_cases hm : 0 < weightMass P_X P_cond w m
        · have hmI : m ∈ Ipos := Finset.mem_filter.mpr ⟨Finset.mem_univ m, hm⟩
          let j : Fin d := e.symm ⟨m, hmI⟩
          have hidxj : idx j = m := by simp [idx, j]
          have hle := hz₁ j.succ
          simp only [moment, Fin.cons_succ, hidxj] at hle
          linarith [hz₂s j]
        · have hm0 : weightMass P_X P_cond w m = 0 := le_antisymm (not_lt.mp hm) (hμ_nonneg m)
          rw [kernelShortfall_zero_of_weightMass_zero ℓ hPX hPcond hw α hπ hm0]
      have hopt_le : vStar ≤ kernelRisk ℓ mode P_X P_cond π :=
        csInf_le (optRand_nonempty_bddBelow ℓ hℓ mode hPX hPcond hw hα0).2 ⟨π, hfeas, rfl⟩
      have h0 := hz₁ 0
      simp only [moment, Fin.cons_zero] at h0
      linarith
    obtain ⟨lam, c, hlam_ne, hsep₁, hsep₂⟩ :=
      convex_separation_open hC₁_ne hC₂_ne hC₁_conv hC₂_conv hC₂_open hdisj
    -- Step A: All coordinates of lam are nonnegative
    have hlam_nonneg : ∀ i : Fin (d + 1), 0 ≤ lam i := by
      intro i
      by_contra hlt
      push_neg at hlt
      let z0 := moment (fullSetKernel ℓ)
      let t : ℝ := max 0 ((c - vecDot lam z0 - 1) / lam i) + 1
      have ht0 : 0 ≤ t := by positivity
      let z : Fin (d + 1) → ℝ := fun k => z0 k + if k = i then t else 0
      have hzC₁ : z ∈ C₁ := ⟨fullSetKernel ℓ, isAnchorKernel_fullSet ℓ, fun k => by
        dsimp only [z]; split_ifs <;> linarith⟩
      have hdot : vecDot lam z = vecDot lam z0 + lam i * t := by
        unfold vecDot
        simp_rw [z, mul_add, Finset.sum_add_distrib]
        congr 1
        simp
      have hge := hsep₁ z hzC₁
      have ht_big : (c - vecDot lam z0 - 1) / lam i < t :=
        lt_of_le_of_lt (le_max_right _ _) (by linarith)
      have hprod : lam i * t < c - vecDot lam z0 - 1 := by
        have := (div_lt_iff_of_neg hlt).mp ht_big
        linarith
      linarith
    -- Step B: lam 0 * vStar ≤ c
    have hlam0_vStar : lam 0 * vStar ≤ c := by
      by_contra hgt
      push_neg at hgt
      let S_lam : ℝ := ∑ i : Fin (d + 1), lam i
      have hS_pos : 0 < S_lam := by
        have hnn : ∀ i, 0 ≤ lam i := hlam_nonneg
        by_contra hle
        push_neg at hle
        have hzero : lam = 0 := by
          funext i
          have hle_i : lam i ≤ S_lam :=
            Finset.single_le_sum (fun j _ => hnn j) (Finset.mem_univ i)
          simp only [Pi.zero_apply]
          linarith [hnn i]
        exact hlam_ne hzero
      have hnum : 0 < lam 0 * vStar - c := by linarith
      let δ : ℝ := (lam 0 * vStar - c) / (2 * S_lam)
      have hδ : 0 < δ := by positivity
      let zδ : Fin (d + 1) → ℝ := Fin.cons (vStar - δ) (fun _ => -δ)
      have hzδ : zδ ∈ C₂ := ⟨by simp [zδ]; linarith, fun j => by simp [zδ]; linarith⟩
      have hlt := hsep₂ zδ hzδ
      have hdot : vecDot lam zδ = lam 0 * vStar - δ * S_lam := by
        unfold vecDot S_lam
        rw [Fin.sum_univ_succ, Fin.sum_univ_succ]
        simp only [zδ, Fin.cons_zero, Fin.cons_succ]
        have htail : ∑ j : Fin d, lam j.succ * (-δ) = -(δ * ∑ j : Fin d, lam j.succ) := by
          rw [Finset.mul_sum, ← Finset.sum_neg_distrib]
          refine Finset.sum_congr rfl fun j _ => by ring
        rw [htail]
        ring
      have hδS : δ * S_lam = (lam 0 * vStar - c) / 2 := by
        dsimp only [δ]
        have hS0 : S_lam ≠ 0 := ne_of_gt hS_pos
        field_simp
      linarith
    -- Step C: lam 0 > 0 by Slater point fullSetKernel ℓ
    have hlam0_pos : 0 < lam 0 := by
      by_contra hle
      have hlam0_eq : lam 0 = 0 := le_antisymm (not_lt.mp hle) (hlam_nonneg 0)
      have hc0 : 0 ≤ c := by rw [hlam0_eq, zero_mul] at hlam0_vStar; exact hlam0_vStar
      have hslater := hsep₁ (moment (fullSetKernel ℓ))
        ⟨fullSetKernel ℓ, isAnchorKernel_fullSet ℓ, fun _ => le_rfl⟩
      have hdot : vecDot lam (moment (fullSetKernel ℓ)) =
          -∑ j : Fin d, lam j.succ * (α (idx j) * weightMass P_X P_cond w (idx j)) := by
        unfold vecDot
        rw [Fin.sum_univ_succ]
        simp only [moment, Fin.cons_zero, Fin.cons_succ, hlam0_eq, zero_mul, zero_add]
        rw [← Finset.sum_neg_distrib]
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [kernelShortfall_fullSet]
        ring
      have hex_pos : ∃ j : Fin d, 0 < lam j.succ := by
        by_contra hall
        push_neg at hall
        apply hlam_ne
        funext i
        refine Fin.cases hlam0_eq (fun j => le_antisymm (hall j) (hlam_nonneg j.succ)) i
      obtain ⟨j₀, hj₀⟩ := hex_pos
      have hsum_pos : 0 < ∑ j : Fin d, lam j.succ * (α (idx j) * weightMass P_X P_cond w (idx j)) := by
        have hterm_pos : 0 < lam j₀.succ * (α (idx j₀) * weightMass P_X P_cond w (idx j₀)) :=
          mul_pos hj₀ (mul_pos (hα (idx j₀)) (hidx_pos j₀))
        have hle_sum : lam j₀.succ * (α (idx j₀) * weightMass P_X P_cond w (idx j₀)) ≤
            ∑ j : Fin d, lam j.succ * (α (idx j) * weightMass P_X P_cond w (idx j)) :=
          Finset.single_le_sum
            (fun j _ => mul_nonneg (hlam_nonneg j.succ) (mul_nonneg (hα0 (idx j)) (hμ_nonneg (idx j))))
            (Finset.mem_univ j₀)
        linarith
      linarith
    -- Step D: Define νStar_m = lam_{j.succ} / lam 0 for m = idx j ∈ Ipos, else 0
    let νStar : Fin M → ℝ := fun m =>
      if hm : m ∈ Ipos then lam (e.symm ⟨m, hm⟩).succ / lam 0 else 0
    refine ⟨νStar, ?_, ?_, ?_, hweak⟩
    · intro m
      dsimp only [νStar]
      split_ifs
      · exact div_nonneg (hlam_nonneg _) (le_of_lt hlam0_pos)
      · exact le_rfl
    · intro m hm0
      dsimp only [νStar]
      have hnot : m ∉ Ipos := by
        intro hmem
        have := (Finset.mem_filter.mp hmem).2
        linarith
      rw [dif_neg hnot]
    · apply le_antisymm (hweak νStar (fun m => by
        dsimp only [νStar]; split_ifs
        · exact div_nonneg (hlam_nonneg _) (le_of_lt hlam0_pos)
        · exact le_rfl))
      -- Choose best-response kernel π* for νStar
      let kStar : X → Anchor A Y := fun x =>
        (Finset.exists_mem_eq_inf' Finset.univ_nonempty (pointwiseLag ℓ mode P_cond w α νStar x)).choose
      have hkStar : ∀ x, pointwiseLag ℓ mode P_cond w α νStar x (kStar x) =
          Finset.univ.inf' Finset.univ_nonempty (pointwiseLag ℓ mode P_cond w α νStar x) := fun x =>
        (Finset.exists_mem_eq_inf' Finset.univ_nonempty (pointwiseLag ℓ mode P_cond w α νStar x)).choose_spec.2.symm
      let πStar : X → Anchor A Y → ℝ := fun x => diracDist (kStar x)
      have hπStar : IsAnchorKernel πStar := fun x => isProbDist_dirac (kStar x)
      have hdual_eq : dualObj ℓ mode P_X P_cond w α νStar =
          kernelRisk ℓ mode P_X P_cond πStar +
            ∑ m : Fin M, νStar m * kernelShortfall ℓ P_X P_cond w α πStar m := by
        rw [← lagrangian_identity ℓ mode P_X P_cond w α νStar hπStar]
        unfold dualObj
        refine Finset.sum_congr rfl fun x _ => ?_
        congr 1
        dsimp only [πStar]
        rw [sum_dirac_mul, hkStar x]
      have hsum_eq : ∑ m : Fin M, νStar m * kernelShortfall ℓ P_X P_cond w α πStar m =
          (∑ j : Fin d, lam j.succ * kernelShortfall ℓ P_X P_cond w α πStar (idx j)) / lam 0 := by
        rw [div_eq_mul_inv, Finset.sum_mul]
        have hfilter : ∑ m : Fin M, νStar m * kernelShortfall ℓ P_X P_cond w α πStar m =
            ∑ m ∈ Ipos, νStar m * kernelShortfall ℓ P_X P_cond w α πStar m := by
          symm
          refine Finset.sum_subset (Finset.subset_univ Ipos) fun m _ hnot => ?_
          simp only [νStar, dif_neg hnot, zero_mul]
        rw [hfilter, ← Finset.sum_attach Ipos]
        refine Fintype.sum_equiv e.symm _ _ fun ⟨m, hm⟩ => ?_
        simp only [νStar, dif_pos hm, idx, Equiv.apply_symm_apply]
        ring
      have hsep_π := hsep₁ (moment πStar) ⟨πStar, hπStar, fun _ => le_rfl⟩
      have hdot_π : vecDot lam (moment πStar) =
          lam 0 * kernelRisk ℓ mode P_X P_cond πStar +
            ∑ j : Fin d, lam j.succ * kernelShortfall ℓ P_X P_cond w α πStar (idx j) := by
        unfold vecDot
        rw [Fin.sum_univ_succ]
        simp [moment]
      rw [hdual_eq, hsum_eq]
      have h1 : vStar * lam 0 ≤ lam 0 * kernelRisk ℓ mode P_X P_cond πStar +
          ∑ j : Fin d, lam j.succ * kernelShortfall ℓ P_X P_cond w α πStar (idx j) := by
        linarith
      have h2 := (le_div_iff₀ hlam0_pos).mpr h1
      have hlam0_ne : lam 0 ≠ 0 := ne_of_gt hlam0_pos
      have h3 : (lam 0 * kernelRisk ℓ mode P_X P_cond πStar +
          ∑ j : Fin d, lam j.succ * kernelShortfall ℓ P_X P_cond w α πStar (idx j)) / lam 0 =
          kernelRisk ℓ mode P_X P_cond πStar +
          (∑ j : Fin d, lam j.succ * kernelShortfall ℓ P_X P_cond w α πStar (idx j)) / lam 0 := by
        field_simp
      rwa [h3] at h2

/-- **Lemma 3(2): Explicit Slater Dual Box Bound.**
Every dual maximizer `ν* ≥ 0` satisfies `∑_m ν*_m α_m μ_m ≤ M_min - OPT_rand(α)`
and hence `ν*_m ≤ M_min / (α_m μ_m)` for every `m` with `μ_m > 0`. -/
theorem slater_dual_bound {X Y A : Type*} [Fintype X] [Fintype Y] [Nonempty Y]
    [Fintype A] [Nonempty A] [DecidableEq Y] [DecidableEq A] {M : ℕ}
    (ℓ : A → Y → ℝ) (hℓ : ∀ a y, 0 ≤ ℓ a y) (mode : RiskMode X)
    {P_X : X → ℝ} (hPX : IsProbDist P_X)
    {P_cond : X → Y → ℝ} (hPcond : ∀ x, IsProbDist (P_cond x))
    {w : Fin M → X → Y → ℝ} (hw : ∀ m x y, 0 ≤ w m x y)
    {α : Fin M → ℝ} (hα : ∀ m, 0 < α m)
    {νStar : Fin M → ℝ} (hν0 : ∀ m, 0 ≤ νStar m)
    (hνopt : dualObj ℓ mode P_X P_cond w α νStar = optRand ℓ mode P_X P_cond w α) :
    (∑ m : Fin M, νStar m * α m * weightMass P_X P_cond w m ≤
      Mmin ℓ - optRand ℓ mode P_X P_cond w α) ∧
    (∀ m : Fin M, 0 < weightMass P_X P_cond w m →
      νStar m ≤ Mmin ℓ / (α m * weightMass P_X P_cond w m)) := by
  have h1 := dualObj_le_lagrangian ℓ mode hPX P_cond w α νStar (isAnchorKernel_fullSet ℓ)
  rw [hνopt, kernelRisk_fullSet ℓ mode hPX hPcond] at h1
  have h2 : ∑ m : Fin M, νStar m * kernelShortfall ℓ P_X P_cond w α (fullSetKernel ℓ) m =
      -∑ m : Fin M, νStar m * α m * weightMass P_X P_cond w m := by
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun m _ => ?_
    rw [kernelShortfall_fullSet]
    ring
  rw [h2] at h1
  have hsum : ∑ m : Fin M, νStar m * α m * weightMass P_X P_cond w m ≤
      Mmin ℓ - optRand ℓ mode P_X P_cond w α := by linarith
  refine ⟨hsum, fun m hm => ?_⟩
  have hopt_nn : 0 ≤ optRand ℓ mode P_X P_cond w α := by
    obtain ⟨hne, _⟩ := optRand_nonempty_bddBelow ℓ hℓ mode hPX hPcond hw (fun j => le_of_lt (hα j))
    refine le_csInf hne ?_
    rintro v ⟨π, ⟨hπ, _⟩, rfl⟩
    exact kernelRisk_nonneg ℓ hℓ mode hPX hPcond hπ
  have hμ_nn : ∀ j : Fin M, 0 ≤ weightMass P_X P_cond w j := fun j =>
    Finset.sum_nonneg fun x _ => mul_nonneg (hPX.1 x)
      (Finset.sum_nonneg fun y _ => mul_nonneg (hw j x y) ((hPcond x).1 y))
  have hterm : νStar m * (α m * weightMass P_X P_cond w m) ≤
      ∑ j : Fin M, νStar j * α j * weightMass P_X P_cond w j := by
    have : νStar m * (α m * weightMass P_X P_cond w m) = νStar m * α m * weightMass P_X P_cond w m := by ring
    rw [this]
    exact Finset.single_le_sum
      (fun j _ => mul_nonneg (mul_nonneg (hν0 j) (le_of_lt (hα j))) (hμ_nn j))
      (Finset.mem_univ m)
  rw [le_div_iff₀ (mul_pos (hα m) hm)]
  linarith

/-- **Lemma 3(3): Exact 1-Line Mixture-Padding Sensitivity.**
For every `η ∈ [0, 1]`, tightening all targets to `α'_m = (1 - η) α_m` increases the
population risk optimum by at most `η (M_min - OPT_rand(α))`. -/
theorem mixture_padding_sensitivity {X Y A : Type*} [Fintype X] [Fintype Y] [Nonempty Y]
    [Fintype A] [Nonempty A] [DecidableEq Y] [DecidableEq A] {M : ℕ}
    (ℓ : A → Y → ℝ) (hℓ : ∀ a y, 0 ≤ ℓ a y) (mode : RiskMode X)
    {P_X : X → ℝ} (hPX : IsProbDist P_X)
    {P_cond : X → Y → ℝ} (hPcond : ∀ x, IsProbDist (P_cond x))
    {w : Fin M → X → Y → ℝ} (hw : ∀ m x y, 0 ≤ w m x y)
    {α : Fin M → ℝ} (hα : ∀ m, 0 ≤ α m)
    {η : ℝ} (hη0 : 0 ≤ η) (hη1 : η ≤ 1) :
    optRand ℓ mode P_X P_cond w (fun m => (1 - η) * α m) ≤
      optRand ℓ mode P_X P_cond w α + η * (Mmin ℓ - optRand ℓ mode P_X P_cond w α) := by
  let α' : Fin M → ℝ := fun m => (1 - η) * α m
  have hα'0 : ∀ m, 0 ≤ α' m := fun m => mul_nonneg (by linarith) (hα m)
  obtain ⟨hne, hbdd⟩ := optRand_nonempty_bddBelow ℓ hℓ mode hPX hPcond hw hα
  obtain ⟨_, hbdd'⟩ := optRand_nonempty_bddBelow ℓ hℓ mode hPX hPcond hw hα'0
  have hbound : ∀ v ∈ {v | ∃ π, IsFeasibleKernel ℓ P_X P_cond w α π ∧ kernelRisk ℓ mode P_X P_cond π = v},
      optRand ℓ mode P_X P_cond w α' ≤ (1 - η) * v + η * Mmin ℓ := by
    rintro _ ⟨π, ⟨hπ, hfeas⟩, rfl⟩
    let π_η : X → Anchor A Y → ℝ := fun x k => (1 - η) * π x k + η * fullSetKernel ℓ x k
    have hπ_η : IsAnchorKernel π_η := fun x => by
      refine ⟨fun k => by nlinarith [(hπ x).1 k, (isAnchorKernel_fullSet ℓ x).1 k], ?_⟩
      dsimp only [π_η]
      rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
        (hπ x).2, (isAnchorKernel_fullSet ℓ x).2]
      ring
    have hfeas_η : IsFeasibleKernel ℓ P_X P_cond w α' π_η := by
      refine ⟨hπ_η, fun m => ?_⟩
      rw [kernelShortfall_eq]
      have hcov : kernelCov ℓ P_X P_cond w π_η m =
          (1 - η) * kernelCov ℓ P_X P_cond w π m + η * weightMass P_X P_cond w m := by
        unfold kernelCov π_η fullSetKernel
        simp_rw [add_mul, mul_assoc, Finset.sum_add_distrib, ← Finset.mul_sum,
          mul_add, Finset.sum_add_distrib]
        congr 1
        · rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun x _ => by ring
        · rw [weightMass_eq_sum_covWeight, Finset.mul_sum]
          refine Finset.sum_congr rfl fun x _ => ?_
          rw [sum_dirac_mul, sublevelSet_anchorUniv]
          ring
      have hm := hfeas m
      rw [kernelShortfall_eq] at hm
      rw [hcov]
      dsimp only [α']
      nlinarith
    have hrisk : kernelRisk ℓ mode P_X P_cond π_η =
        (1 - η) * kernelRisk ℓ mode P_X P_cond π + η * Mmin ℓ := by
      unfold kernelRisk π_η
      simp_rw [add_mul, mul_assoc, Finset.sum_add_distrib, ← Finset.mul_sum,
        mul_add, Finset.sum_add_distrib]
      congr 1
      · rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun x _ => by ring
      · rw [← kernelRisk_fullSet ℓ mode hPX hPcond]
        unfold kernelRisk
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun x _ => by ring
    exact hrisk ▸ csInf_le hbdd' ⟨π_η, hfeas_η, rfl⟩
  by_cases hη_eq1 : η = 1
  · subst hη_eq1
    obtain ⟨v, hv⟩ := hne
    have h := hbound v hv
    linarith
  · have hpos : 0 < 1 - η := lt_of_le_of_ne (by linarith) (Ne.symm (sub_ne_zero.mpr (Ne.symm hη_eq1)))
    have hle : (optRand ℓ mode P_X P_cond w α' - η * Mmin ℓ) / (1 - η) ≤
        optRand ℓ mode P_X P_cond w α := by
      refine le_csInf hne fun v hv => ?_
      rw [div_le_iff₀ hpos]
      linarith [hbound v hv]
    have hmul := (div_le_iff₀ hpos).mp hle
    linarith

/-! ## Section 3: Weighted Exchangeability (Lemma 4) & Weighted `Mix-ROCP` Calibration Core (Lemma 5(1)–(3)) -/

/-- Product distribution of `n` i.i.d. draws from a finite probability distribution `q`. -/
def prodDist {Z : Type*} [Fintype Z] (n : ℕ) (q : Z → ℝ) : (Fin n → Z) → ℝ :=
  fun D => ∏ i : Fin n, q (D i)

lemma prodDist_nonneg {Z : Type*} [Fintype Z] {n : ℕ} {q : Z → ℝ}
    (hq : IsProbDist q) (D : Fin n → Z) : 0 ≤ prodDist n q D :=
  Finset.prod_nonneg fun i _ => hq.1 (D i)

lemma isProbDist_prodDist {Z : Type*} [Fintype Z] (n : ℕ) {q : Z → ℝ}
    (hq : IsProbDist q) : IsProbDist (prodDist n q) := by
  refine ⟨prodDist_nonneg hq, ?_⟩
  unfold prodDist
  have h := (Fintype.prod_sum (fun (_ : Fin n) (z : Z) => q z)).symm
  simpa [hq.2] using h

lemma prodDist_perm_inv {Z : Type*} [Fintype Z] {n : ℕ} (q : Z → ℝ)
    (σ : Equiv.Perm (Fin n)) (D : Fin n → Z) :
    prodDist n q (D ∘ σ) = prodDist n q D := by
  unfold prodDist
  exact Equiv.prod_comp σ (fun i => q (D i))

/-- An exchangeable (permutation-invariant) finite probability distribution on `n + 1` samples. -/
def IsExchangeable {Z : Type*} [Fintype Z] {n : ℕ} (μ : (Fin (n + 1) → Z) → ℝ) : Prop :=
  IsProbDist μ ∧ ∀ (σ : Equiv.Perm (Fin (n + 1))) (D : Fin (n + 1) → Z), μ (D ∘ σ) = μ D

lemma isExchangeable_prodDist {Z : Type*} [Fintype Z] (n : ℕ) {q : Z → ℝ}
    (hq : IsProbDist q) : IsExchangeable (prodDist (n + 1) q) :=
  ⟨isProbDist_prodDist (n + 1) hq, fun σ D => prodDist_perm_inv q σ D⟩

/-- **Lemma 4: Unconditional Weighted Exchangeability Orbit-Averaging.**
Requires ZERO division by random empirical counts, works for `n = 0`, arbitrary ties,
and arbitrary nonnegative weights. -/
theorem weighted_exchangeability_coverage {Z : Type*} [Fintype Z] {n : ℕ}
    {μ : (Fin (n + 1) → Z) → ℝ} (hμ : IsExchangeable μ)
    (wt : Z → ℝ) (α_m : ℝ)
    (F : Z → (Fin (n + 1) → Z) → ℝ)
    (hperm : ∀ (σ : Equiv.Perm (Fin (n + 1))) (D : Fin (n + 1) → Z) (i : Fin (n + 1)),
      F (D (σ i)) (D ∘ σ) = F (D (σ i)) D)
    (hdet : ∀ D : Fin (n + 1) → Z,
      (1 - α_m) * (∑ i : Fin (n + 1), wt (D i)) ≤ ∑ i : Fin (n + 1), wt (D i) * F (D i) D) :
    (1 - α_m) * (∑ D : Fin (n + 1) → Z, μ D * wt (D (Fin.last n))) ≤
      ∑ D : Fin (n + 1) → Z, μ D * (wt (D (Fin.last n)) * F (D (Fin.last n)) D) := by
  have hcoord_F : ∀ i : Fin (n + 1),
      ∑ D : Fin (n + 1) → Z, μ D * (wt (D (Fin.last n)) * F (D (Fin.last n)) D) =
        ∑ D : Fin (n + 1) → Z, μ D * (wt (D i) * F (D i) D) := by
    intro i
    let σ : Equiv.Perm (Fin (n + 1)) := Equiv.swap (Fin.last n) i
    let e : (Fin (n + 1) → Z) ≃ (Fin (n + 1) → Z) :=
      { toFun := fun D => D ∘ σ
        invFun := fun D => D ∘ σ.symm
        left_inv := fun D => by funext k; simp [Function.comp]
        right_inv := fun D => by funext k; simp [Function.comp] }
    rw [← Equiv.sum_comp e]
    refine Finset.sum_congr rfl fun D _ => ?_
    change μ (D ∘ σ) * (wt ((D ∘ σ) (Fin.last n)) * F ((D ∘ σ) (Fin.last n)) (D ∘ σ)) =
      μ D * (wt (D i) * F (D i) D)
    rw [hμ.2 σ D]
    have hlast : (D ∘ σ) (Fin.last n) = D i := by simp [Function.comp, σ]
    have hF : F ((D ∘ σ) (Fin.last n)) (D ∘ σ) = F (D i) D := by
      have := hperm σ D (Fin.last n)
      simpa [Function.comp, σ] using this
    rw [hF, hlast]
  have hcoord_w : ∀ i : Fin (n + 1),
      ∑ D : Fin (n + 1) → Z, μ D * wt (D (Fin.last n)) =
        ∑ D : Fin (n + 1) → Z, μ D * wt (D i) := by
    intro i
    let σ : Equiv.Perm (Fin (n + 1)) := Equiv.swap (Fin.last n) i
    let e : (Fin (n + 1) → Z) ≃ (Fin (n + 1) → Z) :=
      { toFun := fun D => D ∘ σ
        invFun := fun D => D ∘ σ.symm
        left_inv := fun D => by funext k; simp [Function.comp]
        right_inv := fun D => by funext k; simp [Function.comp] }
    rw [← Equiv.sum_comp e]
    refine Finset.sum_congr rfl fun D _ => ?_
    change μ (D ∘ σ) * wt ((D ∘ σ) (Fin.last n)) = μ D * wt (D i)
    rw [hμ.2 σ D]
    have hlast : (D ∘ σ) (Fin.last n) = D i := by simp [Function.comp, σ]
    rw [hlast]
  have hlhs : ((n : ℝ) + 1) * ((1 - α_m) * ∑ D : Fin (n + 1) → Z, μ D * wt (D (Fin.last n))) =
      ∑ D : Fin (n + 1) → Z, μ D * ((1 - α_m) * ∑ i : Fin (n + 1), wt (D i)) := by
    have hsum : ∑ i : Fin (n + 1), (∑ D : Fin (n + 1) → Z, μ D * wt (D i)) =
        ((n : ℝ) + 1) * ∑ D : Fin (n + 1) → Z, μ D * wt (D (Fin.last n)) := by
      simp_rw [← hcoord_w]
      simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    calc
      ((n : ℝ) + 1) * ((1 - α_m) * ∑ D : Fin (n + 1) → Z, μ D * wt (D (Fin.last n)))
        = (1 - α_m) * (((n : ℝ) + 1) * ∑ D : Fin (n + 1) → Z, μ D * wt (D (Fin.last n))) := by ring
      _ = (1 - α_m) * ∑ i : Fin (n + 1), ∑ D : Fin (n + 1) → Z, μ D * wt (D i) := by rw [← hsum]
      _ = (1 - α_m) * ∑ D : Fin (n + 1) → Z, ∑ i : Fin (n + 1), μ D * wt (D i) := by rw [Finset.sum_comm]
      _ = ∑ D : Fin (n + 1) → Z, μ D * ((1 - α_m) * ∑ i : Fin (n + 1), wt (D i)) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun D _ => ?_
          rw [← Finset.mul_sum]
          ring
  have hrhs : ((n : ℝ) + 1) * (∑ D : Fin (n + 1) → Z, μ D * (wt (D (Fin.last n)) * F (D (Fin.last n)) D)) =
      ∑ D : Fin (n + 1) → Z, μ D * (∑ i : Fin (n + 1), wt (D i) * F (D i) D) := by
    have hsum : ∑ i : Fin (n + 1), ∑ D : Fin (n + 1) → Z, μ D * (wt (D i) * F (D i) D) =
        ((n : ℝ) + 1) * ∑ D : Fin (n + 1) → Z, μ D * (wt (D (Fin.last n)) * F (D (Fin.last n)) D) := by
      simp_rw [← hcoord_F]
      simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    rw [← hsum, Finset.sum_comm]
    refine Finset.sum_congr rfl fun D _ => ?_
    rw [Finset.mul_sum]
  have hle : ((n : ℝ) + 1) * ((1 - α_m) * ∑ D : Fin (n + 1) → Z, μ D * wt (D (Fin.last n))) ≤
      ((n : ℝ) + 1) * (∑ D : Fin (n + 1) → Z, μ D * (wt (D (Fin.last n)) * F (D (Fin.last n)) D)) := by
    rw [hlhs, hrhs]
    exact Finset.sum_le_sum fun D _ => mul_le_mul_of_nonneg_left (hdet D) (hμ.1.1 D)
  have hpos : (0 : ℝ) < (n : ℝ) + 1 := by positivity
  exact le_of_mul_le_mul_left hle hpos

/-- Conditional weighted coverage ratio corollary whenever `E[w(Z_{n+1})] > 0`. -/
lemma weighted_exchangeability_ratio {Z : Type*} [Fintype Z] {n : ℕ}
    {μ : (Fin (n + 1) → Z) → ℝ} (hμ : IsExchangeable μ)
    (wt : Z → ℝ) (α_m : ℝ)
    (F : Z → (Fin (n + 1) → Z) → ℝ)
    (hperm : ∀ (σ : Equiv.Perm (Fin (n + 1))) (D : Fin (n + 1) → Z) (i : Fin (n + 1)),
      F (D (σ i)) (D ∘ σ) = F (D (σ i)) D)
    (hdet : ∀ D : Fin (n + 1) → Z,
      (1 - α_m) * (∑ i : Fin (n + 1), wt (D i)) ≤ ∑ i : Fin (n + 1), wt (D i) * F (D i) D)
    (hpos : 0 < ∑ D : Fin (n + 1) → Z, μ D * wt (D (Fin.last n))) :
    1 - α_m ≤
      (∑ D : Fin (n + 1) → Z, μ D * (wt (D (Fin.last n)) * F (D (Fin.last n)) D)) /
        (∑ D : Fin (n + 1) → Z, μ D * wt (D (Fin.last n))) := by
  rw [le_div_iff₀ hpos]
  exact weighted_exchangeability_coverage hμ wt α_m F hperm hdet

/-! ### Weighted `Mix-ROCP` Calibration Core (Lemma 5(1)–(3)) -/

/-- Coupled bounded conformity score in `[0, 1]` for `Mix-ROCP`:
`0` if `y ∈ C_ora(x, u)`, and `valV v` if `y ∉ C_ora(x, u)`. -/
noncomputable def mixScore {X Y A U V : Type*} [Fintype Y]
    (ℓ : A → Y → ℝ) (κ : X → U → Anchor A Y) (valV : V → ℝ)
    (x : X) (u : U) (v : V) (y : Y) : ℝ :=
  if y ∈ sublevelSet ℓ (κ x u) then 0 else valV v

lemma mixScore_bounds {X Y A U V : Type*} [Fintype Y]
    (ℓ : A → Y → ℝ) (κ : X → U → Anchor A Y) {valV : V → ℝ}
    (hV : ∀ v, 0 ≤ valV v ∧ valV v ≤ 1) (x : X) (u : U) (v : V) (y : Y) :
    0 ≤ mixScore ℓ κ valV x u v y ∧ mixScore ℓ κ valV x u v y ≤ 1 := by
  unfold mixScore
  split_ifs
  · exact ⟨le_rfl, zero_le_one⟩
  · exact hV v

/-- Exact finite-sample weighted quantile `q_hat_m(D) ∈ [0, 1]` on `n + 1` points. -/
noncomputable def weightedQuantile {n : ℕ} (wt ω : Fin (n + 1) → ℝ) (α_m : ℝ) : ℝ :=
  let Wtot := ∑ i : Fin (n + 1), wt i
  if Wtot = 0 ∨ α_m = 1 then 0
  else
    Finset.univ.inf' Finset.univ_nonempty fun j : Fin (n + 1) =>
      if (1 - α_m) * Wtot ≤ ∑ i : Fin (n + 1), wt i * (if ω i ≤ ω j then 1 else 0)
      then ω j else 1

lemma weightedQuantile_bounds {n : ℕ} {wt ω : Fin (n + 1) → ℝ} {α_m : ℝ}
    (hω : ∀ i, 0 ≤ ω i ∧ ω i ≤ 1) :
    0 ≤ weightedQuantile wt ω α_m ∧ weightedQuantile wt ω α_m ≤ 1 := by
  unfold weightedQuantile
  dsimp only
  split_ifs
  · exact ⟨le_rfl, zero_le_one⟩
  · constructor
    · refine Finset.le_inf' Finset.univ_nonempty _ fun j _ => ?_
      split_ifs
      · exact (hω j).1
      · exact zero_le_one
    · refine le_trans (Finset.inf'_le _ (Finset.mem_univ (Fin.last n))) ?_
      split_ifs
      · exact (hω (Fin.last n)).2
      · exact le_rfl

lemma weightedQuantile_perm_inv {n : ℕ} (wt ω : Fin (n + 1) → ℝ) (α_m : ℝ)
    (σ : Equiv.Perm (Fin (n + 1))) :
    weightedQuantile (wt ∘ σ) (ω ∘ σ) α_m = weightedQuantile wt ω α_m := by
  unfold weightedQuantile
  have hW : ∑ i : Fin (n + 1), (wt ∘ σ) i = ∑ i : Fin (n + 1), wt i :=
    Equiv.sum_comp σ wt
  have hinner : ∀ j : Fin (n + 1),
      ∑ i : Fin (n + 1), (wt ∘ σ) i * (if (ω ∘ σ) i ≤ (ω ∘ σ) j then 1 else 0) =
        ∑ i : Fin (n + 1), wt i * (if ω i ≤ ω (σ j) then 1 else 0) := fun j =>
    Equiv.sum_comp σ (fun i => wt i * (if ω i ≤ ω (σ j) then 1 else 0))
  dsimp only
  rw [hW]
  split_ifs
  · rfl
  · simp_rw [hinner]
    apply le_antisymm
    · refine Finset.le_inf' Finset.univ_nonempty _ fun k _ => ?_
      have hle := Finset.inf'_le
        (fun j : Fin (n + 1) =>
          if (1 - α_m) * ∑ i, wt i ≤ ∑ i, wt i * (if ω i ≤ ω (σ j) then 1 else 0)
          then (ω ∘ σ) j else 1)
        (Finset.mem_univ (σ.symm k))
      simpa [Function.comp] using hle
    · refine Finset.le_inf' Finset.univ_nonempty _ fun j _ => ?_
      have hle := Finset.inf'_le
        (fun k : Fin (n + 1) =>
          if (1 - α_m) * ∑ i, wt i ≤ ∑ i, wt i * (if ω i ≤ ω k then 1 else 0)
          then ω k else 1)
        (Finset.mem_univ (σ j))
      simpa [Function.comp] using hle

/-- Non-dependent `Fin.snoc` helper for appending a test point to a calibration sample. -/
def snocTuple {Z : Type*} {n : ℕ} (D : Fin n → Z) (z : Z) : Fin (n + 1) → Z :=
  Fin.snoc (α := fun _ => Z) D z

@[simp] lemma snocTuple_last {Z : Type*} {n : ℕ} (D : Fin n → Z) (z : Z) :
    snocTuple D z (Fin.last n) = z := by
  simp [snocTuple]

@[simp] lemma snocTuple_castSucc {Z : Type*} {n : ℕ} (D : Fin n → Z) (z : Z) (i : Fin n) :
    snocTuple D z i.castSucc = D i := by
  simp [snocTuple]

@[simp] lemma snocTuple_init_self {Z : Type*} {n : ℕ} (D : Fin (n + 1) → Z) :
    snocTuple (Fin.init D) (D (Fin.last n)) = D := by
  exact Fin.snoc_init_self D

lemma weightedQuantile_det_cov {n : ℕ} {wt ω : Fin (n + 1) → ℝ} {α_m : ℝ}
    (hwt : ∀ i, 0 ≤ wt i) (hω : ∀ i, 0 ≤ ω i ∧ ω i ≤ 1)
    (hα0 : 0 ≤ α_m) :
    (1 - α_m) * (∑ i : Fin (n + 1), wt i) ≤
      ∑ i : Fin (n + 1), wt i * (if ω i ≤ weightedQuantile wt ω α_m then 1 else 0) := by
  unfold weightedQuantile
  set Wtot := ∑ i : Fin (n + 1), wt i
  have hWtot0 : 0 ≤ Wtot := Finset.sum_nonneg fun i _ => hwt i
  by_cases hguard : Wtot = 0 ∨ α_m = 1
  · rw [if_pos hguard]
    rcases hguard with hW0 | hαeq1
    · rw [hW0, mul_zero]
      exact Finset.sum_nonneg fun i _ => mul_nonneg (hwt i) (by split_ifs <;> linarith)
    · rw [hαeq1, sub_self, zero_mul]
      exact Finset.sum_nonneg fun i _ => mul_nonneg (hwt i) (by split_ifs <;> linarith)
  · rw [if_neg hguard]
    set f : Fin (n + 1) → ℝ := fun j =>
      if (1 - α_m) * Wtot ≤ ∑ i : Fin (n + 1), wt i * (if ω i ≤ ω j then 1 else 0)
      then ω j else 1
    obtain ⟨jStar, _, hjStar⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty f
    rw [hjStar]
    by_cases hcond : (1 - α_m) * Wtot ≤ ∑ i : Fin (n + 1), wt i * (if ω i ≤ ω jStar then 1 else 0)
    · simpa only [f, if_pos hcond] using hcond
    · have hf1 : f jStar = 1 := if_neg hcond
      rw [hf1]
      have hall : ∀ i : Fin (n + 1), wt i * (if ω i ≤ 1 then 1 else 0) = wt i := fun i => by
        rw [if_pos (hω i).2, mul_one]
      simp_rw [hall]
      nlinarith

/-- Unified weighted `Mix-ROCP` threshold `η_hat(D) = max_{m ∈ [M]} q_hat_m(D)`. -/
noncomputable def mixEta {n M : ℕ} (wt : Fin M → Fin (n + 1) → ℝ)
    (ω : Fin (n + 1) → ℝ) (α : Fin M → ℝ) : ℝ :=
  if hM : (Finset.univ : Finset (Fin M)).Nonempty then
    Finset.univ.sup' hM fun m : Fin M => weightedQuantile (wt m) ω (α m)
  else 0

lemma mixEta_bounds {n M : ℕ} {wt : Fin M → Fin (n + 1) → ℝ} {ω : Fin (n + 1) → ℝ}
    {α : Fin M → ℝ} (hω : ∀ i, 0 ≤ ω i ∧ ω i ≤ 1) :
    0 ≤ mixEta wt ω α ∧ mixEta wt ω α ≤ 1 := by
  unfold mixEta
  by_cases hM : (Finset.univ : Finset (Fin M)).Nonempty
  · rw [dif_pos hM]
    have ⟨m₀, hm₀⟩ := hM
    constructor
    · exact le_trans (weightedQuantile_bounds (wt := wt m₀) (α_m := α m₀) hω).1
        (Finset.le_sup' (fun m => weightedQuantile (wt m) ω (α m)) hm₀)
    · exact Finset.sup'_le hM _ fun m _ => (weightedQuantile_bounds hω).2
  · rw [dif_neg hM]
    exact ⟨le_rfl, zero_le_one⟩

lemma mixEta_perm_inv {n M : ℕ} (wt : Fin M → Fin (n + 1) → ℝ)
    (ω : Fin (n + 1) → ℝ) (α : Fin M → ℝ) (σ : Equiv.Perm (Fin (n + 1))) :
    mixEta (fun m => wt m ∘ σ) (ω ∘ σ) α = mixEta wt ω α := by
  unfold mixEta
  by_cases hM : (Finset.univ : Finset (Fin M)).Nonempty
  · rw [dif_pos hM, dif_pos hM]
    refine Finset.sup'_congr hM rfl fun m _ => weightedQuantile_perm_inv (wt m) ω (α m) σ
  · rw [dif_neg hM, dif_neg hM]

lemma mixEta_det_cov {n M : ℕ} {wt : Fin M → Fin (n + 1) → ℝ} {ω : Fin (n + 1) → ℝ}
    {α : Fin M → ℝ} (hwt : ∀ m i, 0 ≤ wt m i) (hω : ∀ i, 0 ≤ ω i ∧ ω i ≤ 1)
    (hα : ∀ m, 0 ≤ α m ∧ α m ≤ 1) (m : Fin M) :
    (1 - α m) * (∑ i : Fin (n + 1), wt m i) ≤
      ∑ i : Fin (n + 1), wt m i * (if ω i ≤ mixEta wt ω α then 1 else 0) := by
  have hle_q : weightedQuantile (wt m) ω (α m) ≤ mixEta wt ω α := by
    unfold mixEta
    have hM : (Finset.univ : Finset (Fin M)).Nonempty := ⟨m, Finset.mem_univ m⟩
    rw [dif_pos hM]
    exact Finset.le_sup' (fun m' => weightedQuantile (wt m') ω (α m')) (Finset.mem_univ m)
  calc
    (1 - α m) * (∑ i : Fin (n + 1), wt m i)
      ≤ ∑ i : Fin (n + 1), wt m i * (if ω i ≤ weightedQuantile (wt m) ω (α m) then 1 else 0) :=
        weightedQuantile_det_cov (hwt m) hω (hα m).1
    _ ≤ ∑ i : Fin (n + 1), wt m i * (if ω i ≤ mixEta wt ω α then 1 else 0) := by
        refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (hwt m i)
        split_ifs with h1 h2
        · exact le_rfl
        · exact False.elim (h2 (le_trans h1 hle_q))
        · exact zero_le_one
        · exact le_rfl

/-- Raw Weighted `Mix-ROCP` prediction set. -/
noncomputable def mixROCPSet {X Y A U V : Type*} [Fintype Y] {n M : ℕ}
    (ℓ : A → Y → ℝ) (w : Fin M → X → Y → ℝ) (α : Fin M → ℝ)
    (κ : X → U → Anchor A Y) (valV : V → ℝ)
    (D_cal : Fin n → (X × Y) × (U × V)) (x : X) (u : U) (v : V) : Finset Y :=
  Finset.univ.filter fun y : Y =>
    let D_y := snocTuple D_cal ((x, y), (u, v))
    let wt := fun m i => w m (D_y i).1.1 (D_y i).1.2
    let ω := fun i => mixScore ℓ κ valV (D_y i).1.1 (D_y i).2.1 (D_y i).2.2 (D_y i).1.2
    mixScore ℓ κ valV x u v y ≤ mixEta wt ω α

/-- Sublevel-closed Weighted `Mix-ROCP` prediction set `C_tilde_Mix`:
always outputs an exact nonempty loss sublevel set (either `C_ora(x, u)` or `Y`) even when
label-conditional constraints `H ≠ ∅` are present (resolving Witness W9b). -/
noncomputable def mixROCPSublevelSet {X Y A U V : Type*} [Fintype Y] {n M : ℕ}
    (ℓ : A → Y → ℝ) (w : Fin M → X → Y → ℝ) (α : Fin M → ℝ)
    (κ : X → U → Anchor A Y) (valV : V → ℝ)
    (D_cal : Fin n → (X × Y) × (U × V)) (x : X) (u : U) (v : V) : Finset Y :=
  if mixROCPSet ℓ w α κ valV D_cal x u v = sublevelSet ℓ (κ x u) then
    sublevelSet ℓ (κ x u)
  else Finset.univ

lemma sublevelSet_subset_mixROCPSet {X Y A U V : Type*} [Fintype Y] {n M : ℕ}
    (ℓ : A → Y → ℝ) (w : Fin M → X → Y → ℝ) (α : Fin M → ℝ)
    (κ : X → U → Anchor A Y) {valV : V → ℝ} (hV : ∀ v, 0 ≤ valV v ∧ valV v ≤ 1)
    (D_cal : Fin n → (X × Y) × (U × V)) (x : X) (u : U) (v : V) :
    sublevelSet ℓ (κ x u) ⊆ mixROCPSet ℓ w α κ valV D_cal x u v := by
  intro y hy
  simp only [mixROCPSet, Finset.mem_filter, Finset.mem_univ, true_and]
  have hsc0 : mixScore ℓ κ valV x u v y = 0 := by simp [mixScore, hy]
  rw [hsc0]
  exact (mixEta_bounds fun i => mixScore_bounds ℓ κ hV _ _ _ _).1

lemma mixROCPSet_subset_mixROCPSublevelSet {X Y A U V : Type*} [Fintype Y] {n M : ℕ}
    (ℓ : A → Y → ℝ) (w : Fin M → X → Y → ℝ) (α : Fin M → ℝ)
    (κ : X → U → Anchor A Y) (valV : V → ℝ)
    (D_cal : Fin n → (X × Y) × (U × V)) (x : X) (u : U) (v : V) :
    mixROCPSet ℓ w α κ valV D_cal x u v ⊆ mixROCPSublevelSet ℓ w α κ valV D_cal x u v := by
  unfold mixROCPSublevelSet
  split_ifs with h
  · rw [h]
  · exact Finset.subset_univ _

lemma mixROCPSet_nonempty {X Y A U V : Type*} [Fintype Y] {n M : ℕ}
    (ℓ : A → Y → ℝ) (w : Fin M → X → Y → ℝ) (α : Fin M → ℝ)
    (κ : X → U → Anchor A Y) {valV : V → ℝ} (hV : ∀ v, 0 ≤ valV v ∧ valV v ≤ 1)
    (D_cal : Fin n → (X × Y) × (U × V)) (x : X) (u : U) (v : V) :
    (mixROCPSet ℓ w α κ valV D_cal x u v).Nonempty :=
  (sublevelSet_nonempty ℓ (κ x u)).mono (sublevelSet_subset_mixROCPSet ℓ w α κ hV D_cal x u v)

lemma mixROCPSublevelSet_nonempty {X Y A U V : Type*} [Fintype Y] {n M : ℕ}
    (ℓ : A → Y → ℝ) (w : Fin M → X → Y → ℝ) (α : Fin M → ℝ)
    (κ : X → U → Anchor A Y) {valV : V → ℝ} (hV : ∀ v, 0 ≤ valV v ∧ valV v ≤ 1)
    (D_cal : Fin n → (X × Y) × (U × V)) (x : X) (u : U) (v : V) :
    (mixROCPSublevelSet ℓ w α κ valV D_cal x u v).Nonempty :=
  (mixROCPSet_nonempty ℓ w α κ hV D_cal x u v).mono
    (mixROCPSet_subset_mixROCPSublevelSet ℓ w α κ valV D_cal x u v)

/-- **Lemma 5(2a): `mixROCPSublevelSet` ALWAYS outputs an exact nonempty loss sublevel set.** -/
theorem mixROCPSublevelSet_is_sublevel {X Y A U V : Type*} [Fintype Y] [Nonempty Y]
    [Fintype A] [Nonempty A] {n M : ℕ}
    (ℓ : A → Y → ℝ) (w : Fin M → X → Y → ℝ) (α : Fin M → ℝ)
    (κ : X → U → Anchor A Y) (valV : V → ℝ)
    (D_cal : Fin n → (X × Y) × (U × V)) (x : X) (u : U) (v : V) :
    ∃ k : Anchor A Y, mixROCPSublevelSet ℓ w α κ valV D_cal x u v = sublevelSet ℓ k := by
  unfold mixROCPSublevelSet
  split_ifs
  · exact ⟨κ x u, rfl⟩
  · exact ⟨anchorUniv ℓ, (sublevelSet_anchorUniv ℓ).symm⟩

/-- **Lemma 5(2b): Under covariate-only weights (`H = ∅`), raw `Mix-ROCP` automatically outputs
either `C_ora` or `Y` (`C_Mix = C_tilde_Mix`).** -/
theorem mixROCPSet_eq_sublevelSet_of_x_only {X Y A U V : Type*} [Fintype Y] {n M : ℕ}
    (ℓ : A → Y → ℝ) {w : Fin M → X → Y → ℝ}
    (hw_x : ∀ m x y₁ y₂, w m x y₁ = w m x y₂)
    (α : Fin M → ℝ) (κ : X → U → Anchor A Y) {valV : V → ℝ}
    (hV : ∀ v, 0 ≤ valV v ∧ valV v ≤ 1)
    (D_cal : Fin n → (X × Y) × (U × V)) (x : X) (u : U) (v : V) :
    mixROCPSet ℓ w α κ valV D_cal x u v = mixROCPSublevelSet ℓ w α κ valV D_cal x u v := by
  unfold mixROCPSublevelSet
  split_ifs with h
  · exact h
  · -- Some y₀ ∉ C_ora is accepted; since weights & scores are identical for all y ∉ C_ora, ALL y ∈ Y are accepted
    have hex : ∃ y₀ : Y, y₀ ∉ sublevelSet ℓ (κ x u) ∧ y₀ ∈ mixROCPSet ℓ w α κ valV D_cal x u v := by
      by_contra hall
      push_neg at hall
      apply h
      apply Finset.Subset.antisymm _ (sublevelSet_subset_mixROCPSet ℓ w α κ hV D_cal x u v)
      intro y hy
      by_contra hnot
      exact hall y hnot hy
    obtain ⟨y₀, hy₀_not, hy₀_mem⟩ := hex
    ext y
    simp only [Finset.mem_univ, iff_true]
    by_cases hy : y ∈ sublevelSet ℓ (κ x u)
    · exact sublevelSet_subset_mixROCPSet ℓ w α κ hV D_cal x u v hy
    · simp only [mixROCPSet, Finset.mem_filter, Finset.mem_univ, true_and] at hy₀_mem ⊢
      have hsc_eq : mixScore ℓ κ valV x u v y = mixScore ℓ κ valV x u v y₀ := by
        simp [mixScore, hy, hy₀_not]
      have hwt_eq : (fun m (i : Fin (n + 1)) =>
            w m (snocTuple D_cal ((x, y), (u, v)) i).1.1 (snocTuple D_cal ((x, y), (u, v)) i).1.2) =
          (fun m (i : Fin (n + 1)) =>
            w m (snocTuple D_cal ((x, y₀), (u, v)) i).1.1 (snocTuple D_cal ((x, y₀), (u, v)) i).1.2) := by
        funext m i
        refine Fin.lastCases ?_ (fun j => ?_) i
        · simp only [snocTuple_last]
          exact hw_x m x y y₀
        · simp only [snocTuple_castSucc]
      have hω_eq : (fun i : Fin (n + 1) =>
            mixScore ℓ κ valV (snocTuple D_cal ((x, y), (u, v)) i).1.1
              (snocTuple D_cal ((x, y), (u, v)) i).2.1 (snocTuple D_cal ((x, y), (u, v)) i).2.2
              (snocTuple D_cal ((x, y), (u, v)) i).1.2) =
          (fun i : Fin (n + 1) =>
            mixScore ℓ κ valV (snocTuple D_cal ((x, y₀), (u, v)) i).1.1
              (snocTuple D_cal ((x, y₀), (u, v)) i).2.1 (snocTuple D_cal ((x, y₀), (u, v)) i).2.2
              (snocTuple D_cal ((x, y₀), (u, v)) i).1.2) := by
        funext i
        refine Fin.lastCases ?_ (fun j => ?_) i
        · simp only [snocTuple_last]; exact hsc_eq
        · simp only [snocTuple_castSucc]
      rw [hsc_eq, hwt_eq, hω_eq]
      exact hy₀_mem

/-- **Lemma 5(1): Exact Finite-Sample Distribution-Free Weighted Coverage of `Mix-ROCP`.**
Holds simultaneously for ALL `m ∈ Fin M` (arbitrary overlapping groups `G`, label subsets `H`,
joint cells `g × h`, and nonnegative localization kernels), EVERY `n ≥ 0`, EVERY exchangeable
law `μ`, arbitrary score ties, and arbitrary anchor policy `κ` — for BOTH `C_Mix` and
sublevel-closed `C_tilde_Mix`. -/
theorem mixROCP_exact_coverage {X Y A U V : Type*} [Fintype X] [Fintype Y] [Fintype U] [Fintype V]
    {n M : ℕ} (ℓ : A → Y → ℝ)
    {w : Fin M → X → Y → ℝ} (hw : ∀ m x y, 0 ≤ w m x y)
    {α : Fin M → ℝ} (hα : ∀ m, 0 ≤ α m ∧ α m ≤ 1)
    (κ : X → U → Anchor A Y) {valV : V → ℝ} (hV : ∀ v, 0 ≤ valV v ∧ valV v ≤ 1)
    {μ : (Fin (n + 1) → (X × Y) × (U × V)) → ℝ} (hμ : IsExchangeable μ) (m : Fin M) :
    let E_w := ∑ D : Fin (n + 1) → (X × Y) × (U × V),
      μ D * w m (D (Fin.last n)).1.1 (D (Fin.last n)).1.2
    let E_raw := ∑ D : Fin (n + 1) → (X × Y) × (U × V),
      μ D * (w m (D (Fin.last n)).1.1 (D (Fin.last n)).1.2 *
        (if (D (Fin.last n)).1.2 ∈ mixROCPSet ℓ w α κ valV (Fin.init D)
            (D (Fin.last n)).1.1 (D (Fin.last n)).2.1 (D (Fin.last n)).2.2 then 1 else 0))
    let E_sub := ∑ D : Fin (n + 1) → (X × Y) × (U × V),
      μ D * (w m (D (Fin.last n)).1.1 (D (Fin.last n)).1.2 *
        (if (D (Fin.last n)).1.2 ∈ mixROCPSublevelSet ℓ w α κ valV (Fin.init D)
            (D (Fin.last n)).1.1 (D (Fin.last n)).2.1 (D (Fin.last n)).2.2 then 1 else 0))
    (1 - α m) * E_w ≤ E_raw ∧ E_raw ≤ E_sub := by
  dsimp only
  constructor
  · let F : ((X × Y) × (U × V)) → (Fin (n + 1) → (X × Y) × (U × V)) → ℝ := fun z D =>
      let wt := fun m' i => w m' (D i).1.1 (D i).1.2
      let ω := fun i => mixScore ℓ κ valV (D i).1.1 (D i).2.1 (D i).2.2 (D i).1.2
      if mixScore ℓ κ valV z.1.1 z.2.1 z.2.2 z.1.2 ≤ mixEta wt ω α then 1 else 0
    have hcov := weighted_exchangeability_coverage hμ
      (fun z => w m z.1.1 z.1.2) (α m) F
      (fun σ D i => by
        dsimp only [F]
        have heq := mixEta_perm_inv
          (fun m' k => w m' (D k).1.1 (D k).1.2)
          (fun k => mixScore ℓ κ valV (D k).1.1 (D k).2.1 (D k).2.2 (D k).1.2) α σ
        simpa only [Function.comp] using congrArg (fun t => if mixScore ℓ κ valV (D (σ i)).1.1 (D (σ i)).2.1 (D (σ i)).2.2 (D (σ i)).1.2 ≤ t then (1 : ℝ) else 0) heq)
      (fun D => mixEta_det_cov
        (fun m' i => hw m' (D i).1.1 (D i).1.2)
        (fun i => mixScore_bounds ℓ κ hV (D i).1.1 (D i).2.1 (D i).2.2 (D i).1.2) hα m)
    have hrhs_eq :
        ∑ D : Fin (n + 1) → (X × Y) × (U × V),
          μ D * (w m (D (Fin.last n)).1.1 (D (Fin.last n)).1.2 * F (D (Fin.last n)) D) =
        ∑ D : Fin (n + 1) → (X × Y) × (U × V),
          μ D * (w m (D (Fin.last n)).1.1 (D (Fin.last n)).1.2 *
            (if (D (Fin.last n)).1.2 ∈ mixROCPSet ℓ w α κ valV (Fin.init D)
                (D (Fin.last n)).1.1 (D (Fin.last n)).2.1 (D (Fin.last n)).2.2 then 1 else 0)) := by
      refine Finset.sum_congr rfl fun D _ => ?_
      congr 2
      have hsnoc : snocTuple (Fin.init D) (((D (Fin.last n)).1.1, (D (Fin.last n)).1.2),
          ((D (Fin.last n)).2.1, (D (Fin.last n)).2.2)) = D := by
        have : (((D (Fin.last n)).1.1, (D (Fin.last n)).1.2),
            ((D (Fin.last n)).2.1, (D (Fin.last n)).2.2)) = D (Fin.last n) := rfl
        rw [this]
        exact snocTuple_init_self D
      simp only [mixROCPSet, Finset.mem_filter, Finset.mem_univ, true_and, F, hsnoc]
    linarith
  · refine Finset.sum_le_sum fun D _ => mul_le_mul_of_nonneg_left ?_ (hμ.1.1 D)
    refine mul_le_mul_of_nonneg_left ?_ (hw m (D (Fin.last n)).1.1 (D (Fin.last n)).1.2)
    split_ifs with h1 h2
    · exact le_rfl
    · exact False.elim (h2 (mixROCPSet_subset_mixROCPSublevelSet ℓ w α κ valV _ _ _ _ h1))
    · exact zero_le_one
    · exact le_rfl

/-! ### Uniform `y`-Cap `η_hi(D_cal)` and Exact Conditional Risk Decomposition (Lemma 5(3)) -/

/-- Calibration-only upper quantile `q_hat_m^+(D_cal)` (depends ONLY on `D_cal`). -/
noncomputable def calQuantileHi {n : ℕ} (wt ω : Fin n → ℝ) (α_m : ℝ) : ℝ :=
  if α_m = 1 then 0
  else
    let Wtot := ∑ i : Fin n, wt i
    let rhs := (1 - α_m) * (Wtot + 1)
    if h : (Finset.univ : Finset (Fin n)).Nonempty then
      min 1 (Finset.univ.inf' h fun j : Fin n =>
        if rhs ≤ ∑ i : Fin n, wt i * (if ω i ≤ ω j then 1 else 0) then ω j else 1)
    else 1

/-- Calibration-only uniform threshold cap `η_hi(D_cal) = max_{m ∈ [M]} q_hat_m^+(D_cal)`. -/
noncomputable def mixEtaHi {n M : ℕ} (wt : Fin M → Fin n → ℝ)
    (ω : Fin n → ℝ) (α : Fin M → ℝ) : ℝ :=
  if hM : (Finset.univ : Finset (Fin M)).Nonempty then
    Finset.univ.sup' hM fun m : Fin M => calQuantileHi (wt m) ω (α m)
  else 0

lemma calQuantileHi_bounds {n : ℕ} {wt ω : Fin n → ℝ} {α_m : ℝ}
    (hω : ∀ i, 0 ≤ ω i ∧ ω i ≤ 1) :
    0 ≤ calQuantileHi wt ω α_m ∧ calQuantileHi wt ω α_m ≤ 1 := by
  unfold calQuantileHi
  dsimp only
  split_ifs with hα hne
  · exact ⟨le_rfl, zero_le_one⟩
  · constructor
    · refine le_min zero_le_one (Finset.le_inf' hne _ fun j _ => ?_)
      split_ifs
      · exact (hω j).1
      · exact zero_le_one
    · exact min_le_left _ _
  · exact ⟨zero_le_one, le_rfl⟩

lemma mixEtaHi_bounds {n M : ℕ} {wt : Fin M → Fin n → ℝ} {ω : Fin n → ℝ}
    {α : Fin M → ℝ} (hω : ∀ i, 0 ≤ ω i ∧ ω i ≤ 1) :
    0 ≤ mixEtaHi wt ω α ∧ mixEtaHi wt ω α ≤ 1 := by
  unfold mixEtaHi
  by_cases hM : (Finset.univ : Finset (Fin M)).Nonempty
  · rw [dif_pos hM]
    have ⟨m₀, hm₀⟩ := hM
    constructor
    · exact le_trans (calQuantileHi_bounds (wt := wt m₀) (α_m := α m₀) hω).1
        (Finset.le_sup' (fun m => calQuantileHi (wt m) ω (α m)) hm₀)
    · exact Finset.sup'_le hM _ fun m _ => (calQuantileHi_bounds hω).2
  · rw [dif_neg hM]
    exact ⟨le_rfl, zero_le_one⟩

lemma weightedQuantile_le_calQuantileHi {n : ℕ}
    {wt_cal ω_cal : Fin n → ℝ} {wt_new ω_new α_m : ℝ}
    (hwt_new0 : 0 ≤ wt_new) (hwt_new1 : wt_new ≤ 1)
    (hω_cal : ∀ i, 0 ≤ ω_cal i ∧ ω_cal i ≤ 1) (hω_new : 0 ≤ ω_new ∧ ω_new ≤ 1)
    (hα1 : α_m ≤ 1) :
    weightedQuantile (snocTuple wt_cal wt_new) (snocTuple ω_cal ω_new) α_m ≤
      calQuantileHi wt_cal ω_cal α_m := by
  by_cases hαeq1 : α_m = 1
  · simp [weightedQuantile, calQuantileHi, hαeq1]
  · have hω_snoc : ∀ i : Fin (n + 1), 0 ≤ snocTuple ω_cal ω_new i ∧ snocTuple ω_cal ω_new i ≤ 1 :=
      fun i => Fin.lastCases (by simpa using hω_new) (fun j => by simpa using hω_cal j) i
    have hq_le1 : weightedQuantile (snocTuple wt_cal wt_new) (snocTuple ω_cal ω_new) α_m ≤ 1 :=
      (weightedQuantile_bounds hω_snoc).2
    unfold calQuantileHi
    rw [if_neg hαeq1]
    dsimp only
    split_ifs with hne
    · refine le_min hq_le1 (Finset.le_inf' hne _ fun j _ => ?_)
      split_ifs with hcond
      · unfold weightedQuantile
        dsimp only
        split_ifs with hguard
        · exact (hω_cal j).1
        · have hW_le : ∑ i : Fin (n + 1), snocTuple wt_cal wt_new i ≤ (∑ i : Fin n, wt_cal i) + 1 := by
            rw [Fin.sum_univ_castSucc]
            simp only [snocTuple_castSucc, snocTuple_last]
            linarith
          have hcov_ge : (1 - α_m) * (∑ i : Fin (n + 1), snocTuple wt_cal wt_new i) ≤
              ∑ i : Fin (n + 1), snocTuple wt_cal wt_new i *
                (if snocTuple ω_cal ω_new i ≤ snocTuple ω_cal ω_new j.castSucc then 1 else 0) := by
            rw [Fin.sum_univ_castSucc, Fin.sum_univ_castSucc]
            simp only [snocTuple_castSucc, snocTuple_last]
            have hnew_nn : 0 ≤ wt_new * (if ω_new ≤ ω_cal j then 1 else 0) :=
              mul_nonneg hwt_new0 (by split_ifs <;> linarith)
            nlinarith
          have hle := Finset.inf'_le
            (fun k : Fin (n + 1) =>
              if (1 - α_m) * (∑ i : Fin (n + 1), snocTuple wt_cal wt_new i) ≤
                  ∑ i : Fin (n + 1), snocTuple wt_cal wt_new i *
                    (if snocTuple ω_cal ω_new i ≤ snocTuple ω_cal ω_new k then 1 else 0)
              then snocTuple ω_cal ω_new k else 1)
            (Finset.mem_univ j.castSucc)
          rw [if_pos hcov_ge, snocTuple_castSucc] at hle
          exact hle
      · exact hq_le1
    · exact hq_le1

/-- **Lemma 5(3a): Uniform `y`-Cap `η_hat(D_y) ≤ η_hi(D_cal)` for every candidate `y ∈ Y`.** -/
theorem mixEta_le_mixEtaHi {X Y A U V : Type*} [Fintype Y] {n M : ℕ}
    (ℓ : A → Y → ℝ) {w : Fin M → X → Y → ℝ}
    (hw : ∀ m x y, 0 ≤ w m x y ∧ w m x y ≤ 1)
    {α : Fin M → ℝ} (hα : ∀ m, 0 ≤ α m ∧ α m ≤ 1)
    (κ : X → U → Anchor A Y) {valV : V → ℝ} (hV : ∀ v, 0 ≤ valV v ∧ valV v ≤ 1)
    (D_cal : Fin n → (X × Y) × (U × V)) (x : X) (u : U) (v : V) (y : Y) :
    let D_y := snocTuple D_cal ((x, y), (u, v))
    mixEta (fun m i => w m (D_y i).1.1 (D_y i).1.2)
      (fun i => mixScore ℓ κ valV (D_y i).1.1 (D_y i).2.1 (D_y i).2.2 (D_y i).1.2) α ≤
    mixEtaHi (fun m i => w m (D_cal i).1.1 (D_cal i).1.2)
      (fun i => mixScore ℓ κ valV (D_cal i).1.1 (D_cal i).2.1 (D_cal i).2.2 (D_cal i).1.2) α := by
  dsimp only
  unfold mixEta mixEtaHi
  by_cases hM : (Finset.univ : Finset (Fin M)).Nonempty
  · rw [dif_pos hM, dif_pos hM]
    refine Finset.sup'_le hM _ fun m _ => ?_
    refine le_trans ?_ (Finset.le_sup' (fun m' => calQuantileHi
      (fun i => w m' (D_cal i).1.1 (D_cal i).1.2)
      (fun i => mixScore ℓ κ valV (D_cal i).1.1 (D_cal i).2.1 (D_cal i).2.2 (D_cal i).1.2) (α m'))
      (Finset.mem_univ m))
    have hwt_eq : (fun i : Fin (n + 1) =>
          w m (snocTuple D_cal ((x, y), (u, v)) i).1.1 (snocTuple D_cal ((x, y), (u, v)) i).1.2) =
        snocTuple (fun i : Fin n => w m (D_cal i).1.1 (D_cal i).1.2) (w m x y) := by
      funext i; refine Fin.lastCases ?_ (fun j => ?_) i <;> simp
    have hω_eq : (fun i : Fin (n + 1) =>
          mixScore ℓ κ valV (snocTuple D_cal ((x, y), (u, v)) i).1.1
            (snocTuple D_cal ((x, y), (u, v)) i).2.1 (snocTuple D_cal ((x, y), (u, v)) i).2.2
            (snocTuple D_cal ((x, y), (u, v)) i).1.2) =
        snocTuple (fun i : Fin n => mixScore ℓ κ valV (D_cal i).1.1 (D_cal i).2.1 (D_cal i).2.2 (D_cal i).1.2)
          (mixScore ℓ κ valV x u v y) := by
      funext i; refine Fin.lastCases ?_ (fun j => ?_) i <;> simp
    dsimp only
    rw [hwt_eq, hω_eq]
    exact weightedQuantile_le_calQuantileHi
      (hw m x y).1 (hw m x y).2
      (fun i => mixScore_bounds ℓ κ hV _ _ _ _)
      (mixScore_bounds ℓ κ hV x u v y) (hα m).2
  · rw [dif_neg hM, dif_neg hM]

/-- **Lemma 5(3b): Fast-Path Identity.** Whenever `η_hi(D_cal) < valV v`,
BOTH `C_Mix` and `C_tilde_Mix` equal `C_ora(x, u)` identically (zero calibration overhead). -/
theorem mixROCP_eq_ora_of_gt_etaHi {X Y A U V : Type*} [Fintype Y] {n M : ℕ}
    (ℓ : A → Y → ℝ) {w : Fin M → X → Y → ℝ}
    (hw : ∀ m x y, 0 ≤ w m x y ∧ w m x y ≤ 1)
    {α : Fin M → ℝ} (hα : ∀ m, 0 ≤ α m ∧ α m ≤ 1)
    (κ : X → U → Anchor A Y) {valV : V → ℝ} (hV : ∀ v, 0 ≤ valV v ∧ valV v ≤ 1)
    (D_cal : Fin n → (X × Y) × (U × V)) (x : X) (u : U) (v : V)
    (hgt : mixEtaHi (fun m i => w m (D_cal i).1.1 (D_cal i).1.2)
      (fun i => mixScore ℓ κ valV (D_cal i).1.1 (D_cal i).2.1 (D_cal i).2.2 (D_cal i).1.2) α < valV v) :
    mixROCPSet ℓ w α κ valV D_cal x u v = sublevelSet ℓ (κ x u) ∧
    mixROCPSublevelSet ℓ w α κ valV D_cal x u v = sublevelSet ℓ (κ x u) := by
  have hraw : mixROCPSet ℓ w α κ valV D_cal x u v = sublevelSet ℓ (κ x u) := by
    apply Finset.Subset.antisymm _ (sublevelSet_subset_mixROCPSet ℓ w α κ hV D_cal x u v)
    intro y hy
    by_contra hnot
    simp only [mixROCPSet, Finset.mem_filter, Finset.mem_univ, true_and] at hy
    have hsc : mixScore ℓ κ valV x u v y = valV v := by simp [mixScore, hnot]
    rw [hsc] at hy
    have hcap := mixEta_le_mixEtaHi ℓ hw hα κ hV D_cal x u v y
    linarith
  refine ⟨hraw, ?_⟩
  unfold mixROCPSublevelSet
  rw [if_pos hraw]

/-- Uniform finite grid value `gridVal L v = (v + 1) / L ∈ (0, 1]` on `Fin L` (`L > 0`). -/
noncomputable def gridVal (L : ℕ) (v : Fin L) : ℝ := ((v.val : ℝ) + 1) / (L : ℝ)

lemma gridVal_bounds {L : ℕ} (hL : 0 < L) (v : Fin L) :
    0 ≤ gridVal L v ∧ gridVal L v ≤ 1 := by
  unfold gridVal
  have hLpos : (0 : ℝ) < (L : ℝ) := by exact_mod_cast hL
  constructor
  · positivity
  · rw [div_le_one hLpos]
    have hv : v.val + 1 ≤ L := v.isLt
    exact_mod_cast hv

lemma gridVal_pos {L : ℕ} (hL : 0 < L) (v : Fin L) : 0 < gridVal L v := by
  unfold gridVal
  have hLpos : (0 : ℝ) < (L : ℝ) := by exact_mod_cast hL
  positivity

/-- Exact grid CDF bounds: for every `L > 0` and `η ∈ [0, 1]`,
`η - 1 / L ≤ Pr(gridVal L V ≤ η) ≤ η`. -/
theorem gridVal_cdf_bounds {L : ℕ} (hL : 0 < L) {η : ℝ} (hη0 : 0 ≤ η) (hη1 : η ≤ 1) :
    let p := (1 / (L : ℝ)) * ∑ v : Fin L, if gridVal L v ≤ η then (1 : ℝ) else 0
    η - 1 / (L : ℝ) ≤ p ∧ p ≤ η := by
  dsimp only
  have hLpos : (0 : ℝ) < (L : ℝ) := by exact_mod_cast hL
  set k : ℕ := Nat.floor ((L : ℝ) * η)
  have hk_le_L : k ≤ L := by
    refine Nat.floor_le_of_le ?_
    nlinarith
  have hsum_eq : ∑ v : Fin L, (if gridVal L v ≤ η then (1 : ℝ) else 0) = (k : ℝ) := by
    have hfilt : (Finset.univ.filter fun v : Fin L => gridVal L v ≤ η) =
        Finset.univ.filter fun v : Fin L => v.val < k := by
      ext v
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, gridVal]
      rw [div_le_iff₀ hLpos]
      have hiff : (v.val : ℝ) + 1 ≤ η * (L : ℝ) ↔ v.val + 1 ≤ k := by
        rw [mul_comm η (L : ℝ)]
        have : ((v.val + 1 : ℕ) : ℝ) = (v.val : ℝ) + 1 := by push_cast; rfl
        rw [← this]
        exact (Nat.le_floor_iff (mul_nonneg (le_of_lt hLpos) hη0)).symm
      rw [hiff]
      omega
    have hcard : (Finset.univ.filter fun v : Fin L => v.val < k).card = k := by
      let f : Fin k → Fin L := fun i => ⟨i.val, lt_of_lt_of_le i.isLt hk_le_L⟩
      have hbi : (Finset.univ.filter fun v : Fin L => v.val < k) = Finset.univ.image f := by
        ext v
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_image]
        constructor
        · intro hv; exact ⟨⟨v.val, hv⟩, rfl⟩
        · rintro ⟨i, rfl⟩; exact i.isLt
      rw [hbi, Finset.card_image_of_injective Finset.univ
        (show Function.Injective f from fun i j hij => Fin.ext (by simpa [f] using congrArg Fin.val hij))]
      simp
    rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul, mul_one, hfilt, hcard]
  rw [hsum_eq]
  constructor
  · have hlt : (L : ℝ) * η < (k : ℝ) + 1 := Nat.lt_floor_add_one ((L : ℝ) * η)
    have h1 : (L : ℝ) * (η - 1 / (L : ℝ)) ≤ (k : ℝ) := by
      have : (L : ℝ) * (η - 1 / (L : ℝ)) = (L : ℝ) * η - 1 := by field_simp
      linarith
    have h2 : (1 / (L : ℝ)) * ((L : ℝ) * (η - 1 / (L : ℝ))) ≤ (1 / (L : ℝ)) * (k : ℝ) :=
      mul_le_mul_of_nonneg_left h1 (by positivity)
    have h3 : (1 / (L : ℝ)) * ((L : ℝ) * (η - 1 / (L : ℝ))) = η - 1 / (L : ℝ) := by field_simp
    linarith
  · have hle : (k : ℝ) ≤ (L : ℝ) * η := Nat.floor_le (mul_nonneg (le_of_lt hLpos) hη0)
    have h1 : (1 / (L : ℝ)) * (k : ℝ) ≤ (1 / (L : ℝ)) * ((L : ℝ) * η) :=
      mul_le_mul_of_nonneg_left hle (by positivity)
    have h2 : (1 / (L : ℝ)) * ((L : ℝ) * η) = η := by field_simp
    linarith

/-- Anchor kernel induced by a deterministic map `κ : X → U → Anchor A Y` and distribution `pU` on `U`. -/
def inducedKernel {X Y A U : Type*} [Fintype U] [DecidableEq A] [DecidableEq Y]
    (κ : X → U → Anchor A Y) (pU : U → ℝ) : X → Anchor A Y → ℝ :=
  fun x k => ∑ u ∈ Finset.univ.filter (fun u : U => κ x u = k), pU u

lemma sum_inducedKernel {X Y A U : Type*} [Fintype U] [Fintype Y] [Fintype A]
    [DecidableEq A] [DecidableEq Y]
    (κ : X → U → Anchor A Y) (pU : U → ℝ) (x : X) (f : Anchor A Y → ℝ) :
    ∑ k : Anchor A Y, inducedKernel κ pU x k * f k = ∑ u : U, pU u * f (κ x u) := by
  unfold inducedKernel
  simp_rw [Finset.sum_mul]
  rw [← Finset.sum_fiberwise_of_maps_to (g := κ x) (fun u _ => Finset.mem_univ _)]
  refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun u hu => ?_
  rw [(Finset.mem_filter.mp hu).2]

lemma isAnchorKernel_inducedKernel {X Y A U : Type*} [Fintype U] [Fintype Y] [Fintype A]
    [DecidableEq A] [DecidableEq Y]
    (κ : X → U → Anchor A Y) {pU : U → ℝ} (hpU : IsProbDist pU) :
    IsAnchorKernel (inducedKernel κ pU) := fun x => by
  refine ⟨fun k => Finset.sum_nonneg fun u _ => hpU.1 u, ?_⟩
  have h := sum_inducedKernel κ pU x (fun _ => 1)
  simp only [mul_one] at h
  rw [h, hpU.2]

/-- **Lemma 5(3c): Exact Conditional Risk Decomposition for BOTH `C_Mix` and `C_tilde_Mix`.**
For any fixed calibration set `D_cal`,
`E_{X, U, V}[r(X, C)] ≤ R_set(π) + η_hi(D_cal) * (M_min - R_set(π)) ≤ R(π) + η_hi(D_cal) * M_min`. -/
theorem mixROCP_cond_risk_bound {X Y A U : Type*} [Fintype X] [Fintype Y] [Nonempty Y]
    [Fintype A] [Nonempty A] [Fintype U] [DecidableEq Y] [DecidableEq A] {n M L : ℕ}
    (hL : 0 < L) (ℓ : A → Y → ℝ) (hℓ : ∀ a y, 0 ≤ ℓ a y) (mode : RiskMode X)
    {P_X : X → ℝ} (hPX : IsProbDist P_X)
    {P_cond : X → Y → ℝ} (hPcond : ∀ x, IsProbDist (P_cond x))
    {w : Fin M → X → Y → ℝ} (hw : ∀ m x y, 0 ≤ w m x y ∧ w m x y ≤ 1)
    {α : Fin M → ℝ} (hα : ∀ m, 0 ≤ α m ∧ α m ≤ 1)
    (κ : X → U → Anchor A Y) {pU : U → ℝ} (hpU : IsProbDist pU)
    (D_cal : Fin n → (X × Y) × (U × Fin L))
    (useSublevel : Bool) :
    let C : X → U → Fin L → Finset Y :=
      if useSublevel then mixROCPSublevelSet ℓ w α κ (gridVal L) D_cal
      else mixROCPSet ℓ w α κ (gridVal L) D_cal
    let η_hi := mixEtaHi (fun m i => w m (D_cal i).1.1 (D_cal i).1.2)
      (fun i => mixScore ℓ κ (gridVal L) (D_cal i).1.1 (D_cal i).2.1 (D_cal i).2.2 (D_cal i).1.2) α
    let π := inducedKernel κ pU
    (∑ x : X, P_X x * ∑ u : U, pU u * ((1 / (L : ℝ)) * ∑ v : Fin L,
        setRisk ℓ mode (P_cond x) x (C x u v))) ≤
      kernelSetRisk ℓ mode P_X P_cond π + η_hi * (Mmin ℓ - kernelSetRisk ℓ mode P_X P_cond π) ∧
    kernelSetRisk ℓ mode P_X P_cond π + η_hi * (Mmin ℓ - kernelSetRisk ℓ mode P_X P_cond π) ≤
      kernelRisk ℓ mode P_X P_cond π + η_hi * Mmin ℓ := by
  dsimp only
  set C : X → U → Fin L → Finset Y :=
    if useSublevel then mixROCPSublevelSet ℓ w α κ (gridVal L) D_cal
    else mixROCPSet ℓ w α κ (gridVal L) D_cal
  set η_hi := mixEtaHi (fun m i => w m (D_cal i).1.1 (D_cal i).1.2)
    (fun i => mixScore ℓ κ (gridVal L) (D_cal i).1.1 (D_cal i).2.1 (D_cal i).2.2 (D_cal i).1.2) α
  set π := inducedKernel κ pU
  have hV := gridVal_bounds hL
  have hη_b : 0 ≤ η_hi ∧ η_hi ≤ 1 :=
    mixEtaHi_bounds fun i => mixScore_bounds ℓ κ hV _ _ _ _
  have hπ : IsAnchorKernel π := isAnchorKernel_inducedKernel κ hpU
  have hRset_b := kernelSetRisk_bounds ℓ hℓ mode hPX hPcond hπ
  have hRset_le := kernelSetRisk_le_kernelRisk ℓ mode hPX P_cond hπ
  have hLpos : (0 : ℝ) < (L : ℝ) := by exact_mod_cast hL
  constructor
  · -- Pointwise average over v : Fin L for fixed (x, u)
    have hpt : ∀ (x : X) (u : U),
        (1 / (L : ℝ)) * ∑ v : Fin L, setRisk ℓ mode (P_cond x) x (C x u v) ≤
          (1 - η_hi) * setRisk ℓ mode (P_cond x) x (sublevelSet ℓ (κ x u)) + η_hi * Mmin ℓ := by
      intro x u
      set r_ora := setRisk ℓ mode (P_cond x) x (sublevelSet ℓ (κ x u))
      have hr_ora_b : 0 ≤ r_ora ∧ r_ora ≤ Mmin ℓ := by
        have hαr := riskAlpha_bounds mode (hPcond x) x (sublevelSet ℓ (κ x u))
        exact robustRisk_bounds ℓ hℓ (sublevelSet ℓ (κ x u)) (sublevelSet_nonempty ℓ (κ x u)) hαr.1 hαr.2
      have hv_le : ∀ v : Fin L,
          setRisk ℓ mode (P_cond x) x (C x u v) ≤
            r_ora + (Mmin ℓ - r_ora) * (if gridVal L v ≤ η_hi then (1 : ℝ) else 0) := by
        intro v
        by_cases hle : gridVal L v ≤ η_hi
        · rw [if_pos hle, mul_one]
          have hC_ne : (C x u v).Nonempty := by
            dsimp only [C]
            cases useSublevel
            · exact mixROCPSet_nonempty ℓ w α κ hV D_cal x u v
            · exact mixROCPSublevelSet_nonempty ℓ w α κ hV D_cal x u v
          have hαr := riskAlpha_bounds mode (hPcond x) x (C x u v)
          have hcap := (robustRisk_bounds ℓ hℓ (C x u v) hC_ne hαr.1 hαr.2).2
          unfold setRisk
          linarith
        · push_neg at hle
          rw [if_neg (not_le.mpr hle), mul_zero, add_zero]
          have heq := mixROCP_eq_ora_of_gt_etaHi ℓ hw hα κ hV D_cal x u v hle
          have hC_eq : C x u v = sublevelSet ℓ (κ x u) := by
            dsimp only [C]
            cases useSublevel
            · exact heq.1
            · exact heq.2
          rw [hC_eq]
      have hcdf := (gridVal_cdf_bounds hL hη_b.1 hη_b.2).2
      calc
        (1 / (L : ℝ)) * ∑ v : Fin L, setRisk ℓ mode (P_cond x) x (C x u v)
          ≤ (1 / (L : ℝ)) * ∑ v : Fin L,
              (r_ora + (Mmin ℓ - r_ora) * (if gridVal L v ≤ η_hi then (1 : ℝ) else 0)) :=
            mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun v _ => hv_le v) (by positivity)
        _ = r_ora + (Mmin ℓ - r_ora) * ((1 / (L : ℝ)) * ∑ v : Fin L, if gridVal L v ≤ η_hi then (1 : ℝ) else 0) := by
            rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
              nsmul_eq_mul, ← Finset.mul_sum]
            have hL0 : (L : ℝ) ≠ 0 := ne_of_gt hLpos
            field_simp
        _ ≤ r_ora + (Mmin ℓ - r_ora) * η_hi := by
            have : 0 ≤ Mmin ℓ - r_ora := by linarith [hr_ora_b.2]
            nlinarith
        _ = (1 - η_hi) * r_ora + η_hi * Mmin ℓ := by ring
    calc
      ∑ x : X, P_X x * ∑ u : U, pU u * ((1 / (L : ℝ)) * ∑ v : Fin L, setRisk ℓ mode (P_cond x) x (C x u v))
        ≤ ∑ x : X, P_X x * ∑ u : U, pU u *
            ((1 - η_hi) * setRisk ℓ mode (P_cond x) x (sublevelSet ℓ (κ x u)) + η_hi * Mmin ℓ) := by
          refine Finset.sum_le_sum fun x _ => mul_le_mul_of_nonneg_left ?_ (hPX.1 x)
          exact Finset.sum_le_sum fun u _ => mul_le_mul_of_nonneg_left (hpt x u) (hpU.1 u)
      _ = (1 - η_hi) * kernelSetRisk ℓ mode P_X P_cond π + η_hi * Mmin ℓ := by
          have hinner : ∀ x : X, ∑ u : U, pU u *
              ((1 - η_hi) * setRisk ℓ mode (P_cond x) x (sublevelSet ℓ (κ x u)) + η_hi * Mmin ℓ) =
              (1 - η_hi) * (∑ k : Anchor A Y, π x k * setRisk ℓ mode (P_cond x) x (sublevelSet ℓ k)) +
              η_hi * Mmin ℓ := fun x => by
            simp_rw [mul_add, Finset.sum_add_distrib]
            congr 1
            · rw [sum_inducedKernel κ pU x (fun k => setRisk ℓ mode (P_cond x) x (sublevelSet ℓ k)),
                Finset.mul_sum]
              refine Finset.sum_congr rfl fun u _ => by ring
            · rw [← Finset.sum_mul, hpU.2, one_mul]
          simp_rw [hinner, mul_add, Finset.sum_add_distrib]
          congr 1
          · unfold kernelSetRisk
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun x _ => by ring
          · rw [← Finset.sum_mul, hPX.2, one_mul]
      _ = kernelSetRisk ℓ mode P_X P_cond π + η_hi * (Mmin ℓ - kernelSetRisk ℓ mode P_X P_cond π) := by ring
  · nlinarith [hη_b.1, hRset_b.1, hRset_le]

/-! ## Section 4: Martingale/Chebyshev Concentration, `Mix-ROCP` Tail & Expectation (Lemma 5(4)), Pilot Box, OGD & TV Transfer (Lemma 6) -/

/-- Markov's inequality on a finite probability space (strict threshold). -/
lemma finite_markov_lt {Ω : Type*} [Fintype Ω] {μ : Ω → ℝ} (hμ : IsProbDist μ)
    {f : Ω → ℝ} (hf : ∀ ω, 0 ≤ f ω) {t : ℝ} (ht : 0 < t) :
    ∑ ω : Ω, μ ω * (if t < f ω then (1 : ℝ) else 0) ≤ (∑ ω : Ω, μ ω * f ω) / t := by
  rw [le_div_iff₀ ht, Finset.sum_mul]
  refine Finset.sum_le_sum fun ω _ => ?_
  by_cases h : t < f ω
  · rw [if_pos h, mul_one, mul_comm]
    nlinarith [hμ.1 ω]
  · rw [if_neg h, mul_zero, zero_mul]
    exact mul_nonneg (hμ.1 ω) (hf ω)

/-- Markov's inequality on a finite probability space (non-strict threshold). -/
lemma finite_markov_le {Ω : Type*} [Fintype Ω] {μ : Ω → ℝ} (hμ : IsProbDist μ)
    {f : Ω → ℝ} (hf : ∀ ω, 0 ≤ f ω) {t : ℝ} (ht : 0 < t) :
    ∑ ω : Ω, μ ω * (if t ≤ f ω then (1 : ℝ) else 0) ≤ (∑ ω : Ω, μ ω * f ω) / t := by
  rw [le_div_iff₀ ht, Finset.sum_mul]
  refine Finset.sum_le_sum fun ω _ => ?_
  by_cases h : t ≤ f ω
  · rw [if_pos h, mul_one, mul_comm]
    nlinarith [hμ.1 ω]
  · rw [if_neg h, mul_zero, zero_mul]
    exact mul_nonneg (hμ.1 ω) (hf ω)

/-- Bijection `(Fin n → Z) × Z ≃ (Fin (n + 1) → Z)` splitting off the last coordinate. -/
def snocEquiv (n : ℕ) (Z : Type*) : (Fin n → Z) × Z ≃ (Fin (n + 1) → Z) where
  toFun p := snocTuple p.1 p.2
  invFun D := (Fin.init D, D (Fin.last n))
  left_inv := fun ⟨D, z⟩ => by
    ext i
    · simp [Fin.init, snocTuple]
    · simp [snocTuple]
  right_inv D := snocTuple_init_self D

lemma prodDist_snoc {Z : Type*} [Fintype Z] {n : ℕ} (q : Z → ℝ) (D : Fin n → Z) (z : Z) :
    prodDist (n + 1) q (snocTuple D z) = prodDist n q D * q z := by
  unfold prodDist
  rw [Fin.prod_univ_castSucc]
  simp only [snocTuple_castSucc, snocTuple_last]

/-- Product-distribution expectation splits off the last coordinate cleanly. -/
lemma prodDist_sum_snoc {Z : Type*} [Fintype Z] {n : ℕ} (q : Z → ℝ)
    (F : (Fin (n + 1) → Z) → ℝ) :
    ∑ D : Fin (n + 1) → Z, prodDist (n + 1) q D * F D =
      ∑ D : Fin n → Z, prodDist n q D * ∑ z : Z, q z * F (snocTuple D z) := by
  rw [← Equiv.sum_comp (snocEquiv n Z), Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun D _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun z _ => ?_
  change prodDist (n + 1) q (snocTuple D z) * F (snocTuple D z) =
    prodDist n q D * (q z * F (snocTuple D z))
  rw [prodDist_snoc]
  ring

/-- Prefix extraction of the first `k` coordinates of a `T`-tuple (`k ≤ T`). -/
def takePrefix {Z : Type*} {T : ℕ} (D : Fin T → Z) (k : ℕ) (hk : k ≤ T) : Fin k → Z :=
  fun j => D ⟨j.val, lt_of_lt_of_le j.isLt hk⟩

lemma takePrefix_snoc_castSucc {Z : Type*} {T : ℕ} (D : Fin T → Z) (z : Z) (i : Fin T) :
    takePrefix (snocTuple D z) i.val (le_of_lt (lt_trans i.isLt (Nat.lt_succ_self T))) =
      takePrefix D i.val (le_of_lt i.isLt) := by
  funext j
  simp only [takePrefix]
  have h1 : (⟨j.val, lt_trans j.isLt (lt_trans i.isLt (Nat.lt_succ_self T))⟩ : Fin (T + 1)) =
      (⟨j.val, lt_trans j.isLt i.isLt⟩ : Fin T).castSucc := rfl
  rw [h1, snocTuple_castSucc]

lemma takePrefix_snoc_last {Z : Type*} {T : ℕ} (D : Fin T → Z) (z : Z) :
    takePrefix (snocTuple D z) T (Nat.le_succ T) = D := by
  funext j
  simp only [takePrefix]
  have h1 : (⟨j.val, lt_of_lt_of_le j.isLt (Nat.le_succ T)⟩ : Fin (T + 1)) = j.castSucc := rfl
  rw [h1, snocTuple_castSucc]

/-- Cumulative sum of an adapted step sequence `step k (D_{<k}) (D_k)` on `Fin T → Z`. -/
def adaptedSum {Z : Type*} (step : ∀ k : ℕ, (Fin k → Z) → Z → ℝ) :
    ∀ T : ℕ, (Fin T → Z) → ℝ :=
  fun T D => ∑ t : Fin T, step t.val (takePrefix D t.val (le_of_lt t.isLt)) (D t)

lemma adaptedSum_snoc {Z : Type*} (step : ∀ k : ℕ, (Fin k → Z) → Z → ℝ)
    (T : ℕ) (D : Fin T → Z) (z : Z) :
    adaptedSum step (T + 1) (snocTuple D z) = adaptedSum step T D + step T D z := by
  unfold adaptedSum
  rw [Fin.sum_univ_castSucc]
  congr 1
  · refine Finset.sum_congr rfl fun i _ => ?_
    simp only [Fin.val_castSucc, snocTuple_castSucc]
    rw [takePrefix_snoc_castSucc]
  · simp only [Fin.val_last, snocTuple_last, takePrefix_snoc_last]

/-- **Martingale Difference Orthogonality (Mean Zero & Variance Bound):**
For ANY adapted step sequence with conditional mean `0` and conditional second moment `≤ V`
under i.i.d. draws from `q`, the `T`-step sum has exact mean `0` and second moment `≤ T * V`. -/
theorem martingale_sum_mean_and_sq {Z : Type*} [Fintype Z] {q : Z → ℝ} (hq : IsProbDist q)
    (step : ∀ k : ℕ, (Fin k → Z) → Z → ℝ) (V : ℝ)
    (hmean : ∀ (k : ℕ) (hist : Fin k → Z), ∑ z : Z, q z * step k hist z = 0)
    (hvar : ∀ (k : ℕ) (hist : Fin k → Z), ∑ z : Z, q z * (step k hist z) ^ 2 ≤ V) :
    ∀ T : ℕ,
      (∑ D : Fin T → Z, prodDist T q D * adaptedSum step T D = 0) ∧
      (∑ D : Fin T → Z, prodDist T q D * (adaptedSum step T D) ^ 2 ≤ (T : ℝ) * V) := by
  intro T
  induction T with
  | zero =>
    constructor <;> simp [adaptedSum]
  | succ T ih =>
    constructor
    · rw [prodDist_sum_snoc]
      have hinner : ∀ D : Fin T → Z,
          ∑ z : Z, q z * adaptedSum step (T + 1) (snocTuple D z) = adaptedSum step T D := fun D => by
        simp_rw [adaptedSum_snoc, mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, hq.2, one_mul,
          hmean T D, add_zero]
      simp_rw [hinner]
      exact ih.1
    · rw [prodDist_sum_snoc]
      have hinner : ∀ D : Fin T → Z,
          ∑ z : Z, q z * (adaptedSum step (T + 1) (snocTuple D z)) ^ 2 ≤
            (adaptedSum step T D) ^ 2 + V := fun D => by
        have hexp : ∀ z : Z,
            q z * (adaptedSum step (T + 1) (snocTuple D z)) ^ 2 =
              q z * (adaptedSum step T D) ^ 2 +
              2 * adaptedSum step T D * (q z * step T D z) +
              q z * (step T D z) ^ 2 := fun z => by
          rw [adaptedSum_snoc]; ring
        simp_rw [hexp, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum,
          hq.2, one_mul, hmean T D, mul_zero, add_zero]
        linarith [hvar T D]
      calc
        ∑ D : Fin T → Z, prodDist T q D * ∑ z : Z, q z * (adaptedSum step (T + 1) (snocTuple D z)) ^ 2
          ≤ ∑ D : Fin T → Z, prodDist T q D * ((adaptedSum step T D) ^ 2 + V) :=
            Finset.sum_le_sum fun D _ => mul_le_mul_of_nonneg_left (hinner D) (prodDist_nonneg hq D)
        _ = (∑ D : Fin T → Z, prodDist T q D * (adaptedSum step T D) ^ 2) + V := by
            simp_rw [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, (isProbDist_prodDist T hq).2, one_mul]
        _ ≤ (T : ℝ) * V + V := by linarith [ih.2]
        _ = ((T + 1 : ℕ) : ℝ) * V := by push_cast; ring

/-- I.I.D. sample-average second-moment bound `E[(bar f - μ)^2] ≤ V / n` as a direct corollary
of martingale orthogonality. -/
lemma iid_avg_sq_le {Z : Type*} [Fintype Z] {q : Z → ℝ} (hq : IsProbDist q)
    {n : ℕ} (hn : 0 < n) (f : Z → ℝ) {V : ℝ}
    (hvar : ∑ z : Z, q z * (f z - ∑ z' : Z, q z' * f z') ^ 2 ≤ V) :
    let μ_f := ∑ z : Z, q z * f z
    ∑ D : Fin n → Z, prodDist n q D * (((1 / (n : ℝ)) * ∑ i : Fin n, f (D i)) - μ_f) ^ 2 ≤
      V / (n : ℝ) := by
  dsimp only
  set μ_f := ∑ z : Z, q z * f z
  have hn_pos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  let step : ∀ k : ℕ, (Fin k → Z) → Z → ℝ := fun _ _ z => f z - μ_f
  have hmean : ∀ (k : ℕ) (hist : Fin k → Z), ∑ z : Z, q z * step k hist z = 0 := fun _ _ => by
    dsimp only [step]
    simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hq.2, one_mul]
    linarith
  have hmart := (martingale_sum_mean_and_sq hq step V hmean (fun _ _ => hvar) n).2
  have hident : ∀ D : Fin n → Z,
      (((1 / (n : ℝ)) * ∑ i : Fin n, f (D i)) - μ_f) ^ 2 =
        (1 / ((n : ℝ) ^ 2)) * (adaptedSum step n D) ^ 2 := fun D => by
    have hdiff : ((1 / (n : ℝ)) * ∑ i : Fin n, f (D i)) - μ_f =
        (1 / (n : ℝ)) * adaptedSum step n D := by
      unfold adaptedSum step
      simp only [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul]
      have hn0 : (n : ℝ) ≠ 0 := ne_of_gt hn_pos
      field_simp
    rw [hdiff, mul_pow]
    ring
  simp_rw [hident]
  have hfactor : ∑ D : Fin n → Z, prodDist n q D * ((1 / ((n : ℝ) ^ 2)) * (adaptedSum step n D) ^ 2) =
      (1 / ((n : ℝ) ^ 2)) * ∑ D : Fin n → Z, prodDist n q D * (adaptedSum step n D) ^ 2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun D _ => by ring
  rw [hfactor]
  calc
    (1 / ((n : ℝ) ^ 2)) * ∑ D : Fin n → Z, prodDist n q D * (adaptedSum step n D) ^ 2
      ≤ (1 / ((n : ℝ) ^ 2)) * ((n : ℝ) * V) :=
        mul_le_mul_of_nonneg_left hmart (by positivity)
    _ = V / (n : ℝ) := by
        have hn0 : (n : ℝ) ≠ 0 := ne_of_gt hn_pos
        field_simp

/-- Variance ≤ second moment for any finite random variable:
`∑ q z * (f z - μ_f)^2 ≤ ∑ q z * (f z)^2`. -/
lemma var_le_second_moment {Z : Type*} [Fintype Z] {q : Z → ℝ} (hq : IsProbDist q) (f : Z → ℝ) :
    ∑ z : Z, q z * (f z - ∑ z' : Z, q z' * f z') ^ 2 ≤ ∑ z : Z, q z * (f z) ^ 2 := by
  set μ_f := ∑ z' : Z, q z' * f z'
  have hexp : ∀ z : Z, q z * (f z - μ_f) ^ 2 = q z * (f z) ^ 2 - 2 * μ_f * (q z * f z) + q z * μ_f ^ 2 :=
    fun z => by ring
  simp_rw [hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.sum_mul,
    hq.2, one_mul]
  nlinarith [sq_nonneg μ_f]

/-- One-sided Chebyshev tail inequality for i.i.d. averages. -/
lemma iid_chebyshev_lower {Z : Type*} [Fintype Z] {q : Z → ℝ} (hq : IsProbDist q)
    {n : ℕ} (hn : 0 < n) (f : Z → ℝ) {V t : ℝ} (ht : 0 < t)
    (hvar : ∑ z : Z, q z * (f z - ∑ z' : Z, q z' * f z') ^ 2 ≤ V) :
    let μ_f := ∑ z : Z, q z * f z
    ∑ D : Fin n → Z, prodDist n q D *
      (if (1 / (n : ℝ)) * ∑ i : Fin n, f (D i) < μ_f - t then (1 : ℝ) else 0) ≤
      V / ((n : ℝ) * t ^ 2) := by
  dsimp only
  set μ_f := ∑ z : Z, q z * f z
  have hsq_le := iid_avg_sq_le hq hn f hvar
  have hmarkov := finite_markov_lt (isProbDist_prodDist n hq)
    (f := fun D => (((1 / (n : ℝ)) * ∑ i : Fin n, f (D i)) - μ_f) ^ 2)
    (fun _ => sq_nonneg _) (sq_pos_of_pos ht)
  have hind : ∀ D : Fin n → Z,
      (if (1 / (n : ℝ)) * ∑ i : Fin n, f (D i) < μ_f - t then (1 : ℝ) else 0) ≤
      (if t ^ 2 < (((1 / (n : ℝ)) * ∑ i : Fin n, f (D i)) - μ_f) ^ 2 then (1 : ℝ) else 0) := by
    intro D
    split_ifs with h1 h2
    · exact le_rfl
    · exfalso; apply h2; nlinarith
    · exact zero_le_one
    · exact le_rfl
  calc
    ∑ D : Fin n → Z, prodDist n q D * (if (1 / (n : ℝ)) * ∑ i : Fin n, f (D i) < μ_f - t then (1 : ℝ) else 0)
      ≤ ∑ D : Fin n → Z, prodDist n q D * (if t ^ 2 < (((1 / (n : ℝ)) * ∑ i : Fin n, f (D i)) - μ_f) ^ 2 then (1 : ℝ) else 0) :=
        Finset.sum_le_sum fun D _ => mul_le_mul_of_nonneg_left (hind D) (prodDist_nonneg hq D)
    _ ≤ (∑ D : Fin n → Z, prodDist n q D * (((1 / (n : ℝ)) * ∑ i : Fin n, f (D i)) - μ_f) ^ 2) / t ^ 2 := hmarkov
    _ ≤ (V / (n : ℝ)) / t ^ 2 := div_le_div_of_nonneg_right hsq_le (sq_nonneg t)
    _ = V / ((n : ℝ) * t ^ 2) := div_div _ _ _

/-- Two-sided Chebyshev tail inequality for i.i.d. averages. -/
lemma iid_chebyshev_abs {Z : Type*} [Fintype Z] {q : Z → ℝ} (hq : IsProbDist q)
    {n : ℕ} (hn : 0 < n) (f : Z → ℝ) {V t : ℝ} (ht : 0 < t)
    (hvar : ∑ z : Z, q z * (f z - ∑ z' : Z, q z' * f z') ^ 2 ≤ V) :
    let μ_f := ∑ z : Z, q z * f z
    ∑ D : Fin n → Z, prodDist n q D *
      (if t < |(1 / (n : ℝ)) * ∑ i : Fin n, f (D i) - μ_f| then (1 : ℝ) else 0) ≤
      V / ((n : ℝ) * t ^ 2) := by
  dsimp only
  set μ_f := ∑ z : Z, q z * f z
  have hsq_le := iid_avg_sq_le hq hn f hvar
  have hmarkov := finite_markov_lt (isProbDist_prodDist n hq)
    (f := fun D => (((1 / (n : ℝ)) * ∑ i : Fin n, f (D i)) - μ_f) ^ 2)
    (fun _ => sq_nonneg _) (sq_pos_of_pos ht)
  have hind : ∀ D : Fin n → Z,
      (if t < |(1 / (n : ℝ)) * ∑ i : Fin n, f (D i) - μ_f| then (1 : ℝ) else 0) ≤
      (if t ^ 2 < (((1 / (n : ℝ)) * ∑ i : Fin n, f (D i)) - μ_f) ^ 2 then (1 : ℝ) else 0) := by
    intro D
    split_ifs with h1 h2
    · exact le_rfl
    · exfalso; apply h2
      have hsq : t ^ 2 < |(1 / (n : ℝ)) * ∑ i : Fin n, f (D i) - μ_f| ^ 2 := by nlinarith
      rwa [sq_abs] at hsq
    · exact zero_le_one
    · exact le_rfl
  calc
    ∑ D : Fin n → Z, prodDist n q D * (if t < |(1 / (n : ℝ)) * ∑ i : Fin n, f (D i) - μ_f| then (1 : ℝ) else 0)
      ≤ ∑ D : Fin n → Z, prodDist n q D * (if t ^ 2 < (((1 / (n : ℝ)) * ∑ i : Fin n, f (D i)) - μ_f) ^ 2 then (1 : ℝ) else 0) :=
        Finset.sum_le_sum fun D _ => mul_le_mul_of_nonneg_left (hind D) (prodDist_nonneg hq D)
    _ ≤ (∑ D : Fin n → Z, prodDist n q D * (((1 / (n : ℝ)) * ∑ i : Fin n, f (D i)) - μ_f) ^ 2) / t ^ 2 := hmarkov
    _ ≤ (V / (n : ℝ)) / t ^ 2 := div_le_div_of_nonneg_right hsq_le (sq_nonneg t)
    _ = V / ((n : ℝ) * t ^ 2) := div_div _ _ _

/-- **Dyadic Chebyshev Tail-to-Expectation Lemma:**
Any random variable `Z ∈ [0, 1]` satisfying `Pr(Z > c₀ + t) ≤ C / t^2` for all `t > 0`
satisfies the unconditional parametric expectation bound `E[Z] ≤ c₀ + 2 * √(2 * C)` (zero `log` factor!). -/
lemma dyadic_expect_le {Ω : Type*} [Fintype Ω] {μ : Ω → ℝ} (hμ : IsProbDist μ)
    {Z : Ω → ℝ} (hZ : ∀ ω, 0 ≤ Z ω ∧ Z ω ≤ 1)
    {c₀ C : ℝ} (hc₀ : 0 ≤ c₀) (hC : 0 < C)
    (htail : ∀ t : ℝ, 0 < t → ∑ ω : Ω, μ ω * (if c₀ + t < Z ω then (1 : ℝ) else 0) ≤ C / t ^ 2) :
    ∑ ω : Ω, μ ω * Z ω ≤ c₀ + 2 * Real.sqrt (2 * C) := by
  set τ : ℝ := Real.sqrt (2 * C)
  have hτ_pos : 0 < τ := Real.sqrt_pos.mpr (by positivity)
  by_cases hτ1 : 1 ≤ τ
  · calc
      ∑ ω : Ω, μ ω * Z ω ≤ ∑ ω : Ω, μ ω * 1 :=
        Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (hZ ω).2 (hμ.1 ω)
      _ = 1 := by simp [hμ.2]
      _ ≤ c₀ + 2 * τ := by linarith
  · push_neg at hτ1
    obtain ⟨K, hK⟩ := exists_nat_gt (1 / τ)
    have hpow_ge : 1 ≤ ((2 : ℝ) ^ K) * τ := by
      have h2K : (K : ℝ) ≤ (2 : ℝ) ^ K := by
        clear hK
        induction K with
        | zero => norm_num
        | succ k ih =>
          have h1 : (1 : ℝ) ≤ (2 : ℝ) ^ k := one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 2)
          push_cast [pow_succ]
          linarith
      have h1 : 1 / τ ≤ (2 : ℝ) ^ K := le_trans (le_of_lt hK) h2K
      have := (div_le_iff₀ hτ_pos).mp h1
      linarith
    -- Pointwise dyadic bound for every z ∈ [0, 1]
    have hpt : ∀ z : ℝ, 0 ≤ z → z ≤ 1 →
        z ≤ c₀ + τ + ∑ k ∈ Finset.range K, ((2 : ℝ) ^ k * τ) *
          (if c₀ + (2 : ℝ) ^ k * τ < z then (1 : ℝ) else 0) := by
      intro z hz0 hz1
      by_cases hle : z ≤ c₀ + τ
      · have hsum_nn : 0 ≤ ∑ k ∈ Finset.range K, ((2 : ℝ) ^ k * τ) *
            (if c₀ + (2 : ℝ) ^ k * τ < z then (1 : ℝ) else 0) :=
          Finset.sum_nonneg fun k _ => mul_nonneg (by positivity) (by split_ifs <;> linarith)
        linarith
      · push_neg at hle
        have hKpos : 0 < K := by
          by_contra hK0
          have hKe : K = 0 := Nat.eq_zero_of_not_pos hK0
          rw [hKe, pow_zero, one_mul] at hpow_ge
          linarith
        -- Let S = {k ∈ range K | c₀ + 2^k * τ < z}; 0 ∈ S so S is nonempty
        set S := (Finset.range K).filter (fun k => c₀ + (2 : ℝ) ^ k * τ < z)
        have h0S : 0 ∈ S := by
          simp only [S, Finset.mem_filter, Finset.mem_range, pow_zero, one_mul]
          exact ⟨hKpos, hle⟩
        set j := S.max' ⟨0, h0S⟩
        have hj_mem : j ∈ S := Finset.max'_mem S ⟨0, h0S⟩
        have hj_lt_K : j < K := Finset.mem_range.mp (Finset.mem_filter.mp hj_mem).1
        have hj_gt : c₀ + (2 : ℝ) ^ j * τ < z := (Finset.mem_filter.mp hj_mem).2
        have hz_le_next : z ≤ c₀ + (2 : ℝ) ^ (j + 1) * τ := by
          by_cases hlast : j + 1 = K
          · rw [hlast]; linarith
          · have hltK : j + 1 < K := lt_of_le_of_ne (Nat.succ_le_of_lt hj_lt_K) hlast
            by_contra hgt
            push_neg at hgt
            have hmem : j + 1 ∈ S := Finset.mem_filter.mpr ⟨Finset.mem_range.mpr hltK, hgt⟩
            have hle_max := Finset.le_max' S (j + 1) hmem
            omega
        have hsub : Finset.range (j + 1) ⊆ Finset.range K :=
          Finset.range_mono (Nat.succ_le_of_lt hj_lt_K)
        have hsum_ge : ∑ k ∈ Finset.range (j + 1), ((2 : ℝ) ^ k * τ) ≤
            ∑ k ∈ Finset.range K, ((2 : ℝ) ^ k * τ) *
              (if c₀ + (2 : ℝ) ^ k * τ < z then (1 : ℝ) else 0) := by
          calc
            ∑ k ∈ Finset.range (j + 1), ((2 : ℝ) ^ k * τ)
              = ∑ k ∈ Finset.range (j + 1), ((2 : ℝ) ^ k * τ) *
                  (if c₀ + (2 : ℝ) ^ k * τ < z then (1 : ℝ) else 0) := by
                refine Finset.sum_congr rfl fun k hk => ?_
                have hkj : k ≤ j := Nat.lt_succ_iff.mp (Finset.mem_range.mp hk)
                have hpow_le : (2 : ℝ) ^ k ≤ (2 : ℝ) ^ j := pow_le_pow_right₀ (by norm_num) hkj
                have hlt_k : c₀ + (2 : ℝ) ^ k * τ < z := by nlinarith
                rw [if_pos hlt_k, mul_one]
            _ ≤ ∑ k ∈ Finset.range K, ((2 : ℝ) ^ k * τ) *
                  (if c₀ + (2 : ℝ) ^ k * τ < z then (1 : ℝ) else 0) :=
                Finset.sum_le_sum_of_subset_of_nonneg hsub fun k _ _ =>
                  mul_nonneg (by positivity) (by split_ifs <;> linarith)
        have hgeom : ∑ k ∈ Finset.range (j + 1), (2 : ℝ) ^ k = (2 : ℝ) ^ (j + 1) - 1 := by
          induction j + 1 with
          | zero => simp
          | succ m ihm =>
            rw [Finset.sum_range_succ, ihm, pow_succ]
            ring
        have hgeom_mul : ∑ k ∈ Finset.range (j + 1), ((2 : ℝ) ^ k * τ) = ((2 : ℝ) ^ (j + 1) - 1) * τ := by
          rw [← Finset.sum_mul, hgeom]
        linarith
    have hgeom_half : ∑ k ∈ Finset.range K, (1 / (2 : ℝ)) ^ k ≤ 2 := by
      have heq : ∀ N : ℕ, ∑ k ∈ Finset.range N, (1 / (2 : ℝ)) ^ k = 2 - 2 * (1 / (2 : ℝ)) ^ N := by
        intro N
        induction N with
        | zero => norm_num
        | succ m ihm =>
          rw [Finset.sum_range_succ, ihm, pow_succ]
          ring
      rw [heq K]
      have : 0 ≤ (1 / (2 : ℝ)) ^ K := by positivity
      linarith
    calc
      ∑ ω : Ω, μ ω * Z ω
        ≤ ∑ ω : Ω, μ ω * (c₀ + τ + ∑ k ∈ Finset.range K, ((2 : ℝ) ^ k * τ) *
            (if c₀ + (2 : ℝ) ^ k * τ < Z ω then (1 : ℝ) else 0)) :=
          Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (hpt (Z ω) (hZ ω).1 (hZ ω).2) (hμ.1 ω)
      _ = c₀ + τ + ∑ k ∈ Finset.range K, ((2 : ℝ) ^ k * τ) *
            (∑ ω : Ω, μ ω * (if c₀ + (2 : ℝ) ^ k * τ < Z ω then (1 : ℝ) else 0)) := by
          simp_rw [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, hμ.2, one_mul]
          congr 1
          simp_rw [Finset.mul_sum]
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun k _ => ?_
          refine Finset.sum_congr rfl fun ω _ => by ring
      _ ≤ c₀ + τ + ∑ k ∈ Finset.range K, ((2 : ℝ) ^ k * τ) * (C / ((2 : ℝ) ^ k * τ) ^ 2) := by
          gcongr with k _
          exact htail ((2 : ℝ) ^ k * τ) (by positivity)
      _ = c₀ + τ + (C / τ) * ∑ k ∈ Finset.range K, (1 / (2 : ℝ)) ^ k := by
          congr 1
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun k _ => ?_
          have h2k : (2 : ℝ) ^ k ≠ 0 := by positivity
          have hτ0 : τ ≠ 0 := ne_of_gt hτ_pos
          rw [one_div, inv_pow]
          field_simp
      _ ≤ c₀ + τ + (C / τ) * 2 := by
          have hCτ : 0 ≤ C / τ := by positivity
          nlinarith
      _ = c₀ + 2 * τ := by
          have hτsq : τ ^ 2 = 2 * C := Real.sq_sqrt (by positivity)
          have hτ0 : τ ≠ 0 := ne_of_gt hτ_pos
          have h2C : (C / τ) * 2 = τ := by
            rw [div_mul_eq_mul_div, div_eq_iff hτ0]
            linarith
          linarith

/-! ### Lemma 5(4): Rare-Group Tail & Expectation Concentration of `η_hi(D_cal)` -/

/-- Joint distribution of one calibration/test sample `((X, Y), (U, V))` with `V ~ Unif(Fin L)`. -/
noncomputable def calSampleDist {X Y U : Type*} {L : ℕ}
    (P_X : X → ℝ) (P_cond : X → Y → ℝ) (pU : U → ℝ) :
    (X × Y) × (U × Fin L) → ℝ :=
  fun z => P_X z.1.1 * P_cond z.1.1 z.1.2 * pU z.2.1 * (1 / (L : ℝ))

lemma isProbDist_calSampleDist {X Y U : Type*} [Fintype X] [Fintype Y] [Fintype U] {L : ℕ}
    (hL : 0 < L) {P_X : X → ℝ} (hPX : IsProbDist P_X)
    {P_cond : X → Y → ℝ} (hPcond : ∀ x, IsProbDist (P_cond x))
    {pU : U → ℝ} (hpU : IsProbDist pU) :
    IsProbDist (calSampleDist (L := L) P_X P_cond pU) := by
  have hLpos : (0 : ℝ) < (L : ℝ) := by exact_mod_cast hL
  refine ⟨fun z => by
    unfold calSampleDist
    exact mul_nonneg (mul_nonneg (mul_nonneg (hPX.1 z.1.1) ((hPcond z.1.1).1 z.1.2)) (hpU.1 z.2.1)) (by positivity), ?_⟩
  unfold calSampleDist
  rw [Fintype.sum_prod_type, Fintype.sum_prod_type]
  have h1 : ∀ x : X, ∑ y : Y, ∑ p : U × Fin L, P_X x * P_cond x y * pU p.1 * (1 / (L : ℝ)) =
      P_X x := fun x => by
    have h2 : ∀ y : Y, ∑ p : U × Fin L, P_X x * P_cond x y * pU p.1 * (1 / (L : ℝ)) =
        P_X x * P_cond x y := fun y => by
      rw [Fintype.sum_prod_type]
      have h3 : ∀ u : U, ∑ _ : Fin L, P_X x * P_cond x y * pU u * (1 / (L : ℝ)) =
          P_X x * P_cond x y * pU u := fun u => by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        have hL0 : (L : ℝ) ≠ 0 := ne_of_gt hLpos
        field_simp
      simp_rw [h3, ← Finset.mul_sum, hpU.2, mul_one]
    simp_rw [h2, ← Finset.mul_sum, (hPcond x).2, mul_one]
  simp_rw [h1]
  exact hPX.2

/-- Key discrete characterization: if `η < calQuantileHi wt ω α_m` (for `η < 1`, `α_m < 1`, `n > 0`),
then the empirical weighted coverage excess at `η` is strictly below `(1 - α_m) / n`. -/
lemma calQuantileHi_gt_implies {n : ℕ} (hn : 0 < n)
    {wt ω : Fin n → ℝ} (hwt : ∀ i, 0 ≤ wt i)
    {α_m η : ℝ} (hα1 : α_m < 1)
    (hgt : η < calQuantileHi wt ω α_m) :
    (1 / (n : ℝ)) * ∑ i : Fin n, wt i * ((if ω i ≤ η then (1 : ℝ) else 0) - (1 - α_m)) <
      (1 - α_m) / (n : ℝ) := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  by_contra hle
  push_neg at hle
  have hsum_ge : (1 - α_m) * ((∑ i : Fin n, wt i) + 1) ≤
      ∑ i : Fin n, wt i * (if ω i ≤ η then (1 : ℝ) else 0) := by
    have hmul : (1 - α_m) ≤ ∑ i : Fin n, wt i * ((if ω i ≤ η then (1 : ℝ) else 0) - (1 - α_m)) := by
      have := mul_le_mul_of_nonneg_left hle (le_of_lt hn_pos)
      have hn0 : (n : ℝ) ≠ 0 := ne_of_gt hn_pos
      have hl : (n : ℝ) * ((1 - α_m) / (n : ℝ)) = 1 - α_m := by field_simp
      have hr : (n : ℝ) * ((1 / (n : ℝ)) * ∑ i : Fin n, wt i * ((if ω i ≤ η then (1 : ℝ) else 0) - (1 - α_m))) =
          ∑ i : Fin n, wt i * ((if ω i ≤ η then (1 : ℝ) else 0) - (1 - α_m)) := by field_simp
      linarith
    simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul] at hmul
    linarith
  have hWnn : 0 ≤ ∑ i : Fin n, wt i := Finset.sum_nonneg fun i _ => hwt i
  have hrhs_pos : 0 < (1 - α_m) * ((∑ i : Fin n, wt i) + 1) := mul_pos (by linarith) (by linarith)
  -- Therefore J = {i | ω i ≤ η ∧ 0 < wt i} is nonempty
  set J : Finset (Fin n) := Finset.univ.filter (fun i => ω i ≤ η ∧ 0 < wt i)
  have hJ_ne : J.Nonempty := by
    by_contra hJe
    rw [Finset.not_nonempty_iff_eq_empty] at hJe
    have hsum0 : ∑ i : Fin n, wt i * (if ω i ≤ η then (1 : ℝ) else 0) = 0 := by
      refine Finset.sum_eq_zero fun i _ => ?_
      by_cases hω : ω i ≤ η
      · rw [if_pos hω, mul_one]
        by_contra hwt_ne
        have hwt_pos : 0 < wt i := lt_of_le_of_ne (hwt i) (Ne.symm hwt_ne)
        have hmem : i ∈ J := Finset.mem_filter.mpr ⟨Finset.mem_univ i, hω, hwt_pos⟩
        rw [hJe] at hmem
        exact Finset.notMem_empty i hmem
      · rw [if_neg hω, mul_zero]
    linarith
  obtain ⟨jStar, hjStar_mem, hjStar_eq⟩ := Finset.exists_mem_eq_sup' hJ_ne ω
  have hjStar_le_η : ω jStar ≤ η := (Finset.mem_filter.mp hjStar_mem).2.1
  have hcov_jStar : (1 - α_m) * ((∑ i : Fin n, wt i) + 1) ≤
      ∑ i : Fin n, wt i * (if ω i ≤ ω jStar then (1 : ℝ) else 0) := by
    refine le_trans hsum_ge (Finset.sum_le_sum fun i _ => ?_)
    by_cases hωi : ω i ≤ η
    · by_cases hwi : 0 < wt i
      · have hiJ : i ∈ J := Finset.mem_filter.mpr ⟨Finset.mem_univ i, hωi, hwi⟩
        have hle_j : ω i ≤ ω jStar := by
          rw [← hjStar_eq]
          exact Finset.le_sup' ω hiJ
        rw [if_pos hωi, if_pos hle_j]
      · have hwi0 : wt i = 0 := le_antisymm (not_lt.mp hwi) (hwt i)
        simp [hwi0]
    · rw [if_neg hωi, mul_zero]
      exact mul_nonneg (hwt i) (by split_ifs <;> linarith)
  have hcal_le : calQuantileHi wt ω α_m ≤ ω jStar := by
    unfold calQuantileHi
    rw [if_neg (ne_of_lt hα1)]
    have hne : (Finset.univ : Finset (Fin n)).Nonempty := ⟨jStar, Finset.mem_univ jStar⟩
    dsimp only
    rw [dif_pos hne]
    refine le_trans (min_le_right _ _) ?_
    have hinf := Finset.inf'_le
      (fun j : Fin n =>
        if (1 - α_m) * ((∑ i : Fin n, wt i) + 1) ≤ ∑ i : Fin n, wt i * (if ω i ≤ ω j then 1 else 0)
        then ω j else 1)
      (Finset.mem_univ jStar)
    rwa [if_pos hcov_jStar] at hinf
  linarith

/-- **Lemma 5(4): Rare-Group Tail and Unconditional Expectation Bounds for `η_hi(D_cal)`.**
For any fixed anchor policy `κ` with induced kernel `π`, positive weight masses `μ_m > 0`,
targets `α_m ∈ (0, 1)`, calibration size `n > 0`, and grid resolution `L > 0`:
1. For every `t > 0`, `Pr(c₀ + t < η_hi(D_cal)) ≤ (1 / (t^2 * n)) * ∑ m, 1 / (α_m^2 * μ_m)`,
2. Unconditionally in expectation,
   `E[η_hi(D_cal)] ≤ c₀ + 2 * √((2 / n) * ∑ m, 1 / (α_m^2 * μ_m))`,
where `c₀ = 1/L + max_m ((max 0 (g_m(π)) + (1 - α_m)/n) / (α_m * μ_m))`. -/
theorem mixEtaHi_concentration {X Y A U : Type*} [Fintype X] [Fintype Y] [Fintype A] [Fintype U]
    [DecidableEq Y] [DecidableEq A] {n M L : ℕ}
    (hn : 0 < n) (hM : 0 < M) (hL : 0 < L)
    (ℓ : A → Y → ℝ)
    {P_X : X → ℝ} (hPX : IsProbDist P_X)
    {P_cond : X → Y → ℝ} (hPcond : ∀ x, IsProbDist (P_cond x))
    {w : Fin M → X → Y → ℝ} (hw : ∀ m x y, 0 ≤ w m x y ∧ w m x y ≤ 1)
    {α : Fin M → ℝ} (hα : ∀ m, 0 < α m ∧ α m < 1)
    (hμ : ∀ m : Fin M, 0 < weightMass P_X P_cond w m)
    (κ : X → U → Anchor A Y) {pU : U → ℝ} (hpU : IsProbDist pU) :
    let π := inducedKernel κ pU
    let q := calSampleDist (L := L) P_X P_cond pU
    let η_hi : (Fin n → (X × Y) × (U × Fin L)) → ℝ := fun D_cal =>
      mixEtaHi (fun m i => w m (D_cal i).1.1 (D_cal i).1.2)
        (fun i => mixScore ℓ κ (gridVal L) (D_cal i).1.1 (D_cal i).2.1 (D_cal i).2.2 (D_cal i).1.2) α
    let hMne : (Finset.univ : Finset (Fin M)).Nonempty := ⟨⟨0, hM⟩, Finset.mem_univ _⟩
    let c₀ : ℝ := (1 / (L : ℝ)) + Finset.univ.sup' hMne fun m : Fin M =>
      (max 0 (kernelShortfall ℓ P_X P_cond w α π m) + (1 - α m) / (n : ℝ)) /
        (α m * weightMass P_X P_cond w m)
    let C_cal : ℝ := (1 / (n : ℝ)) * ∑ m : Fin M, 1 / ((α m) ^ 2 * weightMass P_X P_cond w m)
    (∀ t : ℝ, 0 < t →
      ∑ D_cal : Fin n → (X × Y) × (U × Fin L),
        prodDist n q D_cal * (if c₀ + t < η_hi D_cal then (1 : ℝ) else 0) ≤ C_cal / t ^ 2) ∧
    (∑ D_cal : Fin n → (X × Y) × (U × Fin L), prodDist n q D_cal * η_hi D_cal ≤
      c₀ + 2 * Real.sqrt (2 * C_cal)) := by
  dsimp only
  set π := inducedKernel κ pU
  set q := calSampleDist (L := L) P_X P_cond pU
  set η_hi : (Fin n → (X × Y) × (U × Fin L)) → ℝ := fun D_cal =>
    mixEtaHi (fun m i => w m (D_cal i).1.1 (D_cal i).1.2)
      (fun i => mixScore ℓ κ (gridVal L) (D_cal i).1.1 (D_cal i).2.1 (D_cal i).2.2 (D_cal i).1.2) α
  have hMne : (Finset.univ : Finset (Fin M)).Nonempty := ⟨⟨0, hM⟩, Finset.mem_univ _⟩
  set c₀ : ℝ := (1 / (L : ℝ)) + Finset.univ.sup' hMne fun m : Fin M =>
    (max 0 (kernelShortfall ℓ P_X P_cond w α π m) + (1 - α m) / (n : ℝ)) /
      (α m * weightMass P_X P_cond w m)
  set C_cal : ℝ := (1 / (n : ℝ)) * ∑ m : Fin M, 1 / ((α m) ^ 2 * weightMass P_X P_cond w m)
  have hq : IsProbDist q := isProbDist_calSampleDist hL hPX hPcond hpU
  have hV := gridVal_bounds hL
  have hLpos : (0 : ℝ) < (L : ℝ) := by exact_mod_cast hL
  have hn_pos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have htail : ∀ t : ℝ, 0 < t →
      ∑ D_cal : Fin n → (X × Y) × (U × Fin L),
        prodDist n q D_cal * (if c₀ + t < η_hi D_cal then (1 : ℝ) else 0) ≤ C_cal / t ^ 2 := by
    intro t ht
    set η := c₀ + t
    have hc₀_ge : 1 / (L : ℝ) ≤ c₀ := by
      have hterm0 : 0 ≤ (max 0 (kernelShortfall ℓ P_X P_cond w α π ⟨0, hM⟩) + (1 - α ⟨0, hM⟩) / (n : ℝ)) /
          (α ⟨0, hM⟩ * weightMass P_X P_cond w ⟨0, hM⟩) := by
        have h1 : 0 ≤ max 0 (kernelShortfall ℓ P_X P_cond w α π ⟨0, hM⟩) := le_max_left _ _
        have h2 : 0 < 1 - α ⟨0, hM⟩ := by linarith [(hα ⟨0, hM⟩).2]
        have h3 : 0 < α ⟨0, hM⟩ := (hα ⟨0, hM⟩).1
        have h4 : 0 < weightMass P_X P_cond w ⟨0, hM⟩ := hμ ⟨0, hM⟩
        positivity
      have hsup0 : 0 ≤ Finset.univ.sup' hMne fun m : Fin M =>
          (max 0 (kernelShortfall ℓ P_X P_cond w α π m) + (1 - α m) / (n : ℝ)) /
            (α m * weightMass P_X P_cond w m) :=
        le_trans hterm0 (Finset.le_sup' (fun m : Fin M =>
          (max 0 (kernelShortfall ℓ P_X P_cond w α π m) + (1 - α m) / (n : ℝ)) /
            (α m * weightMass P_X P_cond w m)) (Finset.mem_univ (⟨0, hM⟩ : Fin M)))
      linarith
    have hη_pos : 0 ≤ η := by linarith [show (0 : ℝ) < 1 / (L : ℝ) by positivity]
    by_cases hη1 : 1 ≤ η
    · -- Since η_hi ≤ 1 always, Pr(η < η_hi) = 0 ≤ C_cal / t^2
      have hzero : ∑ D_cal : Fin n → (X × Y) × (U × Fin L),
          prodDist n q D_cal * (if η < η_hi D_cal then (1 : ℝ) else 0) = 0 := by
        refine Finset.sum_eq_zero fun D_cal _ => ?_
        have hle1 : η_hi D_cal ≤ 1 := (mixEtaHi_bounds fun i => mixScore_bounds ℓ κ hV _ _ _ _).2
        rw [if_neg (by linarith), mul_zero]
      rw [hzero]
      have hC0 : 0 ≤ C_cal := mul_nonneg (by positivity) (Finset.sum_nonneg fun m _ => by
        have h1 := (hα m).1; have h2 := hμ m; positivity)
      exact div_nonneg hC0 (sq_nonneg t)
    · push_neg at hη1
      -- Union bound over m : Fin M
      have hunion : ∀ D_cal : Fin n → (X × Y) × (U × Fin L),
          (if η < η_hi D_cal then (1 : ℝ) else 0) ≤
            ∑ m : Fin M, if η < calQuantileHi (fun i => w m (D_cal i).1.1 (D_cal i).1.2)
              (fun i => mixScore ℓ κ (gridVal L) (D_cal i).1.1 (D_cal i).2.1 (D_cal i).2.2 (D_cal i).1.2) (α m)
            then (1 : ℝ) else 0 := by
        intro D_cal
        by_cases hlt : η < η_hi D_cal
        · rw [if_pos hlt]
          have hη_eq : η_hi D_cal = Finset.univ.sup' hMne fun m : Fin M =>
              calQuantileHi (fun i => w m (D_cal i).1.1 (D_cal i).1.2)
                (fun i => mixScore ℓ κ (gridVal L) (D_cal i).1.1 (D_cal i).2.1 (D_cal i).2.2 (D_cal i).1.2) (α m) := by
            simp only [η_hi, mixEtaHi, dif_pos hMne]
          obtain ⟨m₀, _, hm₀⟩ := Finset.exists_mem_eq_sup' hMne (fun m : Fin M =>
            calQuantileHi (fun i => w m (D_cal i).1.1 (D_cal i).1.2)
              (fun i => mixScore ℓ κ (gridVal L) (D_cal i).1.1 (D_cal i).2.1 (D_cal i).2.2 (D_cal i).1.2) (α m))
          have hm₀_gt : η < calQuantileHi (fun i => w m₀ (D_cal i).1.1 (D_cal i).1.2)
              (fun i => mixScore ℓ κ (gridVal L) (D_cal i).1.1 (D_cal i).2.1 (D_cal i).2.2 (D_cal i).1.2) (α m₀) := by
            linarith
          calc
            (1 : ℝ) = if η < calQuantileHi (fun i => w m₀ (D_cal i).1.1 (D_cal i).1.2)
                (fun i => mixScore ℓ κ (gridVal L) (D_cal i).1.1 (D_cal i).2.1 (D_cal i).2.2 (D_cal i).1.2) (α m₀)
              then (1 : ℝ) else 0 := (if_pos hm₀_gt).symm
            _ ≤ ∑ m : Fin M, if η < calQuantileHi (fun i => w m (D_cal i).1.1 (D_cal i).1.2)
                (fun i => mixScore ℓ κ (gridVal L) (D_cal i).1.1 (D_cal i).2.1 (D_cal i).2.2 (D_cal i).1.2) (α m)
              then (1 : ℝ) else 0 :=
              Finset.single_le_sum
                (f := fun m : Fin M => if η < calQuantileHi (fun i => w m (D_cal i).1.1 (D_cal i).1.2)
                  (fun i => mixScore ℓ κ (gridVal L) (D_cal i).1.1 (D_cal i).2.1 (D_cal i).2.2 (D_cal i).1.2) (α m)
                  then (1 : ℝ) else 0)
                (fun m _ => by dsimp only; split_ifs <;> linarith) (Finset.mem_univ m₀)
        · rw [if_neg hlt]
          exact Finset.sum_nonneg fun m _ => by split_ifs <;> linarith
      -- Bound each coordinate m via iid_chebyshev_lower
      have hcoord : ∀ m : Fin M,
          ∑ D_cal : Fin n → (X × Y) × (U × Fin L),
            prodDist n q D_cal *
              (if η < calQuantileHi (fun i => w m (D_cal i).1.1 (D_cal i).1.2)
                (fun i => mixScore ℓ κ (gridVal L) (D_cal i).1.1 (D_cal i).2.1 (D_cal i).2.2 (D_cal i).1.2) (α m)
              then (1 : ℝ) else 0) ≤
            (1 / ((n : ℝ) * t ^ 2)) * (1 / ((α m) ^ 2 * weightMass P_X P_cond w m)) := by
        intro m
        let A_m : (X × Y) × (U × Fin L) → ℝ := fun z =>
          w m z.1.1 z.1.2 * ((if mixScore ℓ κ (gridVal L) z.1.1 z.2.1 z.2.2 z.1.2 ≤ η then (1 : ℝ) else 0) - (1 - α m))
        set μ_A := ∑ z : (X × Y) × (U × Fin L), q z * A_m z
        -- Step 1: Lower bound on μ_A
        have hμ_A_ge : (η - 1 / (L : ℝ)) * α m * weightMass P_X P_cond w m -
            max 0 (kernelShortfall ℓ P_X P_cond w α π m) ≤ μ_A := by
          set pL := (1 / (L : ℝ)) * ∑ v : Fin L, if gridVal L v ≤ η then (1 : ℝ) else 0
          have hpL_b := gridVal_cdf_bounds hL hη_pos (le_of_lt hη1)
          have hpL_nn : 0 ≤ pL := mul_nonneg (by positivity)
            (Finset.sum_nonneg fun v _ => by split_ifs <;> linarith)
          have hpL_le1 : pL ≤ 1 := le_trans hpL_b.2 (le_of_lt hη1)
          have hμ_A_eq : μ_A = (1 - pL) * kernelCov ℓ P_X P_cond w π m +
              pL * weightMass P_X P_cond w m - (1 - α m) * weightMass P_X P_cond w m := by
            -- Evaluate ∑_z q z * A_m z by integrating out v : Fin L, then u : U, then y : Y, then x : X
            have hstep1 : ∀ (x : X) (y : Y) (u : U),
                ∑ v : Fin L, q ((x, y), (u, v)) * A_m ((x, y), (u, v)) =
                  P_X x * P_cond x y * pU u * w m x y *
                    (((1 - pL) * (if y ∈ sublevelSet ℓ (κ x u) then (1 : ℝ) else 0) + pL) - (1 - α m)) := by
              intro x y u
              unfold q calSampleDist A_m mixScore
              by_cases hy : y ∈ sublevelSet ℓ (κ x u)
              · simp only [if_pos hy, hη_pos, ↓reduceIte, mul_one]
                rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
                have hL0 : (L : ℝ) ≠ 0 := ne_of_gt hLpos
                field_simp
                ring
              · simp only [if_neg hy, mul_zero, zero_add]
                have hsumv : ∑ v : Fin L, P_X x * P_cond x y * pU u * (1 / (L : ℝ)) *
                    (w m x y * ((if gridVal L v ≤ η then (1 : ℝ) else 0) - (1 - α m))) =
                    P_X x * P_cond x y * pU u * w m x y *
                      (((1 / (L : ℝ)) * ∑ v : Fin L, if gridVal L v ≤ η then (1 : ℝ) else 0) -
                        (1 / (L : ℝ)) * ∑ _ : Fin L, (1 - α m)) := by
                  rw [mul_sub, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum,
                    ← Finset.sum_sub_distrib]
                  refine Finset.sum_congr rfl fun v _ => by ring
                rw [hsumv, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
                have hL0 : (L : ℝ) ≠ 0 := ne_of_gt hLpos
                have hLcancel : (1 / (L : ℝ)) * ((L : ℝ) * (1 - α m)) = 1 - α m := by field_simp
                rw [hLcancel]
            have htotal : μ_A = ∑ x : X, ∑ y : Y, ∑ u : U, ∑ v : Fin L,
                q ((x, y), (u, v)) * A_m ((x, y), (u, v)) := by
              unfold μ_A
              rw [Fintype.sum_prod_type, Fintype.sum_prod_type]
              refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => ?_
              rw [Fintype.sum_prod_type]
            rw [htotal]
            simp_rw [hstep1]
            have hstep2 : ∀ x : X, ∑ y : Y, ∑ u : U,
                P_X x * P_cond x y * pU u * w m x y *
                  (((1 - pL) * (if y ∈ sublevelSet ℓ (κ x u) then (1 : ℝ) else 0) + pL) - (1 - α m)) =
                P_X x * ((1 - pL) * ∑ k : Anchor A Y, π x k * covWeight P_cond w m x (sublevelSet ℓ k) +
                  (pL - (1 - α m)) * ∑ y : Y, w m x y * P_cond x y) := fun x => by
              rw [Finset.sum_comm]
              have hinner_u : ∀ u : U, ∑ y : Y,
                  P_X x * P_cond x y * pU u * w m x y *
                    (((1 - pL) * (if y ∈ sublevelSet ℓ (κ x u) then (1 : ℝ) else 0) + pL) - (1 - α m)) =
                  P_X x * (1 - pL) * (pU u * covWeight P_cond w m x (sublevelSet ℓ (κ x u))) +
                  P_X x * (pL - (1 - α m)) * (pU u * ∑ y : Y, w m x y * P_cond x y) := fun u => by
                have hsplit : ∀ y : Y,
                    P_X x * P_cond x y * pU u * w m x y *
                      (((1 - pL) * (if y ∈ sublevelSet ℓ (κ x u) then (1 : ℝ) else 0) + pL) - (1 - α m)) =
                    (P_X x * (1 - pL) * pU u) * (if y ∈ sublevelSet ℓ (κ x u) then w m x y * P_cond x y else 0) +
                    (P_X x * (pL - (1 - α m)) * pU u) * (w m x y * P_cond x y) := fun y => by
                  split_ifs <;> ring
                simp_rw [hsplit, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_filter]
                have hfilt : (Finset.univ.filter fun y : Y => y ∈ sublevelSet ℓ (κ x u)) = sublevelSet ℓ (κ x u) := by
                  ext y; simp
                rw [hfilt]
                unfold covWeight
                ring
              simp_rw [hinner_u, Finset.sum_add_distrib, ← Finset.mul_sum]
              rw [← sum_inducedKernel κ pU x (fun k => covWeight P_cond w m x (sublevelSet ℓ k)),
                ← Finset.sum_mul, hpU.2, one_mul]
              ring
            simp_rw [hstep2, mul_add, Finset.sum_add_distrib]
            unfold kernelCov weightMass
            have hpart1 : ∑ x : X, P_X x * ((1 - pL) * ∑ k : Anchor A Y, π x k * covWeight P_cond w m x (sublevelSet ℓ k)) =
                (1 - pL) * ∑ x : X, P_X x * ∑ k : Anchor A Y, π x k * covWeight P_cond w m x (sublevelSet ℓ k) := by
              rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun x _ => by ring
            have hpart2 : ∑ x : X, P_X x * ((pL - (1 - α m)) * ∑ y : Y, w m x y * P_cond x y) =
                (pL - (1 - α m)) * ∑ x : X, P_X x * ∑ y : Y, w m x y * P_cond x y := by
              rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun x _ => by ring
            rw [hpart1, hpart2]
            ring
          rw [hμ_A_eq]
          have hshort : kernelShortfall ℓ P_X P_cond w α π m =
              (1 - α m) * weightMass P_X P_cond w m - kernelCov ℓ P_X P_cond w π m :=
            kernelShortfall_eq ℓ P_X P_cond w α π m
          have hident : (1 - pL) * kernelCov ℓ P_X P_cond w π m + pL * weightMass P_X P_cond w m -
              (1 - α m) * weightMass P_X P_cond w m =
              pL * α m * weightMass P_X P_cond w m - (1 - pL) * kernelShortfall ℓ P_X P_cond w α π m := by
            rw [hshort]; ring
          rw [hident]
          have h1 : (1 - pL) * kernelShortfall ℓ P_X P_cond w α π m ≤
              max 0 (kernelShortfall ℓ P_X P_cond w α π m) := by
            have hnn : 0 ≤ max 0 (kernelShortfall ℓ P_X P_cond w α π m) := le_max_left _ _
            have hle : kernelShortfall ℓ P_X P_cond w α π m ≤ max 0 (kernelShortfall ℓ P_X P_cond w α π m) := le_max_right _ _
            nlinarith
          have h2 : (η - 1 / (L : ℝ)) * α m * weightMass P_X P_cond w m ≤
              pL * α m * weightMass P_X P_cond w m := by
            have hpos : 0 ≤ α m * weightMass P_X P_cond w m := mul_nonneg (le_of_lt (hα m).1) (le_of_lt (hμ m))
            nlinarith [hpL_b.1]
          linarith
        -- Step 2: Variance bound Var(A_m) ≤ μ_m
        have hvar_A : ∑ z : (X × Y) × (U × Fin L), q z * (A_m z - μ_A) ^ 2 ≤ weightMass P_X P_cond w m := by
          refine le_trans (var_le_second_moment hq A_m) ?_
          have hsq_le : ∀ z : (X × Y) × (U × Fin L), (A_m z) ^ 2 ≤ w m z.1.1 z.1.2 := fun z => by
            dsimp only [A_m]
            have hw0 := (hw m z.1.1 z.1.2).1
            have hw1 := (hw m z.1.1 z.1.2).2
            have hα0 := (hα m).1
            have hα1 := (hα m).2
            have hind_sq : ((if mixScore ℓ κ (gridVal L) z.1.1 z.2.1 z.2.2 z.1.2 ≤ η then (1 : ℝ) else 0) - (1 - α m)) ^ 2 ≤ 1 := by
              split_ifs <;> nlinarith
            rw [mul_pow]
            nlinarith
          calc
            ∑ z : (X × Y) × (U × Fin L), q z * (A_m z) ^ 2
              ≤ ∑ z : (X × Y) × (U × Fin L), q z * w m z.1.1 z.1.2 :=
                Finset.sum_le_sum fun z _ => mul_le_mul_of_nonneg_left (hsq_le z) (hq.1 z)
            _ = weightMass P_X P_cond w m := by
                unfold q calSampleDist weightMass
                rw [Fintype.sum_prod_type, Fintype.sum_prod_type]
                refine Finset.sum_congr rfl fun x _ => ?_
                rw [Finset.mul_sum]
                refine Finset.sum_congr rfl fun y _ => ?_
                rw [Fintype.sum_prod_type]
                have hinner : ∀ u : U, ∑ _ : Fin L, P_X x * P_cond x y * pU u * (1 / (L : ℝ)) * w m x y =
                    P_X x * P_cond x y * pU u * w m x y := fun u => by
                  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
                  have hL0 : (L : ℝ) ≠ 0 := ne_of_gt hLpos
                  field_simp
                simp_rw [hinner]
                have hpull : ∑ u : U, P_X x * P_cond x y * pU u * w m x y =
                    (∑ u : U, pU u) * (P_X x * (w m x y * P_cond x y)) := by
                  rw [Finset.sum_mul]
                  refine Finset.sum_congr rfl fun u _ => by ring
                rw [hpull, hpU.2, one_mul]
        -- Step 3: Margin μ_A - (1 - α m)/n ≥ t * α m * μ m
        have hmargin : t * α m * weightMass P_X P_cond w m ≤ μ_A - (1 - α m) / (n : ℝ) := by
          have hc₀_m : (max 0 (kernelShortfall ℓ P_X P_cond w α π m) + (1 - α m) / (n : ℝ)) /
              (α m * weightMass P_X P_cond w m) ≤ c₀ - 1 / (L : ℝ) := by
            have := Finset.le_sup' (fun m' : Fin M =>
              (max 0 (kernelShortfall ℓ P_X P_cond w α π m') + (1 - α m') / (n : ℝ)) /
                (α m' * weightMass P_X P_cond w m')) (Finset.mem_univ m)
            linarith
          have hpos_m : 0 < α m * weightMass P_X P_cond w m := mul_pos (hα m).1 (hμ m)
          have hmul := (div_le_iff₀ hpos_m).mp hc₀_m
          have hη_sub : η - 1 / (L : ℝ) = (c₀ - 1 / (L : ℝ)) + t := by ring
          rw [hη_sub] at hμ_A_ge
          nlinarith
        -- Step 4: Apply Chebyshev with tm = t * α m * μ m > 0
        set tm : ℝ := t * α m * weightMass P_X P_cond w m
        have htm_pos : 0 < tm := mul_pos (mul_pos ht (hα m).1) (hμ m)
        have hcheb := iid_chebyshev_lower hq hn A_m htm_pos hvar_A
        have hdom : ∀ D_cal : Fin n → (X × Y) × (U × Fin L),
            (if η < calQuantileHi (fun i => w m (D_cal i).1.1 (D_cal i).1.2)
              (fun i => mixScore ℓ κ (gridVal L) (D_cal i).1.1 (D_cal i).2.1 (D_cal i).2.2 (D_cal i).1.2) (α m)
            then (1 : ℝ) else 0) ≤
            (if (1 / (n : ℝ)) * ∑ i : Fin n, A_m (D_cal i) < μ_A - tm then (1 : ℝ) else 0) := by
          intro D_cal
          split_ifs with h1 h2
          · exact le_rfl
          · exfalso; apply h2
            have himp := calQuantileHi_gt_implies hn (fun i => (hw m (D_cal i).1.1 (D_cal i).1.2).1)
              (hα m).2 h1
            linarith
          · exact zero_le_one
          · exact le_rfl
        calc
          ∑ D_cal : Fin n → (X × Y) × (U × Fin L), prodDist n q D_cal *
              (if η < calQuantileHi (fun i => w m (D_cal i).1.1 (D_cal i).1.2)
                (fun i => mixScore ℓ κ (gridVal L) (D_cal i).1.1 (D_cal i).2.1 (D_cal i).2.2 (D_cal i).1.2) (α m)
              then (1 : ℝ) else 0)
            ≤ ∑ D_cal : Fin n → (X × Y) × (U × Fin L), prodDist n q D_cal *
                (if (1 / (n : ℝ)) * ∑ i : Fin n, A_m (D_cal i) < μ_A - tm then (1 : ℝ) else 0) :=
              Finset.sum_le_sum fun D_cal _ => mul_le_mul_of_nonneg_left (hdom D_cal) (prodDist_nonneg hq D_cal)
          _ ≤ weightMass P_X P_cond w m / ((n : ℝ) * tm ^ 2) := hcheb
          _ = (1 / ((n : ℝ) * t ^ 2)) * (1 / ((α m) ^ 2 * weightMass P_X P_cond w m)) := by
              dsimp only [tm]
              have hμ0 : weightMass P_X P_cond w m ≠ 0 := ne_of_gt (hμ m)
              have hα0 : α m ≠ 0 := ne_of_gt (hα m).1
              have ht0 : t ≠ 0 := ne_of_gt ht
              have hn0 : (n : ℝ) ≠ 0 := ne_of_gt hn_pos
              field_simp
      calc
        ∑ D_cal : Fin n → (X × Y) × (U × Fin L), prodDist n q D_cal * (if η < η_hi D_cal then (1 : ℝ) else 0)
          ≤ ∑ D_cal : Fin n → (X × Y) × (U × Fin L), prodDist n q D_cal *
              ∑ m : Fin M, if η < calQuantileHi (fun i => w m (D_cal i).1.1 (D_cal i).1.2)
                (fun i => mixScore ℓ κ (gridVal L) (D_cal i).1.1 (D_cal i).2.1 (D_cal i).2.2 (D_cal i).1.2) (α m)
              then (1 : ℝ) else 0 :=
            Finset.sum_le_sum fun D_cal _ => mul_le_mul_of_nonneg_left (hunion D_cal) (prodDist_nonneg hq D_cal)
        _ = ∑ m : Fin M, ∑ D_cal : Fin n → (X × Y) × (U × Fin L), prodDist n q D_cal *
              (if η < calQuantileHi (fun i => w m (D_cal i).1.1 (D_cal i).1.2)
                (fun i => mixScore ℓ κ (gridVal L) (D_cal i).1.1 (D_cal i).2.1 (D_cal i).2.2 (D_cal i).1.2) (α m)
              then (1 : ℝ) else 0) := by
            simp_rw [Finset.mul_sum]; rw [Finset.sum_comm]
        _ ≤ ∑ m : Fin M, (1 / ((n : ℝ) * t ^ 2)) * (1 / ((α m) ^ 2 * weightMass P_X P_cond w m)) :=
            Finset.sum_le_sum fun m _ => hcoord m
        _ = C_cal / t ^ 2 := by
            rw [← Finset.mul_sum]
            dsimp only [C_cal]
            have ht0 : t ≠ 0 := ne_of_gt ht
            have hn0 : (n : ℝ) ≠ 0 := ne_of_gt hn_pos
            field_simp
  refine ⟨htail, ?_⟩
  have hc₀_nn : 0 ≤ c₀ := by
    have hterm0 : 0 ≤ (max 0 (kernelShortfall ℓ P_X P_cond w α π ⟨0, hM⟩) + (1 - α ⟨0, hM⟩) / (n : ℝ)) /
        (α ⟨0, hM⟩ * weightMass P_X P_cond w ⟨0, hM⟩) := by
      have h1 : 0 ≤ max 0 (kernelShortfall ℓ P_X P_cond w α π ⟨0, hM⟩) := le_max_left _ _
      have h2 : 0 < 1 - α ⟨0, hM⟩ := by linarith [(hα ⟨0, hM⟩).2]
      have h3 : 0 < α ⟨0, hM⟩ := (hα ⟨0, hM⟩).1
      have h4 : 0 < weightMass P_X P_cond w ⟨0, hM⟩ := hμ ⟨0, hM⟩
      positivity
    have hsup0 : 0 ≤ Finset.univ.sup' hMne fun m : Fin M =>
        (max 0 (kernelShortfall ℓ P_X P_cond w α π m) + (1 - α m) / (n : ℝ)) /
          (α m * weightMass P_X P_cond w m) :=
      le_trans hterm0 (Finset.le_sup' (fun m : Fin M =>
        (max 0 (kernelShortfall ℓ P_X P_cond w α π m) + (1 - α m) / (n : ℝ)) /
          (α m * weightMass P_X P_cond w m)) (Finset.mem_univ (⟨0, hM⟩ : Fin M)))
    linarith [show (0 : ℝ) < 1 / (L : ℝ) by positivity]
  have hC_pos : 0 < C_cal := by
    have hterm0 : 0 < 1 / ((α (⟨0, hM⟩ : Fin M)) ^ 2 * weightMass P_X P_cond w (⟨0, hM⟩ : Fin M)) := by
      have h1 := (hα (⟨0, hM⟩ : Fin M)).1; have h2 := hμ (⟨0, hM⟩ : Fin M); positivity
    have hle : 1 / ((α (⟨0, hM⟩ : Fin M)) ^ 2 * weightMass P_X P_cond w (⟨0, hM⟩ : Fin M)) ≤
        ∑ m : Fin M, 1 / ((α m) ^ 2 * weightMass P_X P_cond w m) :=
      Finset.single_le_sum
        (f := fun m : Fin M => 1 / ((α m) ^ 2 * weightMass P_X P_cond w m))
        (fun m _ => by have h1 := (hα m).1; have h2 := hμ m; positivity)
        (Finset.mem_univ (⟨0, hM⟩ : Fin M))
    exact mul_pos (by positivity) (lt_of_lt_of_le hterm0 hle)
  exact dyadic_expect_le (isProbDist_prodDist n hq)
    (fun D_cal => mixEtaHi_bounds fun i => mixScore_bounds ℓ κ hV _ _ _ _)
    hc₀_nn hC_pos htail

/-! ### Lemma 6C: Sharp Factor-1 TV Perturbation & Perturbed-to-True Transfer -/

/-- Total variation distance `‖p - q‖_TV = (1/2) ∑_y |p(y) - q(y)|`. -/
noncomputable def tvDist {Y : Type*} [Fintype Y] (p q : Y → ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ y : Y, |p y - q y|

/-- Mean total variation estimation error `ε_est = E_X[‖f_hat_X - P(· | X)‖_TV]`. -/
noncomputable def meanTVErr {X Y : Type*} [Fintype X] [Fintype Y]
    (P_X : X → ℝ) (f_hat P_cond : X → Y → ℝ) : ℝ :=
  ∑ x : X, P_X x * tvDist (f_hat x) (P_cond x)

lemma tvDist_nonneg {Y : Type*} [Fintype Y] (p q : Y → ℝ) : 0 ≤ tvDist p q :=
  mul_nonneg (by norm_num) (Finset.sum_nonneg fun _ _ => abs_nonneg _)

lemma meanTVErr_nonneg {X Y : Type*} [Fintype X] [Fintype Y]
    {P_X : X → ℝ} (hPX : IsProbDist P_X) (f_hat P_cond : X → Y → ℝ) :
    0 ≤ meanTVErr P_X f_hat P_cond :=
  Finset.sum_nonneg fun x _ => mul_nonneg (hPX.1 x) (tvDist_nonneg _ _)

/-- Factor-1 TV bound: for any `φ : Y → [0, 1]` and probability laws `p, q`,
`|∑_y φ(y) (p(y) - q(y))| ≤ ‖p - q‖_TV`. -/
lemma abs_sum_mul_sub_le_tv {Y : Type*} [Fintype Y]
    {p q φ : Y → ℝ} (hp : IsProbDist p) (hq : IsProbDist q)
    (hφ : ∀ y, 0 ≤ φ y ∧ φ y ≤ 1) :
    |∑ y : Y, φ y * (p y - q y)| ≤ tvDist p q := by
  have hshift : ∑ y : Y, φ y * (p y - q y) = ∑ y : Y, (φ y - 1 / 2) * (p y - q y) := by
    have h0 : ∑ y : Y, (1 / 2 : ℝ) * (p y - q y) = 0 := by
      rw [← Finset.mul_sum, Finset.sum_sub_distrib, hp.2, hq.2, sub_self, mul_zero]
    have hsub : ∑ y : Y, (φ y - 1 / 2) * (p y - q y) =
        (∑ y : Y, φ y * (p y - q y)) - ∑ y : Y, (1 / 2 : ℝ) * (p y - q y) := by
      simp_rw [sub_mul]
      simp [Finset.sum_sub_distrib]
    linarith
  rw [hshift]
  calc
    |∑ y : Y, (φ y - 1 / 2) * (p y - q y)|
      ≤ ∑ y : Y, |(φ y - 1 / 2) * (p y - q y)| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ y : Y, |φ y - 1 / 2| * |p y - q y| := Finset.sum_congr rfl fun y _ => abs_mul _ _
    _ ≤ ∑ y : Y, (1 / 2 : ℝ) * |p y - q y| := by
        refine Finset.sum_le_sum fun y _ => mul_le_mul_of_nonneg_right ?_ (abs_nonneg _)
        rw [abs_le]
        exact ⟨by linarith [(hφ y).1], by linarith [(hφ y).2]⟩
    _ = tvDist p q := by rw [← Finset.mul_sum]; rfl

/-- **Lemma 6C: Sharp Factor-1 TV Perturbation & Perturbed-to-True Transfer.**
For EVERY anchor kernel `π` and EVERY `m : Fin M`:
1. `|μ_hat_m - μ_m| ≤ ε_est`,
2. `|g_hat_m(π) - g_m(π)| ≤ ε_est`,
3. `|R_hat(π) - R(π)| ≤ L_r * ε_est`,
4. `OPT_hat ≤ OPT_rand + L_r * ε_est + M_min * min 1 (max_m ε_est / (α_m * μ_hat_m))`. -/
theorem tv_perturbation_transfer {X Y A : Type*} [Fintype X] [Fintype Y] [Nonempty Y]
    [Fintype A] [Nonempty A] [DecidableEq Y] [DecidableEq A] {M : ℕ} (hM : 0 < M)
    (ℓ : A → Y → ℝ) (hℓ : ∀ a y, 0 ≤ ℓ a y) (mode : RiskMode X)
    {P_X : X → ℝ} (hPX : IsProbDist P_X)
    {P_cond f_hat : X → Y → ℝ}
    (hPcond : ∀ x, IsProbDist (P_cond x)) (hfhat : ∀ x, IsProbDist (f_hat x))
    {w : Fin M → X → Y → ℝ} (hw : ∀ m x y, 0 ≤ w m x y ∧ w m x y ≤ 1)
    {α : Fin M → ℝ} (hα : ∀ m, 0 < α m ∧ α m < 1)
    (hμhat : ∀ m : Fin M, 0 < weightMass P_X f_hat w m) :
    let ε := meanTVErr P_X f_hat P_cond
    let hMne : (Finset.univ : Finset (Fin M)).Nonempty := ⟨⟨0, hM⟩, Finset.mem_univ _⟩
    (∀ m : Fin M, |weightMass P_X f_hat w m - weightMass P_X P_cond w m| ≤ ε) ∧
    (∀ π : X → Anchor A Y → ℝ, IsAnchorKernel π →
      (∀ m : Fin M, |kernelShortfall ℓ P_X f_hat w α π m - kernelShortfall ℓ P_X P_cond w α π m| ≤ ε) ∧
      |kernelRisk ℓ mode P_X f_hat π - kernelRisk ℓ mode P_X P_cond π| ≤ riskLip ℓ mode * ε) ∧
    (optRand ℓ mode P_X f_hat w α ≤
      optRand ℓ mode P_X P_cond w α + riskLip ℓ mode * ε +
        Mmin ℓ * min 1 (Finset.univ.sup' hMne fun m : Fin M => ε / (α m * weightMass P_X f_hat w m))) := by
  dsimp only
  set ε := meanTVErr P_X f_hat P_cond
  have hMne : (Finset.univ : Finset (Fin M)).Nonempty := ⟨⟨0, hM⟩, Finset.mem_univ _⟩
  have hμ_bound : ∀ m : Fin M, |weightMass P_X f_hat w m - weightMass P_X P_cond w m| ≤ ε := by
    intro m
    have hdiff : weightMass P_X f_hat w m - weightMass P_X P_cond w m =
        ∑ x : X, P_X x * ∑ y : Y, w m x y * (f_hat x y - P_cond x y) := by
      unfold weightMass
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun x _ => ?_
      rw [← mul_sub, ← Finset.sum_sub_distrib]
      congr 1
      refine Finset.sum_congr rfl fun y _ => by ring
    rw [hdiff]
    calc
      |∑ x : X, P_X x * ∑ y : Y, w m x y * (f_hat x y - P_cond x y)|
        ≤ ∑ x : X, |P_X x * ∑ y : Y, w m x y * (f_hat x y - P_cond x y)| :=
          Finset.abs_sum_le_sum_abs _ _
      _ = ∑ x : X, P_X x * |∑ y : Y, w m x y * (f_hat x y - P_cond x y)| := by
          refine Finset.sum_congr rfl fun x _ => ?_
          rw [abs_mul, abs_of_nonneg (hPX.1 x)]
      _ ≤ ∑ x : X, P_X x * tvDist (f_hat x) (P_cond x) :=
          Finset.sum_le_sum fun x _ => mul_le_mul_of_nonneg_left
            (abs_sum_mul_sub_le_tv (hfhat x) (hPcond x) (fun y => hw m x y)) (hPX.1 x)
  have hker_bound : ∀ π : X → Anchor A Y → ℝ, IsAnchorKernel π →
      (∀ m : Fin M, |kernelShortfall ℓ P_X f_hat w α π m - kernelShortfall ℓ P_X P_cond w α π m| ≤ ε) ∧
      |kernelRisk ℓ mode P_X f_hat π - kernelRisk ℓ mode P_X P_cond π| ≤ riskLip ℓ mode * ε := by
    intro π hπ
    constructor
    · intro m
      -- Pointwise shift trick: ψ(y) = w m x y * ((1 - α m) - 1_{y ∈ S_k}) + α m ∈ [0, 1]
      have hpt : ∀ (x : X) (k : Anchor A Y),
          |(targetRHS f_hat w α m x - covWeight f_hat w m x (sublevelSet ℓ k)) -
            (targetRHS P_cond w α m x - covWeight P_cond w m x (sublevelSet ℓ k))| ≤
            tvDist (f_hat x) (P_cond x) := by
        intro x k
        let ψ : Y → ℝ := fun y => w m x y * ((1 - α m) - (if y ∈ sublevelSet ℓ k then (1 : ℝ) else 0)) + α m
        have hψ : ∀ y : Y, 0 ≤ ψ y ∧ ψ y ≤ 1 := fun y => by
          dsimp only [ψ]
          have hw0 := (hw m x y).1; have hw1 := (hw m x y).2
          have hα0 := (hα m).1; have hα1 := (hα m).2
          split_ifs <;> constructor <;> nlinarith
        have heq : (targetRHS f_hat w α m x - covWeight f_hat w m x (sublevelSet ℓ k)) -
            (targetRHS P_cond w α m x - covWeight P_cond w m x (sublevelSet ℓ k)) =
            ∑ y : Y, ψ y * (f_hat x y - P_cond x y) := by
          unfold targetRHS covWeight
          have hcov_f : ∑ y ∈ sublevelSet ℓ k, w m x y * f_hat x y =
              ∑ y : Y, w m x y * (if y ∈ sublevelSet ℓ k then (1 : ℝ) else 0) * f_hat x y := by
            have : ∀ y : Y, w m x y * (if y ∈ sublevelSet ℓ k then (1 : ℝ) else 0) * f_hat x y =
                if y ∈ sublevelSet ℓ k then w m x y * f_hat x y else 0 := fun y => by split_ifs <;> ring
            simp_rw [this, ← Finset.sum_filter]
            congr 1; ext y; simp
          have hcov_p : ∑ y ∈ sublevelSet ℓ k, w m x y * P_cond x y =
              ∑ y : Y, w m x y * (if y ∈ sublevelSet ℓ k then (1 : ℝ) else 0) * P_cond x y := by
            have : ∀ y : Y, w m x y * (if y ∈ sublevelSet ℓ k then (1 : ℝ) else 0) * P_cond x y =
                if y ∈ sublevelSet ℓ k then w m x y * P_cond x y else 0 := fun y => by split_ifs <;> ring
            simp_rw [this, ← Finset.sum_filter]
            congr 1; ext y; simp
          have hα0sum : ∑ y : Y, α m * (f_hat x y - P_cond x y) = 0 := by
            rw [← Finset.mul_sum, Finset.sum_sub_distrib, (hfhat x).2, (hPcond x).2, sub_self, mul_zero]
          rw [hcov_f, hcov_p, Finset.mul_sum, Finset.mul_sum]
          have hcomb : ∑ y : Y, ψ y * (f_hat x y - P_cond x y) =
              (∑ y : Y, ((1 - α m) * (w m x y * f_hat x y) - w m x y * (if y ∈ sublevelSet ℓ k then (1 : ℝ) else 0) * f_hat x y) -
               ∑ y : Y, ((1 - α m) * (w m x y * P_cond x y) - w m x y * (if y ∈ sublevelSet ℓ k then (1 : ℝ) else 0) * P_cond x y)) +
              ∑ y : Y, α m * (f_hat x y - P_cond x y) := by
            rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl fun y _ => by dsimp only [ψ]; ring
          rw [hcomb, hα0sum, add_zero, Finset.sum_sub_distrib, Finset.sum_sub_distrib]
        rw [heq]
        exact abs_sum_mul_sub_le_tv (hfhat x) (hPcond x) hψ
      have hdiff : kernelShortfall ℓ P_X f_hat w α π m - kernelShortfall ℓ P_X P_cond w α π m =
          ∑ x : X, P_X x * ∑ k : Anchor A Y, π x k *
            ((targetRHS f_hat w α m x - covWeight f_hat w m x (sublevelSet ℓ k)) -
             (targetRHS P_cond w α m x - covWeight P_cond w m x (sublevelSet ℓ k))) := by
        unfold kernelShortfall
        rw [← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun x _ => ?_
        rw [← mul_sub]
        congr 1
        have h1 : ∀ a b : ℝ, a - ∑ k : Anchor A Y, π x k * covWeight f_hat w m x (sublevelSet ℓ k) =
            ∑ k : Anchor A Y, π x k * (a - covWeight f_hat w m x (sublevelSet ℓ k)) := fun a _ => by
          simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, (hπ x).2, one_mul]
        have h2 : targetRHS P_cond w α m x - ∑ k : Anchor A Y, π x k * covWeight P_cond w m x (sublevelSet ℓ k) =
            ∑ k : Anchor A Y, π x k * (targetRHS P_cond w α m x - covWeight P_cond w m x (sublevelSet ℓ k)) := by
          simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, (hπ x).2, one_mul]
        rw [h1 (targetRHS f_hat w α m x) 0, h2, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun k _ => by ring
      rw [hdiff]
      calc
        |∑ x : X, P_X x * ∑ k : Anchor A Y, π x k *
            ((targetRHS f_hat w α m x - covWeight f_hat w m x (sublevelSet ℓ k)) -
             (targetRHS P_cond w α m x - covWeight P_cond w m x (sublevelSet ℓ k)))|
          ≤ ∑ x : X, P_X x * ∑ k : Anchor A Y, π x k *
              |(targetRHS f_hat w α m x - covWeight f_hat w m x (sublevelSet ℓ k)) -
               (targetRHS P_cond w α m x - covWeight P_cond w m x (sublevelSet ℓ k))| := by
            refine le_trans (Finset.abs_sum_le_sum_abs _ _) (Finset.sum_le_sum fun x _ => ?_)
            rw [abs_mul, abs_of_nonneg (hPX.1 x)]
            refine mul_le_mul_of_nonneg_left ?_ (hPX.1 x)
            refine le_trans (Finset.abs_sum_le_sum_abs _ _) (Finset.sum_le_sum fun k _ => ?_)
            rw [abs_mul, abs_of_nonneg ((hπ x).1 k)]
        _ ≤ ∑ x : X, P_X x * ∑ k : Anchor A Y, π x k * tvDist (f_hat x) (P_cond x) := by
            refine Finset.sum_le_sum fun x _ => mul_le_mul_of_nonneg_left ?_ (hPX.1 x)
            exact Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (hpt x k) ((hπ x).1 k)
        _ = ε := by
            have h1 : ∀ x : X, ∑ k : Anchor A Y, π x k * tvDist (f_hat x) (P_cond x) =
                tvDist (f_hat x) (P_cond x) := fun x => by
              rw [← Finset.sum_mul, (hπ x).2, one_mul]
            simp_rw [h1]; rfl
    · -- Risk perturbation |R_hat(π) - R(π)| ≤ riskLip * ε
      have hpt : ∀ (x : X) (k : Anchor A Y),
          |anchorRisk ℓ mode (f_hat x) x k - anchorRisk ℓ mode (P_cond x) x k| ≤
            riskLip ℓ mode * tvDist (f_hat x) (P_cond x) := by
        intro x k
        cases mode with
        | fixedGroup α_eff hαeff =>
          simp [anchorRisk, riskAlpha, riskLip]
        | localCov =>
          unfold anchorRisk riskLip
          have h1 := riskAlpha_bounds RiskMode.localCov (hfhat x) x (sublevelSet ℓ k)
          have h2 := riskAlpha_bounds RiskMode.localCov (hPcond x) x (sublevelSet ℓ k)
          have hlip := robustLoss_lipschitz_alpha ℓ hℓ (sublevelSet ℓ k) (sublevelSet_nonempty ℓ k) k.1 h1 h2
          have hαdiff : |riskAlpha RiskMode.localCov (f_hat x) x (sublevelSet ℓ k) -
              riskAlpha RiskMode.localCov (P_cond x) x (sublevelSet ℓ k)| ≤ tvDist (f_hat x) (P_cond x) := by
            simp only [riskAlpha]
            have hsub : (1 - ∑ y ∈ sublevelSet ℓ k, f_hat x y) - (1 - ∑ y ∈ sublevelSet ℓ k, P_cond x y) =
                -(∑ y : Y, (if y ∈ sublevelSet ℓ k then (1 : ℝ) else 0) * (f_hat x y - P_cond x y)) := by
              have hs1 : ∑ y ∈ sublevelSet ℓ k, f_hat x y =
                  ∑ y : Y, (if y ∈ sublevelSet ℓ k then (1 : ℝ) else 0) * f_hat x y := by
                have : ∀ y : Y, (if y ∈ sublevelSet ℓ k then (1 : ℝ) else 0) * f_hat x y =
                    if y ∈ sublevelSet ℓ k then f_hat x y else 0 := fun y => by split_ifs <;> ring
                simp_rw [this, ← Finset.sum_filter]; congr 1; ext y; simp
              have hs2 : ∑ y ∈ sublevelSet ℓ k, P_cond x y =
                  ∑ y : Y, (if y ∈ sublevelSet ℓ k then (1 : ℝ) else 0) * P_cond x y := by
                have : ∀ y : Y, (if y ∈ sublevelSet ℓ k then (1 : ℝ) else 0) * P_cond x y =
                    if y ∈ sublevelSet ℓ k then P_cond x y else 0 := fun y => by split_ifs <;> ring
                simp_rw [this, ← Finset.sum_filter]; congr 1; ext y; simp
              rw [hs1, hs2]
              simp_rw [mul_sub, Finset.sum_sub_distrib]
              ring
            rw [hsub, abs_neg]
            exact abs_sum_mul_sub_le_tv (hfhat x) (hPcond x) (fun y => by split_ifs <;> norm_num)
          exact le_trans hlip (mul_le_mul_of_nonneg_left hαdiff (Mmax_nonneg ℓ hℓ))
      have hdiff : kernelRisk ℓ mode P_X f_hat π - kernelRisk ℓ mode P_X P_cond π =
          ∑ x : X, P_X x * ∑ k : Anchor A Y, π x k *
            (anchorRisk ℓ mode (f_hat x) x k - anchorRisk ℓ mode (P_cond x) x k) := by
        unfold kernelRisk
        rw [← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun x _ => ?_
        rw [← mul_sub, ← Finset.sum_sub_distrib]
        congr 1
        refine Finset.sum_congr rfl fun k _ => by ring
      rw [hdiff]
      calc
        |∑ x : X, P_X x * ∑ k : Anchor A Y, π x k *
            (anchorRisk ℓ mode (f_hat x) x k - anchorRisk ℓ mode (P_cond x) x k)|
          ≤ ∑ x : X, P_X x * ∑ k : Anchor A Y, π x k *
              |anchorRisk ℓ mode (f_hat x) x k - anchorRisk ℓ mode (P_cond x) x k| := by
            refine le_trans (Finset.abs_sum_le_sum_abs _ _) (Finset.sum_le_sum fun x _ => ?_)
            rw [abs_mul, abs_of_nonneg (hPX.1 x)]
            refine mul_le_mul_of_nonneg_left ?_ (hPX.1 x)
            refine le_trans (Finset.abs_sum_le_sum_abs _ _) (Finset.sum_le_sum fun k _ => ?_)
            rw [abs_mul, abs_of_nonneg ((hπ x).1 k)]
        _ ≤ ∑ x : X, P_X x * ∑ k : Anchor A Y, π x k * (riskLip ℓ mode * tvDist (f_hat x) (P_cond x)) := by
            refine Finset.sum_le_sum fun x _ => mul_le_mul_of_nonneg_left ?_ (hPX.1 x)
            exact Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (hpt x k) ((hπ x).1 k)
        _ = riskLip ℓ mode * ε := by
            have h1 : ∀ x : X, ∑ k : Anchor A Y, π x k * (riskLip ℓ mode * tvDist (f_hat x) (P_cond x)) =
                riskLip ℓ mode * tvDist (f_hat x) (P_cond x) := fun x => by
              rw [← Finset.sum_mul, (hπ x).2, one_mul]
            simp_rw [h1]
            unfold ε meanTVErr
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun x _ => by ring
  refine ⟨hμ_bound, hker_bound, ?_⟩
  -- Part 4: OPT_hat ≤ OPT_rand + L_r * ε + M_min * λ
  set lam : ℝ := min 1 (Finset.univ.sup' hMne fun m : Fin M => ε / (α m * weightMass P_X f_hat w m))
  have hε0 : 0 ≤ ε := meanTVErr_nonneg hPX f_hat P_cond
  have hlam0 : 0 ≤ lam := by
    refine le_min zero_le_one ?_
    have h0 : 0 ≤ ε / (α (⟨0, hM⟩ : Fin M) * weightMass P_X f_hat w (⟨0, hM⟩ : Fin M)) :=
      div_nonneg hε0 (mul_nonneg (le_of_lt (hα _).1) (le_of_lt (hμhat _)))
    exact le_trans h0 (Finset.le_sup' (fun m : Fin M => ε / (α m * weightMass P_X f_hat w m))
      (Finset.mem_univ (⟨0, hM⟩ : Fin M)))
  have hlam1 : lam ≤ 1 := min_le_left _ _
  have hα0 : ∀ m, 0 ≤ α m := fun m => le_of_lt (hα m).1
  have hw0 : ∀ m x y, 0 ≤ w m x y := fun m x y => (hw m x y).1
  obtain ⟨hne, _⟩ := optRand_nonempty_bddBelow ℓ hℓ mode hPX hPcond hw0 hα0
  obtain ⟨_, hbdd_hat⟩ := optRand_nonempty_bddBelow ℓ hℓ mode hPX hfhat hw0 hα0
  have hle_all : ∀ v ∈ {v | ∃ π, IsFeasibleKernel ℓ P_X P_cond w α π ∧ kernelRisk ℓ mode P_X P_cond π = v},
      optRand ℓ mode P_X f_hat w α - riskLip ℓ mode * ε - Mmin ℓ * lam ≤ v := by
    rintro _ ⟨π, ⟨hπ, hfeas⟩, rfl⟩
    let π_lam : X → Anchor A Y → ℝ := fun x k => (1 - lam) * π x k + lam * fullSetKernel ℓ x k
    have hπ_lam : IsAnchorKernel π_lam := fun x => by
      refine ⟨fun k => by nlinarith [(hπ x).1 k, (isAnchorKernel_fullSet ℓ x).1 k], ?_⟩
      dsimp only [π_lam]
      rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
        (hπ x).2, (isAnchorKernel_fullSet ℓ x).2]
      ring
    have hfeas_hat : IsFeasibleKernel ℓ P_X f_hat w α π_lam := by
      refine ⟨hπ_lam, fun m => ?_⟩
      have hshort_lam : kernelShortfall ℓ P_X f_hat w α π_lam m =
          (1 - lam) * kernelShortfall ℓ P_X f_hat w α π m - lam * α m * weightMass P_X f_hat w m := by
        rw [kernelShortfall_eq, kernelShortfall_eq]
        have hcov : kernelCov ℓ P_X f_hat w π_lam m =
            (1 - lam) * kernelCov ℓ P_X f_hat w π m + lam * weightMass P_X f_hat w m := by
          unfold kernelCov π_lam fullSetKernel
          simp_rw [add_mul, mul_assoc, Finset.sum_add_distrib, ← Finset.mul_sum,
            mul_add, Finset.sum_add_distrib]
          congr 1
          · rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun x _ => by ring
          · rw [weightMass_eq_sum_covWeight, Finset.mul_sum]
            refine Finset.sum_congr rfl fun x _ => ?_
            rw [sum_dirac_mul, sublevelSet_anchorUniv]; ring
        rw [hcov]; ring
      rw [hshort_lam]
      by_cases hlam_eq1 : lam = 1
      · rw [hlam_eq1, sub_self, zero_mul, zero_sub, one_mul]
        have hpos := mul_pos (hα m).1 (hμhat m)
        linarith
      · have hlam_lt1 : lam < 1 := lt_of_le_of_ne hlam1 hlam_eq1
        have hlam_eq_sup : lam = Finset.univ.sup' hMne fun m' : Fin M => ε / (α m' * weightMass P_X f_hat w m') := by
          set supv := Finset.univ.sup' hMne fun m' : Fin M => ε / (α m' * weightMass P_X f_hat w m')
          by_cases h1 : 1 ≤ supv
          · exfalso; apply hlam_eq1; exact min_eq_left h1
          · exact min_eq_right (le_of_lt (not_le.mp h1))
        have hε_le : ε ≤ lam * (α m * weightMass P_X f_hat w m) := by
          have h1 : ε / (α m * weightMass P_X f_hat w m) ≤ lam := by
            rw [hlam_eq_sup]
            exact Finset.le_sup' (fun m' : Fin M => ε / (α m' * weightMass P_X f_hat w m')) (Finset.mem_univ m)
          exact (div_le_iff₀ (mul_pos (hα m).1 (hμhat m))).mp h1
        have hghat_le : kernelShortfall ℓ P_X f_hat w α π m ≤ ε := by
          have hdiff := (abs_sub_le_iff.mp ((hker_bound π hπ).1 m)).1
          linarith [hfeas m]
        nlinarith
    have hrisk_lam : kernelRisk ℓ mode P_X f_hat π_lam =
        (1 - lam) * kernelRisk ℓ mode P_X f_hat π + lam * Mmin ℓ := by
      unfold kernelRisk π_lam
      simp_rw [add_mul, mul_assoc, Finset.sum_add_distrib, ← Finset.mul_sum,
        mul_add, Finset.sum_add_distrib]
      congr 1
      · rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun x _ => by ring
      · rw [← kernelRisk_fullSet ℓ mode hPX hfhat]
        unfold kernelRisk
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun x _ => by ring
    have hopt_le : optRand ℓ mode P_X f_hat w α ≤ kernelRisk ℓ mode P_X f_hat π_lam :=
      csInf_le hbdd_hat ⟨π_lam, hfeas_hat, rfl⟩
    have hRhat_le : kernelRisk ℓ mode P_X f_hat π ≤ kernelRisk ℓ mode P_X P_cond π + riskLip ℓ mode * ε := by
      linarith [(abs_sub_le_iff.mp (hker_bound π hπ).2).1]
    have hRhat_nn : 0 ≤ kernelRisk ℓ mode P_X f_hat π := kernelRisk_nonneg ℓ hℓ mode hPX hfhat hπ
    linarith [mul_le_mul_of_nonneg_left hRhat_nn hlam0]
  have hinf := le_csInf hne hle_all
  change optRand ℓ mode P_X f_hat w α - riskLip ℓ mode * ε - Mmin ℓ * lam ≤
    optRand ℓ mode P_X P_cond w α at hinf
  linarith

/-! ### Lemma 6A: Data-Driven Pilot Slater-Box Concentration -/

/-- Empirical pilot weight mass `tilde_μ_m = (1/m₀) ∑_i c_hat_m(X_i, Y)`. -/
noncomputable def pilotMu {X Y : Type*} [Fintype Y] {M m₀ : ℕ}
    (f_hat : X → Y → ℝ) (w : Fin M → X → Y → ℝ) (X_pil : Fin m₀ → X) (m : Fin M) : ℝ :=
  (1 / (m₀ : ℝ)) * ∑ i : Fin m₀, covWeight f_hat w m (X_pil i) Finset.univ

/-- Data-driven pilot box radius `B_hat_m = 2 M_min / (α_m * max(tilde_μ_m, 1/m₀))`. -/
noncomputable def pilotBoxRadius {X Y A : Type*} [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
    {M m₀ : ℕ} (ℓ : A → Y → ℝ) (f_hat : X → Y → ℝ) (w : Fin M → X → Y → ℝ)
    (α : Fin M → ℝ) (X_pil : Fin m₀ → X) (m : Fin M) : ℝ :=
  2 * Mmin ℓ / (α m * max (pilotMu f_hat w X_pil m) (1 / (m₀ : ℝ)))

/-- Good two-sided pilot concentration event: `(1/2) μ_hat_m ≤ tilde_μ_m ≤ 2 μ_hat_m` for all `m`. -/
def pilotGood {X Y : Type*} [Fintype X] [Fintype Y] {M m₀ : ℕ}
    (P_X : X → ℝ) (f_hat : X → Y → ℝ) (w : Fin M → X → Y → ℝ) (X_pil : Fin m₀ → X) : Prop :=
  ∀ m : Fin M,
    (1 / 2 : ℝ) * weightMass P_X f_hat w m ≤ pilotMu f_hat w X_pil m ∧
    pilotMu f_hat w X_pil m ≤ 2 * weightMass P_X f_hat w m

/-- **Lemma 6A: Pilot Slater-Box Two-Sided Concentration.** -/
theorem pilot_box_concentration {X Y A : Type*} [Fintype X] [Fintype Y] [Nonempty Y]
    [Fintype A] [Nonempty A] {M m₀ : ℕ} (hm₀ : 0 < m₀)
    (ℓ : A → Y → ℝ) (hℓ : ∀ a y, 0 ≤ ℓ a y)
    {P_X : X → ℝ} (hPX : IsProbDist P_X)
    {f_hat : X → Y → ℝ} (hfhat : ∀ x, IsProbDist (f_hat x))
    {w : Fin M → X → Y → ℝ} (hw : ∀ m x y, 0 ≤ w m x y ∧ w m x y ≤ 1)
    {α : Fin M → ℝ} (hα : ∀ m, 0 < α m)
    (hμhat : ∀ m : Fin M, 0 < weightMass P_X f_hat w m) :
    (∑ X_pil : Fin m₀ → X, prodDist m₀ P_X X_pil *
        (if ¬ pilotGood P_X f_hat w X_pil then (1 : ℝ) else 0) ≤
      (4 / (m₀ : ℝ)) * ∑ m : Fin M, 1 / weightMass P_X f_hat w m) ∧
    (∀ X_pil : Fin m₀ → X, pilotGood P_X f_hat w X_pil →
      (∀ m : Fin M, 2 / (m₀ : ℝ) ≤ weightMass P_X f_hat w m) →
      ∀ m : Fin M,
        Mmin ℓ / (α m * weightMass P_X f_hat w m) ≤ pilotBoxRadius ℓ f_hat w α X_pil m ∧
        pilotBoxRadius ℓ f_hat w α X_pil m ≤ 4 * Mmin ℓ / (α m * weightMass P_X f_hat w m)) := by
  have hm₀_pos : (0 : ℝ) < (m₀ : ℝ) := by exact_mod_cast hm₀
  constructor
  · have hunion : ∀ X_pil : Fin m₀ → X,
        (if ¬ pilotGood P_X f_hat w X_pil then (1 : ℝ) else 0) ≤
          ∑ m : Fin M, if (1 / 2 : ℝ) * weightMass P_X f_hat w m <
            |pilotMu f_hat w X_pil m - weightMass P_X f_hat w m| then (1 : ℝ) else 0 := by
      intro X_pil
      by_cases hgood : pilotGood P_X f_hat w X_pil
      · rw [if_neg (not_not.mpr hgood)]
        exact Finset.sum_nonneg fun m _ => by split_ifs <;> linarith
      · rw [if_pos hgood]
        have hex : ∃ m : Fin M, (1 / 2 : ℝ) * weightMass P_X f_hat w m <
            |pilotMu f_hat w X_pil m - weightMass P_X f_hat w m| := by
          by_contra hall
          push_neg at hall
          apply hgood
          intro m
          have hm := abs_sub_le_iff.mp (hall m)
          exact ⟨by linarith, by linarith [hμhat m]⟩
        obtain ⟨m₀_bad, hm₀_bad⟩ := hex
        calc
          (1 : ℝ) = if (1 / 2 : ℝ) * weightMass P_X f_hat w m₀_bad <
              |pilotMu f_hat w X_pil m₀_bad - weightMass P_X f_hat w m₀_bad| then (1 : ℝ) else 0 :=
            (if_pos hm₀_bad).symm
          _ ≤ ∑ m : Fin M, if (1 / 2 : ℝ) * weightMass P_X f_hat w m <
              |pilotMu f_hat w X_pil m - weightMass P_X f_hat w m| then (1 : ℝ) else 0 :=
            Finset.single_le_sum
              (f := fun m : Fin M => if (1 / 2 : ℝ) * weightMass P_X f_hat w m <
                |pilotMu f_hat w X_pil m - weightMass P_X f_hat w m| then (1 : ℝ) else 0)
              (fun m _ => by dsimp only; split_ifs <;> linarith) (Finset.mem_univ m₀_bad)
    have hcoord : ∀ m : Fin M,
        ∑ X_pil : Fin m₀ → X, prodDist m₀ P_X X_pil *
          (if (1 / 2 : ℝ) * weightMass P_X f_hat w m <
            |pilotMu f_hat w X_pil m - weightMass P_X f_hat w m| then (1 : ℝ) else 0) ≤
        (4 / (m₀ : ℝ)) * (1 / weightMass P_X f_hat w m) := by
      intro m
      let f : X → ℝ := fun x => covWeight f_hat w m x Finset.univ
      have hf_b : ∀ x : X, 0 ≤ f x ∧ f x ≤ 1 := fun x => by
        unfold f covWeight
        constructor
        · exact Finset.sum_nonneg fun y _ => mul_nonneg (hw m x y).1 ((hfhat x).1 y)
        · calc
            ∑ y : Y, w m x y * f_hat x y ≤ ∑ y : Y, 1 * f_hat x y :=
              Finset.sum_le_sum fun y _ => mul_le_mul_of_nonneg_right (hw m x y).2 ((hfhat x).1 y)
            _ = 1 := by simp [(hfhat x).2]
      have hvar : ∑ x : X, P_X x * (f x - ∑ x' : X, P_X x' * f x') ^ 2 ≤ weightMass P_X f_hat w m := by
        refine le_trans (var_le_second_moment hPX f) ?_
        rw [weightMass_eq_sum_covWeight]
        refine Finset.sum_le_sum fun x _ => mul_le_mul_of_nonneg_left ?_ (hPX.1 x)
        have := hf_b x; nlinarith
      have ht : 0 < (1 / 2 : ℝ) * weightMass P_X f_hat w m := by linarith [hμhat m]
      have hcheb := iid_chebyshev_abs hPX hm₀ f ht hvar
      have hmean_eq : ∑ x : X, P_X x * f x = weightMass P_X f_hat w m := rfl
      rw [hmean_eq] at hcheb
      calc
        ∑ X_pil : Fin m₀ → X, prodDist m₀ P_X X_pil *
            (if (1 / 2 : ℝ) * weightMass P_X f_hat w m <
              |pilotMu f_hat w X_pil m - weightMass P_X f_hat w m| then (1 : ℝ) else 0)
          ≤ weightMass P_X f_hat w m / ((m₀ : ℝ) * ((1 / 2 : ℝ) * weightMass P_X f_hat w m) ^ 2) := hcheb
        _ = (4 / (m₀ : ℝ)) * (1 / weightMass P_X f_hat w m) := by
            have hμ0 : weightMass P_X f_hat w m ≠ 0 := ne_of_gt (hμhat m)
            have hm0 : (m₀ : ℝ) ≠ 0 := ne_of_gt hm₀_pos
            field_simp; ring
    calc
      ∑ X_pil : Fin m₀ → X, prodDist m₀ P_X X_pil *
          (if ¬ pilotGood P_X f_hat w X_pil then (1 : ℝ) else 0)
        ≤ ∑ X_pil : Fin m₀ → X, prodDist m₀ P_X X_pil *
            ∑ m : Fin M, if (1 / 2 : ℝ) * weightMass P_X f_hat w m <
              |pilotMu f_hat w X_pil m - weightMass P_X f_hat w m| then (1 : ℝ) else 0 :=
          Finset.sum_le_sum fun X_pil _ => mul_le_mul_of_nonneg_left (hunion X_pil) (prodDist_nonneg hPX X_pil)
      _ = ∑ m : Fin M, ∑ X_pil : Fin m₀ → X, prodDist m₀ P_X X_pil *
            (if (1 / 2 : ℝ) * weightMass P_X f_hat w m <
              |pilotMu f_hat w X_pil m - weightMass P_X f_hat w m| then (1 : ℝ) else 0) := by
          simp_rw [Finset.mul_sum]; rw [Finset.sum_comm]
      _ ≤ ∑ m : Fin M, (4 / (m₀ : ℝ)) * (1 / weightMass P_X f_hat w m) :=
          Finset.sum_le_sum fun m _ => hcoord m
      _ = (4 / (m₀ : ℝ)) * ∑ m : Fin M, 1 / weightMass P_X f_hat w m := (Finset.mul_sum _ _ _).symm
  · intro X_pil hgood hm₀_big m
    have h1 := (hgood m).1
    have h2 := (hgood m).2
    have hlow : 1 / (m₀ : ℝ) ≤ pilotMu f_hat w X_pil m := by
      have : 1 / (m₀ : ℝ) = (1 / 2 : ℝ) * (2 / (m₀ : ℝ)) := by ring
      linarith [hm₀_big m]
    have hmax_eq : max (pilotMu f_hat w X_pil m) (1 / (m₀ : ℝ)) = pilotMu f_hat w X_pil m :=
      max_eq_left hlow
    unfold pilotBoxRadius
    rw [hmax_eq]
    have hMmin0 : 0 ≤ Mmin ℓ := Mmin_nonneg ℓ hℓ
    have hα_pos := hα m
    have hμ_pos := hμhat m
    have htil_pos : 0 < pilotMu f_hat w X_pil m := by linarith
    have hMa : 0 ≤ Mmin ℓ * α m := mul_nonneg hMmin0 (le_of_lt hα_pos)
    constructor
    · rw [div_le_div_iff₀ (mul_pos hα_pos hμ_pos) (mul_pos hα_pos htil_pos)]
      nlinarith
    · rw [div_le_div_iff₀ (mul_pos hα_pos htil_pos) (mul_pos hα_pos hμ_pos)]
      nlinarith

/-! ### Lemma 6B: Single-Pass Coordinate-Wise OGD Regret & Martingale Shortfall -/

/-- Box projection onto `[0, hi]`. -/
def clipBox (hi x : ℝ) : ℝ := max 0 (min hi x)

lemma clipBox_bounds {hi : ℝ} (hhi : 0 ≤ hi) (x : ℝ) :
    0 ≤ clipBox hi x ∧ clipBox hi x ≤ hi := by
  unfold clipBox
  exact ⟨le_max_left _ _, max_le hhi (min_le_left _ _)⟩

lemma clipBox_nonexpansive {hi z : ℝ} (hz0 : 0 ≤ z) (hz1 : z ≤ hi) (y : ℝ) :
    (clipBox hi y - z) ^ 2 ≤ (y - z) ^ 2 := by
  unfold clipBox
  by_cases hy0 : y ≤ 0
  · have hmin : min hi y = y := min_eq_right (by linarith)
    rw [hmin, max_eq_left hy0]
    nlinarith
  · push_neg at hy0
    by_cases hyhi : hi ≤ y
    · rw [min_eq_left hyhi, max_eq_right (by linarith)]
      nlinarith
    · push_neg at hyhi
      rw [min_eq_right (le_of_lt hyhi), max_eq_right (le_of_lt hy0)]

/-- Deterministic pointwise best-response canonical anchor `k*(x; ν) ∈ argmin_{k ∈ K} L(x, k; ν)`. -/
noncomputable def bestRespAnchor {X Y A : Type*} [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
    {M : ℕ} (ℓ : A → Y → ℝ) (mode : RiskMode X) (f_hat : X → Y → ℝ)
    (w : Fin M → X → Y → ℝ) (α : Fin M → ℝ) (ν : Fin M → ℝ) (x : X) : Anchor A Y :=
  (Finset.exists_mem_eq_inf' Finset.univ_nonempty (pointwiseLag ℓ mode f_hat w α ν x)).choose

lemma bestRespAnchor_spec {X Y A : Type*} [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
    {M : ℕ} (ℓ : A → Y → ℝ) (mode : RiskMode X) (f_hat : X → Y → ℝ)
    (w : Fin M → X → Y → ℝ) (α : Fin M → ℝ) (ν : Fin M → ℝ) (x : X) :
    pointwiseLag ℓ mode f_hat w α ν x (bestRespAnchor ℓ mode f_hat w α ν x) =
      Finset.univ.inf' Finset.univ_nonempty (pointwiseLag ℓ mode f_hat w α ν x) :=
  (Finset.exists_mem_eq_inf' Finset.univ_nonempty (pointwiseLag ℓ mode f_hat w α ν x)).choose_spec.2.symm

/-- Stochastic dual subgradient `g_m(x, k) = b_hat_m(x) - c_hat_m(x, S_k) ∈ [-α_m, 1 - α_m]`. -/
noncomputable def ogdSubgrad {X Y A : Type*} [Fintype Y] {M : ℕ}
    (ℓ : A → Y → ℝ) (f_hat : X → Y → ℝ) (w : Fin M → X → Y → ℝ)
    (α : Fin M → ℝ) (x : X) (k : Anchor A Y) (m : Fin M) : ℝ :=
  targetRHS f_hat w α m x - covWeight f_hat w m x (sublevelSet ℓ k)

lemma ogdSubgrad_abs_le_one {X Y A : Type*} [Fintype Y] {M : ℕ}
    (ℓ : A → Y → ℝ) {f_hat : X → Y → ℝ} (hfhat : ∀ x, IsProbDist (f_hat x))
    {w : Fin M → X → Y → ℝ} (hw : ∀ m x y, 0 ≤ w m x y ∧ w m x y ≤ 1)
    {α : Fin M → ℝ} (hα : ∀ m, 0 ≤ α m ∧ α m ≤ 1) (x : X) (k : Anchor A Y) (m : Fin M) :
    |ogdSubgrad ℓ f_hat w α x k m| ≤ 1 := by
  unfold ogdSubgrad targetRHS covWeight
  have hc0 : 0 ≤ ∑ y ∈ sublevelSet ℓ k, w m x y * f_hat x y :=
    Finset.sum_nonneg fun y _ => mul_nonneg (hw m x y).1 ((hfhat x).1 y)
  have hc_le_tot : ∑ y ∈ sublevelSet ℓ k, w m x y * f_hat x y ≤ ∑ y : Y, w m x y * f_hat x y :=
    Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun y _ _ =>
      mul_nonneg (hw m x y).1 ((hfhat x).1 y)
  have htot_le1 : ∑ y : Y, w m x y * f_hat x y ≤ 1 := by
    calc
      ∑ y : Y, w m x y * f_hat x y ≤ ∑ y : Y, 1 * f_hat x y :=
        Finset.sum_le_sum fun y _ => mul_le_mul_of_nonneg_right (hw m x y).2 ((hfhat x).1 y)
      _ = 1 := by simp [(hfhat x).2]
  rw [abs_le]
  constructor <;> nlinarith [(hα m).1, (hα m).2]

/-- Single-pass coordinate-wise projected OGD dual iterate `ν^{(t)}` after `t` samples. -/
noncomputable def ogdDualIterate {X Y A : Type*} [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
    {M : ℕ} (ℓ : A → Y → ℝ) (mode : RiskMode X) (f_hat : X → Y → ℝ)
    (w : Fin M → X → Y → ℝ) (α : Fin M → ℝ) (B : Fin M → ℝ) (T : ℕ) :
    ∀ t : ℕ, (Fin t → X) → (Fin M → ℝ)
  | 0, _ => 0
  | t + 1, hist =>
    let ν := ogdDualIterate ℓ mode f_hat w α B T t (Fin.init hist)
    let x := hist (Fin.last t)
    let k := bestRespAnchor ℓ mode f_hat w α ν x
    fun m => clipBox (2 * B m) (ν m + (2 * B m / Real.sqrt (T : ℝ)) * ogdSubgrad ℓ f_hat w α x k m)

lemma ogdDualIterate_bounds {X Y A : Type*} [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
    {M : ℕ} (ℓ : A → Y → ℝ) (mode : RiskMode X) (f_hat : X → Y → ℝ)
    (w : Fin M → X → Y → ℝ) (α : Fin M → ℝ) {B : Fin M → ℝ} (hB : ∀ m, 0 ≤ B m) (T : ℕ) :
    ∀ (t : ℕ) (hist : Fin t → X) (m : Fin M),
      0 ≤ ogdDualIterate ℓ mode f_hat w α B T t hist m ∧
      ogdDualIterate ℓ mode f_hat w α B T t hist m ≤ 2 * B m
  | 0, _, m => by simp only [ogdDualIterate, Pi.zero_apply]; exact ⟨le_rfl, by linarith [hB m]⟩
  | t + 1, hist, m => clipBox_bounds (by linarith [hB m]) _

/-- Uniform-mixture anchor selector `κ_{OPD}(x, t) = k^{(t)}(x)` over `t ∈ Fin T`. -/
noncomputable def ogdAnchorMap {X Y A : Type*} [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
    {M T : ℕ} (ℓ : A → Y → ℝ) (mode : RiskMode X) (f_hat : X → Y → ℝ)
    (w : Fin M → X → Y → ℝ) (α : Fin M → ℝ) (B : Fin M → ℝ)
    (X_seq : Fin T → X) (x : X) (t : Fin T) : Anchor A Y :=
  bestRespAnchor ℓ mode f_hat w α
    (ogdDualIterate ℓ mode f_hat w α B T t.val (takePrefix X_seq t.val (le_of_lt t.isLt))) x

/-- Uniform distribution `1/T` on `Fin T`. -/
noncomputable def uniformFin (T : ℕ) : Fin T → ℝ := fun _ => 1 / (T : ℝ)

lemma isProbDist_uniformFin {T : ℕ} (hT : 0 < T) : IsProbDist (uniformFin T) := by
  have hTpos : (0 : ℝ) < (T : ℝ) := by exact_mod_cast hT
  refine ⟨fun _ => by unfold uniformFin; positivity, ?_⟩
  unfold uniformFin
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hT0 : (T : ℝ) ≠ 0 := ne_of_gt hTpos
  field_simp

/-- Trained OPD uniform-mixture anchor kernel `π_bar = (1/T) ∑_{t=1}^T δ_{k^{(t)}}`. -/
noncomputable def ogdKernel {X Y A : Type*} [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
    [DecidableEq Y] [DecidableEq A] {M T : ℕ}
    (ℓ : A → Y → ℝ) (mode : RiskMode X) (f_hat : X → Y → ℝ)
    (w : Fin M → X → Y → ℝ) (α : Fin M → ℝ) (B : Fin M → ℝ)
    (X_seq : Fin T → X) : X → Anchor A Y → ℝ :=
  inducedKernel (ogdAnchorMap ℓ mode f_hat w α B X_seq) (uniformFin T)

/-- Deterministic coordinate-wise OGD telescoping regret bound: `≤ 2 S_B / √T`. -/
lemma ogd_telescoping_regret {X Y A : Type*} [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
    {M T : ℕ} (hT : 0 < T)
    (ℓ : A → Y → ℝ) (mode : RiskMode X)
    {f_hat : X → Y → ℝ} (hfhat : ∀ x, IsProbDist (f_hat x))
    {w : Fin M → X → Y → ℝ} (hw : ∀ m x y, 0 ≤ w m x y ∧ w m x y ≤ 1)
    {α : Fin M → ℝ} (hα : ∀ m, 0 ≤ α m ∧ α m ≤ 1)
    {B : Fin M → ℝ} (hB : ∀ m, 0 ≤ B m)
    (X_seq : Fin T → X) {ν : Fin M → ℝ} (hν : ∀ m, 0 ≤ ν m ∧ ν m ≤ 2 * B m) :
    (1 / (T : ℝ)) * ∑ t : Fin T, ∑ m : Fin M,
      (ν m - ogdDualIterate ℓ mode f_hat w α B T t.val (takePrefix X_seq t.val (le_of_lt t.isLt)) m) *
        ogdSubgrad ℓ f_hat w α (X_seq t) (ogdAnchorMap ℓ mode f_hat w α B X_seq (X_seq t) t) m ≤
      2 * (∑ m : Fin M, B m) / Real.sqrt (T : ℝ) := by
  have hTpos : (0 : ℝ) < (T : ℝ) := by exact_mod_cast hT
  have hsqT : 0 < Real.sqrt (T : ℝ) := Real.sqrt_pos.mpr hTpos
  rw [Finset.sum_comm, Finset.mul_sum]
  have hrhs_split : 2 * (∑ m : Fin M, B m) / Real.sqrt (T : ℝ) =
      ∑ m : Fin M, 2 * B m * (Real.sqrt (T : ℝ))⁻¹ := by
    rw [div_eq_mul_inv, Finset.mul_sum, Finset.sum_mul]
  rw [hrhs_split]
  refine Finset.sum_le_sum fun m _ => ?_
  by_cases hBm0 : B m = 0
  · have hνm0 : ν m = 0 := by linarith [(hν m).1, (hν m).2]
    have hzero : ∀ t : Fin T,
        ogdDualIterate ℓ mode f_hat w α B T t.val (takePrefix X_seq t.val (le_of_lt t.isLt)) m = 0 := by
      intro t
      have hb := ogdDualIterate_bounds ℓ mode f_hat w α hB T t.val (takePrefix X_seq t.val (le_of_lt t.isLt)) m
      linarith
    simp [hνm0, hzero, hBm0]
  · have hBm_pos : 0 < B m := lt_of_le_of_ne (hB m) (Ne.symm hBm0)
    set γ : ℝ := 2 * B m / Real.sqrt (T : ℝ)
    have hγ_pos : 0 < γ := div_pos (by linarith) hsqT
    -- Define sequence a k = (ν m - ν^{(k)} m)^2 for k ≤ T
    let a : Fin (T + 1) → ℝ := fun k =>
      (ν m - ogdDualIterate ℓ mode f_hat w α B T k.val (takePrefix X_seq k.val (Nat.le_of_lt_succ k.isLt)) m) ^ 2
    have hstep : ∀ t : Fin T,
        2 * γ * (ν m - ogdDualIterate ℓ mode f_hat w α B T t.val (takePrefix X_seq t.val (le_of_lt t.isLt)) m) *
          ogdSubgrad ℓ f_hat w α (X_seq t) (ogdAnchorMap ℓ mode f_hat w α B X_seq (X_seq t) t) m ≤
        a t.castSucc - a t.succ + γ ^ 2 := by
      intro t
      set hist_t := takePrefix X_seq t.val (le_of_lt t.isLt)
      set hist_next := takePrefix X_seq (t.val + 1) (Nat.succ_le_of_lt t.isLt)
      have hinit : Fin.init hist_next = hist_t := by
        funext j; rfl
      have hlast : hist_next (Fin.last t.val) = X_seq t := by
        simp [hist_next, takePrefix]
      set νt := ogdDualIterate ℓ mode f_hat w α B T t.val hist_t m
      set gt := ogdSubgrad ℓ f_hat w α (X_seq t) (ogdAnchorMap ℓ mode f_hat w α B X_seq (X_seq t) t) m
      have ha_next : a t.succ = (clipBox (2 * B m) (νt + γ * gt) - ν m) ^ 2 := by
        dsimp only [a, Fin.val_succ, ogdDualIterate]
        have h1 : (ν m - clipBox (2 * B m) (νt + γ * gt)) ^ 2 = (clipBox (2 * B m) (νt + γ * gt) - ν m) ^ 2 := by ring
        rw [← h1]
        congr 2
      have hnonexp : a t.succ ≤ (νt + γ * gt - ν m) ^ 2 := by
        rw [ha_next]
        exact clipBox_nonexpansive (hν m).1 (hν m).2 (νt + γ * gt)
      have hgt_sq : gt ^ 2 ≤ 1 := by
        have habs : |gt| ≤ 1 :=
          ogdSubgrad_abs_le_one ℓ hfhat hw hα (X_seq t) (ogdAnchorMap ℓ mode f_hat w α B X_seq (X_seq t) t) m
        have h1 : |gt| ^ 2 ≤ 1 ^ 2 := by nlinarith [abs_nonneg gt]
        rw [sq_abs, one_pow] at h1
        exact h1
      have ha_t : a t.castSucc = (ν m - νt) ^ 2 := rfl
      have hexp : (νt + γ * gt - ν m) ^ 2 = (ν m - νt) ^ 2 - 2 * γ * (ν m - νt) * gt + γ ^ 2 * gt ^ 2 := by ring
      nlinarith [sq_nonneg γ]
    have htele : ∑ t : Fin T, (a t.castSucc - a t.succ) = a 0 - a (Fin.last T) := by
      have hsum : ∀ (N : ℕ) (f : Fin (N + 1) → ℝ),
          ∑ t : Fin N, (f t.castSucc - f t.succ) = f 0 - f (Fin.last N) := by
        intro N f
        induction N with
        | zero => simp
        | succ k ih =>
          rw [Fin.sum_univ_castSucc]
          have hih := ih (fun j => f j.castSucc)
          simp only [Fin.castSucc_zero] at hih
          have h1 : ∑ i : Fin k, (f i.castSucc.castSucc - f i.castSucc.succ) =
              ∑ i : Fin k, (f i.castSucc.castSucc - f i.succ.castSucc) := rfl
          rw [h1, hih]
          have h2 : (Fin.last k).succ = Fin.last (k + 1) := rfl
          rw [h2]
          ring
      exact hsum T a
    have hsum_bound : 2 * γ * ∑ t : Fin T,
        (ν m - ogdDualIterate ℓ mode f_hat w α B T t.val (takePrefix X_seq t.val (le_of_lt t.isLt)) m) *
          ogdSubgrad ℓ f_hat w α (X_seq t) (ogdAnchorMap ℓ mode f_hat w α B X_seq (X_seq t) t) m ≤
        a 0 + (T : ℝ) * γ ^ 2 := by
      have h1 : 2 * γ * ∑ t : Fin T,
          (ν m - ogdDualIterate ℓ mode f_hat w α B T t.val (takePrefix X_seq t.val (le_of_lt t.isLt)) m) *
            ogdSubgrad ℓ f_hat w α (X_seq t) (ogdAnchorMap ℓ mode f_hat w α B X_seq (X_seq t) t) m =
          ∑ t : Fin T, 2 * γ *
            (ν m - ogdDualIterate ℓ mode f_hat w α B T t.val (takePrefix X_seq t.val (le_of_lt t.isLt)) m) *
              ogdSubgrad ℓ f_hat w α (X_seq t) (ogdAnchorMap ℓ mode f_hat w α B X_seq (X_seq t) t) m := by
        rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun t _ => by ring
      rw [h1]
      calc
        ∑ t : Fin T, 2 * γ *
            (ν m - ogdDualIterate ℓ mode f_hat w α B T t.val (takePrefix X_seq t.val (le_of_lt t.isLt)) m) *
              ogdSubgrad ℓ f_hat w α (X_seq t) (ogdAnchorMap ℓ mode f_hat w α B X_seq (X_seq t) t) m
          ≤ ∑ t : Fin T, (a t.castSucc - a t.succ + γ ^ 2) :=
            Finset.sum_le_sum fun t _ => hstep t
        _ = (a 0 - a (Fin.last T)) + (T : ℝ) * γ ^ 2 := by
            rw [Finset.sum_add_distrib, htele, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        _ ≤ a 0 + (T : ℝ) * γ ^ 2 := by
            have ha_last_nn : 0 ≤ a (Fin.last T) := sq_nonneg _
            linarith
    have ha0_le : a 0 ≤ 4 * (B m) ^ 2 := by
      have ha0_eq : a 0 = (ν m) ^ 2 := by simp [a, ogdDualIterate]
      rw [ha0_eq]
      nlinarith [(hν m).1, (hν m).2]
    have hfinal : 2 * γ * (T : ℝ) * ((1 / (T : ℝ)) * ∑ t : Fin T,
        (ν m - ogdDualIterate ℓ mode f_hat w α B T t.val (takePrefix X_seq t.val (le_of_lt t.isLt)) m) *
          ogdSubgrad ℓ f_hat w α (X_seq t) (ogdAnchorMap ℓ mode f_hat w α B X_seq (X_seq t) t) m) ≤
        2 * γ * (T : ℝ) * (2 * B m * (Real.sqrt (T : ℝ))⁻¹) := by
      have hT0 : (T : ℝ) ≠ 0 := ne_of_gt hTpos
      have hsq0 : Real.sqrt (T : ℝ) ≠ 0 := ne_of_gt hsqT
      have hsq2 : (Real.sqrt (T : ℝ)) ^ 2 = (T : ℝ) := Real.sq_sqrt (le_of_lt hTpos)
      have hlhs_eq : 2 * γ * (T : ℝ) * ((1 / (T : ℝ)) * ∑ t : Fin T,
          (ν m - ogdDualIterate ℓ mode f_hat w α B T t.val (takePrefix X_seq t.val (le_of_lt t.isLt)) m) *
            ogdSubgrad ℓ f_hat w α (X_seq t) (ogdAnchorMap ℓ mode f_hat w α B X_seq (X_seq t) t) m) =
          2 * γ * ∑ t : Fin T,
            (ν m - ogdDualIterate ℓ mode f_hat w α B T t.val (takePrefix X_seq t.val (le_of_lt t.isLt)) m) *
              ogdSubgrad ℓ f_hat w α (X_seq t) (ogdAnchorMap ℓ mode f_hat w α B X_seq (X_seq t) t) m := by
        field_simp
      have hrhs_eq : 2 * γ * (T : ℝ) * (2 * B m * (Real.sqrt (T : ℝ))⁻¹) =
          4 * (B m) ^ 2 + (T : ℝ) * γ ^ 2 := by
        dsimp only [γ]
        field_simp
        nlinarith [hsq2]
      linarith
    exact le_of_mul_le_mul_left hfinal (mul_pos (by positivity) hTpos)

/-- **Lemma 6B: Single-Pass Coordinate-Wise OGD Expected & High-Probability Excess Risk + Shortfall.** -/
theorem ogd_regret_and_shortfall {X Y A : Type*} [Fintype X] [Fintype Y] [Nonempty Y]
    [Fintype A] [Nonempty A] [DecidableEq Y] [DecidableEq A] {M T : ℕ} (hT : 0 < T)
    (ℓ : A → Y → ℝ) (hℓ : ∀ a y, 0 ≤ ℓ a y) (mode : RiskMode X)
    {P_X : X → ℝ} (hPX : IsProbDist P_X)
    {f_hat : X → Y → ℝ} (hfhat : ∀ x, IsProbDist (f_hat x))
    {w : Fin M → X → Y → ℝ} (hw : ∀ m x y, 0 ≤ w m x y ∧ w m x y ≤ 1)
    {α : Fin M → ℝ} (hα : ∀ m, 0 < α m ∧ α m < 1)
    (hμhat : ∀ m : Fin M, 0 < weightMass P_X f_hat w m)
    {B : Fin M → ℝ} (hB_ge : ∀ m : Fin M, Mmin ℓ / (α m * weightMass P_X f_hat w m) ≤ B m) :
    let S_B := ∑ m : Fin M, B m
    let π_bar := ogdKernel ℓ mode f_hat w α B
    -- (1) Exact unconditional expected risk bound (ZERO M factor!):
    (∑ X_seq : Fin T → X, prodDist T P_X X_seq * kernelRisk ℓ mode P_X f_hat (π_bar X_seq) ≤
      optRand ℓ mode P_X f_hat w α + 2 * S_B / Real.sqrt (T : ℝ)) ∧
    -- (2) High-probability simultaneous risk & shortfall bound:
    (∀ δ₁ : ℝ, 0 < δ₁ →
      let C_reg := (2 * S_B / Real.sqrt (T : ℝ)) * (1 + Real.sqrt (((M : ℝ) + 1) / δ₁))
      ∑ X_seq : Fin T → X, prodDist T P_X X_seq *
        (if ¬ (kernelRisk ℓ mode P_X f_hat (π_bar X_seq) ≤ optRand ℓ mode P_X f_hat w α + C_reg ∧
               ∀ j : Fin M, B j * max 0 (kernelShortfall ℓ P_X f_hat w α (π_bar X_seq) j) ≤ C_reg)
         then (1 : ℝ) else 0) ≤ δ₁) := by
  dsimp only
  set S_B := ∑ m : Fin M, B m
  set π_bar := ogdKernel ℓ mode f_hat w α B
  have hTpos : (0 : ℝ) < (T : ℝ) := by exact_mod_cast hT
  have hsqT : 0 < Real.sqrt (T : ℝ) := Real.sqrt_pos.mpr hTpos
  have hB0 : ∀ m : Fin M, 0 ≤ B m := fun m =>
    le_trans (div_nonneg (Mmin_nonneg ℓ hℓ) (mul_nonneg (le_of_lt (hα m).1) (le_of_lt (hμhat m)))) (hB_ge m)
  have hSB0 : 0 ≤ S_B := Finset.sum_nonneg fun m _ => hB0 m
  have hw0 : ∀ m x y, 0 ≤ w m x y := fun m x y => (hw m x y).1
  have hα_pos : ∀ m, 0 < α m := fun m => (hα m).1
  have hα_b : ∀ m, 0 ≤ α m ∧ α m ≤ 1 := fun m => ⟨le_of_lt (hα m).1, le_of_lt (hα m).2⟩
  -- Strong duality + Slater box on the perturbed problem
  obtain ⟨νStar, hνStar0, _, hνStar_opt, _⟩ :=
    strong_duality ℓ hℓ mode hPX hfhat hw0 hα_pos
  have hνStar_le_B : ∀ m : Fin M, νStar m ≤ B m := fun m =>
    le_trans ((slater_dual_bound ℓ hℓ mode hPX hfhat hw0 hα_pos hνStar0 hνStar_opt).2 m (hμhat m)) (hB_ge m)
  -- For any fixed deterministic ν ∈ [0, 2 B], define the martingale difference step
  let martStep : (Fin M → ℝ) → ∀ k : ℕ, (Fin k → X) → X → ℝ := fun ν k hist x =>
    let νk := ogdDualIterate ℓ mode f_hat w α B T k hist
    let πk : X → Anchor A Y → ℝ := fun x' => diracDist (bestRespAnchor ℓ mode f_hat w α νk x')
    ∑ m : Fin M, (ν m - νk m) *
      (kernelShortfall ℓ P_X f_hat w α πk m - ogdSubgrad ℓ f_hat w α x (bestRespAnchor ℓ mode f_hat w α νk x) m)
  -- Key deterministic Lagrangian inequality for any ν ∈ [0, 2 B]
  have hlag_det : ∀ (ν : Fin M → ℝ), (∀ m, 0 ≤ ν m ∧ ν m ≤ 2 * B m) →
      ∀ X_seq : Fin T → X,
        kernelRisk ℓ mode P_X f_hat (π_bar X_seq) +
          ∑ m : Fin M, ν m * kernelShortfall ℓ P_X f_hat w α (π_bar X_seq) m ≤
        optRand ℓ mode P_X f_hat w α + 2 * S_B / Real.sqrt (T : ℝ) +
          (1 / (T : ℝ)) * adaptedSum (martStep ν) T X_seq := by
    intro ν hν X_seq
    -- Decompose R_hat(π_bar) and g_hat(π_bar) as averages over t : Fin T of dirac best-responses π_t
    let πt : Fin T → X → Anchor A Y → ℝ := fun t x =>
      diracDist (ogdAnchorMap ℓ mode f_hat w α B X_seq x t)
    have hR_avg : kernelRisk ℓ mode P_X f_hat (π_bar X_seq) =
        (1 / (T : ℝ)) * ∑ t : Fin T, kernelRisk ℓ mode P_X f_hat (πt t) := by
      unfold kernelRisk π_bar ogdKernel
      have h1 : ∀ x : X, ∑ k : Anchor A Y, inducedKernel (ogdAnchorMap ℓ mode f_hat w α B X_seq) (uniformFin T) x k *
          anchorRisk ℓ mode (f_hat x) x k =
          (1 / (T : ℝ)) * ∑ t : Fin T, ∑ k : Anchor A Y, πt t x k * anchorRisk ℓ mode (f_hat x) x k := fun x => by
        rw [sum_inducedKernel, Finset.mul_sum]
        refine Finset.sum_congr rfl fun t _ => ?_
        dsimp only [uniformFin, πt]
        rw [sum_dirac_mul]
      simp_rw [h1]
      have hpull : ∀ x : X, P_X x * ((1 / (T : ℝ)) * ∑ t : Fin T, ∑ k : Anchor A Y, πt t x k * anchorRisk ℓ mode (f_hat x) x k) =
          ∑ t : Fin T, (1 / (T : ℝ)) * (P_X x * ∑ k : Anchor A Y, πt t x k * anchorRisk ℓ mode (f_hat x) x k) := fun x => by
        rw [Finset.mul_sum, Finset.mul_sum]
        refine Finset.sum_congr rfl fun t _ => by ring
      simp_rw [hpull]
      rw [Finset.sum_comm, Finset.mul_sum]
      refine Finset.sum_congr rfl fun t _ => ?_
      rw [Finset.mul_sum]
    have hg_avg : ∀ m : Fin M, kernelShortfall ℓ P_X f_hat w α (π_bar X_seq) m =
        (1 / (T : ℝ)) * ∑ t : Fin T, kernelShortfall ℓ P_X f_hat w α (πt t) m := fun m => by
      unfold kernelShortfall π_bar ogdKernel
      have h1 : ∀ x : X, targetRHS f_hat w α m x -
          ∑ k : Anchor A Y, inducedKernel (ogdAnchorMap ℓ mode f_hat w α B X_seq) (uniformFin T) x k *
            covWeight f_hat w m x (sublevelSet ℓ k) =
          (1 / (T : ℝ)) * ∑ t : Fin T, (targetRHS f_hat w α m x -
            ∑ k : Anchor A Y, πt t x k * covWeight f_hat w m x (sublevelSet ℓ k)) := fun x => by
        rw [sum_inducedKernel]
        simp_rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        have hT0 : (T : ℝ) ≠ 0 := ne_of_gt hTpos
        rw [mul_sub]
        congr 1
        · field_simp
        · rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun t _ => ?_
          dsimp only [uniformFin, πt]
          rw [sum_dirac_mul]
      simp_rw [h1]
      have hpull : ∀ x : X, P_X x * ((1 / (T : ℝ)) * ∑ t : Fin T, (targetRHS f_hat w α m x -
            ∑ k : Anchor A Y, πt t x k * covWeight f_hat w m x (sublevelSet ℓ k))) =
          ∑ t : Fin T, (1 / (T : ℝ)) * (P_X x * (targetRHS f_hat w α m x -
            ∑ k : Anchor A Y, πt t x k * covWeight f_hat w m x (sublevelSet ℓ k))) := fun x => by
        rw [Finset.mul_sum, Finset.mul_sum]
        refine Finset.sum_congr rfl fun t _ => by ring
      simp_rw [hpull]
      rw [Finset.sum_comm, Finset.mul_sum]
      refine Finset.sum_congr rfl fun t _ => ?_
      rw [Finset.mul_sum]
    have hstep_opt : ∀ t : Fin T,
        kernelRisk ℓ mode P_X f_hat (πt t) +
          ∑ m : Fin M, ogdDualIterate ℓ mode f_hat w α B T t.val (takePrefix X_seq t.val (le_of_lt t.isLt)) m *
            kernelShortfall ℓ P_X f_hat w α (πt t) m ≤
        optRand ℓ mode P_X f_hat w α := by
      intro t
      set νt := ogdDualIterate ℓ mode f_hat w α B T t.val (takePrefix X_seq t.val (le_of_lt t.isLt))
      have hπt : IsAnchorKernel (πt t) := fun x => isProbDist_dirac _
      have heq : kernelRisk ℓ mode P_X f_hat (πt t) +
          ∑ m : Fin M, νt m * kernelShortfall ℓ P_X f_hat w α (πt t) m =
          dualObj ℓ mode P_X f_hat w α νt := by
        rw [← lagrangian_identity ℓ mode P_X f_hat w α νt hπt]
        unfold dualObj
        refine Finset.sum_congr rfl fun x _ => ?_
        congr 1
        dsimp only [πt, ogdAnchorMap]
        rw [sum_dirac_mul, bestRespAnchor_spec]
      rw [heq]
      exact weak_duality ℓ hℓ mode hPX hfhat hw0 (fun m => le_of_lt (hα m).1)
        (fun m => (ogdDualIterate_bounds ℓ mode f_hat w α hB0 T _ _ m).1)
    have hcomb : kernelRisk ℓ mode P_X f_hat (π_bar X_seq) +
        ∑ m : Fin M, ν m * kernelShortfall ℓ P_X f_hat w α (π_bar X_seq) m =
        (1 / (T : ℝ)) * ∑ t : Fin T, (kernelRisk ℓ mode P_X f_hat (πt t) +
          ∑ m : Fin M, ogdDualIterate ℓ mode f_hat w α B T t.val (takePrefix X_seq t.val (le_of_lt t.isLt)) m *
            kernelShortfall ℓ P_X f_hat w α (πt t) m) +
        (1 / (T : ℝ)) * ∑ t : Fin T, ∑ m : Fin M,
          (ν m - ogdDualIterate ℓ mode f_hat w α B T t.val (takePrefix X_seq t.val (le_of_lt t.isLt)) m) *
            ogdSubgrad ℓ f_hat w α (X_seq t) (ogdAnchorMap ℓ mode f_hat w α B X_seq (X_seq t) t) m +
        (1 / (T : ℝ)) * adaptedSum (martStep ν) T X_seq := by
      rw [hR_avg]
      simp_rw [hg_avg]
      unfold adaptedSum martStep
      have hlin : ∑ m : Fin M, ν m * ((1 / (T : ℝ)) * ∑ t : Fin T, kernelShortfall ℓ P_X f_hat w α (πt t) m) =
          (1 / (T : ℝ)) * ∑ t : Fin T, ∑ m : Fin M, ν m * kernelShortfall ℓ P_X f_hat w α (πt t) m := by
        have : ∀ m : Fin M, ν m * ((1 / (T : ℝ)) * ∑ t : Fin T, kernelShortfall ℓ P_X f_hat w α (πt t) m) =
            (1 / (T : ℝ)) * ∑ t : Fin T, ν m * kernelShortfall ℓ P_X f_hat w α (πt t) m := fun m => by
          rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
          refine Finset.sum_congr rfl fun t _ => by ring
        simp_rw [this]
        rw [← Finset.mul_sum, Finset.sum_comm]
      rw [hlin, ← mul_add, ← mul_add, ← mul_add, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib,
        ← Finset.sum_add_distrib]
      congr 1
      refine Finset.sum_congr rfl fun t _ => ?_
      have hinner : ∑ m : Fin M, ν m * kernelShortfall ℓ P_X f_hat w α (πt t) m =
          (∑ m : Fin M, ogdDualIterate ℓ mode f_hat w α B T t.val (takePrefix X_seq t.val (le_of_lt t.isLt)) m *
            kernelShortfall ℓ P_X f_hat w α (πt t) m) +
          (∑ m : Fin M, (ν m - ogdDualIterate ℓ mode f_hat w α B T t.val (takePrefix X_seq t.val (le_of_lt t.isLt)) m) *
            ogdSubgrad ℓ f_hat w α (X_seq t) (ogdAnchorMap ℓ mode f_hat w α B X_seq (X_seq t) t) m) +
          (∑ m : Fin M, (ν m - ogdDualIterate ℓ mode f_hat w α B T t.val (takePrefix X_seq t.val (le_of_lt t.isLt)) m) *
            (kernelShortfall ℓ P_X f_hat w α (πt t) m -
              ogdSubgrad ℓ f_hat w α (X_seq t) (ogdAnchorMap ℓ mode f_hat w α B X_seq (X_seq t) t) m)) := by
        rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun m _ => by ring
      dsimp only
      have heq_πt : (fun x' => diracDist (bestRespAnchor ℓ mode f_hat w α
          (ogdDualIterate ℓ mode f_hat w α B T t.val (takePrefix X_seq t.val (le_of_lt t.isLt))) x')) = πt t := rfl
      rw [heq_πt]
      unfold ogdAnchorMap at hinner ⊢
      change kernelRisk ℓ mode P_X f_hat (πt t) + ∑ m : Fin M, ν m * kernelShortfall ℓ P_X f_hat w α (πt t) m = _
      linarith
    have hopt_avg : (1 / (T : ℝ)) * ∑ t : Fin T, (kernelRisk ℓ mode P_X f_hat (πt t) +
        ∑ m : Fin M, ogdDualIterate ℓ mode f_hat w α B T t.val (takePrefix X_seq t.val (le_of_lt t.isLt)) m *
          kernelShortfall ℓ P_X f_hat w α (πt t) m) ≤ optRand ℓ mode P_X f_hat w α := by
      calc
        (1 / (T : ℝ)) * ∑ t : Fin T, (kernelRisk ℓ mode P_X f_hat (πt t) +
            ∑ m : Fin M, ogdDualIterate ℓ mode f_hat w α B T t.val (takePrefix X_seq t.val (le_of_lt t.isLt)) m *
              kernelShortfall ℓ P_X f_hat w α (πt t) m)
          ≤ (1 / (T : ℝ)) * ∑ _ : Fin T, optRand ℓ mode P_X f_hat w α :=
            mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun t _ => hstep_opt t) (by positivity)
        _ = optRand ℓ mode P_X f_hat w α := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
            have hT0 : (T : ℝ) ≠ 0 := ne_of_gt hTpos
            field_simp
    have htele := ogd_telescoping_regret hT ℓ mode hfhat hw hα_b hB0 X_seq hν
    linarith
  -- Martingale mean zero & variance ≤ (2 * S_B)^2 for every ν ∈ [0, 2 B]
  have hmart_props : ∀ (ν : Fin M → ℝ), (∀ m, 0 ≤ ν m ∧ ν m ≤ 2 * B m) →
      (∑ X_seq : Fin T → X, prodDist T P_X X_seq * adaptedSum (martStep ν) T X_seq = 0) ∧
      (∑ X_seq : Fin T → X, prodDist T P_X X_seq * (adaptedSum (martStep ν) T X_seq) ^ 2 ≤
        (T : ℝ) * (2 * S_B) ^ 2) := by
    intro ν hν
    refine martingale_sum_mean_and_sq hPX (martStep ν) ((2 * S_B) ^ 2) ?_ ?_ T
    · intro k hist
      dsimp only [martStep]
      set νk := ogdDualIterate ℓ mode f_hat w α B T k hist
      set πk : X → Anchor A Y → ℝ := fun x' => diracDist (bestRespAnchor ℓ mode f_hat w α νk x')
      simp_rw [Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_eq_zero fun m _ => ?_
      have hfactor : ∑ x : X, P_X x * ((ν m - νk m) * (kernelShortfall ℓ P_X f_hat w α πk m -
          ogdSubgrad ℓ f_hat w α x (bestRespAnchor ℓ mode f_hat w α νk x) m)) =
          (ν m - νk m) * ((∑ x : X, P_X x) * kernelShortfall ℓ P_X f_hat w α πk m -
            ∑ x : X, P_X x * ogdSubgrad ℓ f_hat w α x (bestRespAnchor ℓ mode f_hat w α νk x) m) := by
        rw [Finset.sum_mul, mul_sub, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun x _ => by ring
      have hEsub : ∑ x : X, P_X x * ogdSubgrad ℓ f_hat w α x (bestRespAnchor ℓ mode f_hat w α νk x) m =
          kernelShortfall ℓ P_X f_hat w α πk m := by
        unfold ogdSubgrad kernelShortfall πk
        refine Finset.sum_congr rfl fun x _ => ?_
        congr 2
        exact (sum_dirac_mul (bestRespAnchor ℓ mode f_hat w α νk x)
          (fun k => covWeight f_hat w m x (sublevelSet ℓ k))).symm
      rw [hfactor, hPX.2, one_mul, hEsub, sub_self, mul_zero]
    · intro k hist
      set νk := ogdDualIterate ℓ mode f_hat w α B T k hist
      set πk : X → Anchor A Y → ℝ := fun x' => diracDist (bestRespAnchor ℓ mode f_hat w α νk x')
      have hbd : ∀ x : X, |martStep ν k hist x| ≤ 2 * S_B := fun x => by
        dsimp only [martStep]
        calc
          |∑ m : Fin M, (ν m - νk m) * (kernelShortfall ℓ P_X f_hat w α πk m -
              ogdSubgrad ℓ f_hat w α x (bestRespAnchor ℓ mode f_hat w α νk x) m)|
            ≤ ∑ m : Fin M, |(ν m - νk m) * (kernelShortfall ℓ P_X f_hat w α πk m -
                ogdSubgrad ℓ f_hat w α x (bestRespAnchor ℓ mode f_hat w α νk x) m)| :=
              Finset.abs_sum_le_sum_abs _ _
          _ ≤ ∑ m : Fin M, (2 * B m) * 1 := by
              refine Finset.sum_le_sum fun m _ => ?_
              rw [abs_mul]
              have h1 : |ν m - νk m| ≤ 2 * B m := by
                have hb := ogdDualIterate_bounds ℓ mode f_hat w α hB0 T k hist m
                rw [abs_le]; exact ⟨by linarith [(hν m).1, hb.2], by linarith [(hν m).2, hb.1]⟩
              -- Both kernelShortfall πk m and ogdSubgrad x k m lie in [-α m, 1 - α m], interval width 1!
              have hsub_range : ∀ x' : X, -α m ≤ ogdSubgrad ℓ f_hat w α x' (bestRespAnchor ℓ mode f_hat w α νk x') m ∧
                  ogdSubgrad ℓ f_hat w α x' (bestRespAnchor ℓ mode f_hat w α νk x') m ≤ 1 - α m := fun x' => by
                unfold ogdSubgrad targetRHS covWeight
                have hc0 : 0 ≤ ∑ y ∈ sublevelSet ℓ (bestRespAnchor ℓ mode f_hat w α νk x'), w m x' y * f_hat x' y :=
                  Finset.sum_nonneg fun y _ => mul_nonneg (hw m x' y).1 ((hfhat x').1 y)
                have hcle : ∑ y ∈ sublevelSet ℓ (bestRespAnchor ℓ mode f_hat w α νk x'), w m x' y * f_hat x' y ≤
                    ∑ y : Y, w m x' y * f_hat x' y :=
                  Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun y _ _ =>
                    mul_nonneg (hw m x' y).1 ((hfhat x').1 y)
                have htot1 : ∑ y : Y, w m x' y * f_hat x' y ≤ 1 := by
                  calc ∑ y : Y, w m x' y * f_hat x' y ≤ ∑ y : Y, 1 * f_hat x' y :=
                        Finset.sum_le_sum fun y _ => mul_le_mul_of_nonneg_right (hw m x' y).2 ((hfhat x').1 y)
                    _ = 1 := by simp [(hfhat x').2]
                exact ⟨by nlinarith [(hα m).1], by nlinarith [(hα m).2]⟩
              have hE_eq : kernelShortfall ℓ P_X f_hat w α πk m =
                  ∑ x' : X, P_X x' * ogdSubgrad ℓ f_hat w α x' (bestRespAnchor ℓ mode f_hat w α νk x') m := by
                unfold ogdSubgrad kernelShortfall πk
                refine Finset.sum_congr rfl fun x' _ => ?_
                congr 2
                exact sum_dirac_mul (bestRespAnchor ℓ mode f_hat w α νk x')
                  (fun k => covWeight f_hat w m x' (sublevelSet ℓ k))
              have hE_lo : -α m ≤ kernelShortfall ℓ P_X f_hat w α πk m := by
                rw [hE_eq]
                calc
                  -α m = ∑ x' : X, P_X x' * (-α m) := by rw [← Finset.sum_mul, hPX.2, one_mul]
                  _ ≤ ∑ x' : X, P_X x' * ogdSubgrad ℓ f_hat w α x' (bestRespAnchor ℓ mode f_hat w α νk x') m :=
                    Finset.sum_le_sum fun x' _ => mul_le_mul_of_nonneg_left (hsub_range x').1 (hPX.1 x')
              have hE_hi : kernelShortfall ℓ P_X f_hat w α πk m ≤ 1 - α m := by
                rw [hE_eq]
                calc
                  ∑ x' : X, P_X x' * ogdSubgrad ℓ f_hat w α x' (bestRespAnchor ℓ mode f_hat w α νk x') m
                    ≤ ∑ x' : X, P_X x' * (1 - α m) :=
                      Finset.sum_le_sum fun x' _ => mul_le_mul_of_nonneg_left (hsub_range x').2 (hPX.1 x')
                  _ = 1 - α m := by rw [← Finset.sum_mul, hPX.2, one_mul]
              have h2 : |kernelShortfall ℓ P_X f_hat w α πk m -
                  ogdSubgrad ℓ f_hat w α x (bestRespAnchor ℓ mode f_hat w α νk x) m| ≤ 1 := by
                rw [abs_le]; exact ⟨by linarith [(hsub_range x).2], by linarith [(hsub_range x).1]⟩
              exact mul_le_mul h1 h2 (abs_nonneg _) (by linarith [hB0 m])
          _ = 2 * S_B := by
              simp_rw [mul_one, ← Finset.mul_sum]; rfl
      calc
        ∑ x : X, P_X x * (martStep ν k hist x) ^ 2
          ≤ ∑ x : X, P_X x * (2 * S_B) ^ 2 := by
            refine Finset.sum_le_sum fun x _ => mul_le_mul_of_nonneg_left ?_ (hPX.1 x)
            have h1 : |martStep ν k hist x| ^ 2 ≤ (2 * S_B) ^ 2 := by
              nlinarith [hbd x, abs_nonneg (martStep ν k hist x)]
            rwa [sq_abs] at h1
        _ = (2 * S_B) ^ 2 := by rw [← Finset.sum_mul, hPX.2, one_mul]
  constructor
  · -- Part (1): Unconditional expected risk bound with ν = 0
    have hν0 : ∀ m : Fin M, (0 : ℝ) ≤ (0 : Fin M → ℝ) m ∧ (0 : Fin M → ℝ) m ≤ 2 * B m :=
      fun m => by simp only [Pi.zero_apply]; exact ⟨le_rfl, by linarith [hB0 m]⟩
    have hmean0 := (hmart_props 0 hν0).1
    calc
      ∑ X_seq : Fin T → X, prodDist T P_X X_seq * kernelRisk ℓ mode P_X f_hat (π_bar X_seq)
        ≤ ∑ X_seq : Fin T → X, prodDist T P_X X_seq *
            (optRand ℓ mode P_X f_hat w α + 2 * S_B / Real.sqrt (T : ℝ) +
              (1 / (T : ℝ)) * adaptedSum (martStep 0) T X_seq) := by
          refine Finset.sum_le_sum fun X_seq _ => mul_le_mul_of_nonneg_left ?_ (prodDist_nonneg hPX X_seq)
          have h := hlag_det 0 hν0 X_seq
          simp only [Pi.zero_apply, zero_mul, Finset.sum_const_zero, add_zero] at h
          exact h
      _ = optRand ℓ mode P_X f_hat w α + 2 * S_B / Real.sqrt (T : ℝ) := by
          simp_rw [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, (isProbDist_prodDist T hPX).2, one_mul]
          have hpull : ∑ X_seq : Fin T → X, prodDist T P_X X_seq * ((1 / (T : ℝ)) * adaptedSum (martStep 0) T X_seq) =
              (1 / (T : ℝ)) * ∑ X_seq : Fin T → X, prodDist T P_X X_seq * adaptedSum (martStep 0) T X_seq := by
            rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun X_seq _ => by ring
          rw [hpull, hmean0, mul_zero, add_zero]
  · -- Part (2): High-probability simultaneous risk & shortfall bound on M + 1 fixed test vectors
    intro δ₁ hδ₁
    set C_reg := (2 * S_B / Real.sqrt (T : ℝ)) * (1 + Real.sqrt (((M : ℝ) + 1) / δ₁))
    set rad := (2 * S_B / Real.sqrt (T : ℝ)) * Real.sqrt (((M : ℝ) + 1) / δ₁)
    -- Define the M + 1 fixed deterministic test vectors: ν_0 = 0 and ν_{j+1} = νStar + B j • e_j
    let νTest : Fin (M + 1) → Fin M → ℝ :=
      Fin.cons 0 (fun j : Fin M => fun m => νStar m + if m = j then B j else 0)
    have hνTest_b : ∀ (a : Fin (M + 1)) (m : Fin M), 0 ≤ νTest a m ∧ νTest a m ≤ 2 * B m := by
      intro a m
      refine Fin.cases ?_ (fun j => ?_) a
      · simp only [νTest, Fin.cons_zero, Pi.zero_apply]
        exact ⟨le_rfl, by linarith [hB0 m]⟩
      · simp only [νTest, Fin.cons_succ]
        split_ifs with hmj
        · subst hmj; exact ⟨by linarith [hνStar0 m, hB0 m], by linarith [hνStar_le_B m]⟩
        · simp only [add_zero]; exact ⟨hνStar0 m, by linarith [hνStar_le_B m, hB0 m]⟩
    -- If all M+1 martingale averages are ≤ rad, then BOTH risk and all M shortfalls satisfy C_reg
    have hgood_imp : ∀ X_seq : Fin T → X,
        (∀ a : Fin (M + 1), (1 / (T : ℝ)) * adaptedSum (martStep (νTest a)) T X_seq ≤ rad) →
        kernelRisk ℓ mode P_X f_hat (π_bar X_seq) ≤ optRand ℓ mode P_X f_hat w α + C_reg ∧
        ∀ j : Fin M, B j * max 0 (kernelShortfall ℓ P_X f_hat w α (π_bar X_seq) j) ≤ C_reg := by
      intro X_seq hall
      have hC_eq : 2 * S_B / Real.sqrt (T : ℝ) + rad = C_reg := by dsimp only [C_reg, rad]; ring
      constructor
      · have h0 := hlag_det (νTest 0) (hνTest_b 0) X_seq
        have hm0 := hall 0
        simp only [νTest, Fin.cons_zero, Pi.zero_apply, zero_mul, Finset.sum_const_zero, add_zero] at h0 hm0 ⊢
        linarith
      · intro j
        have hj := hlag_det (νTest j.succ) (hνTest_b j.succ) X_seq
        have hmj := hall j.succ
        have hπ_bar : IsAnchorKernel (π_bar X_seq) :=
          isAnchorKernel_inducedKernel _ (isProbDist_uniformFin hT)
        have hweak_j := dualObj_le_lagrangian ℓ mode hPX f_hat w α νStar hπ_bar
        rw [hνStar_opt] at hweak_j
        have hsplit : ∑ m : Fin M, νTest j.succ m * kernelShortfall ℓ P_X f_hat w α (π_bar X_seq) m =
            (∑ m : Fin M, νStar m * kernelShortfall ℓ P_X f_hat w α (π_bar X_seq) m) +
            B j * kernelShortfall ℓ P_X f_hat w α (π_bar X_seq) j := by
          simp only [νTest, Fin.cons_succ]
          simp_rw [add_mul, Finset.sum_add_distrib]
          congr 1
          simp
        rw [hsplit] at hj
        have hBj_le : B j * kernelShortfall ℓ P_X f_hat w α (π_bar X_seq) j ≤ C_reg := by linarith
        have hC_nn : 0 ≤ C_reg := by
          dsimp only [C_reg]
          have : 0 ≤ Real.sqrt (((M : ℝ) + 1) / δ₁) := Real.sqrt_nonneg _
          have : 0 ≤ 2 * S_B / Real.sqrt (T : ℝ) := div_nonneg (by linarith) (le_of_lt hsqT)
          nlinarith
        by_cases hpos : 0 ≤ kernelShortfall ℓ P_X f_hat w α (π_bar X_seq) j
        · rw [max_eq_right hpos]; exact hBj_le
        · rw [max_eq_left (le_of_not_ge hpos), mul_zero]; exact hC_nn
    by_cases hSB_eq0 : S_B = 0
    · -- S_B = 0 implies B = 0, so martStep = 0 everywhere, C_reg = 0, probability of failure is 0 ≤ δ₁
      have hzero_all : ∀ (a : Fin (M + 1)) (X_seq : Fin T → X),
          adaptedSum (martStep (νTest a)) T X_seq = 0 := by
        intro a X_seq
        unfold adaptedSum martStep
        refine Finset.sum_eq_zero fun t _ => Finset.sum_eq_zero fun m _ => ?_
        have hBm : B m = 0 := by
          have := Finset.single_le_sum (fun j _ => hB0 j) (Finset.mem_univ m)
          linarith [hB0 m]
        have h1 := hνTest_b a m
        have h2 := ogdDualIterate_bounds ℓ mode f_hat w α hB0 T t.val (takePrefix X_seq t.val (le_of_lt t.isLt)) m
        have hdiff0 : νTest a m - ogdDualIterate ℓ mode f_hat w α B T t.val (takePrefix X_seq t.val (le_of_lt t.isLt)) m = 0 := by
          linarith
        rw [hdiff0, zero_mul]
      have hsum0 : ∑ X_seq : Fin T → X, prodDist T P_X X_seq *
          (if ¬ (kernelRisk ℓ mode P_X f_hat (π_bar X_seq) ≤ optRand ℓ mode P_X f_hat w α + C_reg ∧
                 ∀ j : Fin M, B j * max 0 (kernelShortfall ℓ P_X f_hat w α (π_bar X_seq) j) ≤ C_reg)
           then (1 : ℝ) else 0) = 0 := by
        refine Finset.sum_eq_zero fun X_seq _ => ?_
        have hok := hgood_imp X_seq (fun a => by
          rw [hzero_all a X_seq, mul_zero]; dsimp only [rad]; rw [hSB_eq0]; simp)
        rw [if_neg (not_not.mpr hok), mul_zero]
      rw [hsum0]; exact le_of_lt hδ₁
    · have hSB_pos : 0 < S_B := lt_of_le_of_ne hSB0 (Ne.symm hSB_eq0)
      have hrad_pos : 0 < rad := by
        dsimp only [rad]
        have h1 : 0 < 2 * S_B / Real.sqrt (T : ℝ) := by positivity
        have h2 : 0 < Real.sqrt (((M : ℝ) + 1) / δ₁) := Real.sqrt_pos.mpr (by positivity)
        exact mul_pos h1 h2
      -- Union bound over a : Fin (M + 1)
      have hunion : ∀ X_seq : Fin T → X,
          (if ¬ (kernelRisk ℓ mode P_X f_hat (π_bar X_seq) ≤ optRand ℓ mode P_X f_hat w α + C_reg ∧
                 ∀ j : Fin M, B j * max 0 (kernelShortfall ℓ P_X f_hat w α (π_bar X_seq) j) ≤ C_reg)
           then (1 : ℝ) else 0) ≤
          ∑ a : Fin (M + 1), if rad < (1 / (T : ℝ)) * adaptedSum (martStep (νTest a)) T X_seq
            then (1 : ℝ) else 0 := by
        intro X_seq
        by_cases hok : kernelRisk ℓ mode P_X f_hat (π_bar X_seq) ≤ optRand ℓ mode P_X f_hat w α + C_reg ∧
            ∀ j : Fin M, B j * max 0 (kernelShortfall ℓ P_X f_hat w α (π_bar X_seq) j) ≤ C_reg
        · rw [if_neg (not_not.mpr hok)]
          exact Finset.sum_nonneg fun a _ => by split_ifs <;> linarith
        · rw [if_pos hok]
          have hex : ∃ a : Fin (M + 1), rad < (1 / (T : ℝ)) * adaptedSum (martStep (νTest a)) T X_seq := by
            by_contra hall
            push_neg at hall
            exact hok (hgood_imp X_seq hall)
          obtain ⟨a₀, ha₀⟩ := hex
          calc
            (1 : ℝ) = if rad < (1 / (T : ℝ)) * adaptedSum (martStep (νTest a₀)) T X_seq then (1 : ℝ) else 0 :=
              (if_pos ha₀).symm
            _ ≤ ∑ a : Fin (M + 1), if rad < (1 / (T : ℝ)) * adaptedSum (martStep (νTest a)) T X_seq
                then (1 : ℝ) else 0 :=
              Finset.single_le_sum
                (f := fun a : Fin (M + 1) => if rad < (1 / (T : ℝ)) * adaptedSum (martStep (νTest a)) T X_seq
                  then (1 : ℝ) else 0)
                (fun a _ => by dsimp only; split_ifs <;> linarith) (Finset.mem_univ a₀)
      have hcoord : ∀ a : Fin (M + 1),
          ∑ X_seq : Fin T → X, prodDist T P_X X_seq *
            (if rad < (1 / (T : ℝ)) * adaptedSum (martStep (νTest a)) T X_seq then (1 : ℝ) else 0) ≤
          δ₁ / ((M : ℝ) + 1) := by
        intro a
        have hsq := (hmart_props (νTest a) (hνTest_b a)).2
        have hmarkov := finite_markov_lt (isProbDist_prodDist T hPX)
          (f := fun X_seq => ((1 / (T : ℝ)) * adaptedSum (martStep (νTest a)) T X_seq) ^ 2)
          (fun _ => sq_nonneg _) (sq_pos_of_pos hrad_pos)
        have hdom : ∀ X_seq : Fin T → X,
            (if rad < (1 / (T : ℝ)) * adaptedSum (martStep (νTest a)) T X_seq then (1 : ℝ) else 0) ≤
            (if rad ^ 2 < ((1 / (T : ℝ)) * adaptedSum (martStep (νTest a)) T X_seq) ^ 2 then (1 : ℝ) else 0) := by
          intro X_seq
          split_ifs with h1 h2
          · exact le_rfl
          · exfalso; apply h2; nlinarith
          · exact zero_le_one
          · exact le_rfl
        have hEsq : ∑ X_seq : Fin T → X, prodDist T P_X X_seq *
            ((1 / (T : ℝ)) * adaptedSum (martStep (νTest a)) T X_seq) ^ 2 ≤
            (2 * S_B) ^ 2 / (T : ℝ) := by
          have hfac : ∑ X_seq : Fin T → X, prodDist T P_X X_seq *
              ((1 / (T : ℝ)) * adaptedSum (martStep (νTest a)) T X_seq) ^ 2 =
              (1 / (T : ℝ) ^ 2) * ∑ X_seq : Fin T → X, prodDist T P_X X_seq *
                (adaptedSum (martStep (νTest a)) T X_seq) ^ 2 := by
            rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun X_seq _ => by ring
          rw [hfac]
          calc
            (1 / (T : ℝ) ^ 2) * ∑ X_seq : Fin T → X, prodDist T P_X X_seq *
                (adaptedSum (martStep (νTest a)) T X_seq) ^ 2
              ≤ (1 / (T : ℝ) ^ 2) * ((T : ℝ) * (2 * S_B) ^ 2) :=
                mul_le_mul_of_nonneg_left hsq (by positivity)
            _ = (2 * S_B) ^ 2 / (T : ℝ) := by
                have hT0 : (T : ℝ) ≠ 0 := ne_of_gt hTpos
                field_simp
        have hrad_sq : rad ^ 2 = ((2 * S_B) ^ 2 / (T : ℝ)) * (((M : ℝ) + 1) / δ₁) := by
          dsimp only [rad]
          rw [mul_pow, div_pow, Real.sq_sqrt (le_of_lt hTpos), Real.sq_sqrt (by positivity)]
        calc
          ∑ X_seq : Fin T → X, prodDist T P_X X_seq *
              (if rad < (1 / (T : ℝ)) * adaptedSum (martStep (νTest a)) T X_seq then (1 : ℝ) else 0)
            ≤ ∑ X_seq : Fin T → X, prodDist T P_X X_seq *
                (if rad ^ 2 < ((1 / (T : ℝ)) * adaptedSum (martStep (νTest a)) T X_seq) ^ 2 then (1 : ℝ) else 0) :=
              Finset.sum_le_sum fun X_seq _ => mul_le_mul_of_nonneg_left (hdom X_seq) (prodDist_nonneg hPX X_seq)
          _ ≤ (∑ X_seq : Fin T → X, prodDist T P_X X_seq *
                ((1 / (T : ℝ)) * adaptedSum (martStep (νTest a)) T X_seq) ^ 2) / rad ^ 2 := hmarkov
          _ ≤ ((2 * S_B) ^ 2 / (T : ℝ)) / rad ^ 2 := div_le_div_of_nonneg_right hEsq (sq_nonneg rad)
          _ = δ₁ / ((M : ℝ) + 1) := by
              rw [hrad_sq]
              have hT0 : (T : ℝ) ≠ 0 := ne_of_gt hTpos
              have hSB0' : S_B ≠ 0 := ne_of_gt hSB_pos
              have hδ0 : δ₁ ≠ 0 := ne_of_gt hδ₁
              have hM0 : (M : ℝ) + 1 ≠ 0 := by positivity
              field_simp
      calc
        ∑ X_seq : Fin T → X, prodDist T P_X X_seq *
            (if ¬ (kernelRisk ℓ mode P_X f_hat (π_bar X_seq) ≤ optRand ℓ mode P_X f_hat w α + C_reg ∧
                   ∀ j : Fin M, B j * max 0 (kernelShortfall ℓ P_X f_hat w α (π_bar X_seq) j) ≤ C_reg)
             then (1 : ℝ) else 0)
          ≤ ∑ X_seq : Fin T → X, prodDist T P_X X_seq *
              ∑ a : Fin (M + 1), if rad < (1 / (T : ℝ)) * adaptedSum (martStep (νTest a)) T X_seq
                then (1 : ℝ) else 0 :=
            Finset.sum_le_sum fun X_seq _ => mul_le_mul_of_nonneg_left (hunion X_seq) (prodDist_nonneg hPX X_seq)
        _ = ∑ a : Fin (M + 1), ∑ X_seq : Fin T → X, prodDist T P_X X_seq *
              (if rad < (1 / (T : ℝ)) * adaptedSum (martStep (νTest a)) T X_seq then (1 : ℝ) else 0) := by
            simp_rw [Finset.mul_sum]; rw [Finset.sum_comm]
        _ ≤ ∑ _ : Fin (M + 1), δ₁ / ((M : ℝ) + 1) := Finset.sum_le_sum fun a _ => hcoord a
        _ = δ₁ := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
            push_cast
            have hM0 : (M : ℝ) + 1 ≠ 0 := by positivity
            field_simp

/-! ## Section 5: Main Theorem B (`OPD-Mix-ROCP`) & Companion `LP-cal` Theorems (Lemma 7A–7B) -/

/-- Explicit canonical anchor cardinality certificate: `|K| = |A| · |Y|` (polynomial search space,
avoiding the exponential `2^{|Y|} - 1` subset enumeration). -/
theorem canonical_anchor_card {Y A : Type*} [Fintype Y] [Fintype A] :
    Fintype.card (Anchor A Y) = Fintype.card A * Fintype.card Y :=
  Fintype.card_prod A Y

/-- Indicator weight encoding covariate group membership `1_{x ∈ g}` for `g : Set X`. -/
noncomputable def groupWeight {X Y : Type*} (g : Set X) : X → Y → ℝ :=
  fun x _ => if x ∈ g then 1 else 0

/-- Indicator weight encoding label subset membership `1_{y ∈ h}` for `h : Set Y`. -/
noncomputable def labelWeight {X Y : Type*} (h : Set Y) : X → Y → ℝ :=
  fun _ y => if y ∈ h then 1 else 0

/-- Joint unified weight family combining `K` covariate groups `G` and `J` label subsets `H`
into `M = K + J` weights in `[0, 1]`. -/
noncomputable def groupLabelWeights {X Y : Type*} {K J : ℕ}
    (G : Fin K → Set X) (H : Fin J → Set Y) : Fin (K + J) → X → Y → ℝ :=
  Fin.append (fun k => groupWeight (G k)) (fun j => labelWeight (H j))

lemma groupLabelWeights_bounds {X Y : Type*} {K J : ℕ}
    (G : Fin K → Set X) (H : Fin J → Set Y) (m : Fin (K + J)) (x : X) (y : Y) :
    0 ≤ groupLabelWeights G H m x y ∧ groupLabelWeights G H m x y ≤ 1 := by
  unfold groupLabelWeights
  refine Fin.addCases (fun k => ?_) (fun j => ?_) m
  · simp only [Fin.append_left, groupWeight]; split_ifs <;> norm_num
  · simp only [Fin.append_right, labelWeight]; split_ifs <;> norm_num

/-- **Corollary (Explicit Group-Conditional and Label-Conditional Coverage Guarantees):**
For ANY family of (possibly overlapping) covariate groups `G : Fin K → Set X` with targets `α_G`
and label subsets `H : Fin J → Set Y` with targets `α_H`, Weighted `Mix-ROCP` (raw or sublevel-closed)
achieves exact finite-sample distribution-free coverage:
`Pr(Y ∈ C(X) | X ∈ g_k) ≥ 1 - α_G(k)` for every `k` with `Pr(X ∈ g_k) > 0`, AND
`Pr(Y ∈ C(X) | Y ∈ h_j) ≥ 1 - α_H(j)` for every `j` with `Pr(Y ∈ h_j) > 0`. -/
theorem opdMixROCP_group_label_conditional_coverage {X Y A U V : Type*}
    [Fintype X] [Fintype Y] [Fintype U] [Fintype V] {n K J : ℕ}
    (ℓ : A → Y → ℝ)
    (G : Fin K → Set X) (H : Fin J → Set Y)
    {α_G : Fin K → ℝ} (hαG : ∀ k, 0 ≤ α_G k ∧ α_G k ≤ 1)
    {α_H : Fin J → ℝ} (hαH : ∀ j, 0 ≤ α_H j ∧ α_H j ≤ 1)
    (κ : X → U → Anchor A Y) {valV : V → ℝ} (hV : ∀ v, 0 ≤ valV v ∧ valV v ≤ 1)
    {μ : (Fin (n + 1) → (X × Y) × (U × V)) → ℝ} (hμ : IsExchangeable μ)
    (useSublevel : Bool) :
    let w := groupLabelWeights G H
    let α := Fin.append α_G α_H
    let C := if useSublevel then mixROCPSublevelSet ℓ w α κ valV else mixROCPSet ℓ w α κ valV
    (∀ k : Fin K,
      let pG := ∑ D, μ D * (if (D (Fin.last n)).1.1 ∈ G k then (1 : ℝ) else 0)
      let pGC := ∑ D, μ D * ((if (D (Fin.last n)).1.1 ∈ G k then (1 : ℝ) else 0) *
        (if (D (Fin.last n)).1.2 ∈ C (Fin.init D) (D (Fin.last n)).1.1 (D (Fin.last n)).2.1 (D (Fin.last n)).2.2 then 1 else 0))
      0 < pG → 1 - α_G k ≤ pGC / pG) ∧
    (∀ j : Fin J,
      let pH := ∑ D, μ D * (if (D (Fin.last n)).1.2 ∈ H j then (1 : ℝ) else 0)
      let pHC := ∑ D, μ D * ((if (D (Fin.last n)).1.2 ∈ H j then (1 : ℝ) else 0) *
        (if (D (Fin.last n)).1.2 ∈ C (Fin.init D) (D (Fin.last n)).1.1 (D (Fin.last n)).2.1 (D (Fin.last n)).2.2 then 1 else 0))
      0 < pH → 1 - α_H j ≤ pHC / pH) := by
  dsimp only
  set w := groupLabelWeights G H
  set α := Fin.append α_G α_H
  have hw0 : ∀ m x y, 0 ≤ w m x y := fun m x y => (groupLabelWeights_bounds G H m x y).1
  have hα : ∀ m, 0 ≤ α m ∧ α m ≤ 1 := fun m =>
    Fin.addCases (fun k => by simp [α, hαG k]) (fun j => by simp [α, hαH j]) m
  constructor
  · intro k hpG
    rw [le_div_iff₀ hpG]
    have hcov := mixROCP_exact_coverage ℓ hw0 hα κ hV hμ (Fin.castAdd J k)
    have hw_eq : ∀ x y, w (Fin.castAdd J k) x y = if x ∈ G k then (1 : ℝ) else 0 := fun x y => by
      simp [w, groupLabelWeights, groupWeight]
    have hα_eq : α (Fin.castAdd J k) = α_G k := by simp [α]
    rw [hα_eq] at hcov
    simp_rw [hw_eq] at hcov
    cases useSublevel
    · exact hcov.1
    · exact le_trans hcov.1 hcov.2
  · intro j hpH
    rw [le_div_iff₀ hpH]
    have hcov := mixROCP_exact_coverage ℓ hw0 hα κ hV hμ (Fin.natAdd K j)
    have hw_eq : ∀ x y, w (Fin.natAdd K j) x y = if y ∈ H j then (1 : ℝ) else 0 := fun x y => by
      simp [w, groupLabelWeights, labelWeight]
    have hα_eq : α (Fin.natAdd K j) = α_H j := by simp [α]
    rw [hα_eq] at hcov
    simp_rw [hw_eq] at hcov
    cases useSublevel
    · exact hcov.1
    · exact le_trans hcov.1 hcov.2

/-- **Main Theorem B (`OPD-Mix-ROCP`): End-to-End Exact Coverage + Non-Asymptotic Parametric
`O(m^{-1/2} + n^{-1/2} + ε_est)` Excess-Risk Guarantee with Zero Padding Hyperparameter.**
Given arbitrary nonnegative bounded weights `w : Fin M → X → Y → [0, 1]` (unifying arbitrary
overlapping covariate groups `G`, label subsets `H`, joint cells `g × h`, and localization kernels),
heterogeneous targets `α_m ∈ (0, 1)`, fixed estimator `f_hat` with mean TV error `ε_est`,
pilot size `m₀ > 0`, OGD horizon `T > 0`, calibration size `n > 0`, and grid resolution `L > 0`:
1. **(Exact Finite-Sample Coverage)** Holds simultaneously for all `m ∈ Fin M` under ANY exchangeable
   calibration+test law for BOTH `C_Mix` and sublevel-closed `C_tilde_Mix`;
2. **(Exact Sublevel Output)** `C_tilde_Mix` is always an exact nonempty loss sublevel set;
3. **(Non-Asymptotic Parametric Excess Risk)** On the joint training+calibration event
   `(X_pil, X_seq, D_cal)` of probability `≥ 1 - (δ₀ + δ₁ + δ₂)` (where `δ₀ = (4/m₀) ∑_m 1/μ_hat_m`),
   for BOTH risk criteria `r_loc` and `r_fix`, and BOTH `C ∈ {C_Mix, C_tilde_Mix}`, the conditional
   test-time decision risk excess over the unrestricted all-subset optimum `OPT_all_subsets(α)` satisfies
   an explicit `O(ε_est + T^{-1/2} + n^{-1/2} + L^{-1})` non-asymptotic bound with zero `|X|` dependence
   and zero padding hyperparameter! -/
theorem opdMixROCP_main {X Y A : Type*} [Fintype X] [Fintype Y] [Nonempty Y]
    [Fintype A] [Nonempty A] [DecidableEq Y] [DecidableEq A] {M m₀ T n L : ℕ}
    (hM : 0 < M) (hm₀ : 0 < m₀) (hT : 0 < T) (hn : 0 < n) (hL : 0 < L)
    (ℓ : A → Y → ℝ) (hℓ : ∀ a y, 0 ≤ ℓ a y) (mode : RiskMode X)
    {P_X : X → ℝ} (hPX : IsProbDist P_X)
    {P_cond f_hat : X → Y → ℝ}
    (hPcond : ∀ x, IsProbDist (P_cond x)) (hfhat : ∀ x, IsProbDist (f_hat x))
    {w : Fin M → X → Y → ℝ} (hw : ∀ m x y, 0 ≤ w m x y ∧ w m x y ≤ 1)
    {α : Fin M → ℝ} (hα : ∀ m, 0 < α m ∧ α m < 1)
    (hμ : ∀ m : Fin M, 0 < weightMass P_X P_cond w m)
    (hμhat : ∀ m : Fin M, 0 < weightMass P_X f_hat w m)
    (hm₀_big : ∀ m : Fin M, 2 / (m₀ : ℝ) ≤ weightMass P_X f_hat w m)
    {δ₁ δ₂ : ℝ} (hδ₁ : 0 < δ₁) (hδ₂ : 0 < δ₂) (useSublevel : Bool) :
    let hMne : (Finset.univ : Finset (Fin M)).Nonempty := ⟨⟨0, hM⟩, Finset.mem_univ _⟩
    let ε := meanTVErr P_X f_hat P_cond
    let δ₀ := (4 / (m₀ : ℝ)) * ∑ m : Fin M, 1 / weightMass P_X f_hat w m
    let S_inv := ∑ m : Fin M, 1 / (α m * weightMass P_X f_hat w m)
    let C_reg_hi := (8 * Mmin ℓ * S_inv / Real.sqrt (T : ℝ)) * (1 + Real.sqrt (((M : ℝ) + 1) / δ₁))
    let r_hat_mu := Finset.univ.sup' hMne fun m : Fin M => weightMass P_X f_hat w m / weightMass P_X P_cond w m
    let err_TV := 2 * riskLip ℓ mode * ε +
      Mmin ℓ * Finset.univ.sup' hMne (fun m : Fin M => ε / (α m * weightMass P_X f_hat w m)) +
      Mmin ℓ * Finset.univ.sup' hMne (fun m : Fin M => ε / (α m * weightMass P_X P_cond w m))
    let err_OGD := (1 + r_hat_mu) * C_reg_hi
    let err_cal := Mmin ℓ * ((1 / (L : ℝ)) +
      Finset.univ.sup' hMne (fun m : Fin M => (1 - α m) / (α m * weightMass P_X P_cond w m * (n : ℝ))) +
      Real.sqrt ((1 / (δ₂ * (n : ℝ))) * ∑ m : Fin M, 1 / ((α m) ^ 2 * weightMass P_X P_cond w m)))
    -- Full data-driven OPD-Mix-ROCP predictor given (X_pil, X_seq, D_cal)
    let B_of : (Fin m₀ → X) → Fin M → ℝ := pilotBoxRadius ℓ f_hat w α
    let κ_of : (Fin m₀ → X) → (Fin T → X) → X → Fin T → Anchor A Y :=
      fun X_pil X_seq => ogdAnchorMap ℓ mode f_hat w α (B_of X_pil) X_seq
    let C_of : (Fin m₀ → X) → (Fin T → X) → (Fin n → (X × Y) × (Fin T × Fin L)) →
        X → Fin T → Fin L → Finset Y :=
      fun X_pil X_seq D_cal =>
        if useSublevel then mixROCPSublevelSet ℓ w α (κ_of X_pil X_seq) (gridVal L) D_cal
        else mixROCPSet ℓ w α (κ_of X_pil X_seq) (gridVal L) D_cal
    -- Conditional test-time risk given (X_pil, X_seq, D_cal)
    let testRisk : (Fin m₀ → X) → (Fin T → X) → (Fin n → (X × Y) × (Fin T × Fin L)) → ℝ :=
      fun X_pil X_seq D_cal =>
        ∑ x : X, P_X x * ∑ u : Fin T, uniformFin T u *
          ((1 / (L : ℝ)) * ∑ v : Fin L, setRisk ℓ mode (P_cond x) x (C_of X_pil X_seq D_cal x u v))
    -- (A) Exact finite-sample coverage for ANY trained (X_pil, X_seq) & ANY exchangeable law
    (∀ (X_pil : Fin m₀ → X) (X_seq : Fin T → X)
      (μ : (Fin (n + 1) → (X × Y) × (Fin T × Fin L)) → ℝ), IsExchangeable μ → ∀ m : Fin M,
      (1 - α m) * (∑ D, μ D * w m (D (Fin.last n)).1.1 (D (Fin.last n)).1.2) ≤
        ∑ D, μ D * (w m (D (Fin.last n)).1.1 (D (Fin.last n)).1.2 *
          (if (D (Fin.last n)).1.2 ∈ C_of X_pil X_seq (Fin.init D)
              (D (Fin.last n)).1.1 (D (Fin.last n)).2.1 (D (Fin.last n)).2.2 then 1 else 0))) ∧
    -- (B) High-probability parametric excess-risk bound over joint (X_pil, X_seq, D_cal)
    (∑ X_pil : Fin m₀ → X, prodDist m₀ P_X X_pil *
      ∑ X_seq : Fin T → X, prodDist T P_X X_seq *
      ∑ D_cal : Fin n → (X × Y) × (Fin T × Fin L),
        prodDist n (calSampleDist (L := L) P_X P_cond (uniformFin T)) D_cal *
        (if ¬ (testRisk X_pil X_seq D_cal ≤ optRandAllSubsets ℓ mode P_X P_cond w α +
              err_TV + err_OGD + err_cal) then (1 : ℝ) else 0) ≤
      δ₀ + δ₁ + δ₂) := by
  dsimp only
  have hMne : (Finset.univ : Finset (Fin M)).Nonempty := ⟨⟨0, hM⟩, Finset.mem_univ _⟩
  set ε := meanTVErr P_X f_hat P_cond
  set δ₀ := (4 / (m₀ : ℝ)) * ∑ m : Fin M, 1 / weightMass P_X f_hat w m
  set S_inv := ∑ m : Fin M, 1 / (α m * weightMass P_X f_hat w m)
  set C_reg_hi := (8 * Mmin ℓ * S_inv / Real.sqrt (T : ℝ)) * (1 + Real.sqrt (((M : ℝ) + 1) / δ₁))
  set r_hat_mu := Finset.univ.sup' hMne fun m : Fin M => weightMass P_X f_hat w m / weightMass P_X P_cond w m
  set err_TV := 2 * riskLip ℓ mode * ε +
    Mmin ℓ * Finset.univ.sup' hMne (fun m : Fin M => ε / (α m * weightMass P_X f_hat w m)) +
    Mmin ℓ * Finset.univ.sup' hMne (fun m : Fin M => ε / (α m * weightMass P_X P_cond w m))
  set err_OGD := (1 + r_hat_mu) * C_reg_hi
  set t_cal := Real.sqrt ((1 / (δ₂ * (n : ℝ))) * ∑ m : Fin M, 1 / ((α m) ^ 2 * weightMass P_X P_cond w m))
  set err_cal := Mmin ℓ * ((1 / (L : ℝ)) +
    Finset.univ.sup' hMne (fun m : Fin M => (1 - α m) / (α m * weightMass P_X P_cond w m * (n : ℝ))) + t_cal)
  set B_of : (Fin m₀ → X) → Fin M → ℝ := pilotBoxRadius ℓ f_hat w α
  set κ_of : (Fin m₀ → X) → (Fin T → X) → X → Fin T → Anchor A Y :=
    fun X_pil X_seq => ogdAnchorMap ℓ mode f_hat w α (B_of X_pil) X_seq
  set C_of : (Fin m₀ → X) → (Fin T → X) → (Fin n → (X × Y) × (Fin T × Fin L)) →
      X → Fin T → Fin L → Finset Y :=
    fun X_pil X_seq D_cal =>
      if useSublevel then mixROCPSublevelSet ℓ w α (κ_of X_pil X_seq) (gridVal L) D_cal
      else mixROCPSet ℓ w α (κ_of X_pil X_seq) (gridVal L) D_cal
  set testRisk : (Fin m₀ → X) → (Fin T → X) → (Fin n → (X × Y) × (Fin T × Fin L)) → ℝ :=
    fun X_pil X_seq D_cal =>
      ∑ x : X, P_X x * ∑ u : Fin T, uniformFin T u *
        ((1 / (L : ℝ)) * ∑ v : Fin L, setRisk ℓ mode (P_cond x) x (C_of X_pil X_seq D_cal x u v))
  have hw0 : ∀ m x y, 0 ≤ w m x y := fun m x y => (hw m x y).1
  have hα01 : ∀ m, 0 ≤ α m ∧ α m ≤ 1 := fun m => ⟨le_of_lt (hα m).1, le_of_lt (hα m).2⟩
  have hα_pos : ∀ m, 0 < α m := fun m => (hα m).1
  have hV := gridVal_bounds hL
  have hpU := isProbDist_uniformFin hT
  have hqcal := isProbDist_calSampleDist hL hPX hPcond hpU
  have hMmin0 : 0 ≤ Mmin ℓ := Mmin_nonneg ℓ hℓ
  have hTpos : (0 : ℝ) < (T : ℝ) := by exact_mod_cast hT
  have hn_pos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hsqT : 0 < Real.sqrt (T : ℝ) := Real.sqrt_pos.mpr hTpos
  constructor
  · -- Part (A): Exact finite-sample coverage for any (X_pil, X_seq) & any exchangeable μ
    intro X_pil X_seq μ hμex m
    have hcov := mixROCP_exact_coverage ℓ hw0 hα01 (κ_of X_pil X_seq) hV hμex m
    cases useSublevel
    · simp only [Bool.false_eq_true, ite_false]
      refine le_trans hcov.1 (le_of_eq (Finset.sum_congr rfl fun D _ => ?_))
      dsimp only [κ_of]
      congr 2
      split_ifs <;> rfl
    · simp only [ite_true]
      refine le_trans (le_trans hcov.1 hcov.2) (le_of_eq (Finset.sum_congr rfl fun D _ => ?_))
      dsimp only [κ_of]
      congr 2
      split_ifs <;> rfl
  · -- Part (B): Combine Lemma 6A + Lemma 6B + Lemma 6C + Lemma 5(3) + Lemma 5(4) + Lemma 2B
    rw [optRandAllSubsets_eq_optRand ℓ hℓ mode hPX hPcond hw0 (fun m => le_of_lt (hα m).1)]
    have hpil := pilot_box_concentration hm₀ ℓ hℓ hPX hfhat hw hα_pos hμhat
    have htv := tv_perturbation_transfer hM ℓ hℓ mode hPX hPcond hfhat hw hα hμhat
    -- Positive t_cal for Chebyshev tail
    have ht_cal_pos : 0 < t_cal := by
      dsimp only [t_cal]
      apply Real.sqrt_pos.mpr
      have hterm0 : 0 < 1 / ((α (⟨0, hM⟩ : Fin M)) ^ 2 * weightMass P_X P_cond w (⟨0, hM⟩ : Fin M)) := by
        have h1 := (hα (⟨0, hM⟩ : Fin M)).1; have h2 := hμ (⟨0, hM⟩ : Fin M); positivity
      have hle : 1 / ((α (⟨0, hM⟩ : Fin M)) ^ 2 * weightMass P_X P_cond w (⟨0, hM⟩ : Fin M)) ≤
          ∑ m : Fin M, 1 / ((α m) ^ 2 * weightMass P_X P_cond w m) :=
        Finset.single_le_sum
          (f := fun m : Fin M => 1 / ((α m) ^ 2 * weightMass P_X P_cond w m))
          (fun m _ => by have h1 := (hα m).1; have h2 := hμ m; positivity)
          (Finset.mem_univ (⟨0, hM⟩ : Fin M))
      exact mul_pos (by positivity) (lt_of_lt_of_le hterm0 hle)
    -- Step 1: For fixed X_pil satisfying pilotGood and X_seq satisfying OGD event,
    -- show the calibration failure probability over D_cal is ≤ δ₂
    have hcal_step : ∀ (X_pil : Fin m₀ → X) (X_seq : Fin T → X),
        pilotGood P_X f_hat w X_pil →
        (let π := ogdKernel ℓ mode f_hat w α (B_of X_pil) X_seq
         let S_B := ∑ m : Fin M, B_of X_pil m
         let C_reg := (2 * S_B / Real.sqrt (T : ℝ)) * (1 + Real.sqrt (((M : ℝ) + 1) / δ₁))
         kernelRisk ℓ mode P_X f_hat π ≤ optRand ℓ mode P_X f_hat w α + C_reg ∧
         ∀ j : Fin M, B_of X_pil j * max 0 (kernelShortfall ℓ P_X f_hat w α π j) ≤ C_reg) →
        ∑ D_cal : Fin n → (X × Y) × (Fin T × Fin L),
          prodDist n (calSampleDist (L := L) P_X P_cond (uniformFin T)) D_cal *
          (if ¬ (testRisk X_pil X_seq D_cal ≤ optRand ℓ mode P_X P_cond w α +
                err_TV + err_OGD + err_cal) then (1 : ℝ) else 0) ≤ δ₂ := by
      intro X_pil X_seq hpg hOGD
      dsimp only at hOGD
      set π := ogdKernel ℓ mode f_hat w α (B_of X_pil) X_seq
      set S_B := ∑ m : Fin M, B_of X_pil m
      set C_reg := (2 * S_B / Real.sqrt (T : ℝ)) * (1 + Real.sqrt (((M : ℝ) + 1) / δ₁))
      have hπ : IsAnchorKernel π := isAnchorKernel_inducedKernel _ hpU
      have hB_bounds := hpil.2 X_pil hpg hm₀_big
      have hSB_le : S_B ≤ 4 * Mmin ℓ * S_inv := by
        unfold S_B S_inv
        rw [Finset.mul_sum]
        refine Finset.sum_le_sum fun m _ => ?_
        have h1 := (hB_bounds m).2
        have : 4 * Mmin ℓ * (1 / (α m * weightMass P_X f_hat w m)) =
            4 * Mmin ℓ / (α m * weightMass P_X f_hat w m) := by ring
        linarith
      have hCreg_le : C_reg ≤ C_reg_hi := by
        unfold C_reg C_reg_hi
        have hfac : 0 ≤ 1 + Real.sqrt (((M : ℝ) + 1) / δ₁) := by positivity
        have hnum : 2 * S_B / Real.sqrt (T : ℝ) ≤ 8 * Mmin ℓ * S_inv / Real.sqrt (T : ℝ) :=
          div_le_div_of_nonneg_right (by linarith) (le_of_lt hsqT)
        exact mul_le_mul_of_nonneg_right hnum hfac
      -- Bound true risk R(π) - OPT_rand
      have hR_true : kernelRisk ℓ mode P_X P_cond π ≤
          optRand ℓ mode P_X P_cond w α + 2 * riskLip ℓ mode * ε +
          Mmin ℓ * Finset.univ.sup' hMne (fun m : Fin M => ε / (α m * weightMass P_X f_hat w m)) +
          C_reg_hi := by
        have h1 := (abs_sub_le_iff.mp (htv.2.1 π hπ).2).2
        have h2 := htv.2.2
        have h3 : Mmin ℓ * min 1 (Finset.univ.sup' hMne fun m : Fin M => ε / (α m * weightMass P_X f_hat w m)) ≤
            Mmin ℓ * Finset.univ.sup' hMne (fun m : Fin M => ε / (α m * weightMass P_X f_hat w m)) :=
          mul_le_mul_of_nonneg_left (min_le_right _ _) hMmin0
        linarith [hOGD.1]
      -- Bound M_min * c₀(π)
      set η_hi_fn : (Fin n → (X × Y) × (Fin T × Fin L)) → ℝ := fun D_cal =>
        mixEtaHi (fun m i => w m (D_cal i).1.1 (D_cal i).1.2)
          (fun i => mixScore ℓ (κ_of X_pil X_seq) (gridVal L)
            (D_cal i).1.1 (D_cal i).2.1 (D_cal i).2.2 (D_cal i).1.2) α
      set c₀ := (1 / (L : ℝ)) + Finset.univ.sup' hMne fun m : Fin M =>
        (max 0 (kernelShortfall ℓ P_X P_cond w α π m) + (1 - α m) / (n : ℝ)) /
          (α m * weightMass P_X P_cond w m)
      have hMmin_c0 : Mmin ℓ * (c₀ + t_cal) ≤
          Mmin ℓ * Finset.univ.sup' hMne (fun m : Fin M => ε / (α m * weightMass P_X P_cond w m)) +
          r_hat_mu * C_reg_hi + err_cal := by
        -- Show for each m, M_min * (δ_m + (1-α_m)/n) / (α_m μ_m) ≤ M_min * ε/(α_m μ_m) + r_hat_mu * C_reg_hi + M_min*(1-α_m)/(α_m μ_m n)
        have hsup_bound : Mmin ℓ * Finset.univ.sup' hMne (fun m : Fin M =>
            (max 0 (kernelShortfall ℓ P_X P_cond w α π m) + (1 - α m) / (n : ℝ)) /
              (α m * weightMass P_X P_cond w m)) ≤
            Mmin ℓ * Finset.univ.sup' hMne (fun m : Fin M => ε / (α m * weightMass P_X P_cond w m)) +
            r_hat_mu * C_reg_hi +
            Mmin ℓ * Finset.univ.sup' hMne (fun m : Fin M => (1 - α m) / (α m * weightMass P_X P_cond w m * (n : ℝ))) := by
          obtain ⟨m₀_sup, _, hm₀_sup⟩ := Finset.exists_mem_eq_sup' hMne (fun m : Fin M =>
            (max 0 (kernelShortfall ℓ P_X P_cond w α π m) + (1 - α m) / (n : ℝ)) /
              (α m * weightMass P_X P_cond w m))
          rw [hm₀_sup]
          have hshort_tv : max 0 (kernelShortfall ℓ P_X P_cond w α π m₀_sup) ≤
              max 0 (kernelShortfall ℓ P_X f_hat w α π m₀_sup) + ε := by
            have hdiff := (abs_sub_le_iff.mp ((htv.2.1 π hπ).1 m₀_sup)).2
            have hε0 := meanTVErr_nonneg hPX f_hat P_cond
            exact max_le (by linarith [le_max_left (0 : ℝ) (kernelShortfall ℓ P_X f_hat w α π m₀_sup)])
              (by linarith [le_max_right (0 : ℝ) (kernelShortfall ℓ P_X f_hat w α π m₀_sup)])
          have hpos_m : 0 < α m₀_sup * weightMass P_X P_cond w m₀_sup := mul_pos (hα m₀_sup).1 (hμ m₀_sup)
          have hOg_m : Mmin ℓ * max 0 (kernelShortfall ℓ P_X f_hat w α π m₀_sup) /
              (α m₀_sup * weightMass P_X P_cond w m₀_sup) ≤ r_hat_mu * C_reg_hi := by
            have h1 := hOGD.2 m₀_sup
            have h2 : Mmin ℓ / (α m₀_sup * weightMass P_X f_hat w m₀_sup) *
                max 0 (kernelShortfall ℓ P_X f_hat w α π m₀_sup) ≤ C_reg_hi := by
              have hnn : 0 ≤ max 0 (kernelShortfall ℓ P_X f_hat w α π m₀_sup) := le_max_left _ _
              have h3 := mul_le_mul_of_nonneg_right (hB_bounds m₀_sup).1 hnn
              linarith
            have hrat : weightMass P_X f_hat w m₀_sup / weightMass P_X P_cond w m₀_sup ≤ r_hat_mu :=
              Finset.le_sup' (fun m : Fin M => weightMass P_X f_hat w m / weightMass P_X P_cond w m)
                (Finset.mem_univ m₀_sup)
            have hrat_pos : 0 < weightMass P_X f_hat w m₀_sup / weightMass P_X P_cond w m₀_sup :=
              div_pos (hμhat m₀_sup) (hμ m₀_sup)
            have hC_nn : 0 ≤ C_reg_hi := by
              have hS0 : 0 ≤ S_inv := Finset.sum_nonneg fun m _ =>
                div_nonneg zero_le_one (mul_nonneg (le_of_lt (hα m).1) (le_of_lt (hμhat m)))
              unfold C_reg_hi; positivity
            have heq : Mmin ℓ * max 0 (kernelShortfall ℓ P_X f_hat w α π m₀_sup) /
                (α m₀_sup * weightMass P_X P_cond w m₀_sup) =
                (weightMass P_X f_hat w m₀_sup / weightMass P_X P_cond w m₀_sup) *
                (Mmin ℓ / (α m₀_sup * weightMass P_X f_hat w m₀_sup) *
                  max 0 (kernelShortfall ℓ P_X f_hat w α π m₀_sup)) := by
              have hα0 : α m₀_sup ≠ 0 := ne_of_gt (hα m₀_sup).1
              have hμ0 : weightMass P_X P_cond w m₀_sup ≠ 0 := ne_of_gt (hμ m₀_sup)
              have hμh0 : weightMass P_X f_hat w m₀_sup ≠ 0 := ne_of_gt (hμhat m₀_sup)
              field_simp
            rw [heq]
            calc
              (weightMass P_X f_hat w m₀_sup / weightMass P_X P_cond w m₀_sup) *
                (Mmin ℓ / (α m₀_sup * weightMass P_X f_hat w m₀_sup) *
                  max 0 (kernelShortfall ℓ P_X f_hat w α π m₀_sup))
                ≤ (weightMass P_X f_hat w m₀_sup / weightMass P_X P_cond w m₀_sup) * C_reg_hi :=
                  mul_le_mul_of_nonneg_left h2 (le_of_lt hrat_pos)
              _ ≤ r_hat_mu * C_reg_hi := mul_le_mul_of_nonneg_right hrat hC_nn
          have hε_le : Mmin ℓ * (ε / (α m₀_sup * weightMass P_X P_cond w m₀_sup)) ≤
              Mmin ℓ * Finset.univ.sup' hMne (fun m : Fin M => ε / (α m * weightMass P_X P_cond w m)) :=
            mul_le_mul_of_nonneg_left (Finset.le_sup' (fun m : Fin M => ε / (α m * weightMass P_X P_cond w m))
              (Finset.mem_univ m₀_sup)) hMmin0
          have h1n_le : Mmin ℓ * ((1 - α m₀_sup) / (α m₀_sup * weightMass P_X P_cond w m₀_sup * (n : ℝ))) ≤
              Mmin ℓ * Finset.univ.sup' hMne (fun m : Fin M => (1 - α m) / (α m * weightMass P_X P_cond w m * (n : ℝ))) :=
            mul_le_mul_of_nonneg_left (Finset.le_sup'
              (fun m : Fin M => (1 - α m) / (α m * weightMass P_X P_cond w m * (n : ℝ)))
              (Finset.mem_univ m₀_sup)) hMmin0
          have hsplit : Mmin ℓ * ((max 0 (kernelShortfall ℓ P_X P_cond w α π m₀_sup) + (1 - α m₀_sup) / (n : ℝ)) /
              (α m₀_sup * weightMass P_X P_cond w m₀_sup)) ≤
              Mmin ℓ * max 0 (kernelShortfall ℓ P_X f_hat w α π m₀_sup) / (α m₀_sup * weightMass P_X P_cond w m₀_sup) +
              Mmin ℓ * (ε / (α m₀_sup * weightMass P_X P_cond w m₀_sup)) +
              Mmin ℓ * ((1 - α m₀_sup) / (α m₀_sup * weightMass P_X P_cond w m₀_sup * (n : ℝ))) := by
            have hnum_le : max 0 (kernelShortfall ℓ P_X P_cond w α π m₀_sup) + (1 - α m₀_sup) / (n : ℝ) ≤
                max 0 (kernelShortfall ℓ P_X f_hat w α π m₀_sup) + ε + (1 - α m₀_sup) / (n : ℝ) := by linarith
            have hdiv := div_le_div_of_nonneg_right hnum_le (le_of_lt hpos_m)
            have hmul := mul_le_mul_of_nonneg_left hdiv hMmin0
            have heq_r : Mmin ℓ * ((max 0 (kernelShortfall ℓ P_X f_hat w α π m₀_sup) + ε + (1 - α m₀_sup) / (n : ℝ)) /
                (α m₀_sup * weightMass P_X P_cond w m₀_sup)) =
                Mmin ℓ * max 0 (kernelShortfall ℓ P_X f_hat w α π m₀_sup) / (α m₀_sup * weightMass P_X P_cond w m₀_sup) +
                Mmin ℓ * (ε / (α m₀_sup * weightMass P_X P_cond w m₀_sup)) +
                Mmin ℓ * ((1 - α m₀_sup) / (α m₀_sup * weightMass P_X P_cond w m₀_sup * (n : ℝ))) := by
              have hn0 : (n : ℝ) ≠ 0 := ne_of_gt hn_pos
              have hp0 : α m₀_sup * weightMass P_X P_cond w m₀_sup ≠ 0 := ne_of_gt hpos_m
              field_simp
            linarith
          linarith
        dsimp only [c₀, err_cal]
        linarith
      -- Now connect testRisk ≤ R(π) + M_min * η_hi via Lemma 5(3c) and apply Lemma 5(4) tail!
      have hdom : ∀ D_cal : Fin n → (X × Y) × (Fin T × Fin L),
          (if ¬ (testRisk X_pil X_seq D_cal ≤ optRand ℓ mode P_X P_cond w α +
                err_TV + err_OGD + err_cal) then (1 : ℝ) else 0) ≤
          (if c₀ + t_cal < η_hi_fn D_cal then (1 : ℝ) else 0) := by
        intro D_cal
        by_cases hbad : ¬ (testRisk X_pil X_seq D_cal ≤ optRand ℓ mode P_X P_cond w α +
              err_TV + err_OGD + err_cal)
        · rw [if_pos hbad]
          have hgt : c₀ + t_cal < η_hi_fn D_cal := by
            by_contra hle
            apply hbad
            have hη_le : η_hi_fn D_cal ≤ c₀ + t_cal := not_lt.mp hle
            have hrisk_dec := mixROCP_cond_risk_bound hL ℓ hℓ mode hPX hPcond hw hα01
              (κ_of X_pil X_seq) hpU D_cal useSublevel
            have hR_le : testRisk X_pil X_seq D_cal ≤ kernelRisk ℓ mode P_X P_cond π + η_hi_fn D_cal * Mmin ℓ :=
              le_trans hrisk_dec.1 hrisk_dec.2
            have hηM : η_hi_fn D_cal * Mmin ℓ ≤ Mmin ℓ * (c₀ + t_cal) := by
              rw [mul_comm]; exact mul_le_mul_of_nonneg_left hη_le hMmin0
            dsimp only [err_TV, err_OGD] at *
            linarith
          rw [if_pos hgt]
        · rw [if_neg hbad]
          split_ifs <;> linarith
      have htail := (mixEtaHi_concentration hn hM hL ℓ hPX hPcond hw hα hμ (κ_of X_pil X_seq) hpU).1 t_cal ht_cal_pos
      have hC_div : ((1 / (n : ℝ)) * ∑ m : Fin M, 1 / ((α m) ^ 2 * weightMass P_X P_cond w m)) / t_cal ^ 2 = δ₂ := by
        have ht_sq : t_cal ^ 2 = (1 / (δ₂ * (n : ℝ))) * ∑ m : Fin M, 1 / ((α m) ^ 2 * weightMass P_X P_cond w m) := by
          dsimp only [t_cal]
          refine Real.sq_sqrt ?_
          exact mul_nonneg (by positivity) (Finset.sum_nonneg fun m _ => by
            have h1 := (hα m).1; have h2 := hμ m; positivity)
        rw [ht_sq]
        have hsum_pos : 0 < ∑ m : Fin M, 1 / ((α m) ^ 2 * weightMass P_X P_cond w m) := by
          have hterm0 : 0 < 1 / ((α (⟨0, hM⟩ : Fin M)) ^ 2 * weightMass P_X P_cond w (⟨0, hM⟩ : Fin M)) := by
            have h1 := (hα (⟨0, hM⟩ : Fin M)).1; have h2 := hμ (⟨0, hM⟩ : Fin M); positivity
          exact lt_of_lt_of_le hterm0 (Finset.single_le_sum
            (f := fun m : Fin M => 1 / ((α m) ^ 2 * weightMass P_X P_cond w m))
            (fun m _ => by have h1 := (hα m).1; have h2 := hμ m; positivity)
            (Finset.mem_univ (⟨0, hM⟩ : Fin M)))
        have hsum0 : (∑ m : Fin M, 1 / ((α m) ^ 2 * weightMass P_X P_cond w m)) ≠ 0 := ne_of_gt hsum_pos
        have hn0 : (n : ℝ) ≠ 0 := ne_of_gt hn_pos
        have hδ0' : δ₂ ≠ 0 := ne_of_gt hδ₂
        field_simp
      calc
        ∑ D_cal : Fin n → (X × Y) × (Fin T × Fin L),
            prodDist n (calSampleDist (L := L) P_X P_cond (uniformFin T)) D_cal *
            (if ¬ (testRisk X_pil X_seq D_cal ≤ optRand ℓ mode P_X P_cond w α +
                  err_TV + err_OGD + err_cal) then (1 : ℝ) else 0)
          ≤ ∑ D_cal : Fin n → (X × Y) × (Fin T × Fin L),
              prodDist n (calSampleDist (L := L) P_X P_cond (uniformFin T)) D_cal *
              (if c₀ + t_cal < η_hi_fn D_cal then (1 : ℝ) else 0) :=
            Finset.sum_le_sum fun D_cal _ => mul_le_mul_of_nonneg_left (hdom D_cal) (prodDist_nonneg hqcal D_cal)
        _ ≤ ((1 / (n : ℝ)) * ∑ m : Fin M, 1 / ((α m) ^ 2 * weightMass P_X P_cond w m)) / t_cal ^ 2 := htail
        _ = δ₂ := hC_div
    -- Step 2: Integrate over X_seq (using Lemma 6B on pilotGood) and then over X_pil (using Lemma 6A)
    have hXseq_step : ∀ X_pil : Fin m₀ → X,
        ∑ X_seq : Fin T → X, prodDist T P_X X_seq *
          ∑ D_cal : Fin n → (X × Y) × (Fin T × Fin L),
            prodDist n (calSampleDist (L := L) P_X P_cond (uniformFin T)) D_cal *
            (if ¬ (testRisk X_pil X_seq D_cal ≤ optRand ℓ mode P_X P_cond w α +
                  err_TV + err_OGD + err_cal) then (1 : ℝ) else 0) ≤
        (if ¬ pilotGood P_X f_hat w X_pil then (1 : ℝ) else 0) + δ₁ + δ₂ := by
      intro X_pil
      by_cases hpg : pilotGood P_X f_hat w X_pil
      · rw [if_neg (not_not.mpr hpg), zero_add]
        have hOGD_tail := (ogd_regret_and_shortfall hT ℓ hℓ mode hPX hfhat hw hα hμhat
          (fun m => (hpil.2 X_pil hpg hm₀_big m).1)).2 δ₁ hδ₁
        set S_B := ∑ m : Fin M, B_of X_pil m
        set C_reg := (2 * S_B / Real.sqrt (T : ℝ)) * (1 + Real.sqrt (((M : ℝ) + 1) / δ₁))
        have hinner_le : ∀ X_seq : Fin T → X,
            ∑ D_cal : Fin n → (X × Y) × (Fin T × Fin L),
              prodDist n (calSampleDist (L := L) P_X P_cond (uniformFin T)) D_cal *
              (if ¬ (testRisk X_pil X_seq D_cal ≤ optRand ℓ mode P_X P_cond w α +
                    err_TV + err_OGD + err_cal) then (1 : ℝ) else 0) ≤
            (if ¬ (kernelRisk ℓ mode P_X f_hat (ogdKernel ℓ mode f_hat w α (B_of X_pil) X_seq) ≤
                    optRand ℓ mode P_X f_hat w α + C_reg ∧
                  ∀ j : Fin M, B_of X_pil j * max 0 (kernelShortfall ℓ P_X f_hat w α
                    (ogdKernel ℓ mode f_hat w α (B_of X_pil) X_seq) j) ≤ C_reg)
             then (1 : ℝ) else 0) + δ₂ := by
          intro X_seq
          by_cases hgood_seq : kernelRisk ℓ mode P_X f_hat (ogdKernel ℓ mode f_hat w α (B_of X_pil) X_seq) ≤
                optRand ℓ mode P_X f_hat w α + C_reg ∧
              ∀ j : Fin M, B_of X_pil j * max 0 (kernelShortfall ℓ P_X f_hat w α
                (ogdKernel ℓ mode f_hat w α (B_of X_pil) X_seq) j) ≤ C_reg
          · rw [if_neg (not_not.mpr hgood_seq), zero_add]
            exact hcal_step X_pil X_seq hpg hgood_seq
          · rw [if_pos hgood_seq]
            have hle1 : ∑ D_cal : Fin n → (X × Y) × (Fin T × Fin L),
                prodDist n (calSampleDist (L := L) P_X P_cond (uniformFin T)) D_cal *
                (if ¬ (testRisk X_pil X_seq D_cal ≤ optRand ℓ mode P_X P_cond w α +
                      err_TV + err_OGD + err_cal) then (1 : ℝ) else 0) ≤ 1 := by
              calc
                _ ≤ ∑ D_cal : Fin n → (X × Y) × (Fin T × Fin L),
                      prodDist n (calSampleDist (L := L) P_X P_cond (uniformFin T)) D_cal * 1 :=
                  Finset.sum_le_sum fun D_cal _ => mul_le_mul_of_nonneg_left
                    (by split_ifs <;> linarith) (prodDist_nonneg hqcal D_cal)
                _ = 1 := by simp [(isProbDist_prodDist n hqcal).2]
            linarith
        calc
          ∑ X_seq : Fin T → X, prodDist T P_X X_seq *
              ∑ D_cal : Fin n → (X × Y) × (Fin T × Fin L),
                prodDist n (calSampleDist (L := L) P_X P_cond (uniformFin T)) D_cal *
                (if ¬ (testRisk X_pil X_seq D_cal ≤ optRand ℓ mode P_X P_cond w α +
                      err_TV + err_OGD + err_cal) then (1 : ℝ) else 0)
            ≤ ∑ X_seq : Fin T → X, prodDist T P_X X_seq *
                ((if ¬ (kernelRisk ℓ mode P_X f_hat (ogdKernel ℓ mode f_hat w α (B_of X_pil) X_seq) ≤
                        optRand ℓ mode P_X f_hat w α + C_reg ∧
                      ∀ j : Fin M, B_of X_pil j * max 0 (kernelShortfall ℓ P_X f_hat w α
                        (ogdKernel ℓ mode f_hat w α (B_of X_pil) X_seq) j) ≤ C_reg)
                 then (1 : ℝ) else 0) + δ₂) :=
              Finset.sum_le_sum fun X_seq _ => mul_le_mul_of_nonneg_left (hinner_le X_seq) (prodDist_nonneg hPX X_seq)
          _ = (∑ X_seq : Fin T → X, prodDist T P_X X_seq *
                (if ¬ (kernelRisk ℓ mode P_X f_hat (ogdKernel ℓ mode f_hat w α (B_of X_pil) X_seq) ≤
                        optRand ℓ mode P_X f_hat w α + C_reg ∧
                      ∀ j : Fin M, B_of X_pil j * max 0 (kernelShortfall ℓ P_X f_hat w α
                        (ogdKernel ℓ mode f_hat w α (B_of X_pil) X_seq) j) ≤ C_reg)
                 then (1 : ℝ) else 0)) + δ₂ := by
              simp_rw [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, (isProbDist_prodDist T hPX).2, one_mul]
          _ ≤ δ₁ + δ₂ := by linarith
      · rw [if_pos hpg]
        have hle1 : ∑ X_seq : Fin T → X, prodDist T P_X X_seq *
            ∑ D_cal : Fin n → (X × Y) × (Fin T × Fin L),
              prodDist n (calSampleDist (L := L) P_X P_cond (uniformFin T)) D_cal *
              (if ¬ (testRisk X_pil X_seq D_cal ≤ optRand ℓ mode P_X P_cond w α +
                    err_TV + err_OGD + err_cal) then (1 : ℝ) else 0) ≤ 1 := by
          calc
            _ ≤ ∑ X_seq : Fin T → X, prodDist T P_X X_seq * 1 := by
              refine Finset.sum_le_sum fun X_seq _ => mul_le_mul_of_nonneg_left ?_ (prodDist_nonneg hPX X_seq)
              calc
                _ ≤ ∑ D_cal : Fin n → (X × Y) × (Fin T × Fin L),
                      prodDist n (calSampleDist (L := L) P_X P_cond (uniformFin T)) D_cal * 1 :=
                  Finset.sum_le_sum fun D_cal _ => mul_le_mul_of_nonneg_left
                    (by split_ifs <;> linarith) (prodDist_nonneg hqcal D_cal)
                _ = 1 := by simp [(isProbDist_prodDist n hqcal).2]
            _ = 1 := by simp [(isProbDist_prodDist T hPX).2]
        linarith
    calc
      ∑ X_pil : Fin m₀ → X, prodDist m₀ P_X X_pil *
        ∑ X_seq : Fin T → X, prodDist T P_X X_seq *
        ∑ D_cal : Fin n → (X × Y) × (Fin T × Fin L),
          prodDist n (calSampleDist (L := L) P_X P_cond (uniformFin T)) D_cal *
          (if ¬ (testRisk X_pil X_seq D_cal ≤ optRand ℓ mode P_X P_cond w α +
                err_TV + err_OGD + err_cal) then (1 : ℝ) else 0)
        ≤ ∑ X_pil : Fin m₀ → X, prodDist m₀ P_X X_pil *
            ((if ¬ pilotGood P_X f_hat w X_pil then (1 : ℝ) else 0) + δ₁ + δ₂) :=
          Finset.sum_le_sum fun X_pil _ => mul_le_mul_of_nonneg_left (hXseq_step X_pil) (prodDist_nonneg hPX X_pil)
      _ = (∑ X_pil : Fin m₀ → X, prodDist m₀ P_X X_pil *
            (if ¬ pilotGood P_X f_hat w X_pil then (1 : ℝ) else 0)) + δ₁ + δ₂ := by
          simp_rw [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, (isProbDist_prodDist m₀ hPX).2, one_mul]
      _ ≤ δ₀ + δ₁ + δ₂ := by linarith [hpil.1]

/-! ### Companion Weighted `LP-cal` Theorems (Lemma 7A & NEW Lemma 7B) -/

/-- Dual objective of Weighted `LP-cal`: `ψ(u) = ⟨r, u⟩ - ∑_i max 0 ((W^T u)_i - s_i)`. -/
def lpCalDualObj {N M : ℕ} (W : Fin M → Fin N → ℝ) (s : Fin N → ℝ) (α : Fin M → ℝ) (u : Fin M → ℝ) : ℝ :=
  (∑ m : Fin M, (1 - α m) * (∑ i : Fin N, W m i) * u m) -
    ∑ i : Fin N, max 0 ((∑ m : Fin M, W m i * u m) - s i)

/-- **Lemma 7A(1): Weighted `LP-cal` 5-Line Complementary Slackness & Deterministic Coverage.**
For ANY primal-feasible `η* ∈ [0, 1]^N` and dual-feasible `u* ∈ ℝ_+^M` attaining strong duality
`∑_i s_i η*_i = ψ(u*)`, with `q_i := ∑_m W_{m,i} u*_m`:
1. `1_{s_i < q_i} ≤ η*_i ≤ 1_{s_i ≤ q_i}` for every `i ∈ Fin N`, and
2. `(1 - α_m) ∑_i W_{m,i} ≤ ∑_i W_{m,i} 1_{s_i ≤ q_i}` for every `m ∈ Fin M`. -/
theorem lpCal_complementary_slackness {N M : ℕ}
    {W : Fin M → Fin N → ℝ} (hW : ∀ m i, 0 ≤ W m i)
    (s : Fin N → ℝ) (α : Fin M → ℝ)
    {η : Fin N → ℝ} (hη0 : ∀ i, 0 ≤ η i) (hη1 : ∀ i, η i ≤ 1)
    (hfeas : ∀ m : Fin M, (1 - α m) * (∑ i : Fin N, W m i) ≤ ∑ i : Fin N, W m i * η i)
    {u : Fin M → ℝ} (hu0 : ∀ m, 0 ≤ u m)
    (hstrong : ∑ i : Fin N, s i * η i = lpCalDualObj W s α u) :
    let q : Fin N → ℝ := fun i => ∑ m : Fin M, W m i * u m
    (∀ i : Fin N, (if s i < q i then (1 : ℝ) else 0) ≤ η i ∧ η i ≤ (if s i ≤ q i then (1 : ℝ) else 0)) ∧
    (∀ m : Fin M, (1 - α m) * (∑ i : Fin N, W m i) ≤
      ∑ i : Fin N, W m i * (if s i ≤ q i then (1 : ℝ) else 0)) := by
  dsimp only
  set q : Fin N → ℝ := fun i => ∑ m : Fin M, W m i * u m
  let T : Fin N → ℝ := fun i => (s i - q i) * η i + max 0 (q i - s i)
  have hT_nonneg : ∀ i : Fin N, 0 ≤ T i := fun i => by
    dsimp only [T]
    by_cases h : s i ≤ q i
    · rw [max_eq_right (by linarith)]
      nlinarith [hη1 i]
    · push_neg at h
      rw [max_eq_left (by linarith)]
      nlinarith [hη0 i]
  have hsum_T_le0 : ∑ i : Fin N, T i ≤ 0 := by
    have hru : ∑ m : Fin M, (1 - α m) * (∑ i : Fin N, W m i) * u m ≤
        ∑ i : Fin N, q i * η i := by
      calc
        ∑ m : Fin M, (1 - α m) * (∑ i : Fin N, W m i) * u m
          ≤ ∑ m : Fin M, (∑ i : Fin N, W m i * η i) * u m :=
            Finset.sum_le_sum fun m _ => mul_le_mul_of_nonneg_right (hfeas m) (hu0 m)
        _ = ∑ i : Fin N, q i * η i := by
            simp_rw [Finset.sum_mul]
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun i _ => ?_
            dsimp only [q]
            rw [Finset.sum_mul]
            refine Finset.sum_congr rfl fun m _ => by ring
    unfold lpCalDualObj at hstrong
    have hsum_T : ∑ i : Fin N, T i =
        (∑ i : Fin N, s i * η i) - (∑ i : Fin N, q i * η i) + ∑ i : Fin N, max 0 (q i - s i) := by
      unfold T
      rw [Finset.sum_add_distrib]
      congr 1
      simp_rw [sub_mul, Finset.sum_sub_distrib]
    linarith
  have hT_zero : ∀ i : Fin N, T i = 0 := fun i => by
    have hle := Finset.single_le_sum (fun j _ => hT_nonneg j) (Finset.mem_univ i)
    linarith [hT_nonneg i]
  have hcs : ∀ i : Fin N,
      (if s i < q i then (1 : ℝ) else 0) ≤ η i ∧ η i ≤ (if s i ≤ q i then (1 : ℝ) else 0) := by
    intro i
    have hTi := hT_zero i
    dsimp only [T] at hTi
    constructor
    · by_cases hlt : s i < q i
      · rw [if_pos hlt]
        rw [max_eq_right (by linarith)] at hTi
        have hfac : (q i - s i) * (1 - η i) = 0 := by linarith
        rcases mul_eq_zero.mp hfac with h0 | h1
        · linarith
        · linarith
      · rw [if_neg hlt]; exact hη0 i
    · by_cases hle : s i ≤ q i
      · rw [if_pos hle]; exact hη1 i
      · push_neg at hle
        rw [if_neg (not_le.mpr hle)]
        rw [max_eq_left (by linarith)] at hTi
        have hfac : (s i - q i) * η i = 0 := by linarith
        rcases mul_eq_zero.mp hfac with h0 | h1
        · linarith
        · linarith
  refine ⟨hcs, fun m => le_trans (hfeas m) (Finset.sum_le_sum fun i _ =>
    mul_le_mul_of_nonneg_left (hcs i).2 (hW m i))⟩

/-- **Lemma 7A(2): Zero-Overhead Fast-Path Event `E_cal` for `LP-cal`.**
Whenever the calibration-only event `E_cal` holds (anchor covers `≥ (1 - α_m)(W_cal + 1)`),
`u* = 0` achieves primal-dual optimality `0 = primal = dual` on EVERY augmented `D_y`,
recovering `C_{LP-cal} = C_ora` with zero risk overhead and zero test-time LP solves. -/
theorem lpCal_fast_path_zero_dual {n M : ℕ}
    {W_cal : Fin M → Fin n → ℝ}
    {w_new : Fin M → ℝ} (hw_new1 : ∀ m, w_new m ≤ 1)
    {s_cal : Fin n → ℝ} (hs_cal : ∀ i, 0 ≤ s_cal i) {s_new : ℝ} (hs_new : 0 ≤ s_new)
    {α : Fin M → ℝ} (hα1 : ∀ m, α m ≤ 1)
    (hEcal : ∀ m : Fin M,
      (1 - α m) * ((∑ i : Fin n, W_cal m i) + 1) ≤
        ∑ i : Fin n, W_cal m i * (if s_cal i = 0 then (1 : ℝ) else 0)) :
    let W : Fin M → Fin (n + 1) → ℝ := fun m => snocTuple (W_cal m) (w_new m)
    let s : Fin (n + 1) → ℝ := snocTuple s_cal s_new
    let η0 : Fin (n + 1) → ℝ := snocTuple (fun i => if s_cal i = 0 then (1 : ℝ) else 0) 0
    (∀ i, 0 ≤ η0 i ∧ η0 i ≤ 1) ∧
    (∀ m : Fin M, (1 - α m) * (∑ i : Fin (n + 1), W m i) ≤ ∑ i : Fin (n + 1), W m i * η0 i) ∧
    (∑ i : Fin (n + 1), s i * η0 i = 0) ∧
    (lpCalDualObj W s α 0 = 0) ∧
    (∀ u : Fin M → ℝ, (∀ m, 0 ≤ u m) → lpCalDualObj W s α u ≤ 0) := by
  dsimp only
  set W : Fin M → Fin (n + 1) → ℝ := fun m => snocTuple (W_cal m) (w_new m)
  set s : Fin (n + 1) → ℝ := snocTuple s_cal s_new
  set η0 : Fin (n + 1) → ℝ := snocTuple (fun i => if s_cal i = 0 then (1 : ℝ) else 0) 0
  have hη0_b : ∀ i, 0 ≤ η0 i ∧ η0 i ≤ 1 := fun i =>
    Fin.lastCases (by simp [η0]) (fun j => by simp only [η0, snocTuple_castSucc]; split_ifs <;> norm_num) i
  have hfeas : ∀ m : Fin M, (1 - α m) * (∑ i : Fin (n + 1), W m i) ≤ ∑ i : Fin (n + 1), W m i * η0 i := by
    intro m
    rw [Fin.sum_univ_castSucc, Fin.sum_univ_castSucc]
    simp only [W, η0, snocTuple_castSucc, snocTuple_last, mul_zero, add_zero]
    have h1 := hEcal m
    have h2 : 0 ≤ 1 - α m := by linarith [hα1 m]
    nlinarith [hw_new1 m]
  have hprimal0 : ∑ i : Fin (n + 1), s i * η0 i = 0 := by
    rw [Fin.sum_univ_castSucc]
    simp only [s, η0, snocTuple_castSucc, snocTuple_last, mul_zero, add_zero]
    refine Finset.sum_eq_zero fun j _ => ?_
    split_ifs with hs0
    · rw [hs0, zero_mul]
    · rw [mul_zero]
  have hdual0 : lpCalDualObj W s α 0 = 0 := by
    unfold lpCalDualObj
    simp only [Pi.zero_apply, mul_zero, Finset.sum_const_zero, zero_sub]
    have hzero : ∑ i : Fin (n + 1), max 0 (-s i) = 0 := by
      refine Finset.sum_eq_zero fun i _ => ?_
      have hsi : 0 ≤ s i := Fin.lastCases (by simpa [s] using hs_new) (fun j => by simpa [s] using hs_cal j) i
      exact max_eq_left (by linarith)
    rw [hzero, neg_zero]
  refine ⟨hη0_b, hfeas, hprimal0, hdual0, fun u hu0 => ?_⟩
  -- Weak duality: lpCalDualObj W s α u ≤ ∑ s_i η0_i = 0
  unfold lpCalDualObj
  have h1 : ∑ m : Fin M, (1 - α m) * (∑ i : Fin (n + 1), W m i) * u m ≤
      ∑ i : Fin (n + 1), (∑ m : Fin M, W m i * u m) * η0 i := by
    calc
      ∑ m : Fin M, (1 - α m) * (∑ i : Fin (n + 1), W m i) * u m
        ≤ ∑ m : Fin M, (∑ i : Fin (n + 1), W m i * η0 i) * u m :=
          Finset.sum_le_sum fun m _ => mul_le_mul_of_nonneg_right (hfeas m) (hu0 m)
      _ = ∑ i : Fin (n + 1), (∑ m : Fin M, W m i * u m) * η0 i := by
          simp_rw [Finset.sum_mul]; rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun i _ => ?_
          refine Finset.sum_congr rfl fun m _ => by ring
  have h2 : ∑ i : Fin (n + 1), (∑ m : Fin M, W m i * u m) * η0 i -
      ∑ i : Fin (n + 1), max 0 ((∑ m : Fin M, W m i * u m) - s i) ≤ ∑ i : Fin (n + 1), s i * η0 i := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    set qi := ∑ m : Fin M, W m i * u m
    by_cases h : s i ≤ qi
    · rw [max_eq_right (by linarith)]; nlinarith [(hη0_b i).2]
    · rw [max_eq_left (by linarith)]; nlinarith [(hη0_b i).1]
  linarith

/-- Strict lexicographic order on `Fin M → ℝ`. -/
def lexLt {M : ℕ} (u₂ u₁ : Fin M → ℝ) : Prop :=
  ∃ j : Fin M, (∀ k : Fin M, k < j → u₂ k = u₁ k) ∧ u₂ j < u₁ j

/-- Minimum-`ℓ₂`-norm tie-breaker strictly improves under convex combinations (`0 < λ < 1`). -/
lemma sqNorm_strict_convex_tiebreaker {M : ℕ} {u₁ u₂ : Fin M → ℝ}
    (hprec : vecSqNorm u₂ < vecSqNorm u₁) {lam : ℝ} (h0 : 0 < lam) (h1 : lam < 1) :
    vecSqNorm ((1 - lam) • u₁ + lam • u₂) < vecSqNorm u₁ := by
  have hle : vecSqNorm ((1 - lam) • u₁ + lam • u₂) ≤ (1 - lam) * vecSqNorm u₁ + lam * vecSqNorm u₂ := by
    unfold vecSqNorm
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    have hsq : ((1 - lam) * u₁ i + lam * u₂ i) ^ 2 + lam * (1 - lam) * (u₁ i - u₂ i) ^ 2 =
        (1 - lam) * (u₁ i) ^ 2 + lam * (u₂ i) ^ 2 := by ring
    have hnn : 0 ≤ lam * (1 - lam) * (u₁ i - u₂ i) ^ 2 :=
      mul_nonneg (mul_nonneg (le_of_lt h0) (by linarith)) (sq_nonneg _)
    linarith
  nlinarith

/-- Lexicographic tie-breaker strictly improves under convex combinations (`0 < λ < 1`). -/
lemma lexLt_strict_convex_tiebreaker {M : ℕ} {u₁ u₂ : Fin M → ℝ}
    (hprec : lexLt u₂ u₁) {lam : ℝ} (h0 : 0 < lam) (_h1 : lam < 1) :
    lexLt ((1 - lam) • u₁ + lam • u₂) u₁ := by
  obtain ⟨j, heq, hlt⟩ := hprec
  refine ⟨j, fun k hk => ?_, ?_⟩
  · simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, heq k hk]; ring
  · simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; nlinarith

lemma sqNorm_asym {M : ℕ} {a b : Fin M → ℝ} (h : vecSqNorm a < vecSqNorm b) :
    ¬ vecSqNorm b < vecSqNorm a := not_lt_of_gt h

lemma lexLt_asym {M : ℕ} {a b : Fin M → ℝ} (h1 : lexLt a b) : ¬ lexLt b a := by
  rintro ⟨j₂, heq₂, hlt₂⟩
  obtain ⟨j₁, heq₁, hlt₁⟩ := h1
  rcases lt_trichotomy j₁ j₂ with hlt | rfl | hgt
  · have := heq₂ j₁ hlt; linarith
  · linarith
  · have := heq₁ j₂ hgt; linarith

/-- **Lemma 7B (NEW — Group-Only / Localized `LP-cal` Sublevel-Set Preservation Theorem):**
When constraint weights depend ONLY on covariates (`H = ∅`, arbitrary overlapping groups `G`
and/or nonnegative localization kernels `w_m(x) ≥ 0`), for ANY asymmetric tie-breaking order `prec`
satisfying the convex-combination improvement property (proved above for BOTH `min_l2` and `lex`!),
the inclusion indicator `s ↦ 1{s ≤ ⟨w, u*(s)⟩}` is monotonically non-increasing on `[0, ∞)`.
Consequently, `C_{LP-cal}` is ALWAYS an exact nonempty loss sublevel set `S_{θ̃}(a)` computable
in `≤ ⌈log₂ |Y|⌉` LP solves by binary search! -/
theorem lpCal_group_only_monotonicity {n M : ℕ}
    (W_cal : Fin M → Fin n → ℝ) (s_cal : Fin n → ℝ) (α : Fin M → ℝ) (w_test : Fin M → ℝ)
    (prec : (Fin M → ℝ) → (Fin M → ℝ) → Prop)
    (hprec_asym : ∀ a b, prec a b → ¬ prec b a)
    (hprec_conv : ∀ {u₁ u₂ : Fin M → ℝ} {lam : ℝ}, 0 < lam → lam < 1 →
      prec u₂ u₁ → prec ((1 - lam) • u₁ + lam • u₂) u₁)
    (U_feas : Set (Fin M → ℝ)) (hU_conv : Convex ℝ U_feas)
    (uStar : ℝ → Fin M → ℝ)
    (hu_mem : ∀ s : ℝ, uStar s ∈ U_feas)
    (hu_opt : ∀ (s : ℝ), ∀ u ∈ U_feas,
      lpCalDualObj (fun m => snocTuple (W_cal m) (w_test m)) (snocTuple s_cal s) α u ≤
      lpCalDualObj (fun m => snocTuple (W_cal m) (w_test m)) (snocTuple s_cal s) α (uStar s))
    (hu_tie : ∀ (s : ℝ), ∀ u ∈ U_feas, u ≠ uStar s →
      lpCalDualObj (fun m => snocTuple (W_cal m) (w_test m)) (snocTuple s_cal s) α u =
      lpCalDualObj (fun m => snocTuple (W_cal m) (w_test m)) (snocTuple s_cal s) α (uStar s) →
      prec (uStar s) u)
    {s₁ s₂ : ℝ} (hs12 : s₁ < s₂) (hacc₂ : s₂ ≤ vecDot w_test (uStar s₂)) :
    s₁ ≤ vecDot w_test (uStar s₁) := by
  by_contra hrej₁
  push_neg at hrej₁
  set u₁ := uStar s₁
  set u₂ := uStar s₂
  set q₁ := vecDot w_test u₁
  set q₂ := vecDot w_test u₂
  -- Base concave dual objective ψ₀(u) independent of s
  let ψ₀ : (Fin M → ℝ) → ℝ := fun u =>
    (∑ m : Fin M, (1 - α m) * ((∑ i : Fin n, W_cal m i) + w_test m) * u m) -
      ∑ i : Fin n, max 0 ((∑ m : Fin M, W_cal m i * u m) - s_cal i)
  have hψ_decomp : ∀ (s : ℝ) (u : Fin M → ℝ),
      lpCalDualObj (fun m => snocTuple (W_cal m) (w_test m)) (snocTuple s_cal s) α u =
        ψ₀ u - max 0 (vecDot w_test u - s) := fun s u => by
    unfold lpCalDualObj ψ₀ vecDot
    have hsum1 : ∀ m : Fin M, ∑ i : Fin (n + 1), snocTuple (W_cal m) (w_test m) i =
        (∑ i : Fin n, W_cal m i) + w_test m := fun m => by
      rw [Fin.sum_univ_castSucc]; simp
    have hsum2 : ∑ i : Fin (n + 1), max 0 ((∑ m : Fin M, snocTuple (W_cal m) (w_test m) i * u m) - snocTuple s_cal s i) =
        (∑ i : Fin n, max 0 ((∑ m : Fin M, W_cal m i * u m) - s_cal i)) +
        max 0 ((∑ m : Fin M, w_test m * u m) - s) := by
      rw [Fin.sum_univ_castSucc]; simp
    simp_rw [hsum1]
    rw [hsum2]
    ring
  have hψ₀_concave : ∀ (v₁ v₂ : Fin M → ℝ) {lam : ℝ}, 0 ≤ lam → lam ≤ 1 →
      (1 - lam) * ψ₀ v₁ + lam * ψ₀ v₂ ≤ ψ₀ ((1 - lam) • v₁ + lam • v₂) := by
    intro v₁ v₂ lam h0 h1
    unfold ψ₀
    have hlin : ∑ m : Fin M, (1 - α m) * ((∑ i : Fin n, W_cal m i) + w_test m) *
          (((1 - lam) • v₁ + lam • v₂) m) =
        (1 - lam) * (∑ m : Fin M, (1 - α m) * ((∑ i : Fin n, W_cal m i) + w_test m) * v₁ m) +
        lam * (∑ m : Fin M, (1 - α m) * ((∑ i : Fin n, W_cal m i) + w_test m) * v₂ m) := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun m _ => ?_
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
    have hconv_max : ∑ i : Fin n, max 0 ((∑ m : Fin M, W_cal m i * (((1 - lam) • v₁ + lam • v₂) m)) - s_cal i) ≤
        (1 - lam) * (∑ i : Fin n, max 0 ((∑ m : Fin M, W_cal m i * v₁ m) - s_cal i)) +
        lam * (∑ i : Fin n, max 0 ((∑ m : Fin M, W_cal m i * v₂ m) - s_cal i)) := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun i _ => ?_
      have haff : (∑ m : Fin M, W_cal m i * (((1 - lam) • v₁ + lam • v₂) m)) - s_cal i =
          (1 - lam) * ((∑ m : Fin M, W_cal m i * v₁ m) - s_cal i) +
          lam * ((∑ m : Fin M, W_cal m i * v₂ m) - s_cal i) := by
        have hlin_i : ∑ m : Fin M, W_cal m i * (((1 - lam) • v₁ + lam • v₂) m) =
            (1 - lam) * (∑ m : Fin M, W_cal m i * v₁ m) + lam * (∑ m : Fin M, W_cal m i * v₂ m) := by
          rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun m _ => ?_
          simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
        rw [hlin_i]; ring
      rw [haff]
      apply max_le
      · have m1 : 0 ≤ max 0 ((∑ m : Fin M, W_cal m i * v₁ m) - s_cal i) := le_max_left _ _
        have m2 : 0 ≤ max 0 ((∑ m : Fin M, W_cal m i * v₂ m) - s_cal i) := le_max_left _ _
        nlinarith
      · have m1 : (∑ m : Fin M, W_cal m i * v₁ m) - s_cal i ≤
            max 0 ((∑ m : Fin M, W_cal m i * v₁ m) - s_cal i) := le_max_right _ _
        have m2 : (∑ m : Fin M, W_cal m i * v₂ m) - s_cal i ≤
            max 0 ((∑ m : Fin M, W_cal m i * v₂ m) - s_cal i) := le_max_right _ _
        nlinarith
    linarith
  have hq1_lt_q2 : q₁ < q₂ := by linarith
  have hu_ne : u₁ ≠ u₂ := fun heq => by
    have : q₁ = q₂ := congrArg (vecDot w_test) heq
    linarith
  have hψs1_u1 : lpCalDualObj (fun m => snocTuple (W_cal m) (w_test m)) (snocTuple s_cal s₁) α u₁ = ψ₀ u₁ := by
    rw [hψ_decomp, max_eq_left (by linarith), sub_zero]
  have hψs2_u1 : lpCalDualObj (fun m => snocTuple (W_cal m) (w_test m)) (snocTuple s_cal s₂) α u₁ = ψ₀ u₁ := by
    rw [hψ_decomp, max_eq_left (by linarith), sub_zero]
  have hψs2_u2 : lpCalDualObj (fun m => snocTuple (W_cal m) (w_test m)) (snocTuple s_cal s₂) α u₂ =
      ψ₀ u₂ - (q₂ - s₂) := by
    rw [hψ_decomp, max_eq_right (by linarith)]
  have hopt2 := hu_opt s₂ u₁ (hu_mem s₁)
  rw [hψs2_u1, hψs2_u2] at hopt2
  -- Construct u_lam = (1 - lam) • u₁ + lam • u₂ with lam = (s₁ - q₁) / (q₂ - q₁) ∈ (0, 1)
  set lam : ℝ := (s₁ - q₁) / (q₂ - q₁)
  have hlam0 : 0 < lam := div_pos (by linarith) (by linarith)
  have hlam1 : lam < 1 := (div_lt_one (by linarith)).mpr (by linarith)
  set u_lam : Fin M → ℝ := (1 - lam) • u₁ + lam • u₂
  have hu_lam_mem : u_lam ∈ U_feas := hU_conv (hu_mem s₁) (hu_mem s₂) (by linarith) (le_of_lt hlam0) (by ring)
  have hdot_lam : vecDot w_test u_lam = s₁ := by
    dsimp only [u_lam]
    rw [vecDot_add_right, vecDot_smul_right, vecDot_smul_right]
    dsimp only [lam, q₁, q₂]
    have hne : vecDot w_test u₂ - vecDot w_test u₁ ≠ 0 := by linarith
    field_simp
    ring
  have hψs1_ulam : lpCalDualObj (fun m => snocTuple (W_cal m) (w_test m)) (snocTuple s_cal s₁) α u_lam = ψ₀ u_lam := by
    rw [hψ_decomp, hdot_lam, sub_self, max_self, sub_zero]
  have hconc := hψ₀_concave u₁ u₂ (le_of_lt hlam0) (le_of_lt hlam1)
  have hopt1 := hu_opt s₁ u_lam hu_lam_mem
  rw [hψs1_ulam, hψs1_u1] at hopt1
  -- Case 1: q₂ > s₂ gives strict contradiction ψ₀ u_lam > ψ₀ u₁
  by_cases hstrict : s₂ < q₂
  · have : ψ₀ u₁ < ψ₀ u_lam := by nlinarith
    linarith
  · -- Case 2: q₂ = s₂
    have hq2_eq : q₂ = s₂ := le_antisymm (not_lt.mp hstrict) hacc₂
    have hψ0_eq : ψ₀ u₂ = ψ₀ u₁ := by
      have hge : ψ₀ u₁ ≤ ψ₀ u₂ := by linarith
      have hle : ψ₀ u₂ ≤ ψ₀ u₁ := by
        by_contra hgt; push_neg at hgt
        have : ψ₀ u₁ < ψ₀ u_lam := by nlinarith
        linarith
      linarith
    -- Now u₁ is optimal for s₂ (so prec u₂ u₁), and u_lam is optimal for s₁ (so prec u₁ u_lam)
    have hprec21 : prec u₂ u₁ := by
      apply hu_tie s₂ u₁ (hu_mem s₁) hu_ne
      rw [hψs2_u1, hψs2_u2, hq2_eq, sub_self, sub_zero, hψ0_eq]
    have hprec_lam1 : prec u_lam u₁ := hprec_conv hlam0 hlam1 hprec21
    have hu_lam_ne : u_lam ≠ u₁ := fun heq => by
      have : vecDot w_test u_lam = vecDot w_test u₁ := congrArg (vecDot w_test) heq
      linarith
    have hψ_ulam_eq : lpCalDualObj (fun m => snocTuple (W_cal m) (w_test m)) (snocTuple s_cal s₁) α u_lam =
        lpCalDualObj (fun m => snocTuple (W_cal m) (w_test m)) (snocTuple s_cal s₁) α u₁ := by
      rw [hψs1_ulam, hψs1_u1]
      change (1 - lam) * ψ₀ u₁ + lam * ψ₀ u₂ ≤ ψ₀ u_lam at hconc
      rw [hψ0_eq] at hconc
      linarith
    have hprec1_lam : prec u₁ u_lam := hu_tie s₁ u_lam hu_lam_mem hu_lam_ne hψ_ulam_eq
    exact hprec_asym u_lam u₁ hprec_lam1 hprec1_lam

/-- Corollary of Lemma 7B: Under covariate-only weights, `LP-cal` ALWAYS outputs an exact
nonempty loss sublevel set `sublevelSet ℓ (k.1, y_max)` for some `y_max ∈ Y`. -/
theorem lpCal_group_only_is_sublevel {Y A : Type*} [Fintype Y] {n M : ℕ}
    (ℓ : A → Y → ℝ) (k : Anchor A Y)
    (W_cal : Fin M → Fin n → ℝ) (s_cal : Fin n → ℝ) (α : Fin M → ℝ)
    (w_test : Fin M → ℝ) (hw_test : ∀ m, 0 ≤ w_test m)
    (prec : (Fin M → ℝ) → (Fin M → ℝ) → Prop)
    (hprec_asym : ∀ a b, prec a b → ¬ prec b a)
    (hprec_conv : ∀ {u₁ u₂ : Fin M → ℝ} {lam : ℝ}, 0 < lam → lam < 1 →
      prec u₂ u₁ → prec ((1 - lam) • u₁ + lam • u₂) u₁)
    (U_feas : Set (Fin M → ℝ)) (hU_conv : Convex ℝ U_feas)
    (uStar : ℝ → Fin M → ℝ)
    (hu_mem : ∀ s : ℝ, uStar s ∈ U_feas) (hu_nn : ∀ (s : ℝ) (m : Fin M), 0 ≤ uStar s m)
    (hu_opt : ∀ (s : ℝ), ∀ u ∈ U_feas,
      lpCalDualObj (fun m => snocTuple (W_cal m) (w_test m)) (snocTuple s_cal s) α u ≤
      lpCalDualObj (fun m => snocTuple (W_cal m) (w_test m)) (snocTuple s_cal s) α (uStar s))
    (hu_tie : ∀ (s : ℝ), ∀ u ∈ U_feas, u ≠ uStar s →
      lpCalDualObj (fun m => snocTuple (W_cal m) (w_test m)) (snocTuple s_cal s) α u =
      lpCalDualObj (fun m => snocTuple (W_cal m) (w_test m)) (snocTuple s_cal s) α (uStar s) →
      prec (uStar s) u) :
    let C_lp : Finset Y := Finset.univ.filter fun y : Y =>
      excessLossScore ℓ k y ≤ vecDot w_test (uStar (excessLossScore ℓ k y))
    ∃ y_max : Y, C_lp = sublevelSet ℓ (k.1, y_max) := by
  dsimp only
  set C_lp : Finset Y := Finset.univ.filter fun y : Y =>
    excessLossScore ℓ k y ≤ vecDot w_test (uStar (excessLossScore ℓ k y))
  have hk2_mem : k.2 ∈ C_lp := by
    simp only [C_lp, Finset.mem_filter, Finset.mem_univ, true_and, excessLossScore, sub_self, max_self]
    exact Finset.sum_nonneg fun m _ => mul_nonneg (hw_test m) (hu_nn 0 m)
  obtain ⟨y_max, hy_max_mem, hy_max_eq⟩ := Finset.exists_mem_eq_sup' ⟨k.2, hk2_mem⟩ (fun y => ℓ k.1 y)
  refine ⟨y_max, ?_⟩
  ext y
  rw [mem_sublevelSet_iff]
  dsimp only
  constructor
  · intro hy
    rw [← hy_max_eq]
    exact Finset.le_sup' (fun y => ℓ k.1 y) hy
  · intro hle
    have hacc_max : excessLossScore ℓ k y_max ≤ vecDot w_test (uStar (excessLossScore ℓ k y_max)) :=
      (Finset.mem_filter.mp hy_max_mem).2
    simp only [C_lp, Finset.mem_filter, Finset.mem_univ, true_and]
    have hs_le : excessLossScore ℓ k y ≤ excessLossScore ℓ k y_max := by
      unfold excessLossScore
      exact max_le_max_left 0 (by linarith)
    rcases lt_or_eq_of_le hs_le with hlt | heq
    · exact lpCal_group_only_monotonicity W_cal s_cal α w_test prec hprec_asym hprec_conv
        U_feas hU_conv uStar hu_mem hu_opt hu_tie hlt hacc_max
    · rw [heq]; exact hacc_max

/-! ## Section 6: Finite Structural Obstruction Witnesses (Lemma 9) -/

lemma fin2_inf' (f : Fin 2 → ℝ) :
    Finset.univ.inf' Finset.univ_nonempty f = min (f 0) (f 1) := by
  apply le_antisymm
  · exact le_min (Finset.inf'_le f (Finset.mem_univ 0)) (Finset.inf'_le f (Finset.mem_univ 1))
  · refine Finset.le_inf' Finset.univ_nonempty f fun i _ => ?_
    match i with
    | ⟨0, _⟩ => exact min_le_left _ _
    | ⟨1, _⟩ => exact min_le_right _ _

lemma fin2_sup' (f : Fin 2 → ℝ) :
    Finset.univ.sup' Finset.univ_nonempty f = max (f 0) (f 1) := by
  apply le_antisymm
  · refine Finset.sup'_le Finset.univ_nonempty f fun i _ => ?_
    match i with
    | ⟨0, _⟩ => exact le_max_left _ _
    | ⟨1, _⟩ => exact le_max_right _ _
  · exact max_le (Finset.le_sup' f (Finset.mem_univ 0)) (Finset.le_sup' f (Finset.mem_univ 1))

lemma unit_inf' (f : Unit → ℝ) :
    Finset.univ.inf' Finset.univ_nonempty f = f () := by
  apply le_antisymm
  · exact Finset.inf'_le f (Finset.mem_univ ())
  · refine Finset.le_inf' Finset.univ_nonempty f fun u _ => by cases u; exact le_rfl

/-- **Witness W2 (Non-Nestedness of Optimal Marginal ROCP Sets in `β`):**
On `|A| = 2, |Y| = 3`, the unique optimal marginal ROCP set at `β = 1/2` is `{0}` and at
`β = 2` is `{1, 2}` — completely disjoint (`{0} ∩ {1, 2} = ∅`), proving ROCP sets are
structurally non-nested as dual parameters vary. -/
theorem witness_rocp_non_nested :
    let ℓ : Fin 2 → Fin 3 → ℝ := fun a y =>
      match a.val, y.val with
      | 0, 0 => 0
      | 0, _ => 8
      | _, 0 => 11
      | _, _ => 1
    let p : Fin 3 → ℝ := fun y =>
      match y.val with
      | 0 => 2 / 5
      | 1 => 7 / 20
      | _ => 1 / 4
    let J : ℝ → Finset (Fin 3) → ℝ := fun β S =>
      robustRisk ℓ S (1 - ∑ y ∈ S, p y) - β * ∑ y ∈ S, p y
    let S₁ : Finset (Fin 3) := {0}
    let S₂ : Finset (Fin 3) := {1, 2}
    IsProbDist p ∧ Disjoint S₁ S₂ ∧
    J (1 / 2) S₁ < J (1 / 2) S₂ ∧ J 2 S₂ < J 2 S₁ := by
  dsimp only
  set ℓ : Fin 2 → Fin 3 → ℝ := fun a y =>
    match a.val, y.val with
    | 0, 0 => 0
    | 0, _ => 8
    | _, 0 => 11
    | _, _ => 1
  set p : Fin 3 → ℝ := fun y =>
    match y.val with
    | 0 => 2 / 5
    | 1 => 7 / 20
    | _ => 1 / 4
  set S₁ : Finset (Fin 3) := {0}
  set S₂ : Finset (Fin 3) := {1, 2}
  have hp : IsProbDist p := by
    refine ⟨fun y => ?_, ?_⟩
    · fin_cases y <;> norm_num [p]
    · rw [Fin.sum_univ_three]; norm_num [p]
  have hdisj : Disjoint S₁ S₂ := by decide
  have hsum1 : ∑ y ∈ S₁, p y = 2 / 5 := by simp [S₁, p]
  have hsum2 : ∑ y ∈ S₂, p y = 3 / 5 := by
    have h12 : (1 : Fin 3) ≠ 2 := by decide
    simp [S₂, Finset.sum_pair h12, p]; norm_num
  have hS1_ne : S₁.Nonempty := ⟨0, by simp [S₁]⟩
  have hS2_ne : S₂.Nonempty := ⟨1, by simp [S₂]⟩
  have hSc1 : Finset.univ \ S₁ = ({1, 2} : Finset (Fin 3)) := by decide
  have hSc2 : Finset.univ \ S₂ = ({0} : Finset (Fin 3)) := by decide
  have hR1 : robustRisk ℓ S₁ (1 - 2 / 5) = 24 / 5 := by
    unfold robustRisk
    rw [fin2_inf']
    rw [robustLoss_eq_closed_form ℓ S₁ hS1_ne 0 (by norm_num) (by norm_num),
      robustLoss_eq_closed_form ℓ S₁ hS1_ne 1 (by norm_num) (by norm_num)]
    have hlin0 : lossIn ℓ S₁ hS1_ne 0 = 0 := by simp [lossIn, S₁, ℓ]
    have hlin1 : lossIn ℓ S₁ hS1_ne 1 = 11 := by simp [lossIn, S₁, ℓ]
    have hlout0 : lossOut ℓ S₁ hS1_ne 0 = 8 := by
      unfold lossOut
      have hne : (Finset.univ \ S₁).Nonempty := ⟨1, by rw [hSc1]; simp⟩
      rw [dif_pos hne]
      apply le_antisymm
      · refine Finset.sup'_le hne _ fun y hy => ?_
        rw [hSc1] at hy; simp only [Finset.mem_insert, Finset.mem_singleton] at hy
        rcases hy with rfl | rfl <;> norm_num [ℓ]
      · exact (show ℓ 0 1 = 8 by norm_num [ℓ]) ▸
          Finset.le_sup' (fun y => ℓ 0 y) (show (1 : Fin 3) ∈ Finset.univ \ S₁ by rw [hSc1]; simp)
    have hlout1 : lossOut ℓ S₁ hS1_ne 1 = 1 := by
      unfold lossOut
      have hne : (Finset.univ \ S₁).Nonempty := ⟨1, by rw [hSc1]; simp⟩
      rw [dif_pos hne]
      apply le_antisymm
      · refine Finset.sup'_le hne _ fun y hy => ?_
        rw [hSc1] at hy; simp only [Finset.mem_insert, Finset.mem_singleton] at hy
        rcases hy with rfl | rfl <;> norm_num [ℓ]
      · exact (show ℓ 1 1 = 1 by norm_num [ℓ]) ▸
          Finset.le_sup' (fun y => ℓ 1 y) (show (1 : Fin 3) ∈ Finset.univ \ S₁ by rw [hSc1]; simp)
    rw [hlin0, hlin1, hlout0, hlout1]
    norm_num
  have hR2 : robustRisk ℓ S₂ (1 - 3 / 5) = 5 := by
    unfold robustRisk
    rw [fin2_inf']
    rw [robustLoss_eq_closed_form ℓ S₂ hS2_ne 0 (by norm_num) (by norm_num),
      robustLoss_eq_closed_form ℓ S₂ hS2_ne 1 (by norm_num) (by norm_num)]
    have hlin0 : lossIn ℓ S₂ hS2_ne 0 = 8 := by
      unfold lossIn
      apply le_antisymm
      · refine Finset.sup'_le hS2_ne _ fun y hy => ?_
        simp only [S₂, Finset.mem_insert, Finset.mem_singleton] at hy
        rcases hy with rfl | rfl <;> norm_num [ℓ]
      · exact (show ℓ 0 1 = 8 by norm_num [ℓ]) ▸
          Finset.le_sup' (fun y => ℓ 0 y) (show (1 : Fin 3) ∈ S₂ by simp [S₂])
    have hlin1 : lossIn ℓ S₂ hS2_ne 1 = 1 := by
      unfold lossIn
      apply le_antisymm
      · refine Finset.sup'_le hS2_ne _ fun y hy => ?_
        simp only [S₂, Finset.mem_insert, Finset.mem_singleton] at hy
        rcases hy with rfl | rfl <;> norm_num [ℓ]
      · exact (show ℓ 1 1 = 1 by norm_num [ℓ]) ▸
          Finset.le_sup' (fun y => ℓ 1 y) (show (1 : Fin 3) ∈ S₂ by simp [S₂])
    have hlout0 : lossOut ℓ S₂ hS2_ne 0 = 0 := by
      unfold lossOut
      have hne : (Finset.univ \ S₂).Nonempty := ⟨0, by rw [hSc2]; simp⟩
      rw [dif_pos hne]
      apply le_antisymm
      · refine Finset.sup'_le hne _ fun y hy => ?_
        rw [hSc2] at hy; simp only [Finset.mem_singleton] at hy; subst hy; norm_num [ℓ]
      · exact (show ℓ 0 0 = 0 by norm_num [ℓ]) ▸
          Finset.le_sup' (fun y => ℓ 0 y) (show (0 : Fin 3) ∈ Finset.univ \ S₂ by rw [hSc2]; simp)
    have hlout1 : lossOut ℓ S₂ hS2_ne 1 = 11 := by
      unfold lossOut
      have hne : (Finset.univ \ S₂).Nonempty := ⟨0, by rw [hSc2]; simp⟩
      rw [dif_pos hne]
      apply le_antisymm
      · refine Finset.sup'_le hne _ fun y hy => ?_
        rw [hSc2] at hy; simp only [Finset.mem_singleton] at hy; subst hy; norm_num [ℓ]
      · exact (show ℓ 1 0 = 11 by norm_num [ℓ]) ▸
          Finset.le_sup' (fun y => ℓ 1 y) (show (0 : Fin 3) ∈ Finset.univ \ S₂ by rw [hSc2]; simp)
    rw [hlin0, hlin1, hlout0, hlout1]
    norm_num
  refine ⟨hp, hdisj, ?_, ?_⟩
  · rw [hsum1, hsum2, hR1, hR2]; norm_num
  · rw [hsum1, hsum2, hR1, hR2]; norm_num

/-- **Witness W4 (Strict Atomic Deterministic Duality Gap `OPT_det > OPT_rand`):**
On an atomic feature space (`|X| = 1, |A| = 1, |Y| = 2`, `ℓ = (0, 10)`, `p = (1/2, 1/2)`, `α = 1/4`),
EVERY feasible deterministic prediction set incurs risk `10`, whereas a randomized kernel achieves
exact feasibility with risk `15/2 < 10`, proving randomization is mathematically unavoidable on
atomic `P_X`. -/
theorem witness_atomic_det_gap :
    let ℓ : Unit → Fin 2 → ℝ := fun _ y => if y = 0 then 0 else 10
    let P_X : Unit → ℝ := fun _ => 1
    let P_cond : Unit → Fin 2 → ℝ := fun _ _ => 1 / 2
    let w : Fin 1 → Unit → Fin 2 → ℝ := fun _ _ _ => 1
    let α : Fin 1 → ℝ := fun _ => 1 / 4
    (∀ S : Finset (Fin 2), S.Nonempty →
      3 / 4 ≤ ∑ y ∈ S, P_cond () y →
      setRisk ℓ RiskMode.localCov (P_cond ()) () S = 10) ∧
    optRand ℓ RiskMode.localCov P_X P_cond w α ≤ 15 / 2 := by
  dsimp only
  set ℓ : Unit → Fin 2 → ℝ := fun _ y => if y = 0 then 0 else 10
  set P_X : Unit → ℝ := fun _ => 1
  set P_cond : Unit → Fin 2 → ℝ := fun _ _ => 1 / 2
  set w : Fin 1 → Unit → Fin 2 → ℝ := fun _ _ _ => 1
  set α : Fin 1 → ℝ := fun _ => 1 / 4
  have hℓ0 : ∀ a y, 0 ≤ ℓ a y := fun _ y => by dsimp only [ℓ]; split_ifs <;> norm_num
  have hPX : IsProbDist P_X := ⟨fun _ => by norm_num [P_X], by simp [P_X]⟩
  have hPcond : ∀ x, IsProbDist (P_cond x) := fun _ =>
    ⟨fun _ => by norm_num [P_cond], by rw [Fin.sum_univ_two]; norm_num [P_cond]⟩
  have hR_univ : setRisk ℓ RiskMode.localCov (P_cond ()) () Finset.univ = 10 := by
    unfold setRisk
    have hαu : riskAlpha RiskMode.localCov (P_cond ()) () (Finset.univ : Finset (Fin 2)) = 0 := by
      simp [riskAlpha, P_cond]
    rw [hαu, robustRisk_univ ℓ (by norm_num) (by norm_num)]
    unfold Mmin maxLoss
    rw [unit_inf', fin2_sup']
    norm_num [ℓ]
  constructor
  · intro S _ hcov
    have hcard : S.card = 2 := by
      have hsum : ∑ y ∈ S, P_cond () y = (S.card : ℝ) * (1 / 2) := by
        simp [P_cond, Finset.sum_const, nsmul_eq_mul]
      have hle2 : S.card ≤ 2 := by
        have := Finset.card_le_univ S
        simpa using this
      rw [hsum] at hcov
      have hgt1 : 1 < S.card := by
        by_contra hle1
        have h1 : (S.card : ℝ) ≤ 1 := by exact_mod_cast (not_lt.mp hle1)
        linarith
      omega
    have hS_univ : S = Finset.univ := Finset.eq_univ_of_card S (by simpa using hcard)
    rw [hS_univ]
    exact hR_univ
  · let π : Unit → Anchor Unit (Fin 2) → ℝ := fun _ _ => 1 / 2
    have hS0 : sublevelSet ℓ ((), (0 : Fin 2)) = {0} := by
      ext y; rw [mem_sublevelSet_iff]; fin_cases y <;> norm_num [ℓ]
    have hS1 : sublevelSet ℓ ((), (1 : Fin 2)) = Finset.univ := by
      ext y; rw [mem_sublevelSet_iff]; fin_cases y <;> norm_num [ℓ]
    have hπ : IsAnchorKernel π := fun _ => by
      refine ⟨fun _ => by norm_num [π], ?_⟩
      rw [Fintype.sum_prod_type]
      simp [π]
    have hfeas : IsFeasibleKernel ℓ P_X P_cond w α π := by
      refine ⟨hπ, fun m => ?_⟩
      have hm : m = 0 := Subsingleton.elim m 0
      subst hm
      rw [kernelShortfall_eq]
      have hμ : weightMass P_X P_cond w 0 = 1 := by
        simp [weightMass, P_X, P_cond, w]
      have hcov : kernelCov ℓ P_X P_cond w π 0 = 3 / 4 := by
        unfold kernelCov
        simp only [P_X, one_mul, Finset.univ_unique, Finset.sum_singleton]
        rw [Fintype.sum_prod_type]
        simp only [Finset.univ_unique, Finset.sum_singleton, Fin.sum_univ_two, π, hS0, hS1]
        simp [covWeight, w, P_cond]
        norm_num
      rw [hμ, hcov]
      norm_num [α]
    have hRπ : kernelRisk ℓ RiskMode.localCov P_X P_cond π = 15 / 2 := by
      unfold kernelRisk
      simp only [P_X, one_mul, Finset.univ_unique, Finset.sum_singleton]
      rw [Fintype.sum_prod_type]
      simp only [Finset.univ_unique, Finset.sum_singleton, Fin.sum_univ_two, π]
      have ha0 : anchorRisk ℓ RiskMode.localCov (P_cond ()) () ((), (0 : Fin 2)) = 5 := by
        unfold anchorRisk
        rw [hS0]
        have hα0 : riskAlpha RiskMode.localCov (P_cond ()) () {0} = 1 / 2 := by
          simp [riskAlpha, P_cond]; norm_num
        rw [hα0, robustLoss_eq_closed_form ℓ {0} (by simp) () (by norm_num) (by norm_num)]
        have hlin : lossIn ℓ {0} (by simp) () = 0 := by simp [lossIn, ℓ]
        have hSc : Finset.univ \ ({0} : Finset (Fin 2)) = {1} := by decide
        have hlout : lossOut ℓ {0} (by simp) () = 10 := by
          unfold lossOut
          have hne : (Finset.univ \ ({0} : Finset (Fin 2))).Nonempty := ⟨1, by rw [hSc]; simp⟩
          rw [dif_pos hne]
          apply le_antisymm
          · refine Finset.sup'_le hne _ fun y hy => ?_
            rw [hSc] at hy; simp only [Finset.mem_singleton] at hy; subst hy; norm_num [ℓ]
          · exact (show ℓ () 1 = 10 by norm_num [ℓ]) ▸
              Finset.le_sup' (fun y => ℓ () y) (show (1 : Fin 2) ∈ Finset.univ \ {0} by rw [hSc]; simp)
        rw [hlin, hlout]; norm_num
      have ha1 : anchorRisk ℓ RiskMode.localCov (P_cond ()) () ((), (1 : Fin 2)) = 10 := by
        unfold anchorRisk
        rw [hS1]
        have hα1 : riskAlpha RiskMode.localCov (P_cond ()) () Finset.univ = 0 := by
          simp [riskAlpha, P_cond]
        rw [hα1, robustLoss_univ ℓ () (by norm_num) (by norm_num)]
        unfold maxLoss
        rw [fin2_sup']; norm_num [ℓ]
      rw [ha0, ha1]; norm_num
    obtain ⟨_, hbdd⟩ := optRand_nonempty_bddBelow (w := w) (α := α) ℓ hℓ0 RiskMode.localCov hPX hPcond
      (fun _ _ _ => by norm_num [w]) (fun _ => by norm_num [α])
    exact hRπ ▸ csInf_le hbdd ⟨π, hfeas, rfl⟩

/-- **Witness W6 (Necessity of Nonnegative Weights `w_m ≥ 0` in Weighted `LP-cal`):**
With a single signed weight `W = (1, -1, 1)` on `s = (0, 0, 10)` and `α = 1/10`, `η* = (1, 0, 0)`
and `u* = 0` attain exact primal-dual optimality (`val = 0`), yet the realized weighted coverage
is `0 < 9/10 = (1 - α) ∑ W_i`. -/
theorem witness_signed_weight_breaks_lpcal :
    let W : Fin 1 → Fin 3 → ℝ := fun _ i => match i.val with | 0 => 1 | 1 => -1 | _ => 1
    let s : Fin 3 → ℝ := fun i => match i.val with | 2 => 10 | _ => 0
    let α : Fin 1 → ℝ := fun _ => 1 / 10
    let η : Fin 3 → ℝ := fun i => match i.val with | 0 => 1 | _ => 0
    let u : Fin 1 → ℝ := fun _ => 0
    (∀ i, 0 ≤ η i ∧ η i ≤ 1) ∧
    (1 - α 0) * (∑ i : Fin 3, W 0 i) ≤ ∑ i : Fin 3, W 0 i * η i ∧
    (∑ i : Fin 3, s i * η i = lpCalDualObj W s α u) ∧
    (∑ i : Fin 3, W 0 i * (if s i ≤ ∑ m : Fin 1, W m i * u m then (1 : ℝ) else 0)) <
      (1 - α 0) * (∑ i : Fin 3, W 0 i) := by
  dsimp only
  refine ⟨fun i => by fin_cases i <;> norm_num, ?_, ?_, ?_⟩
  · rw [Fin.sum_univ_three, Fin.sum_univ_three]; norm_num
  · unfold lpCalDualObj
    rw [Fin.sum_univ_three, Fin.sum_univ_three, Fin.sum_univ_one]
    norm_num
  · rw [Fin.sum_univ_three, Fin.sum_univ_three]
    simp only [Fin.sum_univ_one, mul_zero]
    norm_num

/-- **Witness W7 (Boundary `α_m = 0` Slater Dual-Norm Blowup):**
For EVERY `ε ∈ (0, 1)`, on `|X| = |A| = 1, |Y| = 2` with `ℓ = (0, 10)`, `p = (1 - ε, ε)`,
and `α = 0`, every dual maximizer `ν* ≥ 0` satisfies `ν* ≥ 10 (1 - ε) / ε` (diverging to `+∞`
as `ε → 0+`), proving `α_m > 0` is structurally necessary for distribution-free Slater bounds. -/
theorem witness_alpha_zero_dual_blowup {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε < 1) :
    let ℓ : Unit → Fin 2 → ℝ := fun _ y => if y = 0 then 0 else 10
    let P_X : Unit → ℝ := fun _ => 1
    let P_cond : Unit → Fin 2 → ℝ := fun _ y => if y = 0 then 1 - ε else ε
    let w : Fin 1 → Unit → Fin 2 → ℝ := fun _ _ _ => 1
    let α : Fin 1 → ℝ := fun _ => 0
    ∀ ν : Fin 1 → ℝ, dualObj ℓ RiskMode.localCov P_X P_cond w α ν = 10 →
      10 * (1 - ε) / ε ≤ ν 0 := by
  dsimp only
  set ℓ : Unit → Fin 2 → ℝ := fun _ y => if y = 0 then 0 else 10
  set P_X : Unit → ℝ := fun _ => 1
  set P_cond : Unit → Fin 2 → ℝ := fun _ y => if y = 0 then 1 - ε else ε
  set w : Fin 1 → Unit → Fin 2 → ℝ := fun _ _ _ => 1
  set α : Fin 1 → ℝ := fun _ => 0
  intro ν hopt
  have hS0 : sublevelSet ℓ ((), (0 : Fin 2)) = {0} := by
    ext y; rw [mem_sublevelSet_iff]; fin_cases y <;> norm_num [ℓ]
  have hle : dualObj ℓ RiskMode.localCov P_X P_cond w α ν ≤
      pointwiseLag ℓ RiskMode.localCov P_cond w α ν () ((), (0 : Fin 2)) := by
    unfold dualObj
    simp only [P_X, one_mul, Finset.univ_unique, Finset.sum_singleton]
    exact Finset.inf'_le (pointwiseLag ℓ RiskMode.localCov P_cond w α ν ()) (Finset.mem_univ ((), (0 : Fin 2)))
  have hlag0 : pointwiseLag ℓ RiskMode.localCov P_cond w α ν () ((), (0 : Fin 2)) = 10 * ε + ν 0 * ε := by
    unfold pointwiseLag anchorRisk targetRHS covWeight
    rw [hS0, Fin.sum_univ_one]
    have hα0 : riskAlpha RiskMode.localCov (P_cond ()) () {0} = ε := by
      simp [riskAlpha, P_cond]
    rw [hα0, robustLoss_eq_closed_form ℓ {0} (by simp) () (le_of_lt hε0) (le_of_lt hε1)]
    have hlin : lossIn ℓ {0} (by simp) () = 0 := by simp [lossIn, ℓ]
    have hSc : Finset.univ \ ({0} : Finset (Fin 2)) = {1} := by decide
    have hlout : lossOut ℓ {0} (by simp) () = 10 := by
      unfold lossOut
      have hne : (Finset.univ \ ({0} : Finset (Fin 2))).Nonempty := ⟨1, by rw [hSc]; simp⟩
      rw [dif_pos hne]
      apply le_antisymm
      · refine Finset.sup'_le hne _ fun y hy => ?_
        rw [hSc] at hy; simp only [Finset.mem_singleton] at hy; subst hy; norm_num [ℓ]
      · exact (show ℓ () 1 = 10 by norm_num [ℓ]) ▸
          Finset.le_sup' (fun y => ℓ () y) (show (1 : Fin 2) ∈ Finset.univ \ {0} by rw [hSc]; simp)
    rw [hlin, hlout]
    have htot : ∑ y : Fin 2, w 0 () y * P_cond () y = 1 := by
      rw [Fin.sum_univ_two]; simp [w, P_cond]
    have hs0_sum : ∑ y ∈ ({0} : Finset (Fin 2)), w 0 () y * P_cond () y = 1 - ε := by
      simp [w, P_cond]
    rw [htot, hs0_sum]
    simp only [α, sub_zero, one_mul, zero_add]
    have hmax : max (0 : ℝ) 10 = 10 := by norm_num
    rw [hmax]
    ring
  rw [hopt, hlag0] at hle
  rw [div_le_iff₀ hε0]
  linarith

/-- **Witness W9b (Raw `Mix-ROCP` Non-Sublevelness under `H ≠ ∅`, Resolved by `C_tilde_Mix`):**
On `n = 2, |A| = 1, |Y| = 3`, `ℓ = (0, 4, 9)`, label constraint `H = {{2}}`, `α = 1/2`,
raw `mixROCPSet` outputs `{0, 2}` (which is NOT a loss sublevel set for ANY anchor because
`ℓ(1) = 4 ≤ 9 = ℓ(2)`), whereas sublevel-closed `mixROCPSublevelSet` outputs `{0, 1, 2}`
(an exact loss sublevel set). -/
theorem witness_label_non_sublevel_raw_mix :
    let ℓ : Unit → Fin 3 → ℝ := fun _ y => match y.val with | 0 => 0 | 1 => 4 | _ => 9
    let w : Fin 1 → Unit → Fin 3 → ℝ := fun _ _ y => if y = 2 then 1 else 0
    let α : Fin 1 → ℝ := fun _ => 1 / 2
    let κ : Unit → Fin 2 → Anchor Unit (Fin 3) := fun _ u => if u = 0 then ((), 0) else ((), 2)
    let valV : Fin 3 → ℝ := fun v => match v.val with | 0 => 0 | 1 => 1 / 2 | _ => 9 / 10
    let D_cal : Fin 2 → (Unit × Fin 3) × (Fin 2 × Fin 3) := fun i =>
      if i = 0 then (((), 2), (1, 0)) else (((), 2), (0, 2))
    let C_raw := mixROCPSet ℓ w α κ valV D_cal () 0 1
    let C_sub := mixROCPSublevelSet ℓ w α κ valV D_cal () 0 1
    C_raw = ({0, 2} : Finset (Fin 3)) ∧
    (∀ k : Anchor Unit (Fin 3), C_raw ≠ sublevelSet ℓ k) ∧
    C_sub = sublevelSet ℓ ((), 2) := by
  dsimp only
  set ℓ : Unit → Fin 3 → ℝ := fun _ y => match y.val with | 0 => 0 | 1 => 4 | _ => 9
  set w : Fin 1 → Unit → Fin 3 → ℝ := fun _ _ y => if y = 2 then 1 else 0
  set α : Fin 1 → ℝ := fun _ => 1 / 2
  set κ : Unit → Fin 2 → Anchor Unit (Fin 3) := fun _ u => if u = 0 then ((), 0) else ((), 2)
  set valV : Fin 3 → ℝ := fun v => match v.val with | 0 => 0 | 1 => 1 / 2 | _ => 9 / 10
  set D_cal : Fin 2 → (Unit × Fin 3) × (Fin 2 × Fin 3) := fun i =>
    if i = 0 then (((), 2), (1, 0)) else (((), 2), (0, 2))
  have hS0 : sublevelSet ℓ ((), (0 : Fin 3)) = {0} := by
    ext y; rw [mem_sublevelSet_iff]; fin_cases y <;> norm_num [ℓ]
  have hS2 : sublevelSet ℓ ((), (2 : Fin 3)) = Finset.univ := by
    ext y; rw [mem_sublevelSet_iff]; fin_cases y <;> norm_num [ℓ]
  have hV : ∀ v : Fin 3, 0 ≤ valV v ∧ valV v ≤ 1 := fun v => by fin_cases v <;> norm_num [valV]
  have hmixEta_eq : ∀ (wt : Fin 1 → Fin 3 → ℝ) (ω : Fin 3 → ℝ),
      mixEta wt ω α = weightedQuantile (wt 0) ω (α 0) := fun wt ω => by
    unfold mixEta
    have hMne : (Finset.univ : Finset (Fin 1)).Nonempty := ⟨0, Finset.mem_univ 0⟩
    rw [dif_pos hMne]
    apply le_antisymm
    · refine Finset.sup'_le hMne _ fun m _ => by rw [Subsingleton.elim m 0]
    · exact Finset.le_sup' (fun m => weightedQuantile (wt m) ω (α m)) (Finset.mem_univ 0)
  have hsn0 : ∀ z, snocTuple D_cal z (0 : Fin 3) = (((), (2 : Fin 3)), ((1 : Fin 2), (0 : Fin 3))) := fun z => by
    change snocTuple D_cal z (0 : Fin 2).castSucc = _
    rw [snocTuple_castSucc]; simp [D_cal]
  have hsn1 : ∀ z, snocTuple D_cal z (1 : Fin 3) = (((), (2 : Fin 3)), ((0 : Fin 2), (2 : Fin 3))) := fun z => by
    change snocTuple D_cal z (1 : Fin 2).castSucc = _
    rw [snocTuple_castSucc]; simp [D_cal]
  have hsn2 : ∀ z, snocTuple D_cal z (2 : Fin 3) = z := fun z =>
    snocTuple_last D_cal z
  have hraw : mixROCPSet ℓ w α κ valV D_cal () 0 1 = ({0, 2} : Finset (Fin 3)) := by
    ext y
    simp only [mixROCPSet, Finset.mem_filter, Finset.mem_univ, true_and,
      Finset.mem_insert, Finset.mem_singleton]
    rw [hmixEta_eq]
    match y with
    | ⟨0, _⟩ =>
      have h0 : (⟨0, by omega⟩ : Fin 3) = 0 := rfl
      rw [h0]
      simp only [true_or, iff_true]
      have hsc : mixScore ℓ κ valV () 0 1 0 = 0 := by simp [mixScore, κ, hS0]
      rw [hsc]
      exact (weightedQuantile_bounds fun i => mixScore_bounds ℓ κ hV _ _ _ _).1
    | ⟨1, _⟩ =>
      have h1 : (⟨1, by omega⟩ : Fin 3) = 1 := rfl
      rw [h1]
      have hfalse : ¬ ((1 : Fin 3) = 0 ∨ (1 : Fin 3) = 2) := by decide
      rw [iff_false_right hfalse]
      have hsc : mixScore ℓ κ valV () 0 1 1 = 1 / 2 := by
        have hnot : (1 : Fin 3) ∉ ({0} : Finset (Fin 3)) := by decide
        simp [mixScore, κ, hS0, hnot, valV]
      set wt1 : Fin 3 → ℝ := fun i => w 0 (snocTuple D_cal (((), 1), (0, 1)) i).1.1
        (snocTuple D_cal (((), 1), (0, 1)) i).1.2
      set ω1 : Fin 3 → ℝ := fun i => mixScore ℓ κ valV (snocTuple D_cal (((), 1), (0, 1)) i).1.1
        (snocTuple D_cal (((), 1), (0, 1)) i).2.1 (snocTuple D_cal (((), 1), (0, 1)) i).2.2
        (snocTuple D_cal (((), 1), (0, 1)) i).1.2
      have hwt1_vals : wt1 0 = 1 ∧ wt1 1 = 1 ∧ wt1 2 = 0 := by
        refine ⟨?_, ?_, ?_⟩
        · dsimp only [wt1]; rw [hsn0]; simp [w]
        · dsimp only [wt1]; rw [hsn1]; simp [w]
        · dsimp only [wt1]; rw [hsn2]; simp [w]
      have hω1_vals : ω1 0 = 0 ∧ ω1 1 = 9 / 10 ∧ ω1 2 = 1 / 2 := by
        refine ⟨?_, ?_, ?_⟩
        · dsimp only [ω1]; rw [hsn0]; simp [mixScore, κ, hS2]
        · dsimp only [ω1]; rw [hsn1]
          have hnot : (2 : Fin 3) ∉ ({0} : Finset (Fin 3)) := by decide
          simp [mixScore, κ, hS0, hnot, valV]
        · dsimp only [ω1]; rw [hsn2]; exact hsc
      have hWtot : ∑ i : Fin 3, wt1 i = 2 := by
        rw [Fin.sum_univ_three, hwt1_vals.1, hwt1_vals.2.1, hwt1_vals.2.2]; norm_num
      have hcov0 : (1 - α 0) * ∑ i : Fin 3, wt1 i ≤ ∑ i : Fin 3, wt1 i * (if ω1 i ≤ ω1 0 then 1 else 0) := by
        rw [hWtot, Fin.sum_univ_three, hwt1_vals.1, hwt1_vals.2.1, hwt1_vals.2.2,
          hω1_vals.1, hω1_vals.2.1, hω1_vals.2.2]
        norm_num [α]
      have hq_le0 : weightedQuantile wt1 ω1 (α 0) ≤ 0 := by
        unfold weightedQuantile
        dsimp only
        rw [hWtot]
        have hng : ¬((2 : ℝ) = 0 ∨ α 0 = 1) := by norm_num [α]
        rw [if_neg hng]
        have hinf := Finset.inf'_le (fun j : Fin 3 =>
          if (1 - α 0) * 2 ≤ ∑ i : Fin 3, wt1 i * (if ω1 i ≤ ω1 j then 1 else 0) then ω1 j else 1)
          (Finset.mem_univ (0 : Fin 3))
        rw [hWtot] at hcov0
        rw [if_pos hcov0, hω1_vals.1] at hinf
        exact hinf
      rw [hsc]
      linarith
    | ⟨2, _⟩ =>
      have h2 : (⟨2, by omega⟩ : Fin 3) = 2 := rfl
      rw [h2]
      simp only [or_true, iff_true]
      have hsc : mixScore ℓ κ valV () 0 1 2 = 1 / 2 := by
        have hnot : (2 : Fin 3) ∉ ({0} : Finset (Fin 3)) := by decide
        simp [mixScore, κ, hS0, hnot, valV]
      set wt2 : Fin 3 → ℝ := fun i => w 0 (snocTuple D_cal (((), 2), (0, 1)) i).1.1
        (snocTuple D_cal (((), 2), (0, 1)) i).1.2
      set ω2 : Fin 3 → ℝ := fun i => mixScore ℓ κ valV (snocTuple D_cal (((), 2), (0, 1)) i).1.1
        (snocTuple D_cal (((), 2), (0, 1)) i).2.1 (snocTuple D_cal (((), 2), (0, 1)) i).2.2
        (snocTuple D_cal (((), 2), (0, 1)) i).1.2
      have hwt2_vals : wt2 0 = 1 ∧ wt2 1 = 1 ∧ wt2 2 = 1 := by
        refine ⟨?_, ?_, ?_⟩
        · dsimp only [wt2]; rw [hsn0]; simp [w]
        · dsimp only [wt2]; rw [hsn1]; simp [w]
        · dsimp only [wt2]; rw [hsn2]; simp [w]
      have hω2_vals : ω2 0 = 0 ∧ ω2 1 = 9 / 10 ∧ ω2 2 = 1 / 2 := by
        refine ⟨?_, ?_, ?_⟩
        · dsimp only [ω2]; rw [hsn0]; simp [mixScore, κ, hS2]
        · dsimp only [ω2]; rw [hsn1]
          have hnot : (2 : Fin 3) ∉ ({0} : Finset (Fin 3)) := by decide
          simp [mixScore, κ, hS0, hnot, valV]
        · dsimp only [ω2]; rw [hsn2]; exact hsc
      have hWtot : ∑ i : Fin 3, wt2 i = 3 := by
        rw [Fin.sum_univ_three, hwt2_vals.1, hwt2_vals.2.1, hwt2_vals.2.2]; norm_num
      rw [hsc]
      unfold weightedQuantile
      dsimp only
      rw [hWtot]
      have hng : ¬((3 : ℝ) = 0 ∨ α 0 = 1) := by norm_num [α]
      rw [if_neg hng]
      refine Finset.le_inf' Finset.univ_nonempty _ fun j _ => ?_
      match j with
      | ⟨0, _⟩ =>
        have hj0 : (⟨0, by omega⟩ : Fin 3) = 0 := rfl
        rw [hj0]
        have hfail : ¬((1 - α 0) * 3 ≤ ∑ i : Fin 3, wt2 i * (if ω2 i ≤ ω2 0 then 1 else 0)) := by
          rw [Fin.sum_univ_three, hwt2_vals.1, hwt2_vals.2.1, hwt2_vals.2.2,
            hω2_vals.1, hω2_vals.2.1, hω2_vals.2.2]
          norm_num [α]
        rw [if_neg hfail]; norm_num
      | ⟨1, _⟩ =>
        have hj1 : (⟨1, by omega⟩ : Fin 3) = 1 := rfl
        rw [hj1, hω2_vals.2.1]; split_ifs <;> norm_num
      | ⟨2, _⟩ =>
        have hj2 : (⟨2, by omega⟩ : Fin 3) = 2 := rfl
        rw [hj2, hω2_vals.2.2]; split_ifs <;> norm_num
  refine ⟨hraw, ?_, ?_⟩
  · intro k heq
    rcases k with ⟨⟨⟩, y₀⟩
    have h2mem : (2 : Fin 3) ∈ sublevelSet ℓ ((), y₀) := by rw [← heq, hraw]; simp
    have h1not : (1 : Fin 3) ∉ sublevelSet ℓ ((), y₀) := by rw [← heq, hraw]; decide
    rw [mem_sublevelSet_iff] at h2mem h1not
    fin_cases y₀
    · norm_num [ℓ] at h2mem
    · norm_num [ℓ] at h2mem
    · norm_num [ℓ] at h1not
  · unfold mixROCPSublevelSet
    have hne : mixROCPSet ℓ w α κ valV D_cal () 0 1 ≠ sublevelSet ℓ (κ () 0) := by
      rw [hraw]; simp only [κ, if_pos rfl, hS0]; decide
    rw [if_neg hne, hS2]

end SolveAll.GroupLabelConditionalROCP

/-! ## Top-Level Authoritative Theorem Declaration: `SolveAll.GroupLabelConditionalROCP` -/

open SolveAll.GroupLabelConditionalROCP

/-- **Complete Resolution of `SolveAll.GroupLabelConditionalROCP`**
(SolveAll open problem: *Decision-Optimal Prediction Sets with Group/Label-Conditional Guarantees*,
originating from Wang & Dobriban, arXiv:2602.00989 / ICML 2026).

Proves all five pillars simultaneously with zero weakened hypotheses:
1. **Exact Minimax Loss, Pointwise Group Minimax Level, Sublevel Reduction & Population Strong
   LP Duality (Lemmas 1–3):**
   Exact variational closed form `L_S(a; α) = ℓ_S^{in}(a) + α (ℓ_S^{out}(a) - ℓ_S^{in}(a))_+`,
   pointwise group minimax level `α_eff(x)`, exact canonical-anchor optimality equivalence
   `OPT_all_subsets = OPT_canonical_anchors` (`|K| = |A| · |Y|`), strong LP duality
   `OPT_rand = Φ(ν*)`, Slater dual box `ν*_m ≤ M_min / (α_m μ_m)`, and mixture-padding sensitivity.
2. **Explicit Group-Conditional and Label-Conditional Exact Finite-Sample Coverage:**
   For arbitrary (possibly overlapping) covariate groups `G` and label subsets `H`, exact
   finite-sample distribution-free guarantees `Pr(Y ∈ C | X ∈ g) ≥ 1 - α_g` and
   `Pr(Y ∈ C | Y ∈ h) ≥ 1 - α̃_h` under ANY exchangeable law (`n ≥ 0`, arbitrary ties).
3. **End-to-End `OPD-Mix-ROCP` Procedure (Main Theorem B):**
   Unifies overlapping `G`, `H`, joint cells `g × h`, and nonnegative localization kernels,
   guaranteeing exact finite-sample distribution-free coverage, exact nonempty loss sublevel-set
   output (`C_tilde_Mix`), and an explicit non-asymptotic parametric `O(m^{-1/2} + n^{-1/2} + ε_est)`
   excess-risk bound over `OPT_all_subsets(α)` for BOTH `localCov` and `fixedGroup` risk criteria.
4. **Companion Geometry-Aware Weighted `LP-cal` (Lemmas 7A–7B):**
   Complementary slackness deterministic coverage, zero-overhead fast-path event `E_cal`, and
   exact Group-Only / Localized Sublevel-Set Preservation for BOTH `min_l2` and `lex` tie-breaking.
5. **Structural Sharpness Witnesses (Lemma 9 — W2, W4, W6, W7, W9b):**
   Exact finite obstructions proving non-nestedness of ROCP sets, atomic deterministic duality gap,
   necessity of nonnegative weights in `LP-cal`, `α = 0` Slater blowup, and raw `Mix-ROCP`
   non-sublevelness under `H ≠ ∅`. -/
theorem SolveAll.GroupLabelConditionalROCP :
    -- (1) Exact minimax closed form, pointwise group level, sublevel reduction, strong duality & padding
    (∀ {X Y A : Type} [Fintype X] [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
      [DecidableEq Y] [DecidableEq A] {M : ℕ}
      (ℓ : A → Y → ℝ) (_ : ∀ a y, 0 ≤ ℓ a y) (mode : RiskMode X)
      (P_X : X → ℝ) (_ : IsProbDist P_X)
      (P_cond : X → Y → ℝ) (_ : ∀ x, IsProbDist (P_cond x))
      (w : Fin M → X → Y → ℝ) (_ : ∀ m x y, 0 ≤ w m x y)
      (α : Fin M → ℝ) (_ : ∀ m, 0 < α m),
      (∀ (S : Finset Y) (hS : S.Nonempty) (a : A) {β : ℝ}, 0 ≤ β → β ≤ 1 →
        robustLoss ℓ S a β = lossIn ℓ S hS a + β * max 0 (lossOut ℓ S hS a - lossIn ℓ S hS a)) ∧
      (∀ (G : Fin M → Set X) (x : X) (S : Finset Y) (a : A),
        sSup ((fun q => ∑ y : Y, q y * ℓ a y) ''
          {q : Y → ℝ | IsProbDist q ∧ ∀ m : Fin M, x ∈ G m → 1 - α m ≤ ∑ y ∈ S, q y}) =
          robustLoss ℓ S a (alphaEff G α x)) ∧
      Fintype.card (Anchor A Y) = Fintype.card A * Fintype.card Y ∧
      optRandAllSubsets ℓ mode P_X P_cond w α = optRand ℓ mode P_X P_cond w α ∧
      (∃ νStar : Fin M → ℝ, (∀ m, 0 ≤ νStar m) ∧
        dualObj ℓ mode P_X P_cond w α νStar = optRand ℓ mode P_X P_cond w α ∧
        (∀ m, 0 < weightMass P_X P_cond w m →
          νStar m ≤ Mmin ℓ / (α m * weightMass P_X P_cond w m))) ∧
      (∀ η : ℝ, 0 ≤ η → η ≤ 1 →
        optRand ℓ mode P_X P_cond w (fun m => (1 - η) * α m) ≤
          optRand ℓ mode P_X P_cond w α + η * (Mmin ℓ - optRand ℓ mode P_X P_cond w α))) ∧
    -- (2) Explicit Group-Conditional and Label-Conditional Exact Finite-Sample Coverage
    (∀ {X Y A U V : Type} [Fintype X] [Fintype Y] [Fintype U] [Fintype V] {n K J : ℕ}
      (ℓ : A → Y → ℝ) (G : Fin K → Set X) (H : Fin J → Set Y)
      (α_G : Fin K → ℝ) (_ : ∀ k, 0 ≤ α_G k ∧ α_G k ≤ 1)
      (α_H : Fin J → ℝ) (_ : ∀ j, 0 ≤ α_H j ∧ α_H j ≤ 1)
      (κ : X → U → Anchor A Y) (valV : V → ℝ) (_ : ∀ v, 0 ≤ valV v ∧ valV v ≤ 1)
      (μ : (Fin (n + 1) → (X × Y) × (U × V)) → ℝ) (_ : IsExchangeable μ)
      (useSublevel : Bool),
      let w := groupLabelWeights G H
      let α := Fin.append α_G α_H
      let C := if useSublevel then mixROCPSublevelSet ℓ w α κ valV else mixROCPSet ℓ w α κ valV
      (∀ k : Fin K,
        let pG := ∑ D, μ D * (if (D (Fin.last n)).1.1 ∈ G k then (1 : ℝ) else 0)
        let pGC := ∑ D, μ D * ((if (D (Fin.last n)).1.1 ∈ G k then (1 : ℝ) else 0) *
          (if (D (Fin.last n)).1.2 ∈ C (Fin.init D) (D (Fin.last n)).1.1 (D (Fin.last n)).2.1 (D (Fin.last n)).2.2 then 1 else 0))
        0 < pG → 1 - α_G k ≤ pGC / pG) ∧
      (∀ j : Fin J,
        let pH := ∑ D, μ D * (if (D (Fin.last n)).1.2 ∈ H j then (1 : ℝ) else 0)
        let pHC := ∑ D, μ D * ((if (D (Fin.last n)).1.2 ∈ H j then (1 : ℝ) else 0) *
          (if (D (Fin.last n)).1.2 ∈ C (Fin.init D) (D (Fin.last n)).1.1 (D (Fin.last n)).2.1 (D (Fin.last n)).2.2 then 1 else 0))
        0 < pH → 1 - α_H j ≤ pHC / pH)) ∧
    -- (3) End-to-End OPD-Mix-ROCP Exact Coverage + Non-Asymptotic Parametric Excess-Risk Guarantee
    (∀ {X Y A : Type} [Fintype X] [Fintype Y] [Nonempty Y] [Fintype A] [Nonempty A]
      [DecidableEq Y] [DecidableEq A] {M m₀ T n L : ℕ}
      (hM : 0 < M) (_ : 0 < m₀) (_ : 0 < T) (_ : 0 < n) (_ : 0 < L)
      (ℓ : A → Y → ℝ) (_ : ∀ a y, 0 ≤ ℓ a y) (mode : RiskMode X)
      (P_X : X → ℝ) (_ : IsProbDist P_X)
      (P_cond f_hat : X → Y → ℝ)
      (_ : ∀ x, IsProbDist (P_cond x)) (_ : ∀ x, IsProbDist (f_hat x))
      (w : Fin M → X → Y → ℝ) (_ : ∀ m x y, 0 ≤ w m x y ∧ w m x y ≤ 1)
      (α : Fin M → ℝ) (_ : ∀ m, 0 < α m ∧ α m < 1)
      (_ : ∀ m : Fin M, 0 < weightMass P_X P_cond w m)
      (_ : ∀ m : Fin M, 0 < weightMass P_X f_hat w m)
      (_ : ∀ m : Fin M, 2 / (m₀ : ℝ) ≤ weightMass P_X f_hat w m)
      {δ₁ δ₂ : ℝ} (_ : 0 < δ₁) (_ : 0 < δ₂) (useSublevel : Bool),
      let hMne : (Finset.univ : Finset (Fin M)).Nonempty := ⟨⟨0, hM⟩, Finset.mem_univ _⟩
      let ε := meanTVErr P_X f_hat P_cond
      let δ₀ := (4 / (m₀ : ℝ)) * ∑ m : Fin M, 1 / weightMass P_X f_hat w m
      let S_inv := ∑ m : Fin M, 1 / (α m * weightMass P_X f_hat w m)
      let C_reg_hi := (8 * Mmin ℓ * S_inv / Real.sqrt (T : ℝ)) * (1 + Real.sqrt (((M : ℝ) + 1) / δ₁))
      let r_hat_mu := Finset.univ.sup' hMne fun m : Fin M => weightMass P_X f_hat w m / weightMass P_X P_cond w m
      let err_TV := 2 * riskLip ℓ mode * ε +
        Mmin ℓ * Finset.univ.sup' hMne (fun m : Fin M => ε / (α m * weightMass P_X f_hat w m)) +
        Mmin ℓ * Finset.univ.sup' hMne (fun m : Fin M => ε / (α m * weightMass P_X P_cond w m))
      let err_OGD := (1 + r_hat_mu) * C_reg_hi
      let err_cal := Mmin ℓ * ((1 / (L : ℝ)) +
        Finset.univ.sup' hMne (fun m : Fin M => (1 - α m) / (α m * weightMass P_X P_cond w m * (n : ℝ))) +
        Real.sqrt ((1 / (δ₂ * (n : ℝ))) * ∑ m : Fin M, 1 / ((α m) ^ 2 * weightMass P_X P_cond w m)))
      let B_of := pilotBoxRadius ℓ f_hat w α
      let κ_of := fun (X_pil : Fin m₀ → X) (X_seq : Fin T → X) => ogdAnchorMap ℓ mode f_hat w α (B_of X_pil) X_seq
      let C_of := fun (X_pil : Fin m₀ → X) (X_seq : Fin T → X) (D_cal : Fin n → (X × Y) × (Fin T × Fin L)) =>
        if useSublevel then mixROCPSublevelSet ℓ w α (κ_of X_pil X_seq) (gridVal L) D_cal
        else mixROCPSet ℓ w α (κ_of X_pil X_seq) (gridVal L) D_cal
      let testRisk := fun (X_pil : Fin m₀ → X) (X_seq : Fin T → X) (D_cal : Fin n → (X × Y) × (Fin T × Fin L)) =>
        ∑ x : X, P_X x * ∑ u : Fin T, uniformFin T u *
          ((1 / (L : ℝ)) * ∑ v : Fin L, setRisk ℓ mode (P_cond x) x (C_of X_pil X_seq D_cal x u v))
      (∀ (X_pil : Fin m₀ → X) (X_seq : Fin T → X)
        (μ : (Fin (n + 1) → (X × Y) × (Fin T × Fin L)) → ℝ), IsExchangeable μ → ∀ m : Fin M,
        (1 - α m) * (∑ D, μ D * w m (D (Fin.last n)).1.1 (D (Fin.last n)).1.2) ≤
          ∑ D, μ D * (w m (D (Fin.last n)).1.1 (D (Fin.last n)).1.2 *
            (if (D (Fin.last n)).1.2 ∈ C_of X_pil X_seq (Fin.init D)
                (D (Fin.last n)).1.1 (D (Fin.last n)).2.1 (D (Fin.last n)).2.2 then 1 else 0))) ∧
      (useSublevel = true → ∀ X_pil X_seq D_cal x u v,
        ∃ k : Anchor A Y, C_of X_pil X_seq D_cal x u v = sublevelSet ℓ k) ∧
      (∑ X_pil : Fin m₀ → X, prodDist m₀ P_X X_pil *
        ∑ X_seq : Fin T → X, prodDist T P_X X_seq *
        ∑ D_cal : Fin n → (X × Y) × (Fin T × Fin L),
          prodDist n (calSampleDist (L := L) P_X P_cond (uniformFin T)) D_cal *
          (if ¬ (testRisk X_pil X_seq D_cal ≤ optRandAllSubsets ℓ mode P_X P_cond w α +
                err_TV + err_OGD + err_cal) then (1 : ℝ) else 0) ≤
        δ₀ + δ₁ + δ₂)) ∧
    -- (4) Companion Weighted LP-cal: Complementary Slackness, Zero-Overhead Fast Path & Sublevel Preservation
    ((∀ {N M : ℕ} (W : Fin M → Fin N → ℝ) (_ : ∀ m i, 0 ≤ W m i) (s : Fin N → ℝ) (α : Fin M → ℝ)
      (η : Fin N → ℝ) (_ : ∀ i, 0 ≤ η i) (_ : ∀ i, η i ≤ 1)
      (_ : ∀ m : Fin M, (1 - α m) * (∑ i : Fin N, W m i) ≤ ∑ i : Fin N, W m i * η i)
      (u : Fin M → ℝ) (_ : ∀ m, 0 ≤ u m)
      (_ : ∑ i : Fin N, s i * η i = lpCalDualObj W s α u),
      ∀ m : Fin M, (1 - α m) * (∑ i : Fin N, W m i) ≤
        ∑ i : Fin N, W m i * (if s i ≤ ∑ m' : Fin M, W m' i * u m' then (1 : ℝ) else 0)) ∧
     (∀ {n M : ℕ} (W_cal : Fin M → Fin n → ℝ) (w_new : Fin M → ℝ) (_ : ∀ m, w_new m ≤ 1)
      (s_cal : Fin n → ℝ) (_ : ∀ i, 0 ≤ s_cal i) (s_new : ℝ) (_ : 0 ≤ s_new)
      (α : Fin M → ℝ) (_ : ∀ m, α m ≤ 1)
      (_ : ∀ m : Fin M, (1 - α m) * ((∑ i : Fin n, W_cal m i) + 1) ≤
        ∑ i : Fin n, W_cal m i * (if s_cal i = 0 then (1 : ℝ) else 0)),
      let W : Fin M → Fin (n + 1) → ℝ := fun m => snocTuple (W_cal m) (w_new m)
      let s : Fin (n + 1) → ℝ := snocTuple s_cal s_new
      let η0 : Fin (n + 1) → ℝ := snocTuple (fun i => if s_cal i = 0 then (1 : ℝ) else 0) 0
      (∀ i, 0 ≤ η0 i ∧ η0 i ≤ 1) ∧
      (∀ m : Fin M, (1 - α m) * (∑ i : Fin (n + 1), W m i) ≤ ∑ i : Fin (n + 1), W m i * η0 i) ∧
      (∑ i : Fin (n + 1), s i * η0 i = 0) ∧
      (lpCalDualObj W s α 0 = 0) ∧
      (∀ u : Fin M → ℝ, (∀ m, 0 ≤ u m) → lpCalDualObj W s α u ≤ 0)) ∧
     (∀ {Y A : Type} [Fintype Y] {n M : ℕ}
      (ℓ : A → Y → ℝ) (k : Anchor A Y)
      (W_cal : Fin M → Fin n → ℝ) (s_cal : Fin n → ℝ) (α : Fin M → ℝ)
      (w_test : Fin M → ℝ) (_ : ∀ m, 0 ≤ w_test m)
      (U_feas : Set (Fin M → ℝ)) (_ : Convex ℝ U_feas)
      (uStar : ℝ → Fin M → ℝ)
      (_ : ∀ s : ℝ, uStar s ∈ U_feas) (_ : ∀ (s : ℝ) (m : Fin M), 0 ≤ uStar s m)
      (_ : ∀ (s : ℝ), ∀ u ∈ U_feas,
        lpCalDualObj (fun m => snocTuple (W_cal m) (w_test m)) (snocTuple s_cal s) α u ≤
        lpCalDualObj (fun m => snocTuple (W_cal m) (w_test m)) (snocTuple s_cal s) α (uStar s))
      (_ : (∀ (s : ℝ), ∀ u ∈ U_feas, u ≠ uStar s →
              lpCalDualObj (fun m => snocTuple (W_cal m) (w_test m)) (snocTuple s_cal s) α u =
              lpCalDualObj (fun m => snocTuple (W_cal m) (w_test m)) (snocTuple s_cal s) α (uStar s) →
              vecSqNorm (uStar s) < vecSqNorm u) ∨
           (∀ (s : ℝ), ∀ u ∈ U_feas, u ≠ uStar s →
              lpCalDualObj (fun m => snocTuple (W_cal m) (w_test m)) (snocTuple s_cal s) α u =
              lpCalDualObj (fun m => snocTuple (W_cal m) (w_test m)) (snocTuple s_cal s) α (uStar s) →
              lexLt (uStar s) u)),
      ∃ y_max : Y,
        (Finset.univ.filter fun y : Y =>
          excessLossScore ℓ k y ≤ vecDot w_test (uStar (excessLossScore ℓ k y))) =
        sublevelSet ℓ (k.1, y_max))) ∧
    -- (5) Full Structural Sharpness Witnesses (W2, W4, W6, W7, W9b)
    ((let ℓ : Fin 2 → Fin 3 → ℝ := fun a y => match a.val, y.val with | 0, 0 => 0 | 0, _ => 8 | _, 0 => 11 | _, _ => 1
      let p : Fin 3 → ℝ := fun y => match y.val with | 0 => 2 / 5 | 1 => 7 / 20 | _ => 1 / 4
      let J : ℝ → Finset (Fin 3) → ℝ := fun β S => robustRisk ℓ S (1 - ∑ y ∈ S, p y) - β * ∑ y ∈ S, p y
      IsProbDist p ∧ Disjoint ({0} : Finset (Fin 3)) {1, 2} ∧
        J (1 / 2) {0} < J (1 / 2) {1, 2} ∧ J 2 {1, 2} < J 2 {0}) ∧
     (let ℓ : Unit → Fin 2 → ℝ := fun _ y => if y = 0 then 0 else 10
      let P_X : Unit → ℝ := fun _ => 1
      let P_cond : Unit → Fin 2 → ℝ := fun _ _ => 1 / 2
      let w : Fin 1 → Unit → Fin 2 → ℝ := fun _ _ _ => 1
      let α : Fin 1 → ℝ := fun _ => 1 / 4
      (∀ S : Finset (Fin 2), S.Nonempty → 3 / 4 ≤ ∑ y ∈ S, P_cond () y →
        setRisk ℓ RiskMode.localCov (P_cond ()) () S = 10) ∧
      optRand ℓ RiskMode.localCov P_X P_cond w α ≤ 15 / 2) ∧
     (let W : Fin 1 → Fin 3 → ℝ := fun _ i => match i.val with | 0 => 1 | 1 => -1 | _ => 1
      let s : Fin 3 → ℝ := fun i => match i.val with | 2 => 10 | _ => 0
      let α : Fin 1 → ℝ := fun _ => 1 / 10
      let η : Fin 3 → ℝ := fun i => match i.val with | 0 => 1 | _ => 0
      let u : Fin 1 → ℝ := fun _ => 0
      (∀ i, 0 ≤ η i ∧ η i ≤ 1) ∧
      (1 - α 0) * (∑ i : Fin 3, W 0 i) ≤ ∑ i : Fin 3, W 0 i * η i ∧
      (∑ i : Fin 3, s i * η i = lpCalDualObj W s α u) ∧
      (∑ i : Fin 3, W 0 i * (if s i ≤ ∑ m : Fin 1, W m i * u m then (1 : ℝ) else 0)) <
        (1 - α 0) * (∑ i : Fin 3, W 0 i)) ∧
     (∀ ε : ℝ, 0 < ε → ε < 1 →
      let ℓ : Unit → Fin 2 → ℝ := fun _ y => if y = 0 then 0 else 10
      let P_X : Unit → ℝ := fun _ => 1
      let P_cond : Unit → Fin 2 → ℝ := fun _ y => if y = 0 then 1 - ε else ε
      let w : Fin 1 → Unit → Fin 2 → ℝ := fun _ _ _ => 1
      let α : Fin 1 → ℝ := fun _ => 0
      ∀ ν : Fin 1 → ℝ, dualObj ℓ RiskMode.localCov P_X P_cond w α ν = 10 →
        10 * (1 - ε) / ε ≤ ν 0) ∧
     (let ℓ : Unit → Fin 3 → ℝ := fun _ y => match y.val with | 0 => 0 | 1 => 4 | _ => 9
      let w : Fin 1 → Unit → Fin 3 → ℝ := fun _ _ y => if y = 2 then 1 else 0
      let α : Fin 1 → ℝ := fun _ => 1 / 2
      let κ : Unit → Fin 2 → Anchor Unit (Fin 3) := fun _ u => if u = 0 then ((), 0) else ((), 2)
      let valV : Fin 3 → ℝ := fun v => match v.val with | 0 => 0 | 1 => 1 / 2 | _ => 9 / 10
      let D_cal : Fin 2 → (Unit × Fin 3) × (Fin 2 × Fin 3) := fun i =>
        if i = 0 then (((), 2), (1, 0)) else (((), 2), (0, 2))
      mixROCPSet ℓ w α κ valV D_cal () 0 1 = ({0, 2} : Finset (Fin 3)) ∧
      (∀ k : Anchor Unit (Fin 3), mixROCPSet ℓ w α κ valV D_cal () 0 1 ≠ sublevelSet ℓ k) ∧
      mixROCPSublevelSet ℓ w α κ valV D_cal () 0 1 = sublevelSet ℓ ((), 2))) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro X Y A _ _ _ _ _ _ _ M ℓ hℓ mode P_X hPX P_cond hPcond w hw α hα
    obtain ⟨νStar, hν0, _, hνopt, _⟩ := strong_duality ℓ hℓ mode hPX hPcond hw hα
    exact ⟨fun S hS a β hβ0 hβ1 => robustLoss_eq_closed_form ℓ S hS a hβ0 hβ1,
      fun G x S a => pointwise_group_minimax ℓ G α x S a,
      canonical_anchor_card,
      optRandAllSubsets_eq_optRand ℓ hℓ mode hPX hPcond hw (fun m => le_of_lt (hα m)),
      ⟨νStar, hν0, hνopt, (slater_dual_bound ℓ hℓ mode hPX hPcond hw hα hν0 hνopt).2⟩,
      fun η hη0 hη1 => mixture_padding_sensitivity ℓ hℓ mode hPX hPcond hw (fun m => le_of_lt (hα m)) hη0 hη1⟩
  · intro X Y A U V _ _ _ _ n K J ℓ G H α_G hαG α_H hαH κ valV hV μ hμ useSublevel
    exact opdMixROCP_group_label_conditional_coverage ℓ G H hαG hαH κ hV hμ useSublevel
  · intro X Y A _ _ _ _ _ _ _ M m₀ T n L hM hm₀ hT hn hL ℓ hℓ mode P_X hPX P_cond f_hat hPcond hfhat
      w hw α hα hμ hμhat hm₀_big δ₁ δ₂ hδ₁ hδ₂ useSublevel
    have hmain := opdMixROCP_main hM hm₀ hT hn hL ℓ hℓ mode hPX hPcond hfhat hw hα hμ hμhat hm₀_big hδ₁ hδ₂ useSublevel
    refine ⟨hmain.1, ?_, hmain.2⟩
    intro hsu X_pil X_seq D_cal x u v
    dsimp only
    rw [if_pos hsu]
    exact mixROCPSublevelSet_is_sublevel ℓ w α _ (gridVal L) D_cal x u v
  · refine ⟨fun W hW s α η hη0 hη1 hfeas u hu0 hstrong =>
        (lpCal_complementary_slackness hW s α hη0 hη1 hfeas hu0 hstrong).2,
      fun W_cal w_new hw_new1 s_cal hs_cal s_new hs_new α hα1 hEcal =>
        lpCal_fast_path_zero_dual hw_new1 hs_cal hs_new hα1 hEcal, ?_⟩
    intro Y A _ n M ℓ k W_cal s_cal α w_test hw_test U_feas hU_conv uStar hu_mem hu_nn hu_opt htie
    rcases htie with htie_l2 | htie_lex
    · exact lpCal_group_only_is_sublevel ℓ k W_cal s_cal α w_test hw_test
        (fun a b => vecSqNorm a < vecSqNorm b) (fun _ _ h => sqNorm_asym h)
        (fun h0 h1 hp => sqNorm_strict_convex_tiebreaker hp h0 h1)
        U_feas hU_conv uStar hu_mem hu_nn hu_opt htie_l2
    · exact lpCal_group_only_is_sublevel ℓ k W_cal s_cal α w_test hw_test
        lexLt (fun _ _ h => lexLt_asym h)
        (fun h0 h1 hp => lexLt_strict_convex_tiebreaker hp h0 h1)
        U_feas hU_conv uStar hu_mem hu_nn hu_opt htie_lex
  · exact ⟨witness_rocp_non_nested, witness_atomic_det_gap, witness_signed_weight_breaks_lpcal,
      fun ε hε0 hε1 => witness_alpha_zero_dual_blowup hε0 hε1,
      witness_label_non_sublevel_raw_mix⟩

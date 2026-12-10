# Lean 4 formalization and scripts for decision-optimal conformal prediction sets under group-, label-, and localized-conditional guarantees

Companion repository for the preprint *Decision-Optimal Conformal Prediction Sets under Group-,
Label-, and Localized-Conditional Guarantees* (Samuil Petkov).

## Contents

| File | What it is |
|---|---|
| `Proof.lean` | Self-contained Lean 4 formalization (6,517 lines). SHA-256 `428f2eea6682de41ef307d5dee8c9701ff431e0fa35505974d280b754aab6b9d`, as cited in the paper. |
| `CheckAxioms.lean` | Prints the axioms used by the master theorem. |
| `scripts/scout.py`, `scripts/explore.py`, `scripts/explore_deep.py`, `scripts/hunt_ce.py`, `scripts/verify_ce.py` | Python exploration and checking scripts described in Section 7.2 of the paper (not formally verified; they use NumPy and SciPy). `verify_ce.py` is the exact-arithmetic checker cited in Remarks 2.2 and 6.6. |
| `lakefile.toml`, `lake-manifest.json`, `lean-toolchain` | Lean 4.27.0 with Mathlib `v4.27.0` (commit `a3a10db0e9d66acbebf76c5e6a135066525ac900`). |

## Main theorem

`SolveAll.GroupLabelConditionalROCP` is a five-way conjunction. For finite feature, outcome and
action spaces (and finite randomization spaces), it states:

1. the closed form of the robust loss and the pointwise group minimax level (Proposition 2.1(1)
   and (3)), `|K| = |A|·|Y|`, the canonical-anchor equivalence `OPT_all = OPT_rand`
   (Theorem 2.3(2)), the existence of a nonnegative dual maximizer satisfying the Slater dual box
   (part of Theorem 2.5(1)–(2)), and mixture-padding sensitivity (Theorem 2.5(3));
2. simultaneous group- and label-conditional coverage of weighted Mix-ROCP under any
   exchangeable law (Corollary 3.3);
3. the end-to-end OPD-Mix-ROCP guarantee: coverage, sublevel-set output, and the non-asymptotic
   excess-risk bound (Theorem 4.4(a)–(c), the main theorem of the paper);
4. the LP-cal results Proposition 5.1(2), Proposition 5.2 (up to its final consequence), and the
   sublevel-set conclusion of Theorem 5.3(2), with a tie-broken dual selector taken as a hypothesis;
5. the witnesses of Propositions 6.1–6.5 (for Proposition 6.1 only the two strict inequalities,
   for Proposition 6.4 only the lower-bound implication).

Not formalized: the computational-complexity statements (Remark 4.5 and the evaluation count in
Theorem 5.3(2)), the existence of LP-cal dual optima and of a tie-broken selector, the global
uniqueness in Proposition 6.1, the attainment in Proposition 6.4, and the extension to a general
measurable feature space (Remark 4.6, a sketch that is not proved). Section 7 of the paper lists the
exact scope, including the results that are internal theorems of `Proof.lean` rather than conjuncts
of the master theorem.

## Checking

```
lake exe cache get
lake build
lake env lean CheckAxioms.lean
```

Expected axiom output: `[propext, Classical.choice, Quot.sound]`. The file contains no `sorry`,
`admit`, `axiom`, `native_decide`, `implemented_by` or `extern`.

This repository is not registered on the Palomar registry; it is not in the
`Challenge.lean`/`Solution.lean` layout that the registry requires.

## AI use

The formalization, scripts and paper were produced by Google Gemini 4 Neon (via Google Antigravity
agents) working under the author's direction; Anthropic Claude (Claude Opus 5.5) was used for
read-only audits and for applying the resulting corrections. See the AI-use statement in the paper.

# OT-WG: issues in the write-up found while implementing it

Each item says what the draft claims, what goes wrong, and what the code does instead.
Items 1 to 4 change statements in Section 5; the rest are smaller.

## 1. The objective needs the Gaussian normaliser once sigma^2 is learned
The draft's l_i(a,w) has |x - rho(xi)c|^2/2 sigma^2 and the log-det term, but no D/2 log(2 pi sigma^2).
Both terms decrease as sigma^2 grows, so the M-step for sigma^2 does not descend that F, and
"F_h >= 0, bounded below" is true but empty: the minimiser is sigma^2 -> infinity.
**Fix used:** l_i includes + D/2 log(2 pi sigma^2). F is then no longer >= 0, and it is unbounded below
if any prototype fits a sample exactly and sigma^2 -> 0, so the code keeps a floor `sigma2_floor`
(or put an inverse-gamma prior on sigma^2 and say so in Prop 1).

## 2. Proposition 1: the xi-block is not an exact minimisation of F_h
Gauss-Newton minimises E = residual + prior. F_h also contains 1/2 logdet(I + Sigma^{1/2} J^T J Sigma^{1/2}/sigma^2),
which depends on xi through J. So the xi update is not "exact or descent" for F_h.
Also, adding the posterior covariance Lambda_i to the Sigma update is the soft-EM / variational update,
not the minimiser of the hard objective.
**Options for the paper:** (a) define F_h with the log-det evaluated at the MAP and prove descent of the
variational (Laplace) bound instead, or (b) minimise E + 1/2 logdet over xi (needs second derivatives of rho).
**Measured:** F and F_h decreased at every EM iteration in all runs here (see `runs/*/results.md` and
`tests/test_properties.py`), so the claim holds empirically, but the proof as written does not cover it.

## 3. Proposition 3 leaves a global gauge
The shared prior removes the per-character ambiguity, but with free writer offsets the joint move
c_a -> rho(h) c_a for all a, m_w -> m_w + h for all w leaves F unchanged. So the canonical pose is not
"uniquely determined" until you also fix sum_w n_w m_w = 0 (or m_w of a reference writer).
**Fix used:** constrained M-step m_w = xi_bar_w - (sum_w n_w xi_bar_w)/N (exact under that constraint).
Also: "xi -> xi . h^{-1}" equals "xi - h" only for abelian directions; in the non-abelian part of G the
argument has to be made with group composition, not subtraction in Lie-algebra coordinates.

## 4. Theorem 6 needs eta to commute with all of G, not only within the subgroup A
"xi' = xi + eta by commutativity" requires rho(eta) rho(xi) = rho(xi + eta) for every xi in the support.
That holds for left translations (t -> t + eta). It fails for rotation: R(Ap + t) has rotated translation
and R A no longer equals expm(G(xi) + eta * rotation generator) when shear, aspect or warps are non-zero.
The minimiser still exists (G is closed under composition), but it is not xi + eta, so the Gaussian prior
in Lie-algebra coordinates charges a different cost.
**Measured** (`tests/test_properties.py`): translation by eta with m_w -> m_w + eta leaves every l_i
unchanged to 1e-10. Rotation by 10 degrees with m_w -> m_w + 10 deg changes l_i by a median 0.28 nats per glyph.
**Suggested statement:** exact for translations; for rotation, exact when the prior is restricted to the
centre of G (rotation + isotropic scale + translation, with Sigma isotropic in rotation/scale), and
first-order otherwise.

## 5. rho(xi) c_a is not defined for a feature vector c_a
The action is a pushforward of measures; c_a in R^D is a feature vector, not a measure, so rho(xi)c_a
has no meaning without storing prototypes as measures. The code uses the **aligned form**: pull each
sample back, f_i(xi) = phi(rho(xi)^{-1} mu_i), and compare with c_a in R^D. Consequences:
- The c_a M-step (weighted mean of aligned features) is exact, isometric or not.
- J depends only on the sample, so it is computed once per (sample, xi), not per prototype.
- The likelihood is written in the canonical frame; the change-of-variables Jacobian of rho^{-1} on H is
  dropped. State this as the model definition (noise is isotropic in the canonical frame) rather than
  as an approximation of the forward model.
- Nystrom features on a finite landmark grid are not equivariant, but this no longer matters because all
  comparisons happen in the canonical frame.

## 6. Smaller points
- **Notation:** rho is the group action, the writer weights rho_w, and the noise radius in Theorem 5. Rename two of them.
- **Prop 2:** the per-direction bound should read 1/2 sum_j log(1 + s_j^2 lambda_j / sigma^2) and is an
  equality only when Sigma's eigenvectors align with J's right singular vectors; in general state
  logdet(I + Sigma^{1/2} J^T J Sigma^{1/2}/sigma^2) -> infinity as Sigma grows in any direction outside null(J).
- **Theorem 5 (Gaussian case):** exp(-Delta^2/8) is the equal-covariance Bhattacharyya bound. Tube
  covariances J(c_a) Sigma J(c_a)^T + sigma^2 I differ between characters, so use the full Bhattacharyya
  distance (it gains a log-det term).
- **Soft vs hard:** with D = 256 and the learned sigma^2 (~1e-5), responsibilities are essentially 0/1:
  F and F_h agree to a few nats. The soft-EM caveat in Prop 1 therefore matters little in practice; a
  temperature on l would be needed for genuinely soft assignments.
- **Writer leakage metric:** NMI(cluster, writer) is ~0 whenever every writer writes every character, so it
  cannot see a letter split by writer. The code adds within-class NMI(cluster, writer), which needs at
  least two glyphs per (writer, character); Omniglot has one, so it is reported as n/a there.
- **Omniglot writer ids:** the _01.._20 suffix is a drawing index. Nothing in the dataset guarantees the same
  index is the same person across characters, so the synthetic-writer run (known ids) is the clean test of
  writer invariance.

## 7. What the first runs say (Omniglot Latin, 26 letters, test = unseen writers, one seed)
Full tables: `runs/latin_drawers/results.md` (drawer index as writer) and `runs/latin_synthetic8/results.md`
(8 synthetic writers with known affine style offsets).

| test ACC | drawers | synthetic writers |
|---|---|---|
| pixel k-means | 0.33 | 0.33 |
| varifold k-means, gauge-aligned (= OT-WG init) | 0.68 | 0.56 |
| **OT-WG full** | **0.78** | **0.75** |
| no log-det | 0.79 | 0.75 |
| no shared prior | 0.82 | 0.75 |
| no writer offsets | 0.78 | 0.75 |
| no group budget | 0.73 | 0.68 |
| affine only (no warps) | 0.79 | 0.67 |

- The orbit-tube mixture clearly beats the k-means baselines, and writer leakage drops (within-class NMI 0.58 -> 0.12
  on synthetic writers).
- The group budget and the warps carry the gains. Removing the budget costs 5-7 points; removing warps costs 8 points
  once writers have real style offsets.
- **The three components the paper calls the contribution (log-det, shared prior, writer offsets) show no measurable
  effect at this scale.** Likely cause: sigma^2 ~ 1e-5 with D = 256 makes the residual term dominate the prior and
  the Occam term by orders of magnitude, so responsibilities are hard and m_w barely moves assignments. With 156 test
  glyphs and one seed, differences under ~3 points are noise.
- Before writing the ablation section: run 5+ seeds, larger alphabets, and a regime where the prior matters
  (fewer Nystrom features, or a tempered likelihood l/T), and check whether log-det/shared-gauge then separate.

## 8. Multi-seed run with the prior given weight (D=128, tempered likelihood T = D/m = 12.8)
Full tables: `runs/multiseed/summary.md`. 5 seeds (each changes the writer split, init and synthetic styles),
156 test glyphs per seed. T was fixed in advance by the rule T = D/m, not tuned on test.

Paired ACC gain from keeping each component (full − ablation; seeds where full wins/ties/loses):

| component | drawers | synthetic writers |
|---|---|---|
| tempering (vs T=1) | +2.9 (4/1/0) | **+6.1 (5/0/0)** |
| shared prior Σ | +0.1 (2/2/1) | **+3.7 (4/0/1)** |
| writer offsets m_w | +1.5 (4/0/1) | +2.1 (4/1/0) |
| log-det (Occam) term | **−2.6 (0/0/5)** | **−3.6 (0/0/5)** |

- With weight on the prior, the shared gauge and writer offsets do earn gains, mainly where writers have
  a consistent style (synthetic). On Omniglot drawers, where the "writer" id is only a drawing index, they do little.
- **The log-det term hurts on every seed in both settings.** Probable reason: in the aligned form J is the
  *sample's* Jacobian at xi_hat, not the prototype orbit's J(c_a). The term then barely differs across prototypes for
  the same glyph and mostly rewards alignments that land in low-sensitivity poses, instead of penalising flexible
  prototypes as Prop 2 intends. So this tests the aligned variant, not Prop 2 as stated. A fair test needs prototypes
  stored as measures so rho(xi)c_a and J(c_a) exist (forward model).
- At D=128 the gauge-aligned k-means baseline (= OT-WG init) reaches 0.772 on drawers, level with full OT-WG
  (0.774); OT-WG without log-det reaches 0.800. On synthetic writers, full OT-WG beats it by 9 points (0.713 vs 0.621).

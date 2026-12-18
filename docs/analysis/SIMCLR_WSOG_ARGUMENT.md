# Does "SimCLR features + WSOG" beat SCAN? A check before writing any code

**Verdict: no. The argument fails at step 2, so nothing was implemented or run.**
The proposed method reduces, up to a measurable error ε, to *spectral clustering on SimCLR features*,
which we have already run (`simclr_spectral`), and which scores below SCAN. Section 4 gives a variant
that does have a sound argument and a cheap go/no-go test.

Numbers are test NMI, 5 seeds, FEMNIST real writers (upper: 26 classes; digits: 10 classes).
SCAN and SupCon are from the GPU notebook run; the rest are from
`runs/femnist/summary.md` (CPU run, same splits).

| method | upper NMI | digits NMI |
|---|---|---|
| SupCon (uses labels, reference only) | 0.961 | 0.986 |
| **SCAN** | **0.810** | **0.876** |
| WSOG transductive (current method) | 0.813 ± 0.032 | 0.825 ± 0.048 |
| WSOG | 0.778 ± 0.043 | 0.772 ± 0.076 |
| SimCLR + spectral (CPU SimCLR) | 0.744 ± 0.032 | 0.763 ± 0.031 |
| OT-WG no-logdet (old prototype model) | 0.564 | 0.422 |

## 0. A correction to the starting point
The method to improve is WSOG, not OT-WG. OT-WG (0.564 / 0.422) is the earlier prototype model and is
retired. WSOG transductive already **ties SCAN on upper (0.813 vs 0.810)** and trails it by **0.05 NMI on
digits**. Also, WSOG's features are not pixel moments: they are skeleton varifold features (position × orientation)
pulled back along a 10-parameter style group (affine + 4 quadratic warps).

With ~234 (upper) / ~180 (digits) test glyphs per seed and per-seed SD 0.03 to 0.08, a difference under about
0.03 NMI is not distinguishable from zero over 5 seeds. "Beating SCAN" needs a paired win that clears that.

## 1. What the proposal is, written out
WSOG's edge weight for a pair (i, j) is the orbit distance

  d(i→j) = min_δ ‖φ(g_δ⁻¹ · x_i) − φ(x_j)‖² + s² (δ − μ_ij)ᵀ Σ⁻¹ (δ − μ_ij),   μ_ij = m_{w_i} − m_{w_j}

then a kNN graph, spectral embedding, k-means; the writer offsets m_w are refit by least squares from the δ's
of same-cluster, cross-writer pairs. The proposal sets φ = h, the SimCLR encoder (h(x) = normalised 256-d
backbone output; the 128-d head output is the same argument), so φ(g_δ⁻¹ · x) means "warp the image by δ,
re-encode it".

## 2. The step that fails: SimCLR has already quotiented out the group WSOG optimises over
SimCLR in `deep_baselines.py` is trained with the augmentation set
A = {rotation ±20°, scale 0.8 to 1.2, shear ±0.3, translation ±3 px, dilation/erosion}.
That is the affine part of WSOG's style group (WSOG's budget: rotation ±30° at 2 SD, similar shear/scale).
The NT-Xent alignment term pushes ‖h(g x) − h(g′ x)‖ → 0 for g, g′ ∈ A. Define the measured invariance error

  ε = sup_{x, g∈A} ‖h(g x) − h(x)‖   (in practice: a high quantile over the test glyphs).

**Lemma 1 (sandwich).** Let d_E = ‖h(x_i) − h(x_j)‖ and restrict δ to A with the prior term dropped. Then

  (d_E − ε)₊² ≤ d_orb(i, j) ≤ d_E².

*Proof.* Upper: δ = 0 is feasible. Lower: for any g ∈ A, by the triangle inequality,
‖h(g x_i) − h(x_j)‖ ≥ ‖h(x_i) − h(x_j)‖ − ‖h(g x_i) − h(x_i)‖ ≥ d_E − ε. Adding the prior (≥ 0) only raises it. ∎

**Consequence 1 (the graph does not change).** For glyph i, the orbit distance can only reorder neighbours j, k
with |d_E(i,j) − d_E(i,k)| < ε. If ε is small relative to the gap between the k-th and (k+1)-th neighbour
distances, the kNN graph is identical to SimCLR's kNN graph. In general the change in the normalised Laplacian is
O(ε), and by Davis–Kahan the spectral embedding moves by at most O(ε) / (eigengap λ_{K+1} − λ_K).
So **WSOG-on-SimCLR = SimCLR + spectral + O(ε)**. That method is in the table: 0.744 / 0.763, below SCAN.

**Lemma 2 (the writer offsets become a no-op).** The Gauss–Newton step for δ is
(JᵀJ + s²Σ⁻¹) Δ = −Jᵀ r − s²Σ⁻¹(δ − μ), with J = ∂h(g_δ⁻¹ x_i)/∂δ. Along the directions of A, h is ε-invariant,
so those columns of J are O(ε). Then δ̂ − μ_ij = O(ε): the solution is the prior mean.
The least-squares writer update fits m_{w_i} − m_{w_j} to δ̂_ij ≈ m_{w_i} − m_{w_j}. Starting at M = 0 (as the code does),
δ̂ ≈ 0, so M stays ≈ 0. The writer synchronisation receives no signal.

**Consequence 2 (the deeper reason).** WSOG's advantage over plain SimCLR comes from *explicit* invariance to the
writer's pose and shear. SimCLR already has that invariance, learned. What is left of writer style inside h
(open vs closed 4, crossed 7, serif I, stroke order artefacts, allographs) is **not a group action**, so no
choice of m_w ∈ G can remove it. The two sources of invariance do not stack; they are the same invariance twice.

**The only part not covered by Lemma 1** is the four quadratic warps, which are not in A. Aligning along them could
shrink some distances. But warps shrink different-class pairs too (in the varifold run, mean shrink 0.47 same-class
vs 0.64 different-class), and nothing bounds the net effect in our favour. That is not a solid argument, and the
same effect is obtained more cheaply by adding warps to SimCLR's augmentations.

**Cost, for completeness:** every Gauss–Newton step re-encodes a warped image through the CNN with autograd
for 3.6k to 12k pairs × 6 iterations × 3 writer rounds: about 200k forward/backward passes per seed, for an
expected gain of O(ε).

**Prediction:** NMI ≈ 0.74 to 0.78 (upper) and 0.76 to 0.80 (digits); it loses to SCAN on both. Not worth running.

## 3. Why SCAN wins on digits (what actually needs fixing)
SCAN's loss is −E_{(i,j)∈N} log⟨p_i, p_j⟩ − λ H(p̄): it makes each glyph agree with its SimCLR kNN neighbours,
then trains the backbone's last block on the target glyphs with augmentation, so the network keeps refining.
Two consequences:
1. Its accuracy is driven by **neighbour purity** of the graph N (the SCAN paper shows accuracy tracks it).
2. It is **inductive and learned**: it adapts features to the target set; WSOG's features are fixed.
WSOG wins where geometry carries the class (capitals: shapes differ by pose/shear, ties SCAN); SCAN wins where
classes differ by stroke topology that a fixed varifold kernel separates poorly (digits: 1/7, 4/9, 3/5).

## 4. A variant with a sound argument: SCAN on writer-synchronized orbit neighbours
Keep SCAN's head and backbone fine-tuning, but give it a better neighbour set N.

- **Claim.** At a hard, balanced optimum, SCAN's consistency term counts neighbour pairs cut by the labelling,
  so the ground-truth labelling costs β·|N|, where β is the fraction of between-class neighbour pairs. SCAN
  cannot be pushed toward the ground truth by pairs that are themselves wrong; lowering β is the lever.
- **Two graphs with different error sources.** SimCLR neighbours are wrong where learned features confuse
  topology-similar classes; WSOG orbit neighbours are wrong where varifold geometry confuses classes. If their
  between-class edges are weakly correlated, the *mutual* graph N = N_SimCLR ∩ N_WSOG (pairs both agree on)
  has β_∩ ≈ β₁β₂ / (fraction kept), much lower than either. WSOG also uses writer ids, which SCAN does not,
  so N carries information SCAN never sees.
- **This is a hypothesis about data, not a theorem.** It holds only if (a) β_WSOG < β_SimCLR, or (b) the errors
  are weakly correlated so the intersection is purer, while still keeping every class connected.

**Go / no-go gate (cheap, no training):** on the same test glyphs, compute k = 10 neighbour purity for
(i) SimCLR (the Kaggle checkpoint), (ii) WSOG orbit distance, (iii) their intersection. Recorded so far:
WSOG between-class edge fraction 0.12 to 0.30 (digits) and 0.25 to 0.58 (upper), depending on seed and on
transductive or not. SimCLR's purity on these splits has not been measured yet.
- Run "orbit-neighbour SCAN" **only if** the intersection (or WSOG alone) is at least ~5 points purer than
  SimCLR's neighbours on digits, with every class still connected. Otherwise stop: it will not beat SCAN.

## 5. What the code change would be (if the gate passes)
Nothing in `orbitgraph.py`'s distance code changes. The changes are:
1. `orbitgraph.py`: expose the final kNN list from `_spectral` (`nbr` from `Dm`) as `self.knn_` after the
   writer rounds; add `neighbours(k)`.
2. `scripts/deep_baselines.py`: `scan(...)` takes an optional `nbr` array instead of computing
   `np.argsort(-(H @ H.T))`; add `--neighbours {simclr, orbit, mutual}`.
3. A new step in the Kaggle notebook: run WSOG transductive on all target glyphs (train + test writers, as SCAN
   does), save the neighbour indices, then call SCAN with them. Plus a `purity` script for the gate.

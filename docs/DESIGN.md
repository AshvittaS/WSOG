# WSCC: Writer-Synchronized Correlation Clustering

Design, objective, proofs, numerical checks and protocol.
Notation follows OT-WG (`docs/IMPLEMENTATION_NOTES.md`), with clashes removed: $\rho$ is only the group action,
writers are $w$, classes are $a$, the number of style parameters is $m$, feature dimension $D$.

## 0. Alternatives considered and rejected

| direction | problem found | verdict |
|---|---|---|
| TSS (persistence diagrams + shared filtration budget) | Stability theorems give Lipschitz bounds under perturbation of the filtration function, not invariance to deformation; only homology itself is homeomorphism-invariant. Homology barely separates letters: C, I, J, L, M, N, S, U, V, W, Z are all one arc with no loop. Persistence on handwritten digits is already published (Garin & Tauzin 2019, arXiv:1910.08345). | weak discrimination, not new |
| ETPC (writer potential inside the OT cost) | **No-op theorem.** For any coupling $\pi\in\Pi(\mu,\nu)$, $\int (C_0 - f_w\oplus f_w)\,d\pi = \int C_0\,d\pi - \int f_w d\mu - \int f_w d\nu$. The subtracted part is the same for every feasible $\pi$, so the optimal plan, balanced or entropic, is unchanged. The writer potential only adds $-\int f_w\,dc_a$ to each prototype's score, i.e. a per-writer class prior. It cannot absorb geometric style. | mathematically inert |
| CDC (covariant diffusion, writer-dependent time $t_w$) | The stationary distribution of a random walk on a connected graph is proportional to degree, so it carries no cluster information. "Basins at time $t$" is diffusion maps / spectral clustering. $P^{t_w}$ with a different $t$ per writer is not one Markov operator on edges between writers. | reduces to known methods |
| OGSC (first candidate: pairwise orbit distance + spectral) | Same recipe as cryo-EM class averaging (rotational alignment + graph clustering; Singer et al., vector diffusion maps). | known |

## 1. The idea

Every existing invariant-clustering method uses pairwise alignment only through its **residual**: how well $i$ can be deformed onto $j$. WSCC also uses **the deformation itself**, and checks it against a writer-level synchronization:

> If glyphs $i$ and $j$ are the same letter, the deformation $\delta_{ij}$ that aligns them should be explained by their writers' styles, $\delta_{ij}\approx m_{w_i}-m_{w_j}$, with $m_w$ shared by all of that writer's letters. If they are different letters, the deformation that best maps one onto the other is idiosyncratic and does not follow the writers' style differences.

So every candidate edge carries two pieces of evidence (residual and consistency with the synchronization), and the writer offsets are estimated only from same-class edges. That couples three problems that are solved separately elsewhere: clustering (unknown $z$), group synchronization (unknown $m$), and style/content separation (writer × letter).

Closest prior work, and the difference:
- **Joint community detection and rotational synchronization** (Fan, Khoo, Zhao 2021, arXiv:2105.06031): one group element **per node**, compact $SO(d)$, SDP. WSCC has one group element **per writer, shared across all clusters** (a crossed design). This is what lets it work with one glyph per (writer, letter), as in Omniglot. It also uses a non-compact budgeted style group and an explicit Occam normaliser.
- **Cryo-EM class averaging / VDM** (Singer & Wu): uses alignment angles for consistency within a class. There is no nuisance factor shared across classes.
- **Bilinear style/content models** (Tenenbaum & Freeman 2000): factor style × content, but supervised and with linear style. WSCC is unsupervised in content and uses a group-valued style.
- **OT-WG** (this project): prototypes, plus a writer gauge in the prior. WSCC has no prototypes. That removes the per-class gauge problem (NOTES §3) and the misbehaving Laplace log-det (NOTES §8).

## 2. Model

**Data.** Glyph $i$ is a gauge-normalised varifold $\nu_i$ (centroid and RMS radius removed, so it is exactly invariant to translation and isotropic scale). It has a known writer $w_i$ and an unknown class $z_i\in\{1..K\}$. $\phi:\mathcal M\to\mathbb R^D$ is the Nyström varifold map. $\rho(\delta)$, $\delta\in\mathbb R^m$, is the style-group action in Lie-algebra coordinates (affine + warps), with the hard box $\mathcal B$ from OT-WG.

**Candidate graph.** $E$ is the symmetrised Euclidean kNN graph on $\phi(\nu_i)$ with $M$ neighbours. Edges are unordered, and each one is evaluated in the direction $i<j$.

**Residual.** $r_{ij}(\delta)=\phi(\rho(\delta)^{-1}\nu_i)-\phi(\nu_j)$.

**Generative assumptions** (named so the proofs can cite them):
- **(G1) Pose factorisation.** $\nu_i = \rho(g_i)\,\tau_{z_i} + \text{intrinsic variation}$, with $g_i = m_{w_i} + \varepsilon_i$ and $\varepsilon_i\sim N(0,\Sigma_\varepsilon)$, in Lie coordinates.
- **(G2) Same-class edge** (hypothesis $S$). $r_{ij}(\delta)\sim N(0,T\sigma_S^2 I_D)$ at the aligning $\delta$, and $\delta\sim N(m_{w_i}-m_{w_j},\Psi)$ with $\Psi$ diagonal.
- **(G3) Different-class edge** (hypothesis $H$). $r_{ij}(\delta)\sim N(0,T\sigma_H^2 I_D)$, and $\delta\sim N(0,\Omega)$ with $\Omega$ = the group budget (fixed and diagonal).
- **(G4) Composite independence.** Edges are treated as independent: a composite (pairwise) likelihood.
- **(G5) Conditional independence** of residual and deformation given the hypothesis.

$T=D/m$ is the tempering already used for OT-WG (fixed by rule, not tuned). It stops the $D$ residual coordinates from drowning out the $m$ deformation coordinates.

**Edge energies** (negative log densities, with profile over $\delta$):
$$E^S_{ij}(\delta;m,\theta)=\frac{|r_{ij}(\delta)|^2}{2T\sigma_S^2}+\tfrac12|\delta-\Delta m_{ij}|^2_{\Psi^{-1}}+\frac{D}{2T}\log(2\pi\sigma_S^2)+\tfrac12\log\det(2\pi\Psi),\qquad \Delta m_{ij}=m_{w_i}-m_{w_j}$$
$$E^H_{ij}(\delta;\theta)=\frac{|r_{ij}(\delta)|^2}{2T\sigma_H^2}+\tfrac12|\delta|^2_{\Omega^{-1}}+\frac{D}{2T}\log(2\pi\sigma_H^2)+\tfrac12\log\det(2\pi\Omega)$$
Here $\theta=(\sigma_S^2,\sigma_H^2,\Psi)$, with floors $\sigma^2\ge\sigma^2_{\min}$, $\Psi_{kk}\ge\psi_{\min}$ and cap $\Psi_{kk}\le\Omega_{kk}$.

**Objective** (to be maximised):
$$J(z,m,\theta,\delta^S,\delta^H)=-\sum_{(i,j)\in E}\Big([z_i=z_j]\,E^S_{ij}(\delta^S_{ij};m,\theta)+[z_i\ne z_j]\,E^H_{ij}(\delta^H_{ij};\theta)\Big)$$
subject to $|\{z_i\}|\le K$ and the gauge $\sum_w n_w m_w=0$.

Writing $\lambda_{ij}=E^H_{ij}-E^S_{ij}$ (the edge log-likelihood ratio), $J=\text{const}(\delta^H,\theta)+\sum_{(i,j)\in E,\,z_i=z_j}\lambda_{ij}$. For fixed $\lambda$, the $z$-problem is therefore **correlation clustering** with signed weights $\lambda$.

## 3. Algorithm (block-coordinate ascent of $J$)

1. **$\delta$-step.** For every edge, run damped Gauss–Newton on $E^S_{ij}(\cdot;m,\theta)$ (prior centred at $\Delta m_{ij}$) and on $E^H_{ij}(\cdot;\theta)$. A step is accepted only if the energy decreases, and the warm start is the previous $\delta$.
2. **$m$-step.** Maximise $-\tfrac12\sum_{z_i=z_j}|\delta^S_{ij}-(m_{w_i}-m_{w_j})|^2_{\Psi^{-1}}$ subject to the gauge. Because $\Psi$ is shared, this decouples per coordinate into a weighted graph-Laplacian least-squares problem: $L_H M = B$, with $L_H=\sum_{\text{same}}(e_{w_i}-e_{w_j})(e_{w_i}-e_{w_j})^\top$ and $B=\sum_{\text{same}}(e_{w_i}-e_{w_j})\delta_{ij}^{S\top}$, plus the gauge row.
3. **$\theta$-step** (closed form, per coordinate):
   - $\sigma_S^2=\max(\sigma^2_{\min},\ \sum_{\text{same}}|r^S|^2/(T\cdot D\cdot n_S))$, and likewise $\sigma_H^2$ over different-class edges.
   - $\Psi_{kk}=\mathrm{clip}\big(\frac1{n_S}\sum_{\text{same}}(\delta^S_{ij}-\Delta m_{ij})_k^2,\ \psi_{\min},\ \Omega_{kk}\big)$.
4. **$z$-step.**
   - Proposal: signed spectral clustering of $\lambda$ (normalised Laplacian of $\lambda_+$, the positive part, embedded in $K$ dimensions, then k-means). The proposal is accepted only if $J$ does not decrease.
   - Then ICM: move one node to the label that most increases $\sum_{j:(i,j)\in E}[z_i=z_j]\lambda_{ij}$, only if the gain is at least $\epsilon>0$. Repeat until no such move exists.

Initialisation: $m=0$ and $\theta$ from the gauge-frame kNN distances. The first $z$ comes from spectral clustering on $\lambda$ computed with $m=0$, which is OGSC with an Occam-normalised kernel.

## 4. Claims and proofs

### Theorem 1 (monotone ascent and finite termination of labels)
**Assumptions:** the floors $\sigma^2_{\min}>0$ and $\psi_{\min}>0$; $\Omega\succ0$ fixed; $E$ finite; ICM tolerance $\epsilon>0$.
**Claim:** $J$ never decreases across steps 1–4 and converges. $z$ changes only finitely many times.

*Proof.*
- **Step 1:** only energy-decreasing GN steps are accepted, so each $E^S_{ij}$ and $E^H_{ij}$ is non-increasing, and $J$ is non-decreasing whatever $z$ is.
- **Step 2:** the objective is a concave quadratic in $M$ restricted to the gauge hyperplane. The returned point is its exact maximiser (Theorem 3), so $J$ does not decrease. Only the $S$ terms depend on $m$.
- **Step 3:** each term depends on one variance $v$ only through $-\tfrac12(s/v+\log v)$ (times a positive count). That function is unimodal in $v$ with maximum at $v=s$, so the box-constrained maximiser is the clip of $s$. Hence the update is the exact constrained maximiser. This needs $\Psi$ diagonal. For a full $\Psi$, an elementwise cap is not the constrained maximiser.
- **Step 4:** the proposal is accepted only if $J$ does not decrease, and each ICM move raises $J$ by at least $\epsilon$.
- **Bounded above:** every term of $-E$ is at most $-\frac{D}{2T}\log(2\pi\sigma^2_{\min})-\frac12\log\det(2\pi\,\mathrm{diag}(\psi_{\min}))$, and $|E|<\infty$.
- A monotone sequence bounded above converges.
- Each ICM change of $z$ gains at least $\epsilon$, so the number of ICM changes is at most $(\sup J-J_0)/\epsilon$. Spectral proposals that change $z$ without raising $J$ are rejected under the tie rule "keep current".

∎

**Exact vs approximate.** The ascent itself is exact. $J$ is a *profile composite* likelihood (G4 + profiling over $\delta$), not the marginal likelihood. Stationarity of the limit is not claimed: GN finds local minima, and the $z$-step is a heuristic for an NP-hard problem.

### Theorem 2 (no collapse: the true partition is the maximiser when edges are sign-separable)
**Assumptions:**
- **(S1)** $\lambda_{ij}>0$ for every same-class edge and $\lambda_{ij}<0$ for every different-class edge.
- **(S2)** every true class is connected in $E$ using same-class edges.
- **(S3)** every pair of true classes has at least one edge of $E$ between them.

**Claim:** among partitions with at most $K$ blocks, the true partition $z^*$ is the unique maximiser (up to relabelling) of $\Lambda(z)=\sum_{z_i=z_j}\lambda_{ij}$.

*Proof.* Take $z\neq z^*$. Then $z$ either (a) separates two glyphs of the same true class, or (b) joins two glyphs of different true classes.
- In case (a), by (S2) the path between them inside the class contains an edge that $z$ cuts. That edge contributes $\lambda>0$ to $\Lambda(z^*)$ and nothing to $\Lambda(z)$.
- In case (b) with no case (a), $z$ is a coarsening of $z^*$. Some merged pair of classes has an edge by (S3), and that edge adds $\lambda<0$.
- Let $\Delta = \Lambda(z^*) - \Lambda(z)$. In both cases $\Delta$ is the sum of the positive within-class weights $z$ cuts plus the magnitudes of the negative cross-class weights $z$ joins. The first set is non-empty in (a) and the second is non-empty in (b), so $\Delta > 0$.

∎

**The Occam mechanism behind (S1).** Suppose the residual vanishes at the alignment ($r=0$), so pure shape similarity cannot tell the hypotheses apart. Then
$$\lambda_{ij}=\tfrac12|\delta|^2_{\Omega^{-1}}-\tfrac12|\delta-\Delta m_{ij}|^2_{\Psi^{-1}}+\tfrac12\log\frac{\det\Omega}{\det\Psi}+\frac{D}{2T}\log\frac{\sigma_H^2}{\sigma_S^2}.$$
So $\lambda_{ij}>0$ exactly when $\delta$ lies in an ellipsoid around the writers' predicted offset $\Delta m_{ij}$, whose size is set by the log-volume ratio $\log\det\Omega/\det\Psi$ (an Occam factor). A pair that matches only through a deformation unexplained by the writers' styles (6↔9 by rotation, n↔u, or a shape pulled into another by a large warp) is pushed toward "different", even with a perfect residual. This replaces the OT-WG log-det term, which measured the *sample's* Jacobian and hurt on every seed (NOTES §8).

**Not claimed.** (S1) is not guaranteed by the model. It is an empirical property, measured in Test T2 as the fraction of correctly signed edges and the AUC of $\lambda$.

### Theorem 3 (gauge and identifiability of writer offsets)
**Assumptions:** $\Psi\succ0$ diagonal. $H_z$ is the writer co-membership graph: vertices are writers, with an edge $(w_i,w_j)$ for each $(i,j)\in E$ with $z_i=z_j$ and $w_i\neq w_j$.
**Claim:**
- (i) $J$ depends on $m$ only through the differences $\Delta m$, so $m_w\mapsto m_w+c$ for all $w$ leaves $J$ unchanged.
- (ii) The $m$-step has a unique maximiser on the gauge hyperplane $\sum_w n_w m_w=0$ if and only if $H_z$ is connected.
- (iii) $J$ contains no class template, so it has no per-class gauge, unlike OT-WG Prop 3.

*Proof.*
- (i) is immediate from the form of $E^S$.
- (ii) Per coordinate $k$, the objective is $-\frac{1}{2\Psi_{kk}}\big(M_k^\top L_H M_k - 2B_k^\top M_k+\text{const}\big)$, with Hessian proportional to $L_H$. $L_H$ is a graph Laplacian, so it is positive semi-definite, and its null space is spanned by the component indicator vectors. That null space is $\mathrm{span}(\mathbf 1)$ if and only if $H_z$ is connected.
- The gauge constraint $n^\top M_k=0$ with $n>0$ excludes $\mathbf 1$, because $n^\top\mathbf 1>0$. So the quadratic is strictly concave on the hyperplane exactly when the null space is $\mathrm{span}(\mathbf 1)$.
- If $H_z$ has $c>1$ components, each component's offsets are determined only up to its own constant, and one gauge row cannot fix $c$ constants.
- (iii) is by inspection.

∎

**Exact vs approximate.** In Lie coordinates, $\delta_{ij}=g_i-g_j$ is exact for the abelian (translation) directions. For rotation, shear, aspect and warps the composition is $\log(e^{g_i}e^{-g_j})=g_i-g_j+\tfrac12[g_i,-g_j]+\dots$ (BCH), so the model holds to first order, with error $O(|g_i||g_j|)$. This is the same caveat as NOTES §4. Test T3 measures the error.

### Theorem 4 (writer invariance)
**Assumptions:**
- **(W1)** one writer $w_0$'s glyphs are all transformed, $\nu_i'=\rho(h)\nu_i$, where $h$ commutes with every pose in play: translations, or the centre of $G$.
- **(W2)** every GN solve returns the global minimiser over $\mathcal B$, and the shifted minimisers stay inside $\mathcal B$.
- **(W3)** the spectral and ICM steps are deterministic functions of $\lambda$.

**Claim:** WSCC returns the same $z$ on $\{\nu'\}$ as on $\{\nu\}$. Writer $w_0$'s offset absorbs $h$, re-centred by the gauge: $m'_{w_0}-m'_w=m_{w_0}-m_w+h$.

*Proof.*
- **Candidate graph:** $\phi$ is computed after gauge normalisation. For translations this is exact (Prop A of `test_ogsc.py`), so $E$ is unchanged.
- **Same-class energies:** for an edge with $w_i=w_0\ne w_j$, the map $\delta\mapsto\delta+h$ is a bijection of feasible sets (W2). Under it $r_{ij}$ is unchanged, because $\rho(\delta+h)^{-1}\rho(h)\nu_i=\rho(\delta)^{-1}\nu_i$ by (W1). The $S$-prior term is unchanged too, because $\Delta m'_{ij}=\Delta m_{ij}+h$. So $\min E^S$ is unchanged, and similarly when $w_j=w_0$ with $-h$.
- **Different-class energies:** $\min E^H$ is **not** invariant, because its prior is centred at 0. Its value changes by at most $\tfrac12(|\delta^H+h|^2_{\Omega^{-1}}-|\delta^H|^2_{\Omega^{-1}})$.
- So exact invariance needs one more condition: **(W4)** the $H$-prior is flat on the shifted region (uniform $\Omega$ on $\mathcal B$), or $h$ is translation-only and $\Omega_{tt}=\infty$. We take $\Omega_{tt}=\infty$, since translation is already removed by the gauge.
- Under (W1)–(W4) the whole iteration commutes with the transformation, so $\lambda$ and therefore $z$ are identical.

∎

**Exact vs approximate.** Exact for translation, and trivially for isotropic scale via gauge normalisation. For rotation it is first-order (BCH) and holds only to the extent the $H$ prior is flat, which Test T4 measures. This is weaker than a blanket "writer-invariant" claim, and the paper should say so.

### Theorem 5 (an oracle statement: with the true offsets known, synchronization cannot hurt the edge test)
**Assumptions:** (G2), (G3), (G5); the true $m$ is known; writer pairs are random.
**Claim:** the Bayes risk of the optimal $S$-vs-$H$ edge test using $(r,\delta,\Delta m)$ is at most the risk using $(r,\delta)$. For Gaussians, the Chernoff/Bhattacharyya bound factorises:
$$BC_{S,H}(r,\delta\mid\Delta m)=BC(r)\cdot BC(\delta\mid\Delta m),$$
and the $\delta$ factor is strictly below 1 unless $\Psi=\Omega$ and $\Delta m=0$.

*Proof.* Conditioning on additional information cannot increase Bayes risk, since the optimal rule given more information can ignore it. The factorisation follows from (G5), because the Bhattacharyya coefficient of a product of independent coordinates is the product of the coefficients. For two Gaussians, $BC=1$ if and only if their means and covariances coincide. ∎

Without synchronization ($m\equiv0$), the same-class $\delta$ spreads as $N(0,\Psi+\mathrm{Cov}(\Delta m))$, which is closer to $N(0,\Omega)$. That is the formal sense in which knowing the writers' offsets can sharpen the test. It is a statement about known offsets: it does not say that estimated offsets help, and the measured effect with estimated offsets is small (Part IV, section 21). **With estimated $m$** the claim is asymptotic: $\hat m$ is the Laplacian least-squares solution, with covariance $\Psi\,L_H^{+}$, which shrinks as each writer gets more same-class edges. Test T5 checks it on finite data.

## 5. Exact vs approximate (summary)

| statement | status |
|---|---|
| ascent of $J$, finite label changes | exact (given floors and $\epsilon$) |
| $J$ = profile composite likelihood | modelling choice (G4), not the marginal likelihood |
| true partition = unique maximiser | exact **under** (S1)–(S3); (S1) is empirical |
| gauge / identifiability of $m$ | exact in Lie coordinates; offsets model $\delta_{ij}=\Delta m$ exact for translations, first-order (BCH) otherwise |
| writer invariance | exact for translation and scale; first-order for rotation and shear |
| sync helps the edge test | exact with known $m$; asymptotic with estimated $m$ |
| global optimum of $z$ | **not claimed** (correlation clustering is NP-hard) |

## 6. Numerical tests (synthetic, CPU, < 2 min each): `tests/test_wscc.py`

Data: random stroke templates (cubic Bézier letters), $K=6$ classes, 8 writers with planted offsets (translation, rotation, shear), 3 glyphs per (writer, class), per-glyph jitter.

| test | checks | pass criterion |
|---|---|---|
| T1 | $J$ trace over iterations | non-decreasing at every block step (tolerance 1e-9) |
| T2 | sign-separability and Thm 2 | on a planted instance with (S1)–(S3) true, brute-force/ICM optimum = truth; report AUC of $\lambda$ and % correctly signed edges |
| T3 | Thm 3 | $L_H$ rank $= n_W-1$ when connected; translation-only offsets recovered to < 1e-6 from noiseless $\delta$; rotation BCH error reported |
| T4 | Thm 4 | translate one writer: identical labels and $\lambda$ up to 1e-8; rotate one writer by 10°: label agreement reported |
| T5 | Thm 5 | AUC of $\lambda$ with synchronization > AUC with $m\equiv0$, on planted offsets |

## 7. Experiment protocol

- **Datasets:**
  - Omniglot Latin, with drawer index as writer and with 8 synthetic writers. Same 5 splits as `runs/multiseed`, test = unseen writers.
  - Dev alphabets for every hyperparameter: Greek, Cyrillic.
  - Real-writer data, which needs download access: NIST SD19 / EMNIST with HSF writer ids, CASIA-HWDB1.1 (real writers, large K), HP Labs Tamil, IAM character crops.
- **Baselines:**
  - pixel k-means, gauge-frame varifold k-means, OT-WG (full and no-logdet), OGSC (= WSCC with $m\equiv0$ and no Occam).
  - SimCLR + k-means, SimCLR + spectral, SCAN.
  - SupCon trained with labels on the other 29 alphabets (a supervised-transfer upper reference, the KCL/MCL setting).
  - Fan–Khoo–Zhao joint CD + synchronization restricted to rotation, as the closest prior art.
- **Metrics:** Hungarian ACC, NMI, ARI, writer leakage (global and within-class). Paired per-seed differences with win/tie/loss.
- **Ablations:** $m\equiv0$ (no synchronization), no Occam normalisers ($\Psi=\Omega$ in the log-det), $\delta$-term dropped (residual only), no ICM, affine only.

## 8. Literature checks needed before claiming novelty

1. "joint clustering and synchronization" beyond Fan–Khoo–Zhao: heterogeneous / multi-reference synchronization, cryo-EM 2D classification with per-micrograph nuisance.
2. Crossed / factorised synchronization: group elements indexed by a **nuisance factor shared across communities**. Search terms: "synchronization with shared nuisance", "multi-way synchronization", "style synchronization".
3. Correlation clustering with likelihood-ratio edge weights from transformation consistency (multi-object matching, permutation synchronization with clustering).
4. Handwriting: writer-adaptive clustering (Nosary et al.; Bensefia et al.; Tenenbaum–Freeman bilinear), "writer normalization" in HTR.
5. Tangent-distance / transformation-invariant kernels used with the transformation as a feature (not only the residual).
6. "transformation-invariant graph clustering handwriting" and "style-equivariant spectral clustering" (both suggested by the coordinator).

---

# Part II: what survived real data (added after implementation)

## 9. The likelihood version (WSCC, sections 2-4) collapses on real glyphs

On synthetic stroke glyphs WSCC recovered every class and passed T1-T4 (`tests/test_wscc.py`). On Omniglot
Greek (dev alphabet) it collapsed to 3-7 clusters out of 24. Diagnosis (Greek, seed 0, 1438 candidate edges, 23% same-letter):

| edge score | AUC (same vs different letter) |
|---|---|
| global likelihood ratio lambda (sections 2-3) | 0.84 |
| raw orbit residual r(delta) | 0.88 |
| orbit residual with per-glyph scale r/(s_i s_j) | **0.93** |
| deformation consistency alone, -|delta - Delta m|^2_Psi | 0.61 |

Two causes, both fixable in the theory but not worth keeping in this form:
1. **Profile likelihood degeneracy.** With delta profiled out and a normalised prior N(Delta m, Psi), shrinking
   Psi raises J without bound: the per-edge delta follows the prior mean, so the residual barely changes while
   -1/2 logdet Psi grows. Replacing the profile by the Laplace marginal (prior volume / posterior volume
   = 1/2 logdet(I + Psi^1/2 J^T J Psi^1/2 / T s2)) removes the degeneracy. This is the same lesson as NOTES §1-2.
2. **One global noise level cannot fit all letters.** Letters differ a lot in how much they vary, so a 2-component
   edge mixture with global (sigma_S, sigma_H) puts every edge in the "same" component (pi -> 1).
   Per-glyph scales s_i (heteroscedastic noise sigma_ij^2 = s_i s_j) fix the edge scores (AUC 0.93).

The code keeps WSCC (Laplace-marginal edge energies, edge-mixture EM with safeguarded steps) for the record:
`otwg/wscc.py`, variants `wscc*`.

## 10. The architecture that works: WSOG (Writer-Synchronized Orbit Graph)

Same ingredients as WSCC, with the two fixes above built in and the likelihood clustering step replaced by
spectral clustering, whose exact-recovery guarantee (Prop C) does not need calibrated probabilities:

1. Gauge-normalise every glyph (centroid, RMS radius). Exactly invariant to translation and isotropic scale (Prop A).
2. Candidate pairs from Euclidean kNN in the gauge frame.
3. **Writer-synchronized pair alignment.** For each pair, minimise over the full style group (affine + warps, budget Sigma)
   d(i->j) = |phi(rho(delta)^-1 nu_i) - phi(nu_j)|^2 + s2 |delta - (m_wi - m_wj)|^2_{Sigma^-1}.
   The prior is centred at the **writers' predicted style difference**, not at 0. D_ij = min(d(i->j), d(j->i)).
4. **Heteroscedastic affinity** A_ij = exp(-D_ij / (s_i s_j)), s_i = distance to the 7th neighbour, kNN (k = 6).
5. Spectral embedding (normalised Laplacian, K eigenvectors, row-normalised), k-means.
6. **Writer synchronization**: from same-cluster, cross-writer pairs, m solves the Laplacian least-squares problem
   delta_ij ~ m_wi - m_wj with gauge sum_w n_w m_w = 0 (Theorem 3), then steps 3-5 are repeated (2 rounds).

Code: `otwg/orbitgraph.py` (`OrbitGraph(writer_offsets=True)`), variant `wsog` in `scripts/run_orbitgraph.py`.

### What is proved and tested for WSOG

| claim | status | test |
|---|---|---|
| A. gauge-normalised glyph, features and final labels invariant to translation + isotropic scale | exact | `test_ogsc.py` A (feature error 4e-16, labels identical) |
| B(i). orbit distance <= gauge-frame Euclidean distance on every pair | exact (delta = 0 feasible) | B(i), mean ratio 0.59 |
| B(ii). alignment energy never increases | exact (accept-only-if-decrease) | assert in the solver |
| B(iii). extra rotation/shear of a glyph costs at most the prior cost of the composed pose | exact for the global optimum; GN is local | holds on 99% of 300 pairs |
| C. no between-class edges and connected classes -> spectral clustering recovers the classes exactly | exact | ideal-graph test, ACC = 1.000 |
| C. Davis-Kahan sin-theta bound on the real graph | holds, but **vacuous** (bound = 1) at this scale | reported honestly |
| Thm 3. writer offsets identifiable iff the writer co-membership graph is connected; unique under the gauge | exact in Lie coordinates | T3a (error 2e-15), T3b (rank drops by one per extra component) |
| Thm 3. offsets model delta_ij = m_wi - m_wj | exact for translation, first-order (BCH) for rotation/shear | T3: BCH error median 0.022 at <= 15 deg |
| Thm 4. writer invariance | exact for translation and scale; first-order for rotation | T4a exact; T4b 10 deg rotation, labels 100% unchanged |
| writer offsets recovered on real Omniglot glyphs with planted rotations | correlation 0.885, magnitudes shrunk to about half by the prior after 2 rounds | `test_ogsc.py` D |
| Thm 5. synchronization sharpens the same/different decision | exact with known m; asymptotic with estimated m | T5 + benchmark (+1.9 / +2.2 ACC) |

Not claimed: global optimality of the clustering, or that the Davis-Kahan bound explains the accuracy.

## 11. Latin benchmark (5 seeds, test = writers never seen, same splits as runs/multiseed)

Full table: `runs/ogsc/summary.md`. Hyperparameters (k = 6, s2 rule 0.5) were chosen on Greek/Cyrillic only.

| test ACC (mean ± sd, 5 seeds) | drawers | synthetic writers |
|---|---|---|
| pixel k-means | 0.364 ± 0.024 | 0.321 ± 0.018 |
| varifold k-means, gauge frame | 0.772 ± 0.053 | 0.621 ± 0.091 |
| OT-WG full | 0.774 ± 0.027 | 0.713 ± 0.044 |
| OT-WG no log-det (best OT-WG) | 0.800 ± 0.025 | 0.749 ± 0.050 |
| orbit graph without alignment (Euclidean graph) | 0.841 ± 0.030 | 0.662 ± 0.056 |
| OGSC (orbit graph, no writer sync) | 0.892 ± 0.051 | 0.745 ± 0.037 |
| **WSOG** | **0.912 ± 0.048** | **0.766 ± 0.043** |
| **WSOG transductive** (unlabeled train-writer glyphs added to the graph) | 0.905 ± 0.017 | **0.843 ± 0.019** |

Paired per seed, WSOG vs:
- **best OT-WG:** +11.2 points on drawers (5/0/0 wins/ties/losses); +1.8 on synthetic (1/1/3, so not a clear win there).
  WSOG transductive beats it by 9.4 points on synthetic (5/0/0).
- **OGSC (writer sync removed):** +1.9 on drawers (3/0/2), +2.2 on synthetic (4/1/0).
- **Euclidean graph (orbit alignment removed):** +7.1 on drawers, +10.4 on synthetic (5/0/0 both).

Deep baselines (SimCLR + k-means/spectral, SCAN, IIC, SupCon) are run by `notebooks/experiments.ipynb`, plus a
10-epoch CPU SimCLR here (`deep.json` in each run folder).

## 12. Real writers: federated EMNIST (NIST SD19 with true writer ids)

Data: TensorFlow Federated release of EMNIST (`load_femnist` in `otwg/data.py`). For each seed, 30 real writers are sampled.
- **Capitals:** 26 letters, 1 glyph per (writer, letter), 780 glyphs.
- **Digits:** 10 digits, 2 glyphs per (writer, digit), 600 glyphs. Two glyphs per writer make within-class writer leakage measurable.

Test glyphs come from 9 writers never seen while fitting. SimCLR is pretrained on 20k glyphs from FEMNIST writers excluded from every split, for only 6 CPU epochs; the GPU notebook trains it properly. Full table: `runs/femnist/summary.md`.

| test ACC (5 seeds) | capitals | digits |
|---|---|---|
| pixel k-means | 0.310 ± 0.021 | 0.387 ± 0.054 |
| OT-WG full / no log-det | 0.282 / 0.372 | 0.297 / 0.434 |
| varifold k-means, gauge frame | 0.510 ± 0.044 | 0.606 ± 0.103 |
| SimCLR + k-means (6 CPU epochs) | 0.589 ± 0.061 | 0.732 ± 0.062 |
| SimCLR + spectral (6 CPU epochs) | 0.608 ± 0.051 | 0.772 ± 0.045 |
| orbit graph without alignment | 0.590 ± 0.057 | 0.657 ± 0.059 |
| OGSC (no writer sync) | 0.673 ± 0.062 | 0.773 ± 0.096 |
| **WSOG** | **0.691 ± 0.066** | **0.797 ± 0.084** |
| **WSOG transductive** | **0.724 ± 0.039** | 0.830 ± 0.049 |
| OGSC transductive | 0.693 ± 0.058 | **0.833 ± 0.080** |

Paired per seed (wins/ties/losses), WSOG vs:
- **SimCLR + spectral:** +8.3 on capitals (5/0/0), +2.4 on digits (3/0/2).
- **OGSC, i.e. writer sync removed:** +1.8 on capitals (4/0/1), +2.3 on digits (4/1/0). The direction is positive but the effect is small and not statistically significant over 5 seeds (see section 16 and Part IV): writer synchronization is a component that does not hurt and may help when writers differ more in style, not a primary contribution.
- **Orbit alignment removed:** +10 and +14 points (5/0/0).

Writer leakage within class (digits) drops from 0.274 (OGSC) to 0.259 (WSOG), against 0.303 for SimCLR + k-means.

OT-WG does badly on FEMNIST: below gauge-frame k-means and close to pixel k-means. The prototype mixture does not cope with the larger within-class variability of real NIST writers, which is the case the graph formulation was designed for.

Caveat: the deep baselines here are deliberately small (6 CPU epochs). Whether WSOG beats a properly trained SimCLR/SCAN/IIC, and the label-supervised SupCon reference, is what the GPU notebook run settles.


## 13. Test status (final code)

`tests/test_wscc.py`: 11/11 pass. `tests/test_ogsc.py`: 10/10 pass (the D threshold was set to corr > 0.8 after the first run gave 0.885; the shrinkage it reveals is reported above rather than hidden).


# Part III: complexity, convergence and the Kaggle results (added Dec 15)

## 14. Complexity of WSOG (as implemented in `orbitgraph.py`)
Notation: N glyphs, D feature dimension (128 to 256), m = 10 style parameters, c = `n_cand` = 15 candidate neighbours, T = `gn_iters` = 6, R = `writer_iters` = 2, K clusters.
- **Candidate graph:** the Euclidean distance matrix is O(N^2 D) once; candidate pairs P <= 2cN (symmetrised).
- **Orbit distance, one pair:** each Gauss-Newton iteration evaluates the varifold features and their Jacobian, O(n_pts * D * m) for n_pts <= 64 skeleton points, plus an m x m solve, O(m^3) (negligible). Per pair: O(T * n_pts * D * m).
- **Whole graph:** O((1 + R) * P * T * n_pts * D * m) = O(N) in glyph count for fixed c. It is linear in N, and pairs are independent, so it is embarrassingly parallel. Measured: about 3.6k pairs, 58 s (OGSC) and 183 s (WSOG, 3 passes) on 4 CPU cores; transductive (12k pairs) 214 s and 589 s.
- **Spectral step:** dense eigendecomposition of the N x N Laplacian is O(N^3). It is the bottleneck beyond N ~ 5k. With the kNN sparsity (k = 10) a Lanczos solver for K eigenvectors brings it to O(K N k) per iteration; the code uses dense `eigh` for N <= 800.
- **Writer update:** least squares with nW unknowns, O(|pairs| m + nW^3) per round.
- **Memory:** the dense N x N matrices (`Dm_`, `A_`) are O(N^2); only the P pair entries are non-trivial. A sparse version is a straightforward change.

## 15. Convergence: what is and is not guaranteed
1. **Per-pair Gauss-Newton (guaranteed):** only steps that lower the penalised energy E = |r|^2 + s^2 (d - mu)^T Sigma^-1 (d - mu) are accepted (damped, with the code asserting E <= E_start). So E is monotone non-increasing and bounded below by 0; it converges to a stationary value. It need not be the global minimum over the group (non-convex).
2. **Sandwich (guaranteed):** d(i -> j) <= |phi(nu_i) - phi(nu_j)|^2, because delta = mu is feasible; with a nonzero writer prior mean mu the bound holds with the prior term evaluated at delta = 0 (the mean-offset penalty), so the exact statement is d(i -> j) <= |phi_i - phi_j|^2 + s^2 mu^T Sigma^-1 mu.
3. **Writer rounds (not guaranteed to converge):** the loop labels -> M (least squares) -> distances -> labels is alternating, but the labelling is a spectral relaxation plus k-means, so there is no single objective that every step lowers. The code therefore runs a fixed R = 2 rounds; it does not claim a fixed point. What can be said: for fixed labels, the M update is the exact least-squares minimiser under the gauge constraint, and when the true labels are recovered and offsets are exact the update is consistent (Theorem 3 of Part I).
4. **Spectral stability (standard):** by Davis-Kahan, the embedding of the K leading eigenvectors moves by at most ||Delta L|| / (lambda_{K+1} - lambda_K) under a perturbation of the Laplacian. This is the formal sense in which writer correction "can only help": it helps only if it lowers the between-class edge weight; the between-class edge fraction does fall (e.g. 0.26 -> 0.18 -> 0.12 on digits seed 0 for Euclid -> OGSC/WSOG -> transductive).
5. **Exact recovery:** unchanged from Proposition C: if the graph has no between-class edges and every class is connected, normalised spectral clustering recovers the classes.

## 16. What the 5-seed FEMNIST ablations say about the claimed contributions (`docs/analysis/ABLATIONS.md`)
- **Orbit alignment is the main contributor:** +6.2 NMI points (capitals) and +6.4 (digits) over the same graph without alignment, 5/0/0 each, p < 0.01.
- **Writer synchronization is a small effect:** +0.8 NMI (capitals), +1.9 (digits) inductive; +1.0 and -0.5 transductive; no comparison is significant over 5 seeds (p about 0.10 to 0.70). The paper should not claim it as a main contribution without more writers or seeds.
- **Transduction (unlabeled train-writer glyphs in the graph) helps:** +3.4 and +5.3 NMI points (p about 0.02 to 0.03).
- **Against SCAN (Kaggle, NMI):** capitals 0.813 vs 0.810 (tie); digits 0.825 vs 0.876 (WSOG about 5 points behind).

## 17. Two negative results on closing the digits gap (Dec 15; `docs/analysis/SIMCLR_WSOG_ARGUMENT.md`, `docs/analysis/PURITY_RESULT.md`)
- WSOG with SimCLR features is, up to the measured invariance error, spectral clustering on SimCLR features, because SimCLR is already trained to be invariant to the same affine group.
- Writer ids as contrastive negatives: in FEMNIST digits 8% of SimCLR's 10-NN edges are same-writer, and 81% of them are same-class (the two copies of each digit), so treating same-writer pairs as negatives would damage digits. Removing them as cannot-link edges would change purity by under 1 point on digits (0.876 -> 0.881) and about 2 points on capitals (0.78 -> 0.80), where it relies on the protocol assumption "one glyph per class per writer". That cannot close a 5-point gap.


# Part IV: review fixes and Kaggle baselines (Dec 16)

## 18. Comparison table (test writers unseen, 5 seeds, mean ± SD)
Setting flags: **ind.** = inductive (graph built on the test glyphs only), **trans.** = transductive (graph also contains unlabeled train-writer glyphs). All accuracies use the same Hungarian matching of cluster ids to classes (`otwg/metrics.py:hungarian_acc`). WSOG's labels are the k-means labels on the spectral embedding; there are no soft assignments, so no hardening step is involved (a reviewer comment on this point does not apply to the code).

| method | setting | complexity | caps NMI | caps ACC | digits NMI | digits ACC |
|---|---|---|---|---|---|---|
| SupCon (uses labels, reference only) | labelled pretrain | O(N) inference | 0.961 | n/a | 0.986 | n/a |
| SCAN | trained on target glyphs | O(N) inference + training | 0.810 | n/a | 0.876 | n/a |
| WSOG | trans. | graph O(c N T) + dense O(N^3) spectral | 0.813 ± 0.032 | 0.724 ± 0.039 | 0.825 ± 0.048 | 0.830 ± 0.049 |
| WSOG, local 3-round re-run | trans. | same | 0.799 ± 0.050 (4 seeds) | 0.716 ± 0.078 (4 seeds) | 0.796 ± 0.058 | 0.774 ± 0.034 |
| WSOG | ind. | same | 0.778 ± 0.043 | 0.691 ± 0.066 | 0.772 ± 0.076 | 0.797 ± 0.084 |
| OGSC (no writer sync) | ind. | same | 0.770 ± 0.041 | 0.673 ± 0.062 | 0.753 ± 0.091 | 0.773 ± 0.096 |
| SimCLR + spectral (Kaggle checkpoint) | ind. | O(N) inference + O(N^3) spectral | 0.772 ± 0.038 | 0.659 ± 0.068 | 0.831 ± 0.063 | 0.862 ± 0.059 |
| HOG + k-means | ind. | O(N) | 0.568 ± 0.040 | 0.381 ± 0.035 | 0.443 ± 0.019 | 0.458 ± 0.027 |
| HOG + GMM (PCA 20, diagonal) | ind. | O(N) | 0.564 ± 0.021 | 0.375 ± 0.024 | 0.410 ± 0.063 | 0.403 ± 0.053 |
| OT-WG prototype mixture (earlier model, retired) | ind. | O(N K) per EM step | 0.564 | n/a | 0.422 | n/a |

Sources and caveats:
- SCAN, SupCon (Kaggle), SimCLR+spectral, HOG rows: 5-seed numbers from the GPU notebook run (now stored in `runs/experiments/`; the 10-seed results that supersede this table are in `docs/analysis/BENCHMARK.md`). The WSOG and OGSC rows are from the stored CPU run (`runs/femnist/summary.md`).
- A local re-run of WSOG transductive with 3 writer rounds gave 0.796 ± 0.058 (digits) and 0.799 ± 0.050 (capitals, 4 seeds); see `docs/analysis/CONVERGENCE.md`. Both sets are within seed noise, but on digits the gap to SCAN is 5 to 8 points depending on the run.
- "Complexity" is per the implementation: orbit distances are computed only on c N candidate pairs (c = 15), so that step is linear in N; the dense Euclidean candidate search and the dense eigendecomposition are O(N^2) and O(N^3). A reviewer's "O(n^2) orbit distance" holds only if every pair were aligned, which the code does not do.
- Omniglot Latin (not in this table): "writers" are the drawer index in the file names, which is not guaranteed to be the same person across characters; treat the Omniglot writer results as a proxy-writer stress test, not as real-writer evidence.

## 19. Third dataset: MNIST with a synthetic writer id
Writer id = index mod 5 on a random draw of 1000 MNIST digits (100 per class); the test set is the one held-out writer (200 glyphs). The proxy carries no style information by construction, so this checks the orbit graph on a clean digit set and says nothing about writer correction.

| method | NMI | ACC |
|---|---|---|
| HOG + k-means | 0.616 ± 0.018 | 0.600 ± 0.027 |
| SimCLR + spectral | 0.865 ± 0.016 | 0.910 ± 0.011 |
| SimCLR + k-means | 0.801 ± 0.042 | 0.853 ± 0.045 |
| OGSC without alignment (Euclidean graph) | 0.718 ± 0.025 | 0.715 ± 0.047 |
| OGSC | 0.801 ± 0.037 | 0.845 ± 0.052 |
| WSOG (inductive) | 0.801 ± 0.037 | 0.845 ± 0.052 |

Reading: orbit alignment adds +8.3 NMI over the same graph without it, which repeats the FEMNIST finding. WSOG equals OGSC because the inductive test set holds a single writer, so there are no cross-writer pairs to estimate offsets from (expected). SimCLR+spectral is 6 points above OGSC on MNIST; the SimCLR checkpoint was pretrained on FEMNIST digits and letters (different writers, but the same glyph domain), so this row is favourable to SimCLR. The transductive WSOG row of the MNIST run (`wsog_transductive` in `scripts/mnist_proxy_run.py`) was not in the reported numbers.

## 20. Fan, Khoo and Zhao (2021) versus WSOG
Fan, Khoo and Zhao, "Joint community detection and rotational synchronization via semidefinite programming" (arXiv 2105.06031; SIAM J. Math. Data Sci. 2022), solve a related coupled problem: nodes belong to communities and carry an unknown rotation, and pairwise measurements are consistent only after those rotations are removed, so community structure and synchronization are estimated together by a convex (SDP) relaxation. This paragraph is written from the title and abstract only; the paper must be read before submission and the comparison below checked against it.
Differences, as intended in this work: (i) the nuisance variable here is attached to the **writer**, not to each node, and a writer's offset is shared across all classes the writer wrote, which is what makes it estimable from few glyphs; (ii) the group is a 10-parameter style group (affine + warps), not SO(d), with a prior budget that stops unlimited alignment; (iii) WSOG uses a non-convex, pairwise Gauss-Newton alignment followed by spectral clustering, with no SDP relaxation and no recovery guarantee for the joint problem; (iv) its measured benefit is small (section 21). Their SDP route carries guarantees WSOG does not have.

## 21. Positioning of the writer correction (reworded)
Writer synchronization is a component that does not hurt and may help when writers differ more strongly in style; on real FEMNIST writers its measured gain is +0.8 to +1.9 NMI inductive and about zero transductive, not significant over 5 seeds (`docs/analysis/ABLATIONS.md`), and the writer rounds change NMI by under 0.01 on average (`docs/analysis/CONVERGENCE.md`). Orbit alignment (+6.2 and +6.4 NMI, 5/0/0 seeds, p < 0.01) is the primary contribution. Theorem 5 is an oracle statement (known offsets) and should be presented as such.

## 22. Why the digits gap exists
See `docs/analysis/DIGITS_GAP.md`: WSOG loses mostly on the digit 1 (recall 0.56 against 1.00) and on 8/9, 2/3 confusions; alignment shrinks other glyphs toward 1 by 0.50 against 0.65 for other targets.

# Related papers

Papers related to WSOG, grouped by their role. The PDFs are kept locally and are not committed
(`.gitignore`), because several are publisher copies that may not be redistributed. Each entry links
to its official page so the folder can be rebuilt. BibTeX entries are in [references.bib](references.bib).

## 01. Closest prior work (must be cited and distinguished)

| paper | relation to WSOG |
|---|---|
| Fan, Khoo, Zhao (2021). *Joint community detection and rotational synchronization via semidefinite programming.* [arXiv:2105.06031](https://arxiv.org/abs/2105.06031) | Clustering plus group synchronization at the same time. One rotation per node; WSOG has one style offset per writer, shared across all clusters, and a non-compact style group. |
| Singer, Wu (2012). *Vector diffusion maps and the connection Laplacian.* [arXiv:1102.0075](https://arxiv.org/abs/1102.0075) | Uses alignment angles between neighbours for consistency within a class (cryo-EM). |
| Zhao, Singer (2014). *Rotationally invariant image representation for viewing direction classification in cryo-EM.* [arXiv:1309.7643](https://arxiv.org/abs/1309.7643) | Pairwise rotational alignment followed by graph clustering, the same recipe as OGSC for rotations only. |
| Simard, LeCun, Denker (1993). *Efficient pattern recognition using a new transformation distance.* [NeurIPS](https://proceedings.neurips.cc/paper/1992/hash/26408ffa703a72e8ac0117e74ad46f33-Abstract.html) | Tangent distance: transformation-invariant distance for handwriting. WSOG's tangent-distance baseline. |
| Simard, LeCun, Denker, Victorri (1998). *Transformation invariance in pattern recognition: tangent distance and tangent propagation.* [PDF](http://yann.lecun.com/exdb/publis/pdf/simard-00.pdf) | Longer treatment of tangent distance; the 7 transformations used in `scripts/extra_baselines.py`. |
| Tenenbaum, Freeman (2000). *Separating style and content with bilinear models.* Neural Computation 12(6). [MERL report](https://www.merl.com/publications/docs/TR99-04.pdf) | Style x content factorisation, supervised and linear; WSOG is unsupervised in content and uses a group-valued style. |

## 02. Method building blocks

| paper | used for |
|---|---|
| Charon, Trouvé (2013). *The varifold representation of non-oriented shapes for diffeomorphic registration.* [arXiv:1304.6108](https://arxiv.org/abs/1304.6108) | Glyphs as varifolds (oriented stroke measures), `otwg/represent.py` |
| Williams, Seeger (2001). *Using the Nyström method to speed up kernel machines.* [NeurIPS](https://proceedings.neurips.cc/paper/2000/hash/19de10adbaa1b2ee13f77f679fa1483a-Abstract.html) | Nyström features of the varifold kernel |
| Ng, Jordan, Weiss (2002). *On spectral clustering: analysis and an algorithm.* [NeurIPS](https://proceedings.neurips.cc/paper/2001/hash/801272ee79cfde7fa5960571fee36b9b-Abstract.html) | The spectral clustering step |
| Zelnik-Manor, Perona (2005). *Self-tuning spectral clustering.* [NeurIPS](https://proceedings.neurips.cc/paper/2004/hash/40173ea48d9567f1f393b20c855bb40b-Abstract.html) | Self-tuning kNN affinity |
| Jaderberg et al. (2015). *Spatial transformer networks.* [arXiv:1506.02025](https://arxiv.org/abs/1506.02025) | Learned alignment, the deep-learning counterpart of explicit alignment |
| Cohen, Welling (2016). *Group equivariant convolutional networks.* [arXiv:1602.07576](https://arxiv.org/abs/1602.07576) | Built-in invariance to a group, an alternative to aligning along it |

## 03. Baselines in the benchmark

| paper | baseline |
|---|---|
| Van Gansbeke et al. (2020). *SCAN: Learning to classify images without labels.* [arXiv:2005.12320](https://arxiv.org/abs/2005.12320) | `scan` |
| Chen et al. (2020). *A simple framework for contrastive learning of visual representations.* [arXiv:2002.05709](https://arxiv.org/abs/2002.05709) | `simclr_kmeans`, `simclr_spectral` |
| Khosla et al. (2020). *Supervised contrastive learning.* [arXiv:2004.11362](https://arxiv.org/abs/2004.11362) | `supcon_*` (supervised reference) |
| Ji, Henriques, Vedaldi (2019). *Invariant information clustering.* [arXiv:1807.06653](https://arxiv.org/abs/1807.06653) | `iic` |
| Oquab et al. (2023). *DINOv2: Learning robust visual features without supervision.* [arXiv:2304.07193](https://arxiv.org/abs/2304.07193) | `dino_*` |
| Caron et al. (2021). *Emerging properties in self-supervised vision transformers.* [arXiv:2104.14294](https://arxiv.org/abs/2104.14294) | DINO, the predecessor of DINOv2 |
| Dalal, Triggs (2005). *Histograms of oriented gradients for human detection.* [PDF](https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf) | `hog_*` |

## 04. Deep clustering and learning to cluster

| paper | relevance |
|---|---|
| Xie, Girshick, Farhadi (2016). *Unsupervised deep embedding for clustering analysis (DEC).* [arXiv:1511.06335](https://arxiv.org/abs/1511.06335) | Classic deep clustering |
| Li et al. (2021). *Contrastive clustering.* [arXiv:2009.09687](https://arxiv.org/abs/2009.09687) | Recent contrastive deep clustering, a candidate extra baseline |
| Hsu, Lv, Kira (2018). *Learning to cluster in order to transfer across domains and tasks (KCL).* [arXiv:1711.10125](https://arxiv.org/abs/1711.10125) | Supervised transfer to clustering, the setting of the SupCon reference |
| Hsu et al. (2019). *Multi-class classification without multi-class labels (MCL).* [arXiv:1901.00544](https://arxiv.org/abs/1901.00544) | Same |

## 05. Datasets

| paper | dataset |
|---|---|
| Lake, Salakhutdinov, Tenenbaum (2015). *Human-level concept learning through probabilistic program induction.* Science 350(6266). [DOI](https://doi.org/10.1126/science.aab3050) | Omniglot |
| Lake, Salakhutdinov, Tenenbaum (2019). *The Omniglot challenge: a 3-year progress report.* [arXiv:1902.03477](https://arxiv.org/abs/1902.03477) | Omniglot |
| Cohen et al. (2017). *EMNIST: an extension of MNIST to handwritten letters.* [arXiv:1702.05373](https://arxiv.org/abs/1702.05373) | EMNIST (FEMNIST source) |
| Caldas et al. (2018). *LEAF: A benchmark for federated settings.* [arXiv:1812.01097](https://arxiv.org/abs/1812.01097) | FEMNIST with writer ids |
| LeCun et al. (1998). *Gradient-based learning applied to document recognition.* Proc. IEEE 86(11). [PDF](http://yann.lecun.com/exdb/publis/pdf/lecun-01a.pdf) | MNIST |

## 06. Other

| paper | relevance |
|---|---|
| Garin, Tauzin (2019). *A topological "reading" lesson: classification of MNIST using TDA.* [arXiv:1910.08345](https://arxiv.org/abs/1910.08345) | Topological features for digits; alternative considered and rejected in `docs/DESIGN.md` section 0 |

## Not included

- IAM and CASIA-HWDB dataset papers: the datasets need registration and are not used yet.

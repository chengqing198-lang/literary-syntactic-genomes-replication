# Lexicon-blind syntactic genomes decouple lexical reform from grammatical evolution in bilingual literary history

**Chenchen Wang** · University of Chinese Academy of Sciences · [ORCID](https://orcid.org/0009-0005-4884-3861)  
[Replication archive](https://github.com/chengqing198-lang/literary-syntactic-genomes-replication) · v1.1.0 · 29 December 2026 · MIT

![Graphical Abstract — Literary Syntactic Genomes](assets/graphical_abstract.jpg)

| Two-Millennia Series Overview | 中文科普一图读懂 |
| :---: | :---: |
| [![Syntactic Genomes Across Two Millennia](assets/two_millennia_overview.jpg)](assets/two_millennia_overview.jpg) | [![给两千年文本测序：句法基因组揭示了什么？](assets/chinese_summary_card.jpg)](assets/chinese_summary_card.jpg) |

English narrators wrote shorter sentences over time, yet authors’ grammatical profiles diverged after 1914. Thirteen authors appeared on both sides of that divide. Changes in the writers represented accounted for most of the shift in cadence. Across the Chinese collection, classical particles declined earlier than the largest changes in modifier placement. Chapter 80 of *Hongloumeng* falls inside the range observed in 26 comparison works. A change in sentence structure alone cannot establish authorship.

## Quantitative linguistics · v1.1.0

[Preprint](https://doi.org/10.5281/zenodo.25738554) · [Software](https://doi.org/10.5281/zenodo.25741773) · [Companion paper](https://doi.org/10.5281/zenodo.25751816)

The estimated timing of Chinese language change depends on what we measure. In 79 works by 48 authors, the Piotrowski–Altmann scalar curves reach their midpoints in 1880.95 and 1907.99, a 27.04-year gap. The profile midpoints are only 0.71 years apart (1906.76 and 1907.47). Both paired midpoint intervals include zero. The fitted rate ratios are 4.87 and 1.57.

Masked pan-chronic states give positive changes in net English divergence at K = 24, 39 and 48. Across 13 continuing authors, switching synchronic codebooks on the same works produces 13.66 times the mean divergence measured across periods with one shared codebook. Mean English Köhler S-motif length falls by 0.422 per century. Across 154 clusters, masked states improve on the scalar model by 0.186 nats [0.066, 0.307]. The genome improves on motifs by 0.236 [0.153, 0.316].

Run `python -B scripts/reproduce_ql_v1_1.py` to refit M0–M2 from `ql_chinese_progression.csv`. The four unclipped work scores are lex_scalar, syn_ModToStem, lex_F36 and syn_TrackI. Each author receives total weight one. The fit and interval tables include other date cutoffs. The 5,000-draw parameter intervals are supplied estimates. The verifier also recalculates turnover, completion, the time trend and chapter ranks from derived values.

Run `python -B scripts/verify_ql_v1_1.py` for these checks alone. Each row of the held-out table gives cluster mean losses for scalar, motifs, genome, fused and unsup. Positive gains equal baseline loss minus candidate loss. The verifier resamples the five columns together 10,000 times (seed 20261229) and reports percentile 95% intervals. It checks recorded fold drift and distinct training-set counts. It does not retrain the masked codebooks. The full verification command runs these checks alongside the original analyses.

## 中文简介

本研究考察 354 部作品，按 154 个作者簇进行验证。英语小说共 275 部，涉及 106 位作者。中文作品共 79 部，归入 48 个作者簇。剔除引语后，英语叙述句每世纪平均缩短 12.22 个词，1914 年前后节奏变化的 93.81% 来自作者群体更替。以明清至五四的总体变化为基准，晚清已完成古典虚词占比降幅的 65.76%，同期语法序列变化仅完成 26.61%。

《红楼梦》第八十回的语法断点在 26 部对照作品中位于第 61.5 百分位。对多个可能断点进行校正后，证据不足以据此判定作者更替。下列命令可在本地重算统计量、检验分词器并重绘插图。验证无需下载原文。科学论文数据仅提供已发表比较值。

## Reproduce on CPU

Use Python 3.11 and run from the repository root. Install once with `python -B -m pip install -r requirements.txt`. For exact rendering install Times New Roman regular and bold. The checks run offline with the supplied counts. Preserve LF line endings when cloning to keep byte checksums intact.

| Task | Command |
|---|---|
| Refit the models and draw both figures | `python -B scripts/reproduce_analyses_and_figures.py` |
| Verify the archive and estimates | `python -B scripts/verify_replication.py` |
| Run all tests | `python -B -m unittest discover -s tests` |

Refitting writes tables to `reproduced/` and PDFs and PNGs to `reproduced/figures/`. Verification uses a temporary directory, checks every entry in `SHA256SUMS.txt`, then prints `REPLICATION_PASS` on success. The release used NumPy 2.4.5, pandas 3.0.3, SciPy 1.17.1, statsmodels 0.14.6, scikit-learn 1.8.0 and Matplotlib 3.10.9. Library versions can affect tie ordering in grouped folds and font rendering.

## Estimates and uncertainty

| Contrast | Estimate | 95% interval or comparison | Probability |
|:---|---:|:---|:---|
| Narrative words per century | -12.22 | [-14.79, -9.64] | 1.28 × 10⁻¹⁵ |
| Jump in 1914, words | -0.13 | [-2.41, +2.14] | 0.908 |
| Dialogue share, words | -10.58 | [-15.27, -5.89] | 1.99 × 10⁻⁵ |
| Morphosyntax, change × 1,000 | +0.359 | [+0.071, +0.665] | 0.010 |
| Full profile, change × 1,000 | +0.384 | [+0.160, +0.620] | 0.002 |
| Cadence, turnover | 93.81% | [81.45%, 104.92%] | 0.001 |
| Cadence, continuing writers | 6.19% | [-4.92%, +18.55%] | 0.281 |
| Length, turnover | 90.76% | [76.60%, 103.00%] | 0.001 |
| Gain over best scalar, nats | +0.274332 | [+0.157106, +0.395677] | — |
| Gain over equal weights, nats | +0.323877 | [+0.228007, +0.418079] | — |
| Early particle decline | 65.76% | [32.58%, 138.34%] | 0.363 |
| Early grammatical change | 26.61% | [9.19%, 40.31%] | 0.002 |
| Early full profile change | 25.04% | [10.82%, 37.35%] | 0.001 |
| Victorian split, 1860 | +0.057 × 10⁻³ | [−0.414, +0.534] × 10⁻³ | 0.741 |
| Chapter 80, grammar | 61.5th percentile | Fixed / scan | 0.138 / 0.837 |
| Chapter 80, particles | 34.6th percentile | Fixed / scan | 0.077 / 0.625 |
| Qiludeng, chapter 72 | 72 of 108 | Fixed / scan | 0.0024 / 0.0734 |
| Post-tokenization distance | 8.57 × 10⁻⁵ | 20 books | <0.001 |
| Han projection distance | 0.0 | 1,491 chapters | Exact |
| All prose, words per century | −11.58 | [−14.12, −9.03] | 9.83 × 10⁻¹⁵ |
| Track I divergence × 1,000 before 1914 | 1.202 | [1.014, 1.405] | — |
| Track I divergence × 1,000 after 1914 | 1.561 | [1.247, 1.907] | — |
| Science, within-author share | 88.27% cadence | 91.12% lexical | — |

OLS intervals use author-clustered standard errors. The 1914 step and slope model increased AICc by 3.85. Searching the grid gave ΔAICc = −17.10 at 1800. This exploratory boundary depends on the available early novels. The symmetric Price decomposition compares 43 prewar and 32 later authors. The science rows in `mirror.csv` supply fixed reference shares from 55,841 author–paper links. The archive checks these values and does not include the underlying science records.

![Sentence length, divergence, decomposition and prediction](figures/Fig1_Anglophone_Evolution_and_Science_Mirror.png)

Author resampling uses 2,000 draws. Ratios can exceed 100% when components offset one another. For prediction, each outer fold excludes one author cluster and four grouped inner folds select the penalty and scalar comparator. Positive gains mean lower log loss. Against the best scalar the model won 115 times, tied 0 and lost 39. The paired interval uses 10,000 draws of 154 clusters. Changing held-out labels changed 0 decisions. All random sequences start from seed 20261229 or its deterministic derivatives.

| Chinese profile, % with 95% intervals | Ming–Qing | Late Qing | May Fourth |
|---|---:|---:|---:|
| Classical particles | 44.74 [38.96, 51.06] | 31.84 [27.71, 36.42] | 25.12 [17.77, 34.55] |
| Modifier to stem | 2.04 [1.69, 2.42] | 3.32 [2.86, 3.68] | 6.84 [5.80, 7.85] |
| Disyllabic stem chains | 25.96 [24.70, 27.37] | 23.17 [21.70, 25.18] | 14.29 [12.95, 15.67] |

Completion projects the middle epoch onto the axis between the first and last epochs. Probabilities for completion test the halfway point. Fixed and scan probabilities use 5,000 permutations of five-chapter blocks. The latter compare each observed statistic with the largest statistic across cuts. The Qiludeng result illustrates why selection matters. Punctuation editing changed profiles even after punctuation slots were removed. Projecting to Han characters before encoding eliminated this perturbation in all 1,491 chapters. The verifier aggregates stored chapter distances, while the optional extraction script implements the underlying edits.

![Chinese modernization and chapter comparisons](figures/Fig2_Chinese_TwoStage_Modernization_and_Hongloumeng_Layers.png)

## Repository and data dictionary

`scripts/` holds the tokenizer, witness extraction, estimation and verification code. `tests/` exercises both languages. `figures/` contains vector PDFs, 600 dpi PNGs and editable slide files. `data/` holds UTF-8 CSV and JSON records and NumPy archives. Blank numeric cells indicate unavailable estimates. The following keys link records across files.

| Records | Unit, identifiers and interpretation |
|---|---|
| Edition_inventory.csv and bilingual_literary_manifest.json | One row per work. SHA256 joins the inventory to the manifest. The manifest source_id becomes id. Credit preserves attribution. Cluster uses the first listed author, reducing 155 credits to 154 groups. |
| work_metrics.csv and work_profiles.npz | Zero-based row indexes each work and stream. Extra edition pairs have an edition prefix and are excluded from estimation. F stores 50 counts with 36 active Chinese columns. I and II store flattened 39 × 39 and 47 × 47 transition counts in row-major order. |
| vocabulary.json, functions_*.csv and counterexample.json | Ordered function lists, 12 scalar channels, narration frequencies and exact sentence examples. Code 0 separates sentences, 1–8 denote punctuation and 9–47 grammatical categories. Track 0 uses function counts, I removes punctuation slots and II retains them. |
| pairs_*.npz | ids orders both matrix axes. D_XY is cross-work distance, D_net corrects for within-work variation and JSD_M measures Jensen–Shannon divergence. |
| trend, ribbons, epoch_*, price, bridge_contributions, poles, mirror, pc_scores and pc_axes | Regression coefficients, fitted years, author dispersion, additive changes and shares, author examples, external comparisons and principal components. lo and hi bound 95% intervals. |
| zh_*, completion, grammar and transition_shifts | Epoch centroids, distances, endpoint projections and directed transition shares. ZH1 to ZH3 follow chronological order. |
| chapter_counts.npz, chapter_*, control_envelope, hongloumeng_tests and *_2x2 | Keys F_id and I_id index ordered rows by work. k counts eligible chapters and source identifies the printed cut. Matched controls use the nearest two-thirds cut. |
| strict_*, perturbations, punctuation_test, particle_mapping_x_slot_filter, fixed_vs_scanned and edition_invariance_audit | Sensitivity analyses for preprocessing, cut selection, punctuation and alternate editions. Distances are half squared Euclidean differences of frequencies. |
| predictions_*, author_paired_logloss, held_out_prediction_summary and placebo_checks | Losses in natural logarithms by work and then cluster. Each cluster has equal weight. The checks include the significant fixed-cut and punctuation results. |
| variance_hierarchy_summary, victorian_ci and empirical_master_public | Hierarchical summary of 21,383 eligible narrative blocks, pseudo-break interval, study design, checks and table sizes. |

## Witness provenance and citation

Use the Record field to locate [Project Gutenberg](https://www.gutenberg.org/) editions by ebook number and the Wikimedia Chinese digital library pages by title. The manifest records the processed text hashes. Live editions may change. The repository distributes derived measurements. Source texts remain subject to their respective terms and local copyright rules.

For optional extraction, place matching UTF-8 witnesses at their manifest paths under `corpus/`. Chinese extraction additionally requires OpenCC with the t2s configuration. For example, `python -B scripts/extract_witness_features.py pg70841` verifies the witness hash and writes a unit archive under `reproduced/units/`. See [CITATION.cff](CITATION.cff) for attribution and [LICENSE](LICENSE) for software reuse.

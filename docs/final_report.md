# Quality-Aware Adaptive Feature Matching for Robust UAV Image Registration

**CS867 · Computer Vision · NUST SEECS**  
Abdul Ahad (538491)

## Finding

Our training-free geometry-feedback adaptive feature matcher (GF-AFM) achieved **67.26% balanced success** on 35 previously studied UAV pairs and **73.42% on ten new pairs** under artificial degradation. On a separate timing sample, it took 60% less time than exhaustive search. The parent method succeeded more often on both sets. GF-AFM returned fewer inaccurate transforms and rejected more cases.

## 1. Research question

A UAV image can be dark enough to suppress keypoints or noisy enough to produce many unreliable ones. Can a first geometric fit identify when another matching attempt is worth its cost? We tested whether image quality helps order those attempts and whether rejecting weak fits avoids inaccurate registrations.

[MODS](https://cmp.felk.cvut.cz/~matas/papers/mishkin-2015-mods-cviu.pdf) already uses geometric support to decide when to attempt more transformations. [IRAF-SLAM](https://arxiv.org/abs/2507.07752) studies illumination-aware feature processing, and [LightGlue](https://arxiv.org/abs/2306.13643) adjusts computation in a learned matcher. Our contribution is a controlled test of photometric retries, pooled correspondences and a separate rejection rule on a laptop. These precedents rule out a broad claim of priority for adaptive matching. The [review of 18 studies](literature.md) explains the comparison choices.

## 2. How GF-AFM makes a decision

The estimator receives two RGB images and frozen settings. It maps the sensed image into the reference. Only the evaluator reads labels or knows which degradation produced an image.

1. Extract [SIFT](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf) with a low contrast threshold. Start with strong responses and a nearest-neighbour distance ratio below 0.75. If necessary, match the full descriptor sets at 0.80.
2. Use brightness, contrast, Laplacian variance and a noise estimate to order gamma adjustment, CLAHE, sharpening and denoising. Apply each operation to the original sensed frame. Reuse reference descriptors.
3. Pool correspondences across attempts. Resolve conflicts by descriptor ratio, allowing only one match per rounded four-pixel cell on each side. Fit a homography with OpenCV USAC_MAGSAC ([MAGSAC++](https://arxiv.org/abs/1912.05909)). Check residuals, inlier count, spatial coverage, conditioning, visible area, orientation and scale.
4. For a valid fit with *n* distinct inliers, the frozen score is *n* / (*n* + 20). Stop at 30 inliers. If support stays weak, try up to five stages and return the best valid fit with at least 17 inliers. Otherwise report failure. Earlier fits win ties. Exhaustive selection examines all six cumulative stages with the same ordering, merging, checks, ranking and acceptance rule.

**What changed from the proposal.** We tested the proposed geometric cues together. The four-term alternative weights count, inlier fraction, hull coverage and residual quality by 0.40, 0.15, 0.30 and 0.15. Development favored ranking by count after geometric checks. Both versions use an attempt budget and a calibration penalty for extra stages. We measured elapsed time separately so processor load cannot change a registration. The budget is an approximation of cost because stages take different amounts of time. The [method appendix](method.md) gives further details.

### Flowchart

```mermaid
flowchart TD
    A[Sensed image and reference image] --> B[Measure brightness, contrast, sharpness and noise<br/>This sets the filter order only]
    B --> C[Detect SIFT once in each image<br/>Contrast threshold 0.01, at most 3,000 keypoints]
    C --> S1[Stage 1: match strong keypoints, ratio 0.75<br/>Fit H with MAGSAC and check geometry]
    S1 --> D1{Valid geometry and n at least 30?}
    D1 -->|Yes| OK[Accept H and stop early]
    D1 -->|No| S2[Stage 2: match all keypoints, ratio 0.80<br/>Merge matches, fit H again, check geometry]
    S2 --> D2{Valid geometry and n at least 30?}
    D2 -->|Yes| OK
    D2 -->|No| S3[Stages 3 to 5: filter the original sensed image<br/>Next of gamma, CLAHE, sharpening, denoising]
    S3 --> M[Match at ratio 0.80, merge with earlier matches<br/>Remove conflicts, fit H again, check geometry]
    M --> D3{Valid geometry and n at least 30?}
    D3 -->|Yes| OK
    D3 -->|No, stage left| S3
    D3 -->|No, five stages done| D4{Best valid fit has n at least 17?}
    D4 -->|Yes| BEST[Accept the best fit]
    D4 -->|No| R[Reject: return no matrix]
```

Here *n* is the number of distinct inliers. The check runs after every stage, so an input uses only as many stages as it needs. No ground truth enters the flowchart.

### Formulas

**Algorithm**

| Quantity | Formula | Meaning |
|---|---|---|
| Brightness, contrast | $\mu=\frac{1}{M}\sum_{p} I(p),\quad \sigma=\sqrt{\frac{1}{M}\sum_{p}\left(I(p)-\mu\right)^2}$ | I is the gray image with M pixels. Dark: μ < 75. Low contrast: σ < 30. |
| Sharpness | $S=\mathrm{Var}\left(\nabla^2 I\right)$ | Variance of the Laplacian. Soft image: S < 100. |
| Noise | $\nu=\frac{\mathrm{median} \left\vert d-\mathrm{median}(d)\right\vert }{0.6745}$ | d is the diagonal Haar detail of each 2 × 2 block. Noisy: ν ≥ 10. |
| Ratio test | $d_1 \lt \tau d_2$ | Distances to the two nearest descriptors. τ = 0.75 in stage 1 and 0.80 afterwards. |
| Homography | $x'=\frac{h_{11}x+h_{12}y+h_{13}}{h_{31}x+h_{32}y+h_{33}},\quad y'=\frac{h_{21}x+h_{22}y+h_{23}}{h_{31}x+h_{32}y+h_{33}}$ | Maps a sensed point (x, y) into the reference image. MAGSAC estimates the matrix H. |
| Inlier test | $e_i=\left\Vert H(p_i)-q_i\right\Vert\leq 3\ \mathrm{px}$ | Match i joins sensed point p to reference point q. n counts the distinct inliers. |
| Spread of inliers | $a=\frac{\mathrm{area\ of\ convex\ hull}}{\mathrm{image\ area}}\geq 0.005$ | Checked in both images. At least 8 inliers are also required. |
| Local area scale | $J(x,y)=\frac{\det H}{(h_{31}x+h_{32}y+h_{33})^3},\quad 0.01 \lt \mathrm{median}(J) \lt 100$ | H is scaled so the denominator is 1 at the inlier center. A mirrored fit gives J < 0 and fails. |
| Confidence | $C=\frac{n}{n+20}$ | A score for decisions. It is not a probability of success. |
| Decision | $C\geq 0.60\ \Leftrightarrow\ n\geq 30,\qquad C\geq 0.45\ \Leftrightarrow\ n\geq 17$ | Stop early at 30. After the last stage, accept the best valid fit from 17. |

The first quality rule that applies picks the first filter, in the order dark, noisy, low contrast, soft. CLAHE has no single formula. It equalizes the histogram in an 8 × 8 grid with clip limit 2.

**Filters, test inputs and scoring**

| Quantity | Formula | Meaning |
|---|---|---|
| Gamma | $I_{out}=255\left(\frac{I}{255}\right)^{\gamma},\quad \gamma=\frac{\ln 0.5}{\ln(\mu/255)}$ | Moves the mean toward middle gray. γ is limited to 0.2–2. |
| Sharpening | $I_{out}=2I-G_{1.2}\ast I$ | Unsharp mask. G is a Gaussian blur with σ = 1.2 px. |
| Denoising | $h=0.8 \hat{\sigma}_{n},\quad 3\leq h\leq 40$ | Strength h of non-local means, from the estimated noise level. |
| Damage model | $I_{d}=g (K\ast I)+\sigma_n z,\quad z\sim N(0,1)$ | Motion blur K, brightness g and noise. Used only to build test inputs. |
| Correct return | $\frac{1}{N}\sum_{i=1}^{N}\left[ e_i\leq 5\ \mathrm{px} \right]\geq 0.90$ | N labelled points of the pair. Used only for scoring. |
| Balanced success | $B=\frac{1}{20}\sum_{f=1}^{4}\sum_{l=1}^{5}s_{fl}$ | s is the success rate for damage type f at level l, averaged over repeats, then over pairs. |
| Calibration utility | $U=R-2W-0.005 (A-1)$ | R is the correct rate, W the wrong rate and A the average number of stages. |

### How the settings were chosen

| Setting | Options compared | Selected |
|---|---|---|
| Estimator | RANSAC, MAGSAC | MAGSAC |
| Filter strength | Fixed, adapted to the image | Adapted |
| Confidence score | Inlier count, two four-term mixes | Inlier count |
| Maximum stages | 3, 4, 5 | 5 |
| Stop threshold | 0.50, 0.60, 0.70, 0.80, 0.90 | 0.60 |
| Accept threshold | 0.25, 0.35, 0.45, 0.55, 0.65 | 0.45 |

**Calibration.** On 675 degraded development inputs we ran a grid search over every valid combination of the options above, with leave-one-scene-group-out validation. The accept threshold could not exceed the stop threshold. We maximized the utility U above, which subtracts twice the wrong rate and a small cost per extra stage. It expresses a preference for avoiding wrong returns. All 13 folds selected MAGSAC with count ranking. Across held-out development groups we obtained 71.17% success, 1.06% wrong returns and 2.57 stages per input. We refit on all 15 development pairs and froze the [configuration](../configs/combined.json) before running the two evaluation splits.

## 3. Evaluation design

| Split | Pairs | Groups | Role |
|---|---:|---:|---|
| SUIRD v1.0 development | 15 | 13 | Select settings and check stability by group |
| SUIRD v1.0 benchmark | 35 | 32 | Compare methods on previously studied scenes |
| SUIRD v2.2 additions | 10 | 10 assumed | Assess the frozen design on new pairs |

We used the native 800 × 600 RGB frames embedded in [SUIRD](https://github.com/yyangynu/SUIRD/tree/12fd259ee216498c4b8b05edd90a2fc6a5dc856f) and zero-based pixel coordinates. The 50 original pairs have 38,769 positive rows among 59,975 correspondences. We retained every positive, including those on pairs 55 and 61. Both earlier projects informed the design, so the 35-pair comparison may reflect previous exposure.

Version 1.1 supplied no new pairs. Versions 2.0, 2.1 and 2.2 added the same ten IDs. We used them once, from v2.2. IDs 75, 84, 85 and 86 are Extreme and 78–83 are Scaling. They contribute 7,167 positive rows among 10,820. All 120 frames across the study have different pixel hashes. None of 4,360 directional cross-pair checks involving a new image reached the eight-inlier overlap threshold. Weak overlap can evade this screen, and GPS was unavailable for the additions. The sample can check transfer to those pairs but cannot establish geographic independence.

**Conditions.** Each pair produced one clean input, 45 one-sided degradations, two both-frame stress tests and five known planar warps. Five levels used motion lengths of 5, 11, 21, 31 and 41 pixels, brightness multipliers of 0.8, 0.5, 0.3, 0.15 and 0.08, and Gaussian luminance noise with standard deviations of 5, 15, 30, 50 and 75. At each level we tested blur at 0°, 45° and 90°, one darkened image, two noise draws and three combined cases. Combined cases apply blur, exposure loss and noise in that order. All methods received identical pixels.

**Scoring.** For every positive correspondence, we project the sensed point through the estimated homography and measure Euclidean distance to its annotated reference point. A correct return puts at least 90% of positives within 5 pixels. A wrong return supplies a matrix that misses this criterion. A rejection supplies no matrix and counts as a failure. An invalid projection is a miss. No homography fitted to annotations enters the reference.

We average repeats within each degradation family and level, weight the 20 cells equally, then average over original pairs. Clean, both-frame and known-warp cases remain separate. We resample complete scene groups 10,000 times with seed 867 and report 95% percentile intervals. Method differences use the same sampled groups on both sides. The [protocol](protocol.md) designates sensitive SIFT with MAGSAC and exhaustive search as the main comparisons. Component tests are exploratory and have no multiplicity adjustment.

## 4. What changed on the original benchmark?

Across 1,575 one-sided degraded inputs, GF-AFM made 918 correct returns, 67 wrong returns and 590 rejections. These counts give blur and combined degradation more weight because they have three orientations. With equal weights across families and levels, success was **67.26%** (95% interval 61.76–71.37%), wrong returns were **4.17%** (1.04–8.68%) and rejections were **28.57%** (25.71–31.74%). Among returned transforms, the balanced success rate was 94.17%.

| Method | Success % | Wrong % | Rejected % | Mean ms |
|---|---:|---:|---:|---:|
| ORB | 36.79 | 18.88 | 44.33 | 70 |
| Standard SIFT | 50.10 | 9.60 | 40.31 | 463 |
| CLAHE | 55.19 | 10.60 | 34.21 | 515 |
| Gamma | 53.24 | 11.00 | 35.76 | 472 |
| Sharpening | 49.14 | 10.31 | 40.55 | 475 |
| Denoising | 46.62 | 10.60 | 42.79 | 428 |
| Sensitive SIFT | 60.95 | 11.26 | 27.79 | 563 |
| Standard SIFT with MAGSAC | 53.14 | 6.81 | 40.05 | 464 |
| Sensitive SIFT with MAGSAC | 65.29 | 7.48 | 27.24 | 563 |
| Original GF-AFM | 61.69 | 11.24 | 27.07 | 838 |
| Parent matcher | 70.76 | 6.40 | 22.83 | 2,498 |
| Four-term score | 64.69 | 3.52 | 31.79 | 956 |
| Exhaustive | 67.93 | 3.86 | 28.21 | 2,412 |
| **GF-AFM** | 67.26 | 4.17 | 28.57 | 965 |

Each outcome column gives a percentage of all degraded cases under balanced weighting. Times come from a separate paired sample described in Section 7. All fixed enhancements use standard SIFT with RANSAC. We call the two earlier implementations original GF-AFM and the parent matcher. Original GF-AFM compares individual candidates. The parent matcher uses an uncapped detector, a different matching policy and different acceptance thresholds. Its performance reflects those choices together.

- **Against sensitive SIFT with MAGSAC**, success rose 1.98 percentage points (95% paired interval +0.61 to +3.57) and wrong returns fell 3.31 points (−4.21 to −2.35). Much of the 17.17-point advantage over standard SIFT was already available from a sensitive detector and the robust estimator.
- **Against exhaustive search**, GF-AFM lost 0.67 points of success (−1.13 to −0.30) while averaging 2.67 stages instead of six. The comparison includes both early exit and the five-stage cap.
- **Against the historical methods**, GF-AFM improved success over the original by 5.57 points (+3.10 to +8.42). The parent method had the highest success rate. GF-AFM gave up 3.50 points (−4.72 to −2.37) in exchange for 2.24 points fewer wrong returns (−3.35 to −1.12).

![Balanced outcomes and measured CPU time](../results/figures/comparison.png)

### Which components helped?

The numbers below subtract the modified version's success rate from the frozen method's rate. Positive numbers favor the frozen method.

| Change to the frozen policy | Difference (points) | 95% paired interval |
|---|---:|---:|
| Stop after the two raw passes | +4.36 | +2.93 to +5.98 |
| Replace MAGSAC with RANSAC | +3.00 | +0.99 to +5.75 |
| Keep passes separate | +1.98 | +1.26 to +2.83 |
| Allow at most three stages | +1.71 | +0.88 to +2.87 |
| Fix the enhancement order | +0.60 | +0.28 to +0.96 |
| Use fixed filter strengths | +0.17 | −0.32 to +0.65 |
| Always run five stages | +0.05 | −0.54 to +0.70 |
| Remove the final support gate | −2.67 | −3.50 to −1.89 |

Ordering helped modestly here. The effect of adapting filter strength remains uncertain. The support gate reduced wrong returns from 8.48% to 4.17% but discarded some correct fits. The separately calibrated four-term score reached 64.69% success and 3.52% wrong returns. Applying those weights with the count policy's gates yielded 68.36% success and 5.79% wrong returns. Score choice and threshold choice both matter.

### Error, severity and failure cases

For returned models, the balanced means of the per-input median, 90th percentile and RMS error were 0.67, 14.93 and 17.35 pixels. Each statistic averages available repeats, nonempty cells and pairs with a return. These conditional summaries omit rejections, and individual erroneous labels can dominate the tails. Using median error below 3 pixels as a separate success criterion gave 71.36%. Mean checkpoint coverage within 5 pixels was 68.90% when rejections earned zero.

GF-AFM passed 34 of 35 clean cases. Under 21-pixel blur it succeeded on 40.00%, falling to zero at 41 pixels. Under combined degradation it succeeded on 13.33% at level three and on none at levels four and five. With both frames degraded it passed 28 of 35 at level two and rejected all 35 at level five. Multiplying intensity alone preserved much of the structure even at low brightness. Real low-light capture also changes sensor noise and may saturate or smear detail.

![Success by degradation type and level](../results/figures/severity.png)

**Label sensitivity.** The v2.2 annotations changed 1,362 binary labels on the 48 original pairs with identical frames and coordinates. We kept pairs 7 and 39 in the main evaluation but excluded them from this label check because their inputs changed. On the other 33 benchmark pairs, rescoring identical GF-AFM transforms changed balanced success from 66.99% to 69.92%. Pair 55 alone moved from 0% to 65%. At brightness factor 0.3 it produced 324 fitted inliers, yet just 76.43% of v1.0 positives were within 5 pixels. The same transform passed under the revised labels. Geometric support can disagree with the annotated criterion.

**Two development examples.** On pair 41 with noise standard deviation 75, the first two passes found 11 and 21 distinct inliers. Denoising increased support to 45 and put 97.91% of positives within 5 pixels, compared with 21.09% for standard SIFT. The packaged demo reproduces this case. On pair 19 with vertical 21-pixel motion blur, the best fit had only 12 inliers. The acceptance gate discarded it even though it placed 90.71% within 5 pixels. Standard SIFT reached 91.74%. These examples illustrate mechanisms and were selected from development.

## 5. Did the pattern repeat on new pairs?

The ten additional pairs yielded 450 one-sided degraded inputs. We applied the same parameter file and scoring rule without further tuning. This table gives balanced success separately for the two categories.

| Method | Extreme (4) | Scaling (6) | All ten |
|---|---:|---:|---:|
| Standard SIFT | 50.63% | 61.11% | 56.92% |
| Sensitive SIFT with MAGSAC | 63.96% | 75.83% | 71.08% |
| Original GF-AFM | 62.71% | 74.58% | 69.83% |
| Parent matcher | 72.92% | 78.75% | 76.42% |
| Exhaustive search | 67.92% | 77.08% | 73.42% |
| GF-AFM | 67.92% | 77.08% | 73.42% |

GF-AFM produced 294 correct returns, four wrong returns and 152 rejections. Balanced success was 73.42% (95% interval 67.83–79.17%). Compared with sensitive SIFT with MAGSAC, the gain was 2.33 points (+0.58 to +4.00). The difference against exhaustive search was zero (−0.50 to +0.50). This interval allows small differences in either direction.

The parent method gained 3.00 points of success over GF-AFM (+0.92 to +5.25), with 2.17% wrong returns against 0.83% for GF-AFM. Quality ordering improved success by 0.25 points (0.00 to +0.75). All ten clean controls passed. These results concern four Extreme and six Scaling pairs. The small sample limits both the bootstrap and broader conclusions.

![Paired differences and bootstrap intervals for both evaluation samples](../results/figures/differences.png)

## 6. Independent matching precision

Real SUIRD labels describe a supplied list of feature matches. They cannot label every correspondence proposed by a new detector. We therefore generated translation, rotation, scaling, projective and mixed transformations with known matrices. We excluded invisible source projections and padded targets, then compared each remaining match with its analytical destination. A verified match must also be an inlier of the returned fit. The inlier ratio alone cannot measure this precision.

On 175 synthetic controls from the 35 original benchmark pairs, GF-AFM returned a model in every case. It excluded 21 invisible correspondences. The table pools matches within each column and uses a 3-pixel tolerance. Sets count inputs with verified matches.

| Method | Tentative | Correct / verified | Verified | Sets |
|---|---:|---:|---:|---:|
| Standard SIFT | 99.734% | 217,428 / 217,446 | 99.9917% | 174 |
| Sensitive SIFT with MAGSAC | 99.655% | 236,938 / 236,970 | 99.9865% | 175 |
| Parent matcher | 99.490% | 475,343 / 475,363 | 99.9958% | 175 |
| GF-AFM | 99.694% | 208,412 / 208,430 | 99.9914% | 175 |

For GF-AFM, 208,422 of 209,062 tentative matches met the tolerance. The 95% scene-group interval for pooled verified precision was 99.9876–99.9946%. Giving each nonempty set equal weight yielded 98.39% tentative and 99.88% verified precision. At 5 pixels all 208,430 verified matches passed. All 175 models also placed at least 90% of visible grid points within 5 pixels. These planar controls lack parallax and reuse the same source appearance. The near-ceiling precision cannot establish real-flight matching precision or distinguish the methods reliably.

## 7. What did computation cost?

We measured wall time on an HP OMEN 16 with an Intel Core Ultra 7 255H, Ubuntu 22.04, Python 3.10.12 and OpenCV 4.14.0. For 15 seeded inputs from distinct benchmark groups we warmed up the methods, randomized their order and ran each three times with one OpenCV thread and OpenCL disabled. The sample includes three clean inputs and levels one, three and five from each degradation family. Each method ran independently. We timed the full image-to-decision call and excluded disk I/O, degradation and scoring. The reported mean averages the per-input medians.

GF-AFM averaged 965 ms against 2,412 ms for exhaustive search, saving 1,446 ms on average (95% paired interval 1,082–1,781 ms). The median was 611 ms and the 95th percentile was 1,896 ms. Forcing five stages cost 1,833 ms. Recomputing descriptors raised the mean to 1,367 ms. Relative to sensitive SIFT with MAGSAC, GF-AFM added 402 ms (132–712 ms).

On five inputs with four OpenCV threads, GF-AFM averaged 301 ms and exhaustive search averaged 741 ms. All 825 timed decisions agreed with the benchmark on return status, success, stage count and winner. AC power stayed connected. Peak memory for the timing process across all methods was 774 MiB. The small timing sample cannot predict sustained in-flight throughput.

## 8. Interpretation and reproducibility

**The main benefit was avoiding unnecessary computation.** Early stopping saved time with a small loss against exhaustive search on the reused benchmark. Quality ordering made a smaller contribution than merging or changing the geometric estimator. When a missed registration can be retried and a wrong transform is costly, the combined method offers a useful compromise. For maximum correct returns in these experiments, the parent matcher led both comparisons.

**Limits.** The benchmark combines real viewpoints with artificial photometric damage. It tests a global homography on scenes that may contain moving objects, relief or parallax. SUIRD checkpoints derive from precomputed feature matches, so the annotation process can favor similar detectors. Large inlier counts can still accompany poor alignment. Requiring a single matrix can also be too restrictive for a nonplanar scene.

**Next experiment.** Freeze this version and collect new flights with independently surveyed checkpoints, real camera motion and different terrain. Compare against a progressive matcher such as MODS, add a learned baseline, and measure how often an operator would have to intervene after a rejection. A larger evaluation should specify acceptable error and latency in advance.

### Reproducing this study

The [README](../README.md) gives offline checks, exact dependencies, dataset instructions and commands to repeat each stage. The [inventory](../configs/inventory.csv) records pair membership and file hashes. The release includes 3,180 input traces and 85,860 method outcomes. The 27 method labels include two checks that reproduce the frozen configuration by construction. The paired results (results/metrics/test_contrasts.csv in the course ZIP) and timing table (results/metrics/timing.csv in the course ZIP) allow comparison without loading the source images. The [literature review](literature.md) lists the primary sources and related approaches.

## 9. Follow-up: equal strictness

We ran this check on 24 December 2026, after the results above were known. It is exploratory and changes neither the frozen method nor the earlier tables. GF-AFM accepts a fit with at least 17 distinct inliers, while the parent matcher accepts 11. We asked how much of the gap between them comes from that choice.

**Design.** We reran the parent matcher without its acceptance gate and applied stricter gates afterwards. Two rules chose the gates on the 15 development pairs only. The calibration utility, correct rate minus twice the wrong rate, gave 19. Its stage penalty does not depend on this gate. The smallest gate with a development wrong rate no higher than GF-AFM's gave 22. The table covers 34 pairs that tuned neither method. These are the ten new pairs and 24 benchmark pairs. We left out 11 benchmark pairs that had been used to tune the parent matcher. The last column gives the difference from published GF-AFM with its 95% paired interval.

| Method and gate | Success % | Wrong % | Rejected % | Success gap (points) |
|---|---:|---:|---:|---:|
| Parent, 11 (published) | 71.13 | 6.00 | 22.87 | +2.77 (+1.72 to +3.92) |
| Parent, 19 (same utility) | 69.90 | 4.22 | 25.88 | +1.54 (+0.50 to +2.73) |
| Parent, 22 (matched wrong rate) | 68.11 | 3.65 | 28.24 | −0.25 (−1.40 to +0.96) |
| GF-AFM, 11 (parent gate) | 70.12 | 5.20 | 24.68 | +1.76 (+1.15 to +2.40) |
| **GF-AFM, 17 (published)** | 68.36 | 3.75 | 27.89 | reference |

**Result.** At a matched wrong-return rate the two methods were level. At gate 19 the parent matcher still succeeded more often, and its wrong-return rate was not clearly different (+0.47 points, −0.25 to +1.12). Lowering GF-AFM's gate to 11 raised both its success and its wrong returns. The lower wrong-return rate of GF-AFM therefore comes mostly from stricter acceptance. We found no evidence that GF-AFM is more accurate than the parent matcher at equal strictness. Its measured advantage is time, with a mean of 965 ms against 2,498 ms in the Section 4 table.

**Limits.** The parent matcher stops searching at 21 inliers, so gate 22 also rejects fits it accepted early without trying further stages. This may understate its success at that gate. The intervals compare the methods on the same scene groups and are not adjusted for multiple comparisons. The gate table (results/metrics/matched_gates.csv in the course ZIP) also gives the 35-pair and ten-pair results separately. Run `python -B -m experiments.matched_gate` to regenerate it.

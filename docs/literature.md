# When does a second matching attempt help?

A focused review of primary papers and abstracts, December 2026. Searches covered aerial registration, illumination adaptation, robust estimation, adaptive matching and evaluation. This is a targeted comparison. It cannot establish priority.

| Study | Relevant mechanism or question | Consequence for this experiment |
|---|---|---|
| [SIFT (Lowe, 2004)](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf) | Scale-space descriptors and neighbour ambiguity | Retain the ratio test and vary contrast sensitivity. |
| [ORB (Rublee et al., 2011)](https://doi.org/10.1109/ICCV.2011.6126544) | Binary descriptors and oriented keypoints | Measure CPU cost with Hamming distance. |
| [RANSAC (Fischler & Bolles, 1981)](https://doi.org/10.1145/358669.358692) | Sample consensus amid outliers | Compare fitted models on independent locations. |
| [MAGSAC++ (Barath et al., 2020)](https://arxiv.org/abs/1912.05909) | Iteratively reweighted fitting | Test OpenCV USAC_MAGSAC on the same tentative matches. |
| [MAGSAC (Barath et al., 2019)](https://arxiv.org/abs/1803.07469) | Marginalization over noise scales | Separate the estimator choice from preprocessing. |
| [LightGlue (2023)](https://arxiv.org/abs/2306.13643) | Adaptive computation in a learned matcher | Measure the cost of early exit for classical features. |
| [SuperGlue (2020)](https://arxiv.org/abs/1911.11763) | Learned assignment and unmatched points | Use deterministic conflict resolution and score accepted returns. |
| [Image Matching across Wide Baselines (Jin et al.)](https://arxiv.org/abs/2003.01587) | Downstream pose quality depends on the entire pipeline | Measure end-to-end registration and hold the input fixed. |
| [AdaLAM (2020)](https://arxiv.org/abs/2006.04250) | Hierarchical handcrafted outlier rejection | Check both location diversity and homography support. |
| [IRAF-SLAM (2025)](https://arxiv.org/abs/2507.07752) | Illumination enhancement, adaptive detection and culling for tracking | Test the added value of quality ranking after weak geometry. |
| [Gradient-based Camera Exposure Control (2017)](https://arxiv.org/abs/1708.07338) | Gradients guide camera settings before capture | Study post-capture enhancements on fixed imagery. |
| [Fast Automatic Registration of UAV Images via Bidirectional Matching (2023)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10610563/) | ORB with two-way matching | Include a lightweight ORB control. Our ratio matcher uses one direction. |
| [A New Paradigm for Matching UAV- and Aerial Images (2016)](https://isprs-annals.copernicus.org/articles/III-3/83/2016/) | Aerial scale and rotation differences | Report scaling separately from extreme viewpoints. |
| [Remote Sensing Image Registration Using Multiple Image Features (2017)](https://www.mdpi.com/2072-4292/9/6/581) | Multiple features in a mixture model | Pool deduplicated correspondences from different renderings of one descriptor. |
| [HPatches (2017)](https://arxiv.org/abs/1704.05939) | Controlled descriptor evaluation and explicit protocols | Specify visibility, tolerances and empty match lists. |
| [LoFTR (2021)](https://arxiv.org/abs/2104.00680) | Learned coarse-to-fine correspondences | Treat learned matching as a future comparison outside this CPU study. |

IRAF-SLAM already connects image measurements to detection and enhancement. LightGlue already adjusts computation according to the input. Multi-feature registration also predates this work. Our narrower question is whether pixel cues help choose a retry once a cheap geometric estimate is available, while one confidence rule judges both individual and pooled evidence. A matched fixed-order control isolates ordering. Exhaustive search isolates the cost of stopping. Sensitive SIFT with the same estimator checks whether simply detecting more points explains any gain.

We expect early exit to reduce cost. We test whether fusion increases correct returns, whether rejection trades fewer wrong returns for more abstentions, and whether quality ranking helps at a fixed retry budget. Null or negative contrasts remain part of the report. Only the explicitly implemented baselines have measured performance in this study.

## Closest prior work

[Mishkin, Matas and Perdoch, MODS (2015)](https://cmp.felk.cvut.cz/~matas/papers/mishkin-2015-mods-cviu.pdf) provide the clearest precedent for the stopping rule. In their two-view matcher, inadequate support after geometric checks triggers another stage of viewpoint synthesis. They also remove duplicate correspondences and investigate the cost of handling easy and difficult pairs. This establishes a precedent for inlier-driven retries and progressive matching. Our trial asks whether the same general strategy helps when the new evidence comes from photometric operations on sensed UAV frames. It adds a separately calibrated decision to abstain. A fixed-order control measures the incremental effect of choosing the next rendering from the pixels.

[Retaining Image Feature Matching Performance Under Low Light Conditions (2020)](https://arxiv.org/abs/2009.00842) evaluates enhancement and feature matching on low-light pairs. The authors describe artifacts that can generate inconsistent detections despite a brighter image. This motivates studying the geometric consequence of an enhancement and retaining a raw sensitive detector as a control. Our synthetic darkness levels leave a gap for validation under actual sensor noise and nonuniform illumination.

The strongest defensible claim here is a controlled comparison on this benchmark. Direct implementations of MODS, IRAF-SLAM and learned matchers would be needed to compare performance against those approaches.

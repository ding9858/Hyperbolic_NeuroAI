# Multiscale Analysis of Hyperbolic Geometry Across Neuroscience and Artificial Intelligence

[![Preprint DOI](https://img.shields.io/badge/bioRxiv-10.64898%2F2026.11.26.769613-B31B1B)](https://doi.org/10.64898/2026.11.26.769613)
[![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24416077.svg)](https://doi.org/10.5281/zenodo.24416077)
[![Data DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24579223.svg)](https://doi.org/10.5281/zenodo.24579223)

**Code, research data, and supplementary analyses for the accompanying research article.**

- **Research Article:** Preprint available on bioRxiv — https://doi.org/10.64898/2026.11.26.769613
- **Research Code:** Archived software release and computational workflows — https://doi.org/10.5281/zenodo.24416077
- **Research Data:** Supplementary data (Data S1–S3), original data source information, and a demonstration diffusion MRI dataset — https://doi.org/10.5281/zenodo.24579223

This repository brings together three complementary MRI-based computational investigations of geometric principles in biological and artificial neural systems:

1. **Microstructure inference:** Simulation-based inference of diffusion MRI microstructural parameters and posterior uncertainty.
2. **Hyperbolic intervention:** Curvature-controlled hyperbolic interventions in a pretrained physics-informed MRI latent diffusion model.
3. **Structural connectome:** Euclidean and hyperbolic embeddings of diffusion MRI-derived structural shortest-path distances at whole-brain and regional scales.

The repository contains the analysis notebooks, supporting scripts, figure-generation workflows, and shareable source data associated with the manuscript.

This is the main README for the complete research project. The three experimental components are organized into separate directories:

```text
Hyperbolic_NeuroAI/
├── 01_microstructure_inference/
│   └── 01_microstructure_inference_README.md
├── 02_hyperbolic_intervention/
│   └── 02_hyperbolic_intervention_README.md
├── 03_structural_connectome/
│   └── 03_structural_connectome_README.md
└── README.md
```

Each experimental directory contains its own README, providing detailed information on the methodology, computational workflow, dependencies, and reproduction of the corresponding experiments.

**Experiment-specific documentation:**

- **[01 — Microstructure Inference](01_microstructure_inference/01_microstructure_inference_README.md)**
- **[02 — Hyperbolic Intervention](02_hyperbolic_intervention/02_hyperbolic_intervention_README.md)**
- **[03 — Structural Connectome](03_structural_connectome/03_structural_connectome_README.md)**

## Related repositories

- **SBI for diffusion MRI:** https://github.com/ding9858/SBI_MRI_diffusion
- **FSL brain connectivity:** https://github.com/ding9858/FSL-brain-conenctivity-
- **Physics-informed latent diffusion for brain MRI synthesis:** https://github.com/sven-luepke/phy-ldm-mri
- **Earlier multimodal MRI machine-learning collaboration:** https://github.com/sven-luepke/mlmi-project

The present repository documents the analyses developed for this manuscript. Original implementations and contributions remain attributed to respective projects and authors.



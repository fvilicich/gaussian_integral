# Protein flexibility from static structure with Gaussian integrals and deep learning

[![Paper](https://img.shields.io/badge/Bioinformatics-10.1093%2Fbioinformatics%2Fbtag446-1f6feb)](https://doi.org/10.1093/bioinformatics/btag446)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fvilicich/gaussian_integral/blob/main/gaussian_integral_classification.ipynb)

Code for **Vilicich F, Bottino N, Su Z, Yin S, Wu Y. _Inferring dynamic information from protein structures by Gaussian integrals and deep learning._ Bioinformatics.** [doi:10.1093/bioinformatics/btag446](https://doi.org/10.1093/bioinformatics/btag446)

## Overview

Molecular dynamics (MD) simulations are the standard way to measure how flexible a protein is, but they are too slow to run across whole structural databases. This project predicts flexibility **directly from a static structure**:

1. Each protein's Cα backbone is encoded as **30 Gaussian integrals**: global shape and topology invariants of the chain.
2. A **1D convolutional network with attention** reads that 30-number vector and classifies the protein as more or less flexible.
3. Labels come from all-atom MD trajectories in the [ATLAS database](https://www.dsimb.inserm.fr/ATLAS) (1,374 protein chains).
4. **Integrated gradients** show which Gaussian-integral features drive each prediction.

```
30 Gaussian integrals (1 × 30)
        │
Conv1d × 4  (128 filters, kernel 3, ReLU)
        │
Attention pooling
        │
Linear → sigmoid  →  P(flexible)
```

## What's in the notebook

`gaussian_integral_classification.ipynb` runs the full analysis, top to bottom:

| Section | What it does |
|---|---|
| Load data | Reads the table of Gaussian-integral vectors and MD-derived flexibility labels |
| Tensors and dataloaders | Builds PyTorch datasets from predefined train / validation / test splits (5 folds) |
| Define net | Attention-based 1D CNN (`ProteinClassifierTCNWithAttentionNoDilation`) |
| Train and validate | 5-fold cross-validation with Adam and early stopping |
| Re-train and test | Retrains the best configuration and evaluates it on the held-out test set |
| Figures | ROC, precision–recall, confusion matrix and calibration curves |
| Interpretability | Integrated gradients ([Captum](https://captum.ai)) to rank the 30 Gaussian-integral features |
| Per-cluster evaluation | Performance within the structural clusters found by PCA of the Gaussian-integral profiles |
| Baselines and ablations | Comparison with an SVM, a CNN without attention, and an RNN |

## Data

The notebook expects three input files:

| File | Contents |
|---|---|
| `ATLAS_GI_IOresult.dat` | One row per protein chain: index, PDB ID, chain, 30 Gaussian-integral values, the MD-derived flexibility value and the binary label |
| `folds_gaussian_integral_ids_clean.json` | Protein IDs for the train / validation / test split of each fold |
| `pca_results_with_structure.csv` | PCA coordinates and cluster assignments, used for the per-cluster analysis |

The MD trajectories themselves come from [ATLAS](https://www.dsimb.inserm.fr/ATLAS).

## Running it

The notebook was developed in **Google Colab with a GPU**.

**In Colab:** click the badge above, put the three data files in `MyDrive/Gaussian_Integral/` in your Google Drive, and run all cells. The first cell mounts Drive.

**Locally:**

```bash
pip install -r requirements.txt
jupyter notebook gaussian_integral_classification.ipynb
```

Skip the first cell (`drive.mount`) and change the `/content/drive/MyDrive/Gaussian_Integral/` paths to wherever you keep the data files. A GPU is used if one is available.

## Citation

```bibtex
@article{vilicich_gaussian_integrals,
  title   = {Inferring dynamic information from protein structures by Gaussian integrals and deep learning},
  author  = {Vilicich, Felipe and Bottino, Nicol{\'a}s and Su, Zhaoqian and Yin, Shanye and Wu, Yinghao},
  journal = {Bioinformatics},
  doi     = {10.1093/bioinformatics/btag446}
}
```

## Contact

Felipe Vilicich · [felipevilicich98@gmail.com](mailto:felipevilicich98@gmail.com) · [fvilicich.github.io](https://fvilicich.github.io)

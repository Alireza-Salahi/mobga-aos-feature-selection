# MOBGA-AOS for Bi-Objective Feature Selection

A Python implementation and empirical evaluation of **MOBGA-AOS (Multi-Objective Binary Genetic Algorithm with Adaptive Operator Selection)** for feature selection in classification (*Evolutionary Algorithms — Shiraz University*).

### Reference Paper
This project implements and evaluates the framework introduced in:
> **Yu Xue, Haokai Zhu, Jiayu Liang, and Adam Słowik**, *"Adaptive crossover operator based multi-objective binary genetic algorithm for feature selection in classification"*, **Knowledge-Based Systems**, Vol. 227, 2021, Article 107218 ([DOI: 10.1016/j.knosys.2021.107218](https://doi.org/10.1016/j.knosys.2021.107218)).

*(Per repository guidelines, the paper PDF is not included in the repository.)*

---

## Problem Formulation & Algorithm Design

Each candidate feature subset is encoded as a binary vector $\mathbf{x} \in \{0, 1\}^D$ ($1$ = feature selected, $0$ = excluded) and evaluated by simultaneously minimizing two objectives:

$$
\min \mathbf{F}(\mathbf{x}) = \big(f_1(\mathbf{x}),\; f_2(\mathbf{x})\big)
$$

- **$f_1(\mathbf{x})$ — Classification Error:** 3-Nearest Neighbors ($k = 3$) classification error in $[0, 1]$ evaluated via 3-fold cross-validation.
- **$f_2(\mathbf{x})$ — Subset Size:** Number of selected features $f_2(\mathbf{x}) = \sum_{j=1}^{D} x_j$.

### Key Algorithmic Components
- **Environmental Selection (NSGA-II):** Fast non-dominated sorting + crowding distance preservation (`population = 50`, `generations = 80`, `3` runs per dataset).
- **Crossover Operator Pool:** Adaptive selection between **Shuffle Crossover** and **Reduced Surrogate Crossover** ($p_c = 0.9$).
- **Mutation:** Uniform bit-flip mutation with per-bit rate $p_m = 1 / D$.
- **Adaptive Operator Selection (AOS):** Dominance-based credit assignment between parent pairs and offspring pairs, updating Operator Selection Probabilities (OSP) every `lp = 5` generations:

$$
q_k = \frac{R_k + 1}{R_k + P_k + 2}, \qquad p_k = \frac{q_k}{\sum_{j=1}^{K} q_j}
$$

- **Caching & Speed:** Vectorized batched Euclidean $k$-NN evaluation and bit-packed hash caching (`_mask_key`) prevent re-evaluating identical subsets.

---

## Datasets & Public Download

The six benchmark CSV files (`DS02.csv`, `DS04.csv`, `DS05.csv`, `DS07.csv`, `DS08.csv`, `DS10.csv`) total **~22.7 MB** (`DS08.csv` alone is ~12.4 MB) and are **not uploaded to GitHub due to dataset size** (`data/` is listed in `.gitignore`).

All six underlying benchmarks are **publicly available** from the UCI Machine Learning Repository (and OpenML), and [`notebooks/mobga_aos_feature_selection.ipynb`](notebooks/mobga_aos_feature_selection.ipynb) includes an **automatic downloader** (`AUTO_DOWNLOAD = True` via `ensure_datasets`) that fetches and formats missing datasets directly into `data/`:

| ID | Dataset Name | Source | Samples | Features ($D$) | Classes | Local CSV Size |
|---|---|---|---:|---:|---:|---:|
| `DS02` | Lung Cancer | [UCI ID 62](https://archive.ics.uci.edu/dataset/62/lung+cancer) | 27 | 56 | 3 | ~3.2 KB |
| `DS04` | Optical Recognition of Handwritten Digits | [UCI ID 80](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) | 1,000 | 64 | 10 | ~270 KB |
| `DS05` | Madelon Validation Set | [UCI ID 171](https://archive.ics.uci.edu/dataset/171/madelon) | 600 | 500 | 2 | ~1.15 MB |
| `DS07` | Human Activity Recognition (HAR) | [UCI ID 240](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) / [OpenML 1478](https://www.openml.org/d/1478) | 900 | 561 | 6 | ~5.62 MB |
| `DS08` | Smartphone HAPT | [UCI ID 341](https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions) | 1,200 | 561 | 12 | ~12.43 MB |
| `DS10` | Multiple Features (Digits) | [UCI ID 72](https://archive.ics.uci.edu/dataset/72/multiple+features) | 1,000 | 649 | 10 | ~3.22 MB |

> **Note:** The raw UCI archives for `DS07` (HAR) and `DS08` (HAPT) are ~60–70 MB zips and can occasionally time out on UCI servers. If `DS08.csv` times out during auto-download, download `HAPT Data Set.zip` manually from the UCI link above or place your pre-split `DSxx.csv` files directly into `data/`. Auto-downloaded stratified subsamples (`DS04`, `DS07`, `DS08`, `DS10`) match exact feature dimensions and sample budgets, though exact row indices may differ slightly from the course-provided CSVs.

---

## Experimental Results

Full discussion, indicator definitions, and comparison against the original paper are available in [`report/MOBGA_AOS_Feature_Selection_Report.pdf`](report/MOBGA_AOS_Feature_Selection_Report.pdf).

### Summary Metrics (`pop_size = 50`, `n_generations = 80`, `3` runs per dataset)

| Dataset | IGD (Mean ± Std) | HV (Mean ± Std) | Best Error (Mean) | Min Features (Mean) |
|---|---:|---:|---:|---:|
| `DS02.csv` | 0.742605 ± 0.373220 | 9.387654 ± 0.176319 | 0.098765 | 0.33 |
| `DS04.csv` | 0.142219 ± 0.080822 | 15.446400 ± 0.407267 | 0.014003 | 2.67 |
| `DS05.csv` | 4.340798 ± 3.921614 | 13.393333 ± 1.740718 | 0.314444 | 137.67 |
| `DS07.csv` | 4.501406 ± 2.030012 | 3.496296 ± 1.079823 | 0.053333 | 138.67 |
| `DS08.csv` | 2.709546 ± 1.663906 | 3.917500 ± 1.110319 | 0.065278 | 150.00 |
| `DS10.csv` | 5.000334 ± 2.598366 | 3.294499 ± 0.537993 | 0.010001 | 174.00 |

### Pareto Fronts & Hypervolume Progression

| Pareto Fronts (Error vs. Solution Size) | Hypervolume vs. Generation |
|---|---|
| ![Pareto Fronts](figures/pareto_fronts.png) | ![Hypervolume History](figures/hypervolume_history.png) |

### High-Dimensional Convergence (>250 Features)
For large feature spaces (`DS05`, `DS07`, `DS08`, `DS10` with 500–649 features), random `0.5`-density binary initialization searches subsets near $D/2$ features. Convergence can be accelerated via filter-based preselection (e.g., Fisher score / univariate correlation ranking) or sparse-biased initialization to shrink the effective search space before applying MOBGA-AOS.

---

## Project Structure

```text
.
├── notebooks/
│   └── mobga_aos_feature_selection.ipynb       # Modular MOBGA-AOS implementation + auto-downloader
├── report/
│   └── MOBGA_AOS_Feature_Selection_Report.pdf  # Full experimental report
├── figures/
│   ├── pareto_fronts.png                       # 6×3 Pareto front grid
│   └── hypervolume_history.png                 # 6×3 Hypervolume convergence grid
├── requirements.txt
├── .gitignore
└── README.md
```

*(Course handouts, paper PDF, drafts, legacy scripts, and submission archives are stored in `archive/`, and local CSV datasets live in `data/`; both folders are excluded via `.gitignore`.)*

---

## Getting Started

1. **Install dependencies:**
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Open and run the notebook:**
   ```bash
   jupyter notebook notebooks/mobga_aos_feature_selection.ipynb
   ```
   Missing datasets are downloaded automatically into `data/` on first run (`AUTO_DOWNLOAD = True`), or loaded immediately if already placed in `data/`.

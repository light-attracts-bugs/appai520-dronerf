# Drone Detection and Classification Using Radio-Frequency Signal Features

APPAI 520 (Data Science Foundations) course project, Boise State University, Fall 2026
Micah Urizar · Instructor: Dr. Edoardo Serra

## Summary

Small consumer drones are now common in modern conflicts, and many rely on radio links for control and video. This project asks:

> How accurately can conventional machine learning models detect a drone and identify its type and flight mode from the frequency content of its RF signal?

Using the public DroneRF dataset, each 0.25-second recording is cut into ten 25 ms slices, converted to a log-power spectrum with a Fourier transform, and summarized as 256 frequency-bin features (128 per band). Three tasks are modeled:

| Task | Classes |
|---|---|
| 2-class | Drone present or not |
| 4-class | Background, Parrot Bebop, Parrot AR, DJI Phantom |
| 10-class | Background, Bebop and AR in four flight modes each (on, hover, fly, fly + video), Phantom |

The project compares a majority-class baseline, k-nearest neighbors, logistic regression and a random forest (supervised), and k-means (unsupervised). It also checks whether the models rely on signal loudness rather than spectrum shape.

## Results

Held-out test set: 46 whole segments (460 slices) that were never used for training or tuning. Models were chosen by 5-fold grouped cross-validation on the training segments.

| Task | Model chosen by CV | CV macro F1 | Test macro F1 (slices) | Test accuracy (segments, majority vote) |
|---|---|---|---|---|
| 2-class | Logistic regression | 0.996 | 0.989 | 46 / 46 |
| 4-class | Logistic regression | 0.972 | 0.974 | 46 / 46 |
| 10-class | Logistic regression | 0.878 | 0.899 | 46 / 46 |

The majority-class baseline scores 0.45, 0.14 and 0.03 macro F1 on the same three tasks.

- **Loudness check:** level-removed "shape" features score almost the same as the full spectrum, while loudness alone scores much lower. The models are using the shape of the spectrum, not just signal strength.
- **k-means:** clusters separate Background and the Phantom but mix Bebop and AR.
- **Limitations:** three drones recorded in one lab; only 4 Phantom segments in the test set; slices from one recording are correlated; segments may come from the same recording sessions, so these scores are likely optimistic for real-world use.

Full results, figures and discussion are in `dronerf_modeling.ipynb` and the final report.

## Repository contents

```
├── README.md
├── requirements.txt          main libraries, pinned versions
├── requirements-lock.txt     full package list from the project environment (exact reproduction)
├── extract_features.py       Step 1: raw CSVs -> feature tables (resumable)
├── dronerf_eda.ipynb         Step 2: data understanding, cleaning checks, train/test split, EDA
├── dronerf_modeling.ipynb    Step 3: models, tuning, loudness check, k-means, test evaluation
├── data/
│   ├── DroneRF/              raw dataset (NOT included, ~40 GB; see below)
│   ├── features/
│   │   ├── segments.csv      227 rows: one per segment, 256 features + labels
│   │   ├── slices.csv        2,270 rows: one per 25 ms slice
│   │   └── split.csv         train/test assignment of each segment
│   └── results/              result tables written by the modeling notebook
└── figures/                  every figure as PNG (slides) and PDF (report)
```

The feature tables are included (about 5 MB), so the notebooks can be run without downloading the raw data.

## Setup

Tested with Python 3.14 on Windows 11.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate`. To reproduce the exact environment, install `requirements-lock.txt` instead.

The notebooks can be run in VS Code (with the Jupyter extension, using the `.venv` kernel) or in JupyterLab. Run them from the project folder, because all paths are relative to it.

## How to reproduce

**Step 1: Feature extraction (optional; the outputs are already included).**

1. Download the DroneRF dataset from Mendeley Data: https://doi.org/10.17632/f4c2b4n755.1
2. Extract all of the archives into `data/DroneRF/`. Subfolders are fine; the script searches them all.
3. Run a quick test, then the full extraction:

   ```powershell
   python extract_features.py --limit 3
   python extract_features.py
   ```

   The full run reads all 454 CSV files (about 40 GB) and takes roughly 40 minutes with 8 parallel workers. It caches each file's result in `data/features/cache/`, so it can be stopped and restarted without losing progress. Use `--workers N` to change the number of parallel processes.

**Step 2: Exploratory data analysis.** Open `dronerf_eda.ipynb` and run all cells. It checks data quality, makes the segment-level train/test split (saved to `data/features/split.csv`), and creates the EDA figures. Section 3.2 reads four raw CSV files for the signal plots, so it needs the raw data in `data/DroneRF/`. Without the raw data, the notebook skips the file inventory and those plots (their saved figures are already in `figures/`) and runs everything else from the included feature tables.

**Step 3: Modeling and evaluation.** Open `dronerf_modeling.ipynb` and run all cells (about 5–10 minutes). It uses only the files in `data/features/`.

## Reproducibility notes

- All random steps use `SEED = 42`.
- The train/test split is made once, by segment, and saved to `split.csv`. Every slice of a segment stays on the same side of the split.
- Scaling and PCA are inside scikit-learn `Pipeline`s, so they are refit on training data only within every cross-validation fold.
- Cross-validation uses `StratifiedGroupKFold` grouped by segment, so slices of one recording never appear in both the training and validation parts of a fold.
- The test set is used once, in Section 5 of the modeling notebook, after all model choices are fixed.
- The reported results come from the pinned environment in `requirements-lock.txt` (Python 3.14 on Windows 11). Logistic regression with weak regularization is numerically sensitive, so a different Python version, operating system or math library (for example Anaconda's MKL build) can change its scores in the third decimal. Every other model reproduces exactly.

## Data

DroneRF dataset (Al-Sa'd et al., 2019), Mendeley Data, licensed under Creative Commons Attribution 4.0 (CC BY 4.0). The raw data is not redistributed here because of its size.

## References

Al-Sa'd, M. F., Allahham, M. S., Mohamed, A., Al-Ali, A., Khattab, T., & Erbad, A. (2019). *DroneRF dataset: A dataset of drones for RF-based detection, classification, and identification* (Version 1) [Data set]. Mendeley Data. https://doi.org/10.17632/f4c2b4n755.1

Al-Sa'd, M. F., Al-Ali, A., Mohamed, A., Khattab, T., & Erbad, A. (2019). RF-based drone detection and identification using deep learning approaches: An initiative towards a large open source drone database. *Future Generation Computer Systems, 100*, 86–97. https://doi.org/10.1016/j.future.2019.05.007

Allahham, M. S., Al-Sa'd, M. F., Al-Ali, A., Mohamed, A., Khattab, T., & Erbad, A. (2019). DroneRF dataset: A dataset of drones for RF-based detection, classification and identification. *Data in Brief, 26*, Article 104313. https://doi.org/10.1016/j.dib.2019.104313

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830. https://www.jmlr.org/papers/volume12/pedregosa11a/pedregosa11a.pdf

Pettyjohn, S. (2024). *Evolution not revolution: Drone warfare in Russia's 2022 invasion of Ukraine*. Center for a New American Security. https://www.cnas.org/publications/reports/evolution-not-revolution

## AI use

I wrote the code with help from Claude (Anthropic), which suggested improvements, helped with formatting, and rewrote some functions for clarity and readability. 

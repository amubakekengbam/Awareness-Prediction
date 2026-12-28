# CS5079 Applied AI – Assessment 2, Task 2: Situation Awareness Prediction

Group coursework for CS5079 Applied Artificial Intelligence (University of Aberdeen). The notebook predicts a driver's situation awareness (SA) score when taking back control from an automated car. It compares two gradient-boosting models (Task A) and explains their predictions with SHAP (Task B).

## Repository contents

| File | Description |
|---|---|
| `Task2-Code-AS.ipynb` | Full notebook: data preparation, EDA, LightGBM, XGBoost, the experiments, Ridge regression and SHAP |
| `README.md` | This file |
| `requirements.txt` | Python libraries needed to run the notebook |
| `.gitignore` | Keeps the dataset and temporary files out of the repository |

The dataset (`SAdata_allMeasures.csv`) is not included. Place it in the same folder as the notebook before running.

## Dataset

- 1,054 take-over events, 28 features and the target `Y` (situation awareness score, from 0.023 to 0.823)
- Features cover the driver (age, gender, experience), the scenario (decision time, danger, difficulty, take-over window) and eye tracking summarised over each take-over
- `numF` is an exact copy of `numS`, so it is dropped, leaving 27 features
- No missing or duplicate values

## Method

All models are scored on the same 10-fold cross-validation split (`KFold`, shuffled, `random_state=2026`). Each fold trains on 948–949 events and tests on 105–106. One shared `evaluate_cv()` function reports RMSE, MAE, R², training time and prediction time for every model.

### Task A – Gradient boosting

| Part | Contents |
|---|---|
| A1.1 | Data import, 10-fold setup, LightGBM baseline and 40-trial random search |
| A1.2 | XGBoost baseline and 40-trial random search over the same folds |
| A2 | Training and test loss curves per boosting round at four learning rates (0.01, 0.05, 0.1, 0.3) |
| A3 | Experiments on tree depth (1–10) and growth strategy (level-wise vs leaf-wise), and the XGBoost vs LightGBM comparison |

### Task B – Explaining predictions with SHAP

| Part | Contents |
|---|---|
| 2.2 | EDA: target distribution, feature skew, Pearson and Spearman correlations |
| 2.4 | Pre-processing: `log1p` and `RobustScaler` on skewed features (non-tree model only) |
| 2.5 | Tuned LightGBM and tuned Ridge regression |
| 2.6 | Out-of-fold SHAP using the 10 fold models (`TreeExplainer` for LightGBM, `LinearExplainer` for Ridge) |
| 2.7 | Most influential features (beeswarm plots) |
| 2.8 | Comparison of the LightGBM and Ridge explanations |

## Results (mean over the 10 test folds)

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Mean predictor | 0.1353 | 0.1112 | −0.020 |
| LightGBM (default) | 0.1134 | 0.0888 | 0.276 |
| XGBoost (default) | 0.1188 | 0.0921 | 0.208 |
| LightGBM (tuned) | 0.1099 | 0.0870 | 0.324 |
| XGBoost (tuned) | 0.1098 | 0.0865 | 0.324 |
| Ridge (tuned, α = 19.31) | 0.1198 | 0.0954 | 0.197 |

After tuning, the two boosting models are equally accurate, and both beat the mean predictor by about 19% in RMSE. Training and prediction times are printed in the notebook; they vary from one machine and run to the next.

## How to run

1. Install Python 3.10 or newer, then the libraries:
   ```bash
   pip install -r requirements.txt
   ```
2. Put `SAdata_allMeasures.csv` next to the notebook.
3. Open the notebook and run every cell in order (in Jupyter: **Kernel → Restart & Run All**):
   ```bash
   jupyter notebook Task2-Code-AS.ipynb
   ```

Running the whole notebook takes a few minutes; the random searches and the learning-rate experiment are the slowest parts.

## Team

| Person | Responsibility |
|---|---|
| Abdurraafi | Data import, cross-validation, LightGBM, EDA and pre-processing (A1.1, 2.1, 2.2, 2.4, 2.5) |
| Deepak Singh Kekengbam | XGBoost, training curves, depth and growth experiments, XGBoost vs LightGBM comparison (A1.2, A2, A3) |
| Salah | Ridge regression and SHAP explanations (2.3, 2.6, 2.7, 2.8) |

## Libraries and references

- XGBoost: Chen, T. and Guestrin, C. (2016) 'XGBoost: a scalable tree boosting system', *KDD '16*, pp. 785–794.
- LightGBM: Ke, G. et al. (2017) 'LightGBM: a highly efficient gradient boosting decision tree', *NeurIPS 30*, pp. 3146–3154.
- SHAP: Lundberg, S. M. and Lee, S.-I. (2017) 'A unified approach to interpreting model predictions', *NeurIPS 30*, pp. 4765–4774.
- scikit-learn: Pedregosa, F. et al. (2011) 'Scikit-learn: machine learning in Python', *JMLR*, 12, pp. 2825–2830.

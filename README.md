# Intelligent Irrigation Scheduling for Aman Rice (Ens-DWB)

Code and results for the B.Sc. thesis **"An Intelligent Irrigation Scheduling Framework for Aman Rice Based on Multi-Source Environmental Data Using Machine Learning"**. The authors are Nahiduzzaman and Zarin, supervised by Rubayea Ferdows, Department of Computer Science and Engineering, IUBAT, Dhaka, Bangladesh.

For transplanted Aman (T. Aman) rice in Bangladesh, the framework predicts **whether supplemental irrigation will be needed in the next seven days** and **how much (mm)**. It gives the answer as a probability with a 10th–90th percentile range for the amount.

![Framework](results/figures/fig02_framework.png)

## Data (all public, downloaded by the notebook)

| Source | Use |
|---|---|
| BMD daily rainfall, 35 stations ([Mendeley Data tbrhznpwg9](https://data.mendeley.com/datasets/tbrhznpwg9)) | Observed rainfall for the water-balance labels and the bias correction |
| BMD-derived FAO-56 reference evapotranspiration ([Mendeley Data xbb2g3snnb](https://data.mendeley.com/datasets/xbb2g3snnb)) | Observed ET0 for the labels and the bias correction |
| NOAA GEFSv12 reforecast 2000–2019 (`noaa-gefs-retrospective`, AWS Open Data) | Five-member ensemble forecasts for training, validation and the 2016–2019 test years |
| NOAA GEFSv12 operational forecasts 2021–2022 (`noaa-gefs-pds`, AWS Open Data) | Forecasts for the 2021–2022 test years |
| Published BRRI CROPWAT estimates (Yesmin et al., 2021) | Independent check of the labels (values typed into `cropwat_check/cropwat_check.py`) |

No field measurements and no remote-sensing data are used.

## What the notebook does

`aman_ensdwb_full.ipynb` runs the whole study from start to finish:

1. Downloads the station data and the GEFSv12 forecasts for 10 BMD stations (2000–2022).
2. Builds 7-day irrigation labels with an alternate wetting and drying (AWD) paddy water balance driven by observed weather. It uses 3 transplanting dates and 3 percolation classes.
3. Corrects the forecasts with empirical quantile mapping for each station and each lead day.
4. Trains the proposed **Ens-DWB** model and 12 comparison models: Climatology, Persistence, No-rain, Physics (raw and corrected GEFS), Logistic/Ridge, Random Forest, MLP, XGBoost, XGBoost-hybrid, LSTM and DWB.
   - Ens-DWB corrects each ensemble member, runs it through a differentiable water balance, and pools the members with a Deep Sets network.
5. Evaluates all models on the test years (2016–2019 and 2021–2022) and on two stations withheld from training (Chuadanga and Tangail). The evaluation includes:
   - season-block bootstrap confidence intervals
   - McNemar and Wilcoxon paired tests
   - ablation and label-sensitivity studies
   - ensemble-size and calibration analyses
6. Saves every figure and table and zips them as `aman_results.zip`.

### How to run the notebook

- Open the notebook on Kaggle with a GPU and internet enabled, then choose **Run All**.
- The only extra packages are `eccodes` and `xgboost`, which the notebook installs itself.
- The full run took about 3.8 hours (13,521 s) on Kaggle.

### CROPWAT check (separate script)

The comparison with the published BRRI CROPWAT estimates is not part of the notebook. It is in `cropwat_check/`:

1. Extract the two Mendeley datasets that the notebook downloads.
2. Run:

```
cd cropwat_check
python cropwat_check.py <ET0_PET_SolarRadiation_1961-2023_v1.csv> <"Station Wise Data" folder>
```

It uses the same AWD water-balance rules (`labels_core10.py`) and writes `cropwat_comparison.csv`. The results are:

- **Need or no need:** agrees with CROPWAT in 20 of 21 station × transplanting-date cases.
- **Amount:** Pearson r = 0.91 and MAE = 15 mm for a normal-weather season.
- **Real seasons:** they needed about 3.9 times the irrigation of the normal-weather season.

## Main results

| Model | F1 (test) | MAE mm/7 d (test) | Water bias (test) | F1 (unseen stations) | MAE (unseen) | Water bias (unseen) |
|---|---|---|---|---|---|---|
| Climatology | 0.632 | 9.79 | −49.6% | 0.616 | 9.58 | −54.7% |
| Physics (corrected GEFS) | 0.830 | 6.54 | −5.5% | 0.839 | 6.22 | −5.7% |
| XGBoost | 0.849 | 6.66 | −9.9% | 0.850 | 6.45 | −10.2% |
| LSTM | 0.846 | 6.33 | −2.0% | 0.850 | 6.09 | −2.6% |
| **Ens-DWB (proposed)** | **0.848** | **6.23** | **−1.8%** | **0.850** | **6.01** | **−3.0%** |

- **Decision:** Ens-DWB matches the best models on the irrigation decision.
- **Amount:** it gives the lowest amount error (MAE). Its MAE is significantly lower than that of XGBoost and of all non-learned methods. It is not significantly lower than that of the LSTM at the unseen stations.
- **Ablation:** removing the water balance raises the MAE by 21%.

The full metrics are in [`results/tables`](results/tables) and all figures are in [`results/figures`](results/figures).

## Repository contents

```
aman_ensdwb_full.ipynb   end-to-end notebook
results/figures/         18 figures used in the thesis
results/tables/          17 CSV tables (metrics, CIs, paired tests, ablation, sensitivity, ...)
cropwat_check/           CROPWAT comparison script, water-balance module and its output
```

## Limitations

- The irrigation labels come from a simulated AWD water balance, not from field records.
- The test period has only two operational forecast years and two unseen stations.
- Crop yield and economic returns are not modelled.

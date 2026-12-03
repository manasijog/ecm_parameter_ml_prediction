# Machine Learning-Based Prediction of 2RC ECM Parameters for Lithium-Ion Cells

## Overview

An end-to-end machine learning framework for predicting the parameters of a Second-Order RC (2RC) Equivalent Circuit Model of lithium-ion batteries using **Temperature, State of Charge (SOC), and C-rate** as input features.

The project uses the open-source Panasonic 18650PF dataset and combines experimental parameter extraction, machine learning, hybrid modelling, and drive-cycle validation.

## Methodology

1. **Data Preparation:** Processing MATLAB battery data and extracting HPPC discharge pulses.
2. **Parameter Extraction:** Implementing and comparing RoPE, Extended Kalman Filter (EKF), and Nonlinear Curve Fitting.
3. **Preprocessing:** Data filtering, feature engineering, and feature selection.
4. **Model Development:** Evaluating Random Forest, SVR, MLP, XGBoost, and CatBoost.
5. **Hybrid Modelling:** Combining XGBoost and CatBoost based on parameter-wise prediction performance.
6. **Validation:** Reconstructing terminal voltage using multiple drive-cycle profiles.

## Predicted Parameters

- Ohmic Resistance (R₀)
- Polarization Resistances (R₁, R₂)
- Time Constants (τ₁, τ₂)

Capacitances (C₁, C₂) are calculated from the predicted resistances and time constants.

## Hybrid Model

| Model    | Predicted Parameters |
| -------- | -------------------- |
| XGBoost  | R₀, R₁               |
| CatBoost | R₂, τ₁, τ₂           |

Hyperparameter optimization is performed using Optuna, with five-fold Group K-fold cross-validation for model evaluation.

## Drive-Cycle Validation

The predicted parameters are integrated into the 2RC model for terminal voltage reconstruction using:

HWFET, UDDS, US06, LA92, Neural Network Cycle, and three custom drive cycles.

Performance is evaluated using RMSE.

## Repository Structure

| File                                   | Description                         |
| -------------------------------------- | ----------------------------------- |
| `parameter_extraction_single_pulse.py` | Single-pulse parameter extraction   |
| `parameter_extraction_all_pulses.py`   | Multiple-pulse parameter extraction |
| `xgboost.py`                           | XGBoost implementation              |
| `catboost.py`                          | CatBoost implementation             |
| `hybrid.py`                            | Hybrid prediction framework         |
| `k_fold.py`                            | Grouped K-fold validation           |
| `random_sampling.py`                   | Random sampling evaluation          |
| `drive_cycle_validation.py`            | Drive-cycle voltage reconstruction  |

## Technologies

Python · Pandas · NumPy · SciPy · Scikit-learn · XGBoost · CatBoost · Optuna · Matplotlib

**Development Environment:** Google Colab

## Dataset

[Panasonic 18650PF Lithium-Ion Battery Dataset – Mendeley Data](https://doi.org/10.17632/wykht8y7tg.1)

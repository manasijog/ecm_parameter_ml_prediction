import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from catboost import CatBoostRegressor

from sklearn.model_selection import (
    GroupKFold
)

from sklearn.multioutput import MultiOutputRegressor

from xgboost import XGBRegressor

from sklearn.metrics import r2_score

from sklearn.model_selection import cross_val_score

import optuna

optuna.logging.set_verbosity(
    optuna.logging.CRITICAL
)

import os
import random
import numpy as np

SEED = 42

os.environ["PYTHONHASHSEED"] = str(SEED)

random.seed(SEED)

np.random.seed(SEED)


# Read data

input_file = "/content/ml_data_added_features.xlsx"

df = pd.read_excel(input_file)

# Filtering based on reliability
tau1_p99 = df["Tau_1"].quantile(0.99)

df["Reliable"] = (

    (df["Tau_2"] < 3400)

    &

    (df["R2"] < 0.19)

    &

    (df["Tau_1"] < tau1_p99)

)

df = df[df["Reliable"] == 1].reset_index(drop=True)

# Create features

df["Log_Tau_1"] = np.log10(
    df["Tau_1"]
)

df["Log_Tau_2"] = np.log10(
    df["Tau_2"]
)

df["Current"] = df["C-Rate"] * 2.9

df["Temp_K"] = (
    df["Temperature"]
    + 273.15
)

df["InvTemp"] = (
    1 /
    df["Temp_K"]
)

# df["SOC_CR"] = (
#     df["SOC"]
#     *
#     df["C-Rate"]
# )

# df["SOC_InvTemp"] = (
#     df["SOC"]
#     *
#     df["InvTemp"]
# )

df["CR_InvTemp"] = (
    df["C-Rate"]
    *
    df["InvTemp"]
)

# df["Log_CR"] = np.log10(
#     df["C-Rate"]
# )

df["SOC_Mid"] = np.abs(
    df["SOC"] - 50
)

# df["Power"] = (
#     df["Voltage"]
#     *
#     df["Current"]
# )

# Create study definitions

# corr_cols = [
#     "InvTemp",

#     "SOC_CR",
#     "SOC_InvTemp",
#     "CR_InvTemp",

#     "SOC_Mid",

#     "Avg_dV/dt",
#     "Avg_dI/dt",
#     "Avg_dT/dt",

#     "Avg_Power",

#     "Ah_Throughput",


#     "R0",
#     "R1",
#     "R2",
#     "Log_Tau_1",
#     "Log_Tau_2"
# ]

# corr_matrix = df[corr_cols].corr()

# print("Correlation matrix:")

# print(
#     corr_matrix[
#         ["R0","R1","R2","Log_Tau_1","Log_Tau_2"]
#     ].round(3)
#)

print()

study_groups = {

    "temp_soc":
    (
        df["Temperature"].astype(str)
        + "_"
        + df["SOC"].astype(str)
    ),

    "temp_cr":
    (
        df["Temperature"].astype(str)
        + "_"
        + df["C-Rate"].astype(str)
    ),

    "soc_cr":
      (
        df["SOC"].astype(str)
        + "_"
        + df["C-Rate"].astype(str)
    )

}

# Create folds

fold_data = {}

for study, groups in study_groups.items():

    # if study == "temp_holdout":

    #     splitter = LeaveOneGroupOut()

    # else:

    splitter = GroupKFold(
        n_splits=5
    )

    fold_data[study] = []

    for fold, (
        train_idx,
        test_idx
    ) in enumerate(

        splitter.split(
            df,
            groups=groups
        ),

        start=1
    ):

        fold_data[study].append({

            "fold":
                fold,

            "train_df":
                df.iloc[
                    train_idx
                ].reset_index(
                    drop=True
                ),

            "test_df":
                df.iloc[
                    test_idx
                ].reset_index(
                    drop=True
                )

        })


# Define features

features = [
    "Temperature",
    "SOC",
    "C-Rate",

    "InvTemp",

    "CR_InvTemp",

    "SOC_Mid",

    "Avg_dV/dt"
]

# Define targets

targets = [

    "R0",
    "R1",
    "R2",
    "Log_Tau_1",
    "Log_Tau_2"

]

X = df[features]
Y = df[targets]

def create_tau_objective(y):

    def objective(trial):

        params = {

            "n_estimators":
                trial.suggest_int(
                    "n_estimators",
                    100,
                    600
                ),

            "max_depth":
                trial.suggest_int(
                    "max_depth",
                    3,
                    8
                ),

            "learning_rate":
                trial.suggest_float(
                    "learning_rate",
                    0.01,
                    0.10,
                    log=True
                ),

            "subsample":
                trial.suggest_float(
                    "subsample",
                    0.7,
                    1.0
                ),

            "colsample_bytree":
                trial.suggest_float(
                    "colsample_bytree",
                    0.6,
                    1.0
                ),

            "min_child_weight":
                trial.suggest_int(
                    "min_child_weight",
                    1,
                    15
                ),

            "gamma":
                trial.suggest_float(
                    "gamma",
                    0,
                    2
                ),

            "objective":
                "reg:squarederror",

            "random_state":
                42
        }

        model = XGBRegressor(**params)

        scores = []

        for groups in study_groups.values():

            score = cross_val_score(

                model,
                X,
                y,

                cv=GroupKFold(5),

                groups=groups,

                scoring="r2",

                n_jobs=-1

            ).mean()

            scores.append(score)

        return np.mean(scores)

    return objective


# print("Tuning Log_Tau_1")

# tau1_study = optuna.create_study(
#     direction="maximize",
#     sampler=optuna.samplers.TPESampler(seed=42)
# )

# tau1_study.optimize(

#     create_tau_objective(
#         df["Log_Tau_1"]
#     ),

#     n_trials=200,


#     show_progress_bar=True

# )

# best_tau1_params = tau1_study.best_params

# print(
#     tau1_study.best_value
# )

# print(
#     best_tau1_params
# )

# print("Tuning Log_Tau_2")

# tau2_study = optuna.create_study(
#     direction="maximize",
#     sampler=optuna.samplers.TPESampler(seed=42)
# )

# tau2_study.optimize(

#     create_tau_objective(
#         df["Log_Tau_2"]
#     ),

#     n_trials=200,


#     show_progress_bar=True

# )

# best_tau2_params = tau2_study.best_params

# print(
#     tau2_study.best_value
# )

# print(
#     best_tau2_params
# )

# print("Tuning R2")

# r2_study = optuna.create_study(
#     direction="maximize",
#     sampler=optuna.samplers.TPESampler(
#         seed=42
#     )
# )

# r2_study.optimize(

#     create_tau_objective(
#         df["R2"]
#     ),

#     n_trials=200,

#     show_progress_bar=True

# )

# best_r2_params = r2_study.best_params

# print(
#     r2_study.best_value
# )

# print(
#     best_r2_params
# )

# Store results

results = []
prediction_results = []


# Run all folds

for study in fold_data.keys():

    for fold_info in fold_data[study]:

        train_df = fold_info["train_df"]

        test_df = fold_info["test_df"]

        X_train = train_df[
            features
        ]

        X_test = test_df[
            features
        ]

        y_train = train_df[
            targets
        ]

        y_test = test_df[
            targets
        ]



        y_pred_df = pd.DataFrame(index=X_test.index)

        r0_model = CatBoostRegressor(
            iterations=1866,
            depth=6,
            learning_rate=0.11549330836998019,
            l2_leaf_reg=12.8778794563515,
            bagging_temperature=6.934833910053151,
            random_strength=5.7907424353339705,
            loss_function='RMSE',
            verbose=False,
            random_seed=42
        )


        r0_model.fit(
            X_train,
            y_train["R0"]
        )

        y_pred_df["R0"] = r0_model.predict(
            X_test
        )

        r1_model = CatBoostRegressor(
          iterations=1687,
          depth=4,
          learning_rate=0.043092675921693295,
          l2_leaf_reg=1.3186270769842345,
          bagging_temperature=8.142491620971846,
          random_strength=3.0075889832715146,
          loss_function='RMSE',
          verbose=False,
          random_seed=42
      )

        r1_model.fit(
            X_train,
            y_train["R1"]
        )

        y_pred_df["R1"] = r1_model.predict(
            X_test
        )

        r2_model = CatBoostRegressor(

            iterations=1930,

            depth=5,

            learning_rate=0.05053943327960973,

            l2_leaf_reg=1.5062097350373769,

            bagging_temperature=4.598579129914344,

            random_strength=0.3085445685965652,

            loss_function="RMSE",

            random_seed=42,

            verbose=0

        )

        r2_model.fit(
            X_train,
            y_train["R2"]
        )

        y_pred_df["R2"] = r2_model.predict(
            X_test
        )

        tau1_model = CatBoostRegressor(

              iterations=1176,

              depth=9,

              learning_rate=0.1534663928061313,

              l2_leaf_reg=3.0273280604961355,

              bagging_temperature=5.720330174573584,

              random_strength=3.1356760805157506,

              loss_function="RMSE",

              random_seed=42,

              verbose=0

        )

        tau1_model.fit(
            X_train,
            y_train["Log_Tau_1"]
        )

        y_pred_df["Log_Tau_1"] = tau1_model.predict(
            X_test
        )

        tau2_model = CatBoostRegressor(

            iterations=533,

            depth=8,

            learning_rate=0.041903338143203094,

            l2_leaf_reg=1.2686124865081583,

            bagging_temperature=1.7318605604827846,

            random_strength=0.865340177119118,

            loss_function="RMSE",

            random_seed=42,

            verbose=0

        )

        tau2_model.fit(
            X_train,
            y_train["Log_Tau_2"]
        )

        y_pred_df["Log_Tau_2"] = tau2_model.predict(
            X_test
        )



        for i in range(len(y_test)):

              # R0
              prediction_results.append([
                  study,
                  fold_info["fold"],
                  "R0",
                  y_test["R0"].iloc[i],
                  y_pred_df["R0"].iloc[i]
              ])

              # R1
              prediction_results.append([
                  study,
                  fold_info["fold"],
                  "R1",
                  y_test["R1"].iloc[i],
                  y_pred_df["R1"].iloc[i]
              ])

              # R2
              prediction_results.append([
                  study,
                  fold_info["fold"],
                  "R2",
                  y_test["R2"].iloc[i],
                  y_pred_df["R2"].iloc[i]
              ])

              # Tau1 (convert back)

              prediction_results.append([
                  study,
                  fold_info["fold"],
                  "Tau_1",
                  10**y_test["Log_Tau_1"].iloc[i],
                  10**y_pred_df["Log_Tau_1"].iloc[i]
              ])

              # Tau2 (convert back)

              prediction_results.append([
                  study,
                  fold_info["fold"],
                  "Tau_2",
                  10**y_test["Log_Tau_2"].iloc[i],
                  10**y_pred_df["Log_Tau_2"].iloc[i]
              ])

        for target in targets:

            r2 = r2_score(

                y_test[target],

                y_pred_df[target]

            )

            results.append([

                study,

                fold_info["fold"],

                target,

                r2

            ])



# Convert results to dataframe

results_df = pd.DataFrame(

    results,

    columns=[

        "Study",

        "Fold",

        "Parameter",

        "R2"

    ]

)

prediction_results_df = pd.DataFrame(

    prediction_results,

    columns=[

        "Study",

        "Fold",

        "Parameter",

        "Actual",

        "Predicted"

    ]

)

# Interpolation performance

parameter_interpolation = (

    results_df

    .groupby(
        "Parameter"
    )[
        "R2"
    ]

    .mean()

    .reset_index()

)

print(
    "\nInterpolation Results\n"
)

print(
    parameter_interpolation.round(4)
)

# Average R²

avg_r2 = (

    parameter_interpolation[
        "R2"
    ].mean()

)

print()

print(
    "Average R² =",
    round(
        avg_r2,
        4
    )
)



parameters = [

    "R0",
    "R1",
    "R2",
    "Tau_1",
    "Tau_2"

]

for parameter in parameters:

    plot_df = prediction_results_df[

        prediction_results_df["Parameter"]
        ==
        parameter

    ]

    plt.figure(figsize=(6,6))

    plt.scatter(

        plot_df["Actual"],

        plot_df["Predicted"],

        alpha=0.6

    )

    min_val = min(

        plot_df["Actual"].min(),

        plot_df["Predicted"].min()

    )

    max_val = max(

        plot_df["Actual"].max(),

        plot_df["Predicted"].max()

    )

    plt.plot(

        [min_val, max_val],

        [min_val, max_val],

        'r--',

        linewidth=2

    )

    plt.xlabel(
        f"Actual {parameter}"
    )

    plt.ylabel(
        f"Predicted {parameter}"
    )

    plt.title(
        f"Actual vs Predicted : {parameter}"
    )

    plt.grid(True)

    plt.tight_layout()

    plt.show()

# tau1_df = prediction_results_df[
#     prediction_results_df["Parameter"] == "Tau_1"
# ].copy()

# tau1_df["Residual"] = (

#     tau1_df["Actual"]
#     -
#     tau1_df["Predicted"]

# )

# plt.figure(figsize=(8,4))

# plt.scatter(
#     tau1_df["Predicted"],
#     tau1_df["Residual"],
#     alpha=0.5
# )

# plt.axhline(
#     0,
#     color="red",
#     linestyle="--"
# )

# plt.xlabel("Predicted Tau1 (s)")
# plt.ylabel("Residual (s)")
# plt.title("Tau1 Residual Plot")

# plt.grid(True)
# plt.show()
# print()

# tau2_df = prediction_results_df[
#     prediction_results_df["Parameter"] == "Tau_2"
# ].copy()

# tau2_df["Residual"] = (

#     tau2_df["Actual"]
#     -
#     tau2_df["Predicted"]

# )

# plt.figure(figsize=(8,4))

# plt.scatter(
#     tau2_df["Predicted"],
#     tau2_df["Residual"],
#     alpha=0.5
# )

# plt.axhline(
#     0,
#     color="red",
#     linestyle="--"
# )

# plt.xlabel("Predicted Tau2 (s)")
# plt.ylabel("Residual (s)")
# plt.title("Tau2 Residual Plot")

# plt.grid(True)
# plt.show()

# print()

# import matplotlib.pyplot as plt
# import pandas as pd

# parameter_names = [
#     "R0",
#     "R1",
#     "R2",
#     "Log_Tau_1",
#     "Log_Tau_2"
# ]

# for i, parameter in enumerate(parameter_names):

#     model = xgb_model.estimators_[i]

#     importance = pd.DataFrame({

#         "Feature": features,

#         "Importance": model.feature_importances_

#     })

#     importance = importance.sort_values(
#         "Importance",
#         ascending=False
#     )

#     print("\n")
#     print(parameter)
#     print(
#         importance.round(4)
#     )

#     plt.figure(figsize=(8,4))

#     plt.barh(
#         importance["Feature"],
#         importance["Importance"]
#     )

#     plt.title(
#         f"Feature Importance - {parameter}"
#     )

#     plt.xlabel(
#         "Importance"
#     )

#     plt.tight_layout()

#     plt.show()

final_models = {}

X_all = df[features]

r0_model = CatBoostRegressor(
          iterations=1866,
          depth=6,
          learning_rate=0.11549330836998019,
          l2_leaf_reg=12.8778794563515,
          bagging_temperature=6.934833910053151,
          random_strength=5.7907424353339705,
          loss_function='RMSE',
          verbose=False,
          random_seed=42
      )


r0_model.fit(
    X_all,
    df["R0"]
)

final_models["R0"] = r0_model


r1_model = CatBoostRegressor(
  iterations=1687,
  depth=4,
  learning_rate=0.043092675921693295,
  l2_leaf_reg=1.3186270769842345,
  bagging_temperature=8.142491620971846,
  random_strength=3.0075889832715146,
  loss_function='RMSE',
  verbose=False,
  random_seed=42
)

r1_model.fit(
      X_all,
      df["R1"]
)

final_models["R1"] = r1_model

# R2 - CatBoost

r2_model = CatBoostRegressor(

    iterations=1930,

    depth=5,

    learning_rate=0.05053943327960973,

    l2_leaf_reg=1.5062097350373769,

    bagging_temperature=4.598579129914344,

    random_strength=0.3085445685965652,

    loss_function="RMSE",

    random_seed=42,

    verbose=0

)

r2_model.fit(
    X_all,
    df["R2"]
)

final_models["R2"] = r2_model


# Tau1 - CatBoost
tau1_model = CatBoostRegressor(

    iterations=1176,

    depth=9,

    learning_rate=0.1534663928061313,

    l2_leaf_reg=3.0273280604961355,

    bagging_temperature=5.720330174573584,

    random_strength=3.1356760805157506,

    loss_function="RMSE",

    random_seed=42,

    verbose=0

)

tau1_model.fit(
    X_all,
    df["Log_Tau_1"]
)

final_models["Log_Tau_1"] = tau1_model


# Tau2 - CatBoost
tau2_model = CatBoostRegressor(

    iterations=533,

    depth=8,

    learning_rate=0.041903338143203094,

    l2_leaf_reg=1.2686124865081583,

    bagging_temperature=1.7318605604827846,

    random_strength=0.865340177119118,

    loss_function="RMSE",

    random_seed=42,

    verbose=0

)

tau2_model.fit(
    X_all,
    df["Log_Tau_2"]
)

final_models["Log_Tau_2"] = tau2_model


import joblib

joblib.dump(
    final_models,
    "/content/catboost_ecm_model.pkl"
)

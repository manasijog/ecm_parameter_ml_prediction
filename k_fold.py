import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor

from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.gaussian_process import GaussianProcessRegressor

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from sklearn.model_selection import (
GroupKFold,
LeaveOneGroupOut
)


# 1. Read Data

input_file = "/content/ml_data_added_features.xlsx"

df = pd.read_excel(input_file)

## Filtering based on reliability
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
    "C-Rate"
]

# Define targets

targets = [

    "R0",
    "R1",
    "R2",
    "Log_Tau_1",
    "Log_Tau_2"

]

# Create models

models = {

    "Random Forest":

    MultiOutputRegressor(

        RandomForestRegressor(
            n_estimators=250,
            max_depth=6,
            random_state=42
        )
    ),

    "XGBoost":

    MultiOutputRegressor(

        XGBRegressor(
            n_estimators=250,
            max_depth=6,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42
        )
    ),

    "SVR":

    MultiOutputRegressor(

        Pipeline([
            ("scaler", StandardScaler()),
            ("svr", SVR(
                kernel="rbf",
                C=10,
                epsilon=0.01
            ))
        ])
    ),

    "MLP":

    Pipeline([

        ("scaler", StandardScaler()),

        ("mlp",

         MLPRegressor(
             hidden_layer_sizes=(100, 100),
             max_iter=2000,
             random_state=42
         ))
    ])

    # "GPR":

    # MultiOutputRegressor(

    #     Pipeline([
    #         ("scaler", StandardScaler()),
    #         ("gpr",
    #          GaussianProcessRegressor())
    #     ])
    # )
}

# Store results

parameter_results = []
summary_results = []

# Run all studies, folds and models

for study in fold_data.keys():

    for fold_info in fold_data[study]:

        fold = fold_info["fold"]

        train_df = fold_info["train_df"]

        test_df = fold_info["test_df"]

        X_train = train_df[features]

        X_test = test_df[features]

        y_train = train_df[targets]

        y_test = test_df[targets]

        for model_name, model in models.items():

              model.fit(
                  X_train,
                  y_train
              )

              y_pred = model.predict(
                  X_test
              )

              parameter_r2 = []

              for i, parameter in enumerate(targets):

                  if parameter in ["Log_Tau_1", "Log_Tau_2"]:

                      y_true = np.power(
                          10,
                          y_test[parameter]
                      )

                      y_pred_param = np.power(
                          10,
                          y_pred[:, i]
                      )

                      parameter_name = (
                          parameter
                          .replace("Log_", "")
                      )

                  else:

                      y_true = y_test[parameter]

                      y_pred_param = y_pred[:, i]

                      parameter_name = parameter

                  r2 = r2_score(
                      y_true,
                      y_pred_param
                  )

                  parameter_r2.append(r2)

                  parameter_results.append(
                      [
                          study,
                          fold,
                          model_name,
                          parameter_name,
                          r2
                      ]
                  )

              overall_r2 = np.mean(
                  parameter_r2
              )

              summary_results.append(
                  [
                      study,
                      fold,
                      model_name,
                      overall_r2
                  ]
              )

parameter_results_df = pd.DataFrame(

    parameter_results,

    columns=[
        "Study",
        "Fold",
        "Model",
        "Parameter",
        "R2"
    ]
)



parameter_summary = (

    parameter_results_df

    .groupby(
        ["Model","Parameter"]
    )

    ["R2"]

    .mean()

    .reset_index()
)



overall_summary = (

    parameter_results_df

    .groupby("Model")

    ["R2"]

    .mean()

    .reset_index()

    .rename(
        columns={
            "R2":"Overall_R2"
        }
    )
)

final_table = pd.merge(

    parameter_summary,

    overall_summary,

    on="Model"
)

# pd.set_option(
#     "display.float_format",
#     lambda x: f"{x:.4f}"
# )

print(
    final_table.sort_values(
        ["Overall_R2","Model"],
        ascending=False
    ).round(4)
)


import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor

from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import r2_score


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

df = df[
    df["Reliable"] == 1
].reset_index(drop=True)


# Create log targets

df["Log_Tau_1"] = np.log10(
    df["Tau_1"]
)

df["Log_Tau_2"] = np.log10(
    df["Tau_2"]
)


# Create study groups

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


# Create random train/test split for each study

split_data = {}

for study, groups in study_groups.items():

    unique_groups = groups.unique()

    train_groups, test_groups = train_test_split(

        unique_groups,

        test_size=0.2,

        random_state=42,

        shuffle=True

    )

    train_mask = groups.isin(
        train_groups
    )

    test_mask = groups.isin(
        test_groups
    )

    split_data[study] = {

        "train_df":
            df.loc[
                train_mask
            ].reset_index(
                drop=True
            ),

        "test_df":
            df.loc[
                test_mask
            ].reset_index(
                drop=True
            )

    }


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

            (
                "scaler",
                StandardScaler()
            ),

            (
                "svr",

                SVR(
                    kernel="rbf",
                    C=10,
                    epsilon=0.01
                )
            )

        ])

    ),


    "MLP":

    Pipeline([

        (
            "scaler",
            StandardScaler()
        ),

        (
            "mlp",

            MLPRegressor(
                hidden_layer_sizes=(100, 100),
                max_iter=2000,
                random_state=42
            )
        )

    ])

}


# Store results

parameter_results = []

summary_results = []


# Run all studies and models

for study in split_data.keys():

    train_df = split_data[
        study
    ]["train_df"]

    test_df = split_data[
        study
    ]["test_df"]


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


    for model_name, model in models.items():

        model.fit(
            X_train,
            y_train
        )

        y_pred = model.predict(
            X_test
        )


        parameter_r2 = []


        for i, parameter in enumerate(
            targets
        ):

            # Convert Tau back to seconds

            if parameter in [
                "Log_Tau_1",
                "Log_Tau_2"
            ]:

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
                    .replace(
                        "Log_",
                        ""
                    )
                )

            else:

                y_true = (
                    y_test[
                        parameter
                    ]
                )

                y_pred_param = (
                    y_pred[
                        :,
                        i
                    ]
                )

                parameter_name = (
                    parameter
                )


            # R²

            r2 = r2_score(
                y_true,
                y_pred_param
            )


            parameter_r2.append(
                r2
            )


            parameter_results.append(
                [
                    study,
                    model_name,
                    parameter_name,
                    r2
                ]
            )


        # Overall R²

        overall_r2 = np.mean(
            parameter_r2
        )


        summary_results.append(
            [
                study,
                model_name,
                overall_r2
            ]
        )


# Parameter-level results

parameter_results_df = pd.DataFrame(

    parameter_results,

    columns=[
        "Study",
        "Model",
        "Parameter",
        "R2"
    ]

)


# Study/model summary

summary_results_df = pd.DataFrame(

    summary_results,

    columns=[
        "Study",
        "Model",
        "Overall_R2"
    ]

)


# Parameter summary across studies

parameter_summary = (

    parameter_results_df

    .groupby(
        [
            "Model",
            "Parameter"
        ]
    )

    ["R2"]

    .mean()

    .reset_index()

)


# Overall model summary

overall_summary = (

    parameter_results_df

    .groupby(
        "Model"
    )

    ["R2"]

    .mean()

    .reset_index()

    .rename(
        columns={
            "R2":
            "Overall_R2"
        }
    )

)


# Combine parameter and overall results

final_table = pd.merge(

    parameter_summary,

    overall_summary,

    on="Model"

)


# Print final result

print(
    final_table.sort_values(
        [
            "Overall_R2",
            "Model"
        ],
        ascending=False
    ).round(4)
)
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, Alignment
import joblib
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
import numpy as np

def run_validation(excel_file, model_dict):

      # Read Drive cycle excel file
      drive_cycle_df = pd.read_excel(excel_file)

      print(drive_cycle_df.columns.tolist())
      #print(drive_cycle_df.columns)

      numeric_cols = [

          "Time",
          "Voltage",
          "Current",
          "Ah",
          "Power",
          "Battery_Temp_degC",
          "Chamber_Temp_degC"
      ]

      drive_cycle_df[numeric_cols] = drive_cycle_df[numeric_cols].apply(
          pd.to_numeric,
          errors="coerce"
      )

      # Calculate SOC
      drive_cycle_df["C-Rate"] = abs(drive_cycle_df["Current"] / 2.9)

      CELL_CAPACITY_AH = 2.9

      drive_cycle_df["SOC"] = 100.0

      for i in range(1, len(drive_cycle_df)):

          delta_ah = (
                  drive_cycle_df.loc[
                      i,
                      "Ah"
                  ]
                  -
                  drive_cycle_df.loc[
                      i - 1,
                      "Ah"
                  ]
              )

          drive_cycle_df.loc[
                        i,
                        "SOC"
                    ] = (
              drive_cycle_df.loc[
                        i - 1,
                        "SOC"
                    ]
              +
              (
                  delta_ah /
                  CELL_CAPACITY_AH
              ) *
              100
          )


      # Create output df
      output_df = drive_cycle_df[["Battery_Temp_degC", "SOC", "C-Rate", "Voltage"]].copy()
      output_df.rename(
          columns={
              "Voltage": "Vactual",
              "Battery_Temp_degC": "Temperature"
          },
          inplace=True
      )
      # print(output_df.columns)



      # Temperature-wise OCV Lookup
      ml_df = pd.read_excel("/content/ml_data_added_features.xlsx")

      mean_temp = round(
          output_df["Temperature"].mean()
      )

      available_temps = sorted(
          ml_df["Temperature"].unique()
      )

      nearest_temp = min(

          available_temps,

          key=lambda x:
          abs(x - mean_temp)

      )

      ocv_lookup_df = (

          ml_df

          .loc[
              ml_df["Temperature"] == nearest_temp
          ]

          .groupby("SOC")

          ["OCV"]

          .mean()

          .reset_index()

          .sort_values("SOC")

      )

      ocv_interp = interp1d(

          ocv_lookup_df["SOC"],

          ocv_lookup_df["OCV"],

          kind="linear",

          fill_value="extrapolate"

      )

      output_df["OCV"] = ocv_interp(
          output_df["SOC"]
      )


      # Create input ML features
      output_df["Temp_K"] = (
          output_df["Temperature"]
          + 273.15
      )

      output_df["InvTemp"] = (
          1 /
          output_df["Temp_K"]
      )

      output_df["SOC_CR"] = (
          output_df["SOC"]
          *
          output_df["C-Rate"]
      )

      output_df["SOC_InvTemp"] = (
          output_df["SOC"]
          *
          output_df["InvTemp"]
      )

      output_df["CR_InvTemp"] = (
          output_df["C-Rate"]
          *
          output_df["InvTemp"]
      )

      output_df["SOC_Mid"] = np.abs(
          output_df["SOC"] - 50
      )

      # Calculate dV/dt feature
      time = drive_cycle_df["Time"].values

      voltage = drive_cycle_df["Voltage"].values

      dt = np.diff(time)

      dv = np.diff(voltage)

      dv_dt = np.zeros(len(voltage))

      valid = dt > 0

      dv_dt[1:][valid] = (
          dv[valid]
          /
          dt[valid]
      )

      output_df["Avg_dV/dt"] = dv_dt


      # Create ML input features

      features = [
          "Temperature",
          "SOC",
          "C-Rate",

          "InvTemp",

          "CR_InvTemp",

          "SOC_Mid",

          "Avg_dV/dt"
      ]

      X_drive = output_df[features]

      # Predict RC parameters using imported ML model
      pred_df = pd.DataFrame()

      pred_df["R0"] = model_dict["R0"].predict(X_drive)

      pred_df["R1"] = model_dict["R1"].predict(X_drive)

      pred_df["R2"] = model_dict["R2"].predict(X_drive)

      pred_df["Log_Tau_1"] = (

          model_dict["Log_Tau_1"].predict(X_drive)

      )

      pred_df["Log_Tau_2"] = (

          model_dict["Log_Tau_2"].predict(X_drive)

      )

      pred_df["Tau_1"] = 10 ** pred_df["Log_Tau_1"]
      pred_df["Tau_2"] = 10 ** pred_df["Log_Tau_2"]

      # Store predictions in output df
      output_df["R0"] = pred_df["R0"]

      output_df["R1"] = pred_df["R1"]

      output_df["R2"] = pred_df["R2"]

      output_df["Tau_1"] = pred_df["Tau_1"]

      output_df["Tau_2"] = pred_df["Tau_2"]


      # Calculate Vpred using predicted RC parameters
      time = drive_cycle_df["Time"].values

      current = drive_cycle_df["Current"].values

      n = len(output_df)

      # # OCV assumption
      # OCV = output_df["Vactual"].iloc[0]
      # output_df["OCV"] = OCV

      vrc1 = np.zeros(n)
      vrc2 = np.zeros(n)

      for i in range(1, n):

          dt = time[i] - time[i-1]

          if dt <= 0:
              dt = 1e-6

          R1 = output_df.loc[i, "R1"]
          R2 = output_df.loc[i, "R2"]

          Tau1 = output_df.loc[i, "Tau_1"]
          Tau2 = output_df.loc[i, "Tau_2"]

          alpha1 = np.exp(
              -dt / Tau1
          )

          alpha2 = np.exp(
              -dt / Tau2
          )

          vrc1[i] = (

              alpha1 * vrc1[i-1]

              +

              R1 *
              (1 - alpha1)
              *
              current[i]

          )

          vrc2[i] = (

              alpha2 * vrc2[i-1]

              +

              R2 *
              (1 - alpha2)
              *
              current[i]

          )

      output_df["Vpred"] = (

              output_df["OCV"]

              +

              output_df["R0"] * current

              +

              vrc1

              +

              vrc2

          )

      # Fixed sampling interval

      dt_energy = 0.1


      # Actual instantaneous power, matching Excel Power (W)

      actual_power = (
          output_df["Vactual"].to_numpy()
          *
          current
      )


      # Predicted instantaneous power

      pred_power = (
          output_df["Vpred"].to_numpy()
          *
          current
      )


      # Energy contribution at each instant in Wh
      # Same as Excel formula: Power * 0.1 / 3600

      actual_energy_increment_Wh = (
          actual_power
          *
          dt_energy
          /
          3600
      )

      pred_energy_increment_Wh = (
          pred_power
          *
          dt_energy
          /
          3600
      )


      # Cumulative energy, same as Excel last column

      actual_energy_curve_Wh = np.cumsum(
          actual_energy_increment_Wh
      )

      pred_energy_curve_Wh = np.cumsum(
          pred_energy_increment_Wh
      )


      # Final signed energy in Wh

      actual_energy_Wh_signed = (
          actual_energy_curve_Wh[-1]
      )

      pred_energy_Wh_signed = (
          pred_energy_curve_Wh[-1]
      )


      # Use magnitude for reporting energy delivered

      actual_energy_Wh = abs(
          actual_energy_Wh_signed
      )

      pred_energy_Wh = abs(
          pred_energy_Wh_signed
      )


      # Convert Wh to kWh

      actual_energy_kWh = (
          actual_energy_Wh
          /
          1000
      )

      pred_energy_kWh = (
          pred_energy_Wh
          /
          1000
      )


      # Percentage error

      energy_error_pct = (

          abs(
              pred_energy_Wh
              -
              actual_energy_Wh
          )

          /

          actual_energy_Wh

      ) * 100


      # Calculate rmse between Vactual and Vpred
      rmse = np.sqrt(

          np.mean(

              (
                  output_df["Vactual"]
                  -
                  output_df["Vpred"]
              )**2

          )

      )

      output_df["RMSE"] = ""
      output_df.loc[
          0,
          "RMSE"
      ] = rmse

      # print(f"{excel_file} : RMSE = {rmse*1000:.2f} mV")

      return (
        time,
        output_df,
        rmse,
        actual_energy_kWh,
        pred_energy_kWh,
        energy_error_pct
)


file = "/content/06-11-17_01.39 n10degC_Cycle_3_Pan18650PF.xlsx"

models = {
    "XGBoost": joblib.load("/content/xgboost_ecm_hybrid_model.pkl"),
    "CatBoost": joblib.load("/content/catboost_ecm_model.pkl"),
    "Hybrid": joblib.load("/content/final_ecm_hybrid_model.pkl")
}

results = {}

for model_name, model_dict in models.items():

    (
    time,
    output_df,
    rmse,
    actual_energy_kWh,
    pred_energy_kWh,
    energy_error_pct

) = run_validation(
    file,
    model_dict
)

    results[model_name] = {

    "time": time,

    "Vactual":
        output_df["Vactual"].values,

    "Vpred":
        output_df["Vpred"].values,

    "rmse":
        rmse,

    "actual_energy":
        actual_energy_kWh,

    "pred_energy":
        pred_energy_kWh,

    "energy_error":
        energy_error_pct
}

    print(
    f"\n{model_name}"
    )

    print(
        f"Voltage RMSE : "
        f"{rmse:.4f} V"
    )

    print(
        f"Actual Energy : "
        f"{actual_energy_kWh:.6f} kWh"
    )

    print(
        f"Pred Energy : "
        f"{pred_energy_kWh:.6f} kWh"
    )

    print(
        f"Energy Error : "
        f"{energy_error_pct:.3f} %"
    )


import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

fig, ax = plt.subplots(figsize=(12, 5))

# Main actual voltage
ax.plot(
    results["Hybrid"]["time"],
    results["Hybrid"]["Vactual"],
    color="red",
    linewidth=1,
    label="Actual"
)

colors = {
    "XGBoost": "orange",
    "CatBoost": "blue",
    "Hybrid": "green"
}

# Main predicted voltages
for model_name in models.keys():

    ax.plot(
        results[model_name]["time"],
        results[model_name]["Vpred"],
        color=colors[model_name],
        linewidth=1,
        label=(
            f"{model_name} "
        )
    )

ax.set_title(
    "UDDS Validation: XGBoost vs CatBoost vs Hybrid\n"
    "T=-10°C"
)

ax.set_xlabel("Time (s)")
ax.set_ylabel("Voltage (V)")
ax.grid(True)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=4,
    fontsize=10,
    frameon=False
)


# Create inset plot in bottom-left
axins = ax.inset_axes([
    0.04,   # x position
    0.07,   # y position
    0.25,   # width
    0.22    # height
])


# Select region to magnify
x1 = 8000
x2 = 8010


# Actual voltage in inset
time_actual = results["Hybrid"]["time"]

mask_actual = (
    (time_actual >= x1) &
    (time_actual <= x2)
)

axins.plot(
    time_actual[mask_actual],
    results["Hybrid"]["Vactual"][mask_actual],
    color="red",
    linewidth=1.5
)


# Predicted voltages in inset
for model_name in models.keys():

    time_model = results[model_name]["time"]

    mask = (
        (time_model >= x1) &
        (time_model <= x2)
    )

    axins.plot(
        time_model[mask],
        results[model_name]["Vpred"][mask],
        color=colors[model_name],
        linewidth=1.5
    )


# Set inset limits
axins.set_xlim(x1, x2)

axins.grid(True)

axins.tick_params(
    axis="both",
    labelsize=7
)

axins.set_title(
    "Magnified View",
    fontsize=8
)


# Mark magnified region on main plot
ax.indicate_inset_zoom(
    axins,
    edgecolor="black"
)


plt.tight_layout()
plt.show()

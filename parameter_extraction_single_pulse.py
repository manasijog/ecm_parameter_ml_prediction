import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.optimize import curve_fit

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font

HPPC_FILES = ["/content/03-11-17_08.47 25degC_5Pulse_HPPC_Pan18650PF.mat_output.xlsx",
              "/content/03-27-17_09.06 10degC_5Pulse_HPPC_Pan18650PF.xlsx",
              "/content/05-20-17_10.44 0degC_5pulse_HPPC_Pan18650PF_output.xlsx",
              "/content/06-07-17_12.29 n10degC_5pulse_HPPC_Pan18650PF_output.xlsx",
              "/content/06-15-17_11.31 n20degC_5Pulse_HPPC_Pan18650PF_output.xlsx"]

Temp = [25, 10, 0, -10, -20]

required_soc = input(
    "Enter SOC: "
).strip()

required_c_rate = float(
    input(
        "Enter C-Rate: "
    )
)

temp = int(input("Enter Temperature: "))

HPPC_FILE = HPPC_FILES[Temp.index(temp)]

# print("\nProcessing pulse ", temp)

BATTERY_CAPACITY_AH = 2.9

SLOPE_WINDOW = 5
SLOPE_THRESHOLD = 0.01

VE_POINTS = 50
POINTS_BEFORE = 20

FIT_R_MIN = 1e-5
FIT_R_MAX = 0.20

FIT_TAU1_MIN = 0.01
FIT_TAU1_MAX = 100.0

FIT_TAU2_MIN = 1.0
FIT_TAU2_MAX = 3500.0

FIT_OCV_BIAS_MIN = -0.50
FIT_OCV_BIAS_MAX = 0.50

FIT_VRC1_MIN = -0.50
FIT_VRC1_MAX = 0.50

FIT_VRC2_MIN = -0.50
FIT_VRC2_MAX = 0.50


df = pd.read_excel(
    HPPC_FILE
)

df = df.loc[:99017].copy()

df["Time"] = pd.to_numeric(
    df["Time"],
    errors="coerce"
)

df["Voltage"] = pd.to_numeric(
    df["Voltage"],
    errors="coerce"
)

df["Current"] = pd.to_numeric(
    df["Current"],
    errors="coerce"
)

df["Ah"] = pd.to_numeric(
    df["Ah"],
    errors="coerce"
)

df = df.dropna(
    subset=[
        "Time",
        "Voltage",
        "Current",
        "Ah"
    ]
).copy()

df = df.reset_index(
    drop=True
)


soc_sequence = [
    "95",
    "90",
    "80",
    "70",
    "60",
    "50",
    "40",
    "30",
    "25",
    "20",
    "15",
    "10",
    "5"
]

c_rate_sequence = np.array([
    0.5,
    1.0,
    2.0,
    4.0,
    6.0
])


pulse_records = []

pulse_number = 0
previous_current = 0


for index, row in df.iterrows():

    current = row["Current"]

    if (
        current != 0
        and
        previous_current == 0
    ):

        pulse_number += 1

        pulse_start = index
        pulse_end = index

        while (
            pulse_end + 1 < len(df)
            and
            df.loc[
                pulse_end + 1,
                "Current"
            ] != 0
        ):

            pulse_end += 1

        pulse_current_values = df.loc[
            pulse_start:pulse_end,
            "Current"
        ].values

        pulse_current = np.mean(
            np.abs(
                pulse_current_values
            )
        )

        measured_c_rate = (
            pulse_current /
            BATTERY_CAPACITY_AH
        )

        c_rate_difference = np.abs(
            c_rate_sequence -
            measured_c_rate
        )

        c_rate_index = np.argmin(
            c_rate_difference
        )

        identified_c_rate = (
            c_rate_sequence[
                c_rate_index
            ]
        )

        pulse_records.append({
            "pulse_number": pulse_number,
            "start_index": pulse_start,
            "end_index": pulse_end,
            "pulse_current": pulse_current,
            "measured_c_rate": measured_c_rate,
            "c_rate": identified_c_rate
        })

    previous_current = current


current_soc_index = 0
previous_c_rate = None


for i, pulse in enumerate(
    pulse_records
):

    current_c_rate = pulse["c_rate"]

    if i == 0:

        current_soc_index = 0

    else:

        if (
            current_c_rate <
            previous_c_rate
        ):

            current_soc_index += 1

    if (
        current_soc_index <
        len(soc_sequence)
    ):

        pulse["soc"] = (
            soc_sequence[
                current_soc_index
            ]
        )

    else:

        pulse["soc"] = None

    previous_c_rate = current_c_rate



def simulate_two_rc_model(
    time,
    current,
    ocv,
    R0_model,
    R1_model,
    R2_model,
    tau1_model,
    tau2_model,
    vrc1_initial=0.0,
    vrc2_initial=0.0
):

    n = len(time)

    vrc1 = np.zeros(n)
    vrc2 = np.zeros(n)

    vrc1[0] = vrc1_initial
    vrc2[0] = vrc2_initial

    for i in range(
        1,
        n
    ):

        dt = (
            time[i]
            -
            time[i - 1]
        )

        if dt <= 0:
            dt = 1e-6

        alpha1 = np.exp(
            -dt /
            tau1_model
        )

        vrc1[i] = (
            alpha1 *
            vrc1[i - 1]
            +
            R1_model *
            (
                1 -
                alpha1
            ) *
            current[i]
        )

        alpha2 = np.exp(
            -dt /
            tau2_model
        )

        vrc2[i] = (
            alpha2 *
            vrc2[i - 1]
            +
            R2_model *
            (
                1 -
                alpha2
            ) *
            current[i]
        )

    vo = (
        R0_model *
        current
    )

    vt = (
        ocv
        +
        vo
        +
        vrc1
        +
        vrc2
    )

    return (
        vt,
        vrc1,
        vrc2
    )


summary_records = []


matching_pulses = [

    p

    for p in pulse_records

    if

    p["soc"] == required_soc

    and

    p["c_rate"] == required_c_rate

]

if len(matching_pulses) == 0:

    raise ValueError(
        "Requested pulse not found."
    )

pulse_info = matching_pulses[0]

pulse_start = (
    pulse_info[
        "start_index"
    ]
)

pulse_end = (
    pulse_info[
        "end_index"
    ]
)

extract_start = max(
    0,
    pulse_start -
    POINTS_BEFORE
)

next_pulse_indices = df.index[
    (
        df.index >
        pulse_end
    )
    &
    (
        df["Current"] != 0
    )
]

if len(
    next_pulse_indices
) > 0:

    next_pulse_start = (
        next_pulse_indices.min()
    )

    extract_end = (
        next_pulse_start - 1
    )

else:

    extract_end = df.index.max()

extracted_pulse = df.loc[
    extract_start:
    extract_end
].copy()

extracted_pulse = (
    extracted_pulse.reset_index()
)

relative_pulse_start = (
    pulse_start -
    extract_start
)

relative_pulse_end = (
    pulse_end -
    extract_start
)

pulse_current_values = (
    extracted_pulse.loc[
        relative_pulse_start:
        relative_pulse_end,
        "Current"
    ].values
)

pulse_current = np.mean(
    np.abs(
        pulse_current_values
    )
)

if pulse_current <= 0:
    "Error1"

va_index = (
    relative_pulse_end
)

Va = extracted_pulse.loc[
    va_index,
    "Voltage"
]

vb_index = (
    va_index + 1
)

if vb_index >= len(
    extracted_pulse
):
    "Error2"

Vb = extracted_pulse.loc[
    vb_index,
    "Voltage"
]

# time_values = (
#     extracted_pulse[
#         "Time"
#     ].values
# )

voltage_values = (
    extracted_pulse[
        "Voltage"
    ].values
)

# dt_actual = np.diff(
#     time_values
# )

# dV = np.diff(
#     voltage_values
# )

# dV_dt = np.zeros(
#     len(
#         extracted_pulse
#     )
# )

# valid_dt = (
#     dt_actual > 0
# )

# dV_dt[1:][valid_dt] = (
#     dV[valid_dt] /
#     dt_actual[valid_dt]
# )

# abs_dV_dt = np.abs(
#     dV_dt
# )

# rolling_abs_slope = (
#     pd.Series(
#         abs_dV_dt
#     )
#     .rolling(
#         window=SLOPE_WINDOW,
#         min_periods=SLOPE_WINDOW
#     )
#     .mean()
# )

# vc_candidates = np.where(

#     (
#         np.arange(
#             len(
#                 extracted_pulse
#             )
#         )
#         >
#         vb_index
#     )

#     &

#     (
#         rolling_abs_slope.values
#         <
#         SLOPE_THRESHOLD
#     )

# )[0]

# if len(
#     vc_candidates
# ) == 0:
#     continue

# vc_index = (
#     vc_candidates[0]
# )

# Vc = extracted_pulse.loc[
#     vc_index,
#     "Voltage"
# ]


ve_start_index = (
    len(extracted_pulse)
    -
    VE_POINTS
)

ve_end_index = (
    len(extracted_pulse)
    -
    1
)

Ve = extracted_pulse.loc[
    ve_start_index:
    ve_end_index,
    "Voltage"
].mean()

Ve_time = extracted_pulse.loc[
    ve_start_index,
    "Time"
]

Vc_target = (
      Vb
      +
      0.632 * (Ve - Vb)
  )

vc_index = np.argmin(
    np.abs(
        voltage_values
        -
        Vc_target
    )
)

Vc = voltage_values[
    vc_index
]

vd_index = (
    vc_index + 1
)

if vd_index >= len(
    extracted_pulse
):
    "Error3"

Vd = extracted_pulse.loc[
    vd_index,
    "Voltage"
]

if len(
    extracted_pulse
) < VE_POINTS:
    "Error4"


OCV_CONSTANT = Ve

delta_V_ohmic = (
    Vb -
    Va
)

R0 = (
    abs(
        delta_V_ohmic
    )
    /
    pulse_current
)

R_total_polarization = (
    abs(
        Ve -
        Vb
    )
    /
    pulse_current
)

tau1 = (
    extracted_pulse.loc[
        vc_index,
        "Time"
    ]
    -
    extracted_pulse.loc[
        vb_index,
        "Time"
    ]
)

tau2 = (
    Ve_time
    -
    extracted_pulse.loc[
        vd_index,
        "Time"
    ]
)

tau1 = max(
    tau1,
    1e-5
)

tau2 = max(
    tau2,
    1e-3
)

R1 = (
    abs(
        Vc -
        Vb
    )
    /
    pulse_current
)

if R1 <= 0:
    R1 = FIT_R_MIN

R2 = (
    R_total_polarization -
    R1
)

R2 = max(
0.1 * R_total_polarization,
R2
)

R0 = np.clip(
    R0,
    FIT_R_MIN,
    FIT_R_MAX
)

R1 = np.clip(
    R1,
    FIT_R_MIN,
    FIT_R_MAX
)

R2 = np.clip(
    R2,
    FIT_R_MIN,
    FIT_R_MAX
)

tau1 = np.clip(
    tau1,
    FIT_TAU1_MIN,
    FIT_TAU1_MAX
)

tau2 = np.clip(
    tau2,
    FIT_TAU2_MIN,
    FIT_TAU2_MAX
)

C1 = (
    tau1 /
    R1
)

C2 = (
    tau2 /
    R2
)

constant_ocv_array = np.full(
    len(extracted_pulse),
    OCV_CONSTANT
)

math_vt, math_vrc1, math_vrc2 = (
    simulate_two_rc_model(

        time=
            extracted_pulse[
                "Time"
            ].values,

        current=
            extracted_pulse[
                "Current"
            ].values,

        ocv=
            constant_ocv_array,

        R0_model=R0,

        R1_model=R1,

        R2_model=R2,

        tau1_model=tau1,

        tau2_model=tau2
    )
)

math_error = (
    extracted_pulse[
        "Voltage"
    ].values
    -
    math_vt
)

math_rmse = np.sqrt(
    np.mean(
        math_error ** 2
    )
)

fit_time = (
    extracted_pulse[
        "Time"
    ].values.astype(float)
)

fit_current = (
    extracted_pulse[
        "Current"
    ].values.astype(float)
)

fit_voltage = (
    extracted_pulse[
        "Voltage"
    ].values.astype(float)
)


def joint_curve_fit_model(
    xdata,
    R0_model,
    R1_model,
    R2_model,
    tau1_model,
    tau2_model,
    ocv_bias_model
):

    time_model = xdata[0]
    current_model = xdata[1]

    ocv_model = (
        OCV_CONSTANT +
        ocv_bias_model
    )

    ocv_model_array = np.full(
        len(time_model),
        ocv_model
    )

    vt, _, _ = simulate_two_rc_model(

        time=time_model,

        current=current_model,

        ocv=ocv_model_array,

        R0_model=R0_model,

        R1_model=R1_model,

        R2_model=R2_model,

        tau1_model=tau1_model,

        tau2_model=tau2_model,

        # FIXED
        vrc1_initial=0.0,

        vrc2_initial=0.0
    )

    return vt


initial_guess = np.array([
    R0,
    R1,
    R2,
    tau1,
    tau2,
    0.0
], dtype=float)



lower_bounds = [
    FIT_R_MIN,
    FIT_R_MIN,
    FIT_R_MIN,
    FIT_TAU1_MIN,
    FIT_TAU2_MIN,
    FIT_OCV_BIAS_MIN
]


upper_bounds = [
    FIT_R_MAX,
    FIT_R_MAX,
    FIT_R_MAX,
    FIT_TAU1_MAX,
    FIT_TAU2_MAX,
    FIT_OCV_BIAS_MAX
]


lower_array = np.array(
    lower_bounds,
    dtype=float
)

upper_array = np.array(
    upper_bounds,
    dtype=float
)

initial_guess = np.maximum(
    initial_guess,
    lower_array + 1e-10
)

initial_guess = np.minimum(
    initial_guess,
    upper_array - 1e-10
)


try:

    fitted_params, covariance = curve_fit(

    joint_curve_fit_model,

    (
        fit_time,
        fit_current
    ),

    fit_voltage,

    p0=initial_guess,

    bounds=(
        lower_bounds,
        upper_bounds
    ),

    method="trf",

    x_scale="jac",

    maxfev=200000
)



    fitted_R0 = fitted_params[0]
    fitted_R1 = fitted_params[1]
    fitted_R2 = fitted_params[2]

    fitted_tau1 = fitted_params[3]
    fitted_tau2 = fitted_params[4]

    fitted_ocv_bias = fitted_params[5]

    # fixed values
    fitted_vrc1_initial = 0.0
    fitted_vrc2_initial = 0.0

    fitted_ocv = (
    OCV_CONSTANT +
    fitted_ocv_bias
    )

    fit_ocv_array = np.full(
        len(fit_time),
        fitted_ocv
    )


    fit_vt, fit_vrc1, fit_vrc2 = (
    simulate_two_rc_model(

        time=fit_time,

        current=fit_current,

        ocv=fit_ocv_array,

        R0_model=fitted_R0,

        R1_model=fitted_R1,

        R2_model=fitted_R2,

        tau1_model=fitted_tau1,

        tau2_model=fitted_tau2,

        vrc1_initial=0.0,

        vrc2_initial=0.0
    )
)


    fit_error = (
        fit_voltage -
        fit_vt
    )


    fit_rmse = np.sqrt(
        np.mean(
            fit_error ** 2
        )
    )


    fit_success = True

    fitted_C1 = (
    fitted_tau1 /
    fitted_R1
    )

    fitted_C2 = (
        fitted_tau2 /
        fitted_R2
    )



except Exception as e:

    print("Curve fitting failed:")
    print(e)

    fitted_R0 = np.nan
    fitted_R1 = np.nan
    fitted_R2 = np.nan

    fitted_tau1 = np.nan
    fitted_tau2 = np.nan

    fit_rmse = np.nan

    fit_success = False


# EKF Parameter Estimation
x = np.array([

    R0,
    R1,
    R2,

    tau1,
    tau2,

    0.0

], dtype=float)

P = np.diag([

    1e-4,
    1e-4,
    1e-4,

    10,
    100,

    1e-3

])

Q = np.diag([
    1e-6,
    1e-6,
    1e-6,
    1e-1,
    10,
    1e-4
])

ekf_start = relative_pulse_start

ekf_end = len(extracted_pulse)-1

ekf_time = (
extracted_pulse.loc[
    ekf_start:ekf_end,
    "Time"
].values.astype(float)
)

ekf_current = (
    extracted_pulse.loc[
        ekf_start:ekf_end,
        "Current"
    ].values.astype(float)
)

ekf_voltage = (
    extracted_pulse.loc[
        ekf_start:ekf_end,
        "Voltage"
    ].values.astype(float)
)

R_meas = np.array([[1e-3]])

for k in range(1, len(ekf_time)):

    P = P + Q

    ocv = (

        OCV_CONSTANT

        +

        x[5]

    )

    ocv_array = np.full(

        k + 1,

        ocv

    )

    vt_pred, _, _ = (

        simulate_two_rc_model(

            ekf_time[:k+1],

            ekf_current[:k+1],

            ocv_array,

            x[0],
            x[1],
            x[2],

            x[3],
            x[4]

        )

    )

    V_pred = vt_pred[-1]

    H = np.zeros((1,6))

    eps_vec = np.array([

        1e-4,

        1e-4,

        1e-4,

        0.1,

        1.0,

        1e-3

    ])

    for j in range(6):

        x_temp = x.copy()

        x_temp[j] += eps_vec[j]

        ocv_temp = (

            OCV_CONSTANT

            +

            x_temp[5]

        )

        ocv_temp_array = np.full(

            k + 1,

            ocv_temp

        )

        vt_temp, _, _ = (

            simulate_two_rc_model(

                ekf_time[:k+1],

                ekf_current[:k+1],

                ocv_temp_array,

                x_temp[0],
                x_temp[1],
                x_temp[2],

                x_temp[3],
                x_temp[4]

            )

        )

        H[0,j] = (

            vt_temp[-1]

            -

            V_pred

        ) / eps_vec[j]

    y = ekf_voltage[k]

    innovation = (

        y

        -

        V_pred

    )

    S = (

        H @ P @ H.T

        +

        R_meas

    )

    K = (

        P

        @

        H.T

        @

        np.linalg.inv(S)

    )

    x = (

        x

        +

        K.flatten()

        *

        innovation

    )

    x[0] = np.clip(
        x[0],
        FIT_R_MIN,
        FIT_R_MAX
    )

    x[1] = np.clip(
        x[1],
        FIT_R_MIN,
        FIT_R_MAX
    )

    x[2] = np.clip(
        x[2],
        FIT_R_MIN,
        FIT_R_MAX
    )

    x[3] = np.clip(
        x[3],
        FIT_TAU1_MIN,
        FIT_TAU1_MAX
    )

    x[4] = np.clip(
        x[4],
        FIT_TAU2_MIN,
        FIT_TAU2_MAX
    )

    x[5] = np.clip(
        x[5],
        FIT_OCV_BIAS_MIN,
        FIT_OCV_BIAS_MAX
    )

    P = (

        np.eye(6)

        -

        K @ H

    ) @ P

    if k == len(ekf_time) - 1:

        print("\nFinal Jacobian")

        print(H)

# Final EKF parameters

ekf_R0 = x[0]
ekf_R1 = x[1]
ekf_R2 = x[2]

ekf_tau1 = x[3]
ekf_tau2 = x[4]

ekf_ocv_bias = x[5]

ekf_ocv = (
    OCV_CONSTANT
    +
    ekf_ocv_bias
)

ekf_ocv_array = np.full(

    len(fit_time),

    ekf_ocv

)

ekf_vt, _, _ = (

    simulate_two_rc_model(

        fit_time,

        fit_current,

        ekf_ocv_array,

        ekf_R0,
        ekf_R1,
        ekf_R2,

        ekf_tau1,
        ekf_tau2

    )

)

ekf_rmse = np.sqrt(

    np.mean(

        (
            fit_voltage
            -
            ekf_vt

        )**2

    )

)

ekf_C1 = (
    ekf_tau1
    /
    ekf_R1
)

ekf_C2 = (
    ekf_tau2
    /
    ekf_R2
)




print("MATHEMATICAL PARAMETERS")
print("="*60)

print(f"Temperature = {temp} °C")
print(f"SOC         = {required_soc} %")
print(f"C-rate      = {required_c_rate} C")

print()

print(f"R0     = {R0:.8f} Ohm")
print(f"R1     = {R1:.8f} Ohm")
print(f"R2     = {R2:.8f} Ohm")

print(f"Tau1   = {tau1:.4f} s")
print(f"Tau2   = {tau2:.4f} s")

print(f"C1     = {C1:.2f} F")
print(f"C2     = {C2:.2f} F")

print(f"RMSE   = {math_rmse*1000:.3f} mV")

print()

print("="*60)
print("CURVE FITTED PARAMETERS")
print("="*60)

print(f"R0'    = {fitted_R0:.8f} Ohm")
print(f"R1'    = {fitted_R1:.8f} Ohm")
print(f"R2'    = {fitted_R2:.8f} Ohm")

print(f"Tau1'  = {fitted_tau1:.4f} s")
print(f"Tau2'  = {fitted_tau2:.4f} s")

print(f"C1'    = {fitted_C1:.2f} F")
print(f"C2'    = {fitted_C2:.2f} F")

print(f"OCV Bias = {fitted_ocv_bias:.6f} V")

print(f"RMSE     = {fit_rmse*1000:.3f} mV")

print()
print("="*60)
print("EKF PARAMETERS")
print("="*60)

print(f"R0_EKF   = {ekf_R0:.8f}")
print(f"R1_EKF   = {ekf_R1:.8f}")
print(f"R2_EKF   = {ekf_R2:.8f}")

print(f"Tau1_EKF = {ekf_tau1:.4f}")
print(f"Tau2_EKF = {ekf_tau2:.4f}")

print(f"C1_EKF   = {ekf_C1:.2f}")
print(f"C2_EKF   = {ekf_C2:.2f}")

print(f"RMSE_EKF = {ekf_rmse*1000:.3f} mV")

if math_rmse > 0:

    improvement = (

        (math_rmse - fit_rmse)

        / math_rmse

    ) * 100

    print(
        f"Improvement = {improvement:.2f} %"
    )

import os
import numpy as np
import pandas as pd
from openpyxl.styles import Font, Alignment
from openpyxl.utils import get_column_letter

# ============================================================
# EXPORT ORIGINAL EXTRACTED PULSE + ALL THREE MODEL VOLTAGES
# ============================================================

# 1. Verify the extracted pulse exists
if extracted_pulse is None or extracted_pulse.empty:
    raise ValueError("Cannot export: extracted_pulse is empty.")

# 2. Preserve every original column in extracted_pulse
results_df = extracted_pulse.copy()

# 3. Convert model outputs to 1-D NumPy arrays
math_vt = np.asarray(math_vt, dtype=float).flatten()
ekf_vt = np.asarray(ekf_vt, dtype=float).flatten()

# If curve fitting failed, export NaN for that model
if fit_success and 'fit_vt' in locals():
    fit_vt = np.asarray(fit_vt, dtype=float).flatten()
else:
    fit_vt = np.full(len(results_df), np.nan)

# 4. Check that every model output matches the extracted pulse length
expected_length = len(results_df)

for model_name, voltage_array in [
    ("Mathematical Model", math_vt),
    ("Curve-Fitted Model", fit_vt),
    ("EKF Model", ekf_vt)
]:
    if len(voltage_array) != expected_length:
        raise ValueError(
            f"{model_name} has {len(voltage_array)} voltage values, "
            f"but extracted_pulse has {expected_length} rows."
        )

# 5. Append measured voltage and the three predicted voltages
#    All original extracted_pulse columns remain unchanged.
results_df["Measured Terminal Voltage (V)"] = pd.to_numeric(
    results_df["Voltage"], errors="coerce"
).to_numpy()

results_df["Mathematical Model Vt (V)"] = math_vt
results_df["Curve-Fitted Model Vt (V)"] = fit_vt
results_df["EKF Estimated Vt (V)"] = ekf_vt

# 6. Generate output filename
output_file = (
    f"2RC_Extracted_Pulse_Results_"
    f"T{temp}C_SOC{required_soc}_C{required_c_rate:g}.xlsx"
)

# 7. Export everything to one Excel sheet
with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
    results_df.to_excel(
        writer,
        sheet_name="Extracted Pulse Results",
        index=False
    )

    worksheet = writer.sheets["Extracted Pulse Results"]

    # Format header
    for cell in worksheet[1]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(
            horizontal="center",
            vertical="center",
            wrap_text=True
        )

    # Freeze header and enable filters
    worksheet.freeze_panes = "A2"
    worksheet.auto_filter.ref = worksheet.dimensions

    # Adjust column widths
    for column_cells in worksheet.columns:
        column_letter = get_column_letter(column_cells[0].column)
        max_length = max(
            len(str(cell.value)) if cell.value is not None else 0
            for cell in column_cells
        )
        worksheet.column_dimensions[column_letter].width = min(
            max_length + 2, 35
        )

# 8. Verify the saved file
if not os.path.exists(output_file) or os.path.getsize(output_file) == 0:
    raise IOError("Excel export failed: output file was not created correctly.")

check_df = pd.read_excel(
    output_file,
    sheet_name="Extracted Pulse Results"
)

print("\nEXCEL EXPORT SUCCESSFUL")
print(f"File: {os.path.abspath(output_file)}")
print(f"Rows exported: {len(check_df)}")
print(f"Columns exported: {len(check_df.columns)}")
print("\nExported columns:")
print(check_df.columns.tolist())
print("\nFirst 5 rows:")
print(check_df.head())

# Optional: automatically download in Google Colab
try:
    from google.colab import files
    files.download(output_file)
except ImportError:
    pass

import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset


# Create main figure
fig, ax = plt.subplots(
    figsize=(12, 6)
)

# Measured voltage
ax.plot(
    extracted_pulse["Time"],
    extracted_pulse["Voltage"],
    linewidth=2,
    label="Measured"
)

# RoPE voltage
ax.plot(
    extracted_pulse["Time"],
    math_vt,
    "--",
    linewidth=2,
    label="RoPE"
)

# Curve Fit voltage
ax.plot(
    extracted_pulse["Time"],
    fit_vt,
    "-.",
    linewidth=2,
    label="Curve Fit"
)

# EKF voltage
ax.plot(
    extracted_pulse["Time"],
    ekf_vt,
    ":",
    linewidth=2,
    label="EKF"
)

ax.grid(True)

ax.set_xlabel("Time (s)")
ax.set_ylabel("Voltage (V)")

ax.set_title(
    f"Measured vs RoPE vs EKF vs Curve-Fitted Voltage\n"
    f"SOC={required_soc}% "
    f"C-rate={required_c_rate}C "
    f"T={temp}°C"
)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=4,
    fontsize=10,
    frameon=False
)


from matplotlib.patches import ConnectionPatch

axins = ax.inset_axes([
    0.38,   # x position
    0.18,   # y position
    0.28,   # width
    0.25    # height
])

x1 = 5800
x2 = 5805

time = extracted_pulse["Time"]

mask = (
    (time >= x1) &
    (time <= x2)
)

axins.plot(
    time[mask],
    extracted_pulse["Voltage"][mask],
    linewidth=1.5
)

axins.plot(
    time[mask],
    math_vt[mask],
    "--",
    linewidth=1.5
)

axins.plot(
    time[mask],
    fit_vt[mask],
    "-.",
    linewidth=1.5
)

axins.plot(
    time[mask],
    ekf_vt[mask],
    ":",
    linewidth=1.5
)

axins.set_xlim(x1, x2)

axins.ticklabel_format(
    style="plain",
    axis="x",
    useOffset=False
)

axins.grid(True)

axins.tick_params(
    axis="both",
    labelsize=7
)

axins.set_title(
    "Magnified View",
    fontsize=8
)

y1, y2 = axins.get_ylim()

rect = plt.Rectangle(
    (x1, y1),
    x2 - x1,
    y2 - y1,
    fill=False,
    edgecolor="black",
    linewidth=1
)

ax.add_patch(rect)

con1 = ConnectionPatch(
    xyA=(x1, y1),
    coordsA=ax.transData,
    xyB=(0, 1),
    coordsB=axins.transAxes,
    color="gray",
    linewidth=1
)

ax.add_artist(con1)

con2 = ConnectionPatch(
    xyA=(x2, y1),
    coordsA=ax.transData,
    xyB=(1, 1),
    coordsB=axins.transAxes,
    color="gray",
    linewidth=1
)

ax.add_artist(con2)

plt.tight_layout()
plt.show()

# plt.figure(
#     figsize=(12,6)
# )

# plt.plot(

#     extracted_pulse["Time"],

#     extracted_pulse["Voltage"],

#     linewidth=2,

#     label="Measured"

# )

# plt.plot(

#     extracted_pulse["Time"],

#     math_vt,

#     "--",

#     label="RoPE"

# )

# plt.plot(

#     extracted_pulse["Time"],

#     fit_vt,

#     "-.",

#     linewidth=2,

#     label="Curve Fit"

# )

# plt.plot(

#     extracted_pulse["Time"],

#     ekf_vt,

#     ":",

#     linewidth=2,

#     label="EKF"

# )

# plt.grid(True)

# plt.xlabel(
#     "Time (s)"
# )

# plt.ylabel(
#     "Voltage (V)"
# )

# plt.legend(
#     loc='upper center',
#     bbox_to_anchor=(0.5, -0.12),
#     ncol=4,
#     fontsize=10,
#     frameon=False
# )

# plt.title(
#     f"Measured vs RoPE vs EKF vs Curve-Fitted Voltage\n"
#     f"SOC={required_soc}% "
#     f"C-rate={required_c_rate}C "
#     f"T={temp}°C"
# )

# plt.show()

# print()

# plt.figure(figsize=(10,6))

# plt.plot(
#     tau2_test_values,
#     rmse_values,
#     linewidth=2
# )

# plt.axvline(
#     fitted_tau2,
#     color="red",
#     linestyle="--",
#     label=f"Fitted Tau2 = {fitted_tau2:.1f} s"
# )

# plt.grid(True)

# plt.xlabel("Tau2 (s)")
# plt.ylabel("RMSE (mV)")

# plt.title(
#     f"Tau2 Sensitivity\n"
#     f"SOC={required_soc}% , "
#     f"C-rate={required_c_rate}C , "
#     f"T={temp}°C"
# )

# plt.legend()

# plt.show()

# print()

# plt.figure(figsize=(10,6))

# plt.plot(
#     R2_test_values,
#     rmse_r2_values,
#     linewidth=2,
#     marker="o",
#     markersize=3
# )

# plt.axvline(
#     fitted_R2,
#     color="red",
#     linestyle="--",
#     label=f"Fitted R2 = {fitted_R2:.6f} Ω"
# )

# plt.grid(True)

# plt.xlabel("R2 (Ohm)")
# plt.ylabel("RMSE (mV)")

# plt.title(
#     f"R2 Sensitivity\n"
#     f"SOC={required_soc}% , "
#     f"C-rate={required_c_rate}C , "
#     f"T={temp}°C"
# )

# plt.legend()

# plt.show()

# print()

# plt.figure(figsize=(10,8))

# plt.contourf(
#     R2_grid,
#     Tau2_grid,
#     RMSE_map,
#     levels=30,
#     cmap="viridis"
# )

# plt.colorbar(
#     label="RMSE (mV)"
# )

# plt.scatter(
#     fitted_R2,
#     fitted_tau2,
#     color="red",
#     s=100,
#     label="Fitted Point"
# )

# plt.xlabel("R2 (Ohm)")
# plt.ylabel("Tau2 (s)")

# plt.title(
#     f"R2-Tau2 RMSE Map\n"
#     f"SOC={required_soc}% "
#     f"C-rate={required_c_rate}C "
#     f"T={temp}°C"
# )

# plt.legend()
# plt.show()



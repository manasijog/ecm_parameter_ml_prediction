import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font

HPPC_FILES = ["/content/03-11-17_08.47 25degC_5Pulse_HPPC_Pan18650PF.mat_output.xlsx",
              "/content/03-27-17_09.06 10degC_5Pulse_HPPC_Pan18650PF.xlsx",
              "/content/05-20-17_10.44 0degC_5pulse_HPPC_Pan18650PF.xlsx",
              "/content/06-07-17_12.29 n10degC_5pulse_HPPC_Pan18650PF.xlsx",
              "/content/06-15-17_11.31 n20degC_5Pulse_HPPC_Pan18650PF.xlsx"]

OUTPUT_FILES = ["/content/ALL_PULSES_2RC_PARAMETERS_25.xlsx",
                "/content/ALL_PULSES_2RC_PARAMETERS_10.xlsx",
                "/content/ALL_PULSES_2RC_PARAMETERS_0.xlsx",
                "/content/ALL_PULSES_2RC_PARAMETERS_-10.xlsx",
                "/content/ALL_PULSES_2RC_PARAMETERS_-20.xlsx"]
Temp = [25, 10, 0, -10, -20]

for i in HPPC_FILES:
    HPPC_FILE = i
    temp = Temp[HPPC_FILES.index(i)]
    output_filename = (
        OUTPUT_FILES[HPPC_FILES.index(i)]
    )

    print("\nProcessing pulse ", temp)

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


    for pulse_info in pulse_records:

        if pulse_info["soc"] is None:
            continue

        print(
            "Processing pulse ",
            pulse_info["soc"], pulse_info["c_rate"]
        )

        pulse_start = pulse_info["start_index"]
        pulse_end = pulse_info["end_index"]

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
            continue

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
            continue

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
            continue

        Vd = extracted_pulse.loc[
            vd_index,
            "Voltage"
        ]

        if len(
            extracted_pulse
        ) < VE_POINTS:
            continue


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

        # Average dV/dt over pulse

        pulse_time = extracted_pulse["Time"].values
        pulse_voltage = extracted_pulse["Voltage"].values

        dt_v = np.diff(pulse_time)
        dv = np.diff(pulse_voltage)

        valid_v = dt_v > 0

        avg_dv_dt = np.mean(
              np.abs(
                  dv[valid_v]
                  /
                  dt_v[valid_v]
              )
          )

        # dv_dt = (
        #       dv[valid_v]
        #       /
        #       dt_v[valid_v]
        #   )

        # max_dvdt = np.max(
        #     np.abs(dv_dt)
        # )

        # std_dvdt = np.std(
        #     dv_dt
        # )

        # # Average dI/dt over pulse

        # pulse_current_signal = (
        #     extracted_pulse["Current"].values
        # )

        # dt_i = np.diff(pulse_time)

        # di = np.diff(
        #     pulse_current_signal
        # )

        # valid_i = dt_i > 0

        # avg_di_dt = np.mean(
        #     di[valid_i] / dt_i[valid_i]
        # )

        # avg_di_dt = np.abs(avg_di_dt)

        # # Cumulative Ah throughput
        # ah_throughput = np.trapezoid(
        #       np.abs(
        #           extracted_pulse["Current"]
        #       ),
        #       extracted_pulse["Time"]
        #   ) / 3600


        # # Average dT/dt over pulse

        # if "Battery_Temp_degC" in extracted_pulse.columns:

        #     pulse_temp = (
        #         extracted_pulse[
        #             "Battery_Temp_degC"
        #         ].values
        #     )

        #     dt_t = np.diff(
        #         pulse_time
        #     )

        #     dtemp = np.diff(
        #         pulse_temp
        #     )

        #     valid_t = dt_t > 0

        #     avg_dtemp_dt = np.mean(
        #         dtemp[valid_t]
        #         /
        #         dt_t[valid_t]
        #     )

        #     avg_dtemp_dt = np.abs(avg_dtemp_dt)

        # else:

        #     avg_dtemp_dt = np.nan

        # pulse_power = (

        #     extracted_pulse["Power"].values

        # )


        # avg_power = np.mean(

        #     pulse_power

        # )

        # avg_power = np.abs(avg_power)

        OCV = np.mean(
            fit_ocv_array
        )


        summary_records.append({

            "Temperature":
                temp,

            "SOC":
                float(
                    pulse_info["soc"]
                ),

            "C-Rate":
                float(
                    pulse_info["c_rate"]
                ),

            # "R0":
            #     R0,

            # "R1":
            #     R1,

            # "C1":
            #     C1,

            # "Tau_1":
            #     tau1,

            # "R2":
            #     R2,

            # "C2":
            #     C2,

            # "Tau_2":
            #     tau2,

            # "Vtrmse":
            #     math_rmse,

            "R0":
                fitted_R0,

            "R1":
                fitted_R1,

            "C1":
                fitted_C1,

            "Tau_1":
                fitted_tau1,

            "R2":
                fitted_R2,

            "C2":
                fitted_C2,

            "Tau_2":
                fitted_tau2,

            "Vtrmse":
                fit_rmse,

            "Avg_dV/dt":
                avg_dv_dt,

            # "Max_dV/dt":
            #     max_dvdt,

            # "Std_dV/dt":
            #     std_dvdt

            # "Avg_dI/dt":
            #     avg_di_dt,

            # "Avg_dT/dt":
            #     avg_dtemp_dt,

            # "Avg_Power":
            #     avg_power,

            # "Ah_Throughput":
            #     ah_throughput,

            "OCV":
                OCV

        })


    summary_df = pd.DataFrame(
        summary_records,
        columns=[
            "Temperature",
            "SOC",
            "C-Rate",
            "R0",
            "R1",
            "C1",
            "Tau_1",
            "R2",
            "C2",
            "Tau_2",
            "Vtrmse",
            # "R0'",
            # "R1'",
            # "C1'",
            # "Tau'_1",
            # "R2'",
            # "C2'",
            # "Tau'_2",
            # "V'trmse",
            "Avg_dV/dt",
            # "Avg_dI/dt",
            # "Avg_dT/dt",
            # "Avg_Power",
            # "Ah_Throughput",
            "OCV"
            # "Max_dV/dt",
            # "Std_dV/dt"
        ]
    )

    wb = Workbook()

    ws = wb.active

    ws.title = "2RC Parameters"


    center_alignment = Alignment(
        horizontal="center",
        vertical="center"
    )

    bold_font = Font(
        bold=True
    )


    for col_num, header in enumerate(
        summary_df.columns,
        start=1
    ):

        cell = ws.cell(
            row=1,
            column=col_num,
            value=header
        )

        cell.font = bold_font

        cell.alignment = (
            center_alignment
        )


    for row_idx, row in enumerate(

        summary_df.itertuples(
            index=False
        ),

        start=2
    ):

        for col_idx, value in enumerate(
            row,
            start=1
        ):

            cell = ws.cell(
                row=row_idx,
                column=col_idx,
                value=value
            )

            cell.alignment = (
                center_alignment
            )


    column_widths = {

        "A": 12,
        "B": 12,
        "C": 16,
        "D": 16,
        "E": 16,
        "F": 16,
        "G": 16,
        "H": 16,
        "I": 16,
        "J": 16,
        "K": 16,
        "L": 16,
        "M": 16,
        "N": 16,
        "O": 16,
        "P": 16,
        "Q": 16,
        "R": 16
    }


    for column, width in (
        column_widths.items()
    ):

        ws.column_dimensions[
            column
        ].width = width


    ws.freeze_panes = "A2"

    ws.auto_filter.ref = (
        ws.dimensions
    )


    wb.save(
        output_filename
    )
import numpy as np
import pandas as pd
import scipy.optimize
import scipy.stats
import matplotlib.pyplot as plt

R_GAS = 8.31446


class CalendarAgingModel:

    def __init__(self, data, temperature, years, max_temp_C):
        self.data = data
        self.temperature = temperature
        self.time = years
        self.max_temp_C = max_temp_C
        self.fit1_df = None
        self.arr_df = None

    def aging_params(self):
        fit1_records = []
        clean = self.data[
            (self.data["soh_meas"] > 80) & (self.data["temp_C"] <= self.max_temp_C)
        ].sort_values(["cell_id", "days"])

        for soc, df in clean.groupby("soc"):
            df = df.groupby("cell_id").filter(
                lambda g: g["days"].is_monotonic_increasing
                and g["days"].is_unique
                and g["soh_meas"].is_monotonic_decreasing
            )

            cell_ids = df["cell_id"].unique()
            if len(cell_ids) == 0:
                continue

            T_celsius, t_days, soh_meas = [], [], []
            for cid in cell_ids:
                sub = df[df["cell_id"] == cid]
                T_celsius.append(float(sub["temp_C"].iloc[0]))
                t_days.append(sub["days"].to_numpy(dtype=float))
                soh_meas.append(sub["soh_meas"].to_numpy(dtype=float))

            def residuals_fit1(params):
                a_vals, b = params[:-1], params[-1]
                return np.concatenate([
                    (100.0 - a * (t ** b)) - soh
                    for a, t, soh in zip(a_vals, t_days, soh_meas)
                ])

            b_init = 0.5
            a_init = [max(1e-6, (100.0 - soh[-1]) / (t[-1] ** b_init)) for t, soh in zip(t_days, soh_meas)]
            n_cells = len(t_days)
            bounds = ([0.0] * n_cells + [0.2], [10.0 * max(a_init)] * n_cells + [1.2])

            sol = scipy.optimize.least_squares(residuals_fit1, a_init + [b_init], bounds=bounds)
            a_fit, b_fit = sol.x[:-1], sol.x[-1]

            for cid, temp_c, a_val in zip(cell_ids, T_celsius, a_fit):
                fit1_records.append({
                    "soc": soc,
                    "cell_id": cid,
                    "temp_C": temp_c,
                    "a": a_val,
                    "b": b_fit
                })

        self.fit1_df = pd.DataFrame(fit1_records)
        return self.fit1_df

    def arrhenius_parameters(self, aging_param_df=None):
        df_in = aging_param_df if aging_param_df is not None else self.fit1_df
        arrhenius_params = []

        for soc, grp in df_in.groupby("soc"):
            if len(grp) < 2 or grp["temp_C"].nunique() < 2:
                print(f"Skipping Arrhenius fit for SOC {soc}%: only {grp['temp_C'].nunique()} unique temperature(s).")
                continue
            inv_T = 1.0 / (grp["temp_C"] + 273.15)
            ln_a = np.log(grp["a"])

            slope, intercept, r_val, _, _ = scipy.stats.linregress(inv_T, ln_a)
            Ea_kJ = (-slope * R_GAS) / 1000.0
            A_val = np.exp(intercept)

            arrhenius_params.append({
                "soc": soc,
                "A": A_val,
                "ln_A": intercept,
                "Ea_kJ_mol": Ea_kJ,
                "R2": r_val ** 2,
                "b": grp["b"].iloc[0],
            })

        self.arr_df = pd.DataFrame(arrhenius_params)
        return self.arr_df

    def full_model(self, soc, arr_df=None):
        df_arr = arr_df if arr_df is not None else self.arr_df

        con = df_arr["soc"] == soc
        if not con.any():
            raise KeyError(f"SOC {soc} has no Arrhenius fit in arr_df.")

        row = df_arr.loc[con].iloc[0]
        T_k = self.temperature + 273.15
        a = row["A"] * np.exp(-(row["Ea_kJ_mol"] * 1000.0) / (R_GAS * T_k))
        t_grid = np.linspace(0, self.time * 365.25, 5000)
        soh_curve = 100.0 - a * (t_grid ** row["b"])

        meas_sub = self.data[
            (self.data["soc"] == soc)
            & (self.data["temp_C"] == self.temperature)
            & (self.data["soh_meas"] > 80)
        ]

        plt.figure(figsize=(7, 5))
        plt.plot(
            t_grid / 365.25,
            soh_curve,
            linewidth=2,
            color="navy",
            label=f"Arrhenius Model ({self.temperature}°C)"
        )

        if not meas_sub.empty:
            plt.scatter(
                meas_sub["days"] / 365.25,
                meas_sub["soh_meas"],
                color="crimson",
                s=30,
                zorder=5,
                label=f"Measured Cells ({self.temperature}°C)"
            )

        plt.xlabel("Time [Years]")
        plt.ylabel("SoH [%]")
        plt.title(f"Arrhenius Prognosis vs. Measured SoH (SOC {soc}% | {self.temperature}°C)")
        plt.legend()
        plt.grid(True)
        plt.show()

        return soh_curve


class CalendarAgingResistanceModel:

    def __init__(self, data, temperature, years, max_temp_C):
        self.data = data
        self.temperature = temperature
        self.time = years
        self.max_temp_C = max_temp_C
        self.fit1_df = None
        self.arr_df = None

    def aging_params(self):
        fit1_records = []
        clean = self.data[
            (self.data["soh_meas"] > 80)
            & (self.data["res_meas"] >= 95.0)
            & (self.data["temp_C"] <= self.max_temp_C)
        ].sort_values(["cell_id", "days"])

        for soc, df in clean.groupby("soc"):
            df = df.groupby("cell_id").filter(
                lambda g: g["days"].is_monotonic_increasing
                and g["days"].is_unique
                and g["res_meas"].diff().abs().max() < 10.0
            )

            cell_ids = df["cell_id"].unique()
            if len(cell_ids) == 0:
                continue

            T_celsius, t_days, res_meas = [], [], []
            for cid in cell_ids:
                sub = df[df["cell_id"] == cid]
                T_celsius.append(float(sub["temp_C"].iloc[0]))
                t_days.append(sub["days"].to_numpy(dtype=float))
                res_meas.append(sub["res_meas"].to_numpy(dtype=float))

            def residuals_fit1(params):
                a_vals, b = params[:-1], params[-1]
                return np.concatenate([
                    (100.0 + a * (t ** b)) - res
                    for a, t, res in zip(a_vals, t_days, res_meas)
                ])

            b_init = 0.5
            a_init = [max(1e-6, (res[-1] - 100.0) / (t[-1] ** b_init)) for t, res in zip(t_days, res_meas)]
            n_cells = len(t_days)
            bounds = ([0.0] * n_cells + [0.2], [10.0 * max(a_init)] * n_cells + [1.2])

            sol = scipy.optimize.least_squares(residuals_fit1, a_init + [b_init], bounds=bounds)
            a_fit, b_fit = sol.x[:-1], sol.x[-1]

            for cid, temp_c, a_val in zip(cell_ids, T_celsius, a_fit):
                fit1_records.append({
                    "soc": soc,
                    "cell_id": cid,
                    "temp_C": temp_c,
                    "a": a_val,
                    "b": b_fit
                })

        self.fit1_df = pd.DataFrame(fit1_records)
        return self.fit1_df

    def arrhenius_parameters(self, aging_param_df=None):
        df_in = aging_param_df if aging_param_df is not None else self.fit1_df
        arrhenius_params = []

        for soc, grp in df_in.groupby("soc"):
            if len(grp) < 2 or grp["temp_C"].nunique() < 2:
                print(f"Skipping Arrhenius fit for SOC {soc}%: only {grp['temp_C'].nunique()} unique temperature(s).")
                continue
            inv_T = 1.0 / (grp["temp_C"] + 273.15)
            ln_a = np.log(grp["a"])

            slope, intercept, r_val, _, _ = scipy.stats.linregress(inv_T, ln_a)
            Ea_kJ = (-slope * R_GAS) / 1000.0
            A_val = np.exp(intercept)

            arrhenius_params.append({
                "soc": soc,
                "A": A_val,
                "ln_A": intercept,
                "Ea_kJ_mol": Ea_kJ,
                "R2": r_val ** 2,
                "b": grp["b"].iloc[0],
            })

        self.arr_df = pd.DataFrame(arrhenius_params)
        return self.arr_df

    def full_model(self, soc, arr_df=None):
        df_arr = arr_df if arr_df is not None else self.arr_df

        con = df_arr["soc"] == soc
        if not con.any():
            raise KeyError(f"SOC {soc} has no Arrhenius fit in arr_df.")

        row = df_arr.loc[con].iloc[0]
        T_k = self.temperature + 273.15
        a = row["A"] * np.exp(-(row["Ea_kJ_mol"] * 1000.0) / (R_GAS * T_k))
        t_grid = np.linspace(0, self.time * 365.25, 5000)
        res_curve = 100.0 + a * (t_grid ** row["b"])

        meas_sub = self.data[
            (self.data["soc"] == soc)
            & (self.data["temp_C"] == self.temperature)
            & (self.data["soh_meas"] > 80)
            & (self.data["res_meas"] >= 95.0)
        ]

        plt.figure(figsize=(7, 5))
        plt.plot(
            t_grid / 365.25,
            res_curve,
            linewidth=2,
            color="navy",
            label=f"Arrhenius Model ({self.temperature}°C)"
        )

        if not meas_sub.empty:
            plt.scatter(
                meas_sub["days"] / 365.25,
                meas_sub["res_meas"],
                color="crimson",
                s=30,
                zorder=5,
                label=f"Measured Cells ({self.temperature}°C)"
            )

        plt.xlabel("Time [Years]")
        plt.ylabel("Resistance [%]")
        plt.title(f"Arrhenius Prognosis vs. Measured Resistance (SOC {soc}% | {self.temperature}°C)")
        plt.legend()
        plt.grid(True)
        plt.show()

        return res_curve

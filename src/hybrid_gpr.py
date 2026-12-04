import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import root_mean_squared_error

from src.physics_models import CalendarAgingModel, CalendarAgingResistanceModel, R_GAS


def gpr_fit_smooth(x, y, mode="dcir"):
    mask = x[:, 2] > 0
    x_train, y_train = x[mask], y[mask]

    if mode == "soh":
        kernel = (
            ConstantKernel(1.0, (1e-3, 1e3))
            * Matern(length_scale=[1.5, 1.0, 1.5], length_scale_bounds=(0.4, 1e2), nu=2.5)
            + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-4, 2.0))
        )
    else:
        kernel = (
            ConstantKernel(10.0, (1e-2, 1e4))
            * Matern(length_scale=[1.5, 1.0, 1.5], length_scale_bounds=(0.5, 1e2), nu=2.5)
            + WhiteKernel(noise_level=2.0, noise_level_bounds=(0.05, 50.0))
        )

    gpr = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5, random_state=42)
    )
    gpr.fit(x_train, y_train)
    return gpr


def get_residual_dataset(df, mode="dcir", max_temp_C=55.0):
    if mode == "soh":
        model = CalendarAgingModel(df, temperature=30.0, years=15.0, max_temp_C=max_temp_C)
        target_col = "soh_meas"
        sign = -1.0
    else:
        model = CalendarAgingResistanceModel(df, temperature=30.0, years=15.0, max_temp_C=max_temp_C)
        target_col = "res_meas"
        sign = 1.0

    model.aging_params()
    arr = model.arrhenius_parameters()

    valid_socs = set(arr["soc"])
    clean_df = df[
        (df["soh_meas"] > 80)
        & (df["res_meas"] >= 95.0)
        & (df["soc"].isin(valid_socs))
    ].sort_values(["cell_id", "days"])

    clean_df = clean_df.groupby("cell_id").filter(
        lambda g: g["days"].is_monotonic_increasing
        and g["days"].is_unique
        and g["res_meas"].diff().abs().max() < 10.0
    )

    x, y, phys_list, meas_list, cell_ids = [], [], [], [], []
    for _, row in clean_df.iterrows():
        p = arr[arr["soc"] == row["soc"]].iloc[0]
        a = p["A"] * np.exp(-(p["Ea_kJ_mol"] * 1000.0) / (R_GAS * (row["temp_C"] + 273.15)))
        pred = 100.0 + sign * a * (row["days"] ** p["b"])

        x.append([row["soc"], row["temp_C"], row["days"]])
        y.append(row[target_col] - pred)
        phys_list.append(pred)
        meas_list.append(row[target_col])
        cell_ids.append(row["cell_id"])

    return (
        arr,
        np.array(x, dtype=float),
        np.array(y, dtype=float),
        np.array(phys_list, dtype=float),
        np.array(meas_list, dtype=float),
        np.array(cell_ids),
    )


def evaluate_group_kfold(x, y, phys_all, meas_all, groups, mode="dcir"):
    gkf = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    oof_res = np.zeros_like(y)

    for train_idx, val_idx in gkf.split(x, y, groups):
        fold_gpr = gpr_fit_smooth(x[train_idx], y[train_idx], mode=mode)
        oof_res[val_idx] = fold_gpr.predict(x[val_idx])

    hybrid_oof = phys_all + oof_res
    metrics = {
        "physics_rmse_all": root_mean_squared_error(meas_all, phys_all),
        "hybrid_oof_rmse_all": root_mean_squared_error(meas_all, hybrid_oof),
    }

    mask_60 = x[:, 1] == 60.0
    if mask_60.any():
        metrics["physics_rmse_60C"] = root_mean_squared_error(meas_all[mask_60], phys_all[mask_60])
        metrics["hybrid_oof_rmse_60C"] = root_mean_squared_error(meas_all[mask_60], hybrid_oof[mask_60])

    return metrics


def predict_hybrid(arr_df, gpr_model, soc, temp_C, days, mode="dcir", t_max=330.0):
    days = np.asarray(days, dtype=float)
    p = arr_df[arr_df["soc"] == soc].iloc[0]
    a = p["A"] * np.exp(-(p["Ea_kJ_mol"] * 1000.0) / (R_GAS * (temp_C + 273.15)))
    sign = -1.0 if mode == "soh" else 1.0
    phys_pred = 100.0 + sign * a * (days ** p["b"])

    scaler = gpr_model.named_steps["standardscaler"]
    gpr = gpr_model.named_steps["gaussianprocessregressor"]

    days_clamped = np.minimum(days, t_max)
    X_mean = np.column_stack([np.full_like(days, soc), np.full_like(days, temp_C), days_clamped])
    residual_mean = gpr.predict(scaler.transform(X_mean))

    X_std = np.column_stack([np.full_like(days, soc), np.full_like(days, temp_C), days])
    _, residual_std = gpr.predict(scaler.transform(X_std), return_std=True)

    return phys_pred, phys_pred + residual_mean, residual_std


def generate_prognosis_table(arr_df, gpr_model, mode="dcir", target_temp_C=30.0, t_max=330.0):
    eow_days = 8.0 * 365.25
    eol_days = 15.0 * 365.25
    rows = []

    for soc in sorted(arr_df["soc"].unique()):
        phys_p, hyb_p, std = predict_hybrid(
            arr_df, gpr_model, soc, target_temp_C, np.array([eow_days, eol_days]), mode=mode, t_max=t_max
        )
        delta_15yr = (100.0 - float(hyb_p[1])) if mode == "soh" else (float(hyb_p[1]) - 100.0)
        delta_col = "15yr_Capacity_Loss_Hybrid [%]" if mode == "soh" else "15yr_DCIR_Increase_Hybrid [%]"

        rows.append({
            "SOC [%]": soc,
            "Temp [°C]": target_temp_C,
            "EoW_8yr_Phys [%]": round(float(phys_p[0]), 2),
            "EoW_8yr_Hybrid [%]": round(float(hyb_p[0]), 2),
            "EoW_±2σ [%]": round(float(2 * std[0]), 2),
            "EoL_15yr_Phys [%]": round(float(phys_p[1]), 2),
            "EoL_15yr_Hybrid [%]": round(float(hyb_p[1]), 2),
            "EoL_±2σ [%]": round(float(2 * std[1]), 2),
            delta_col: round(delta_15yr, 2),
        })

    return pd.DataFrame(rows)

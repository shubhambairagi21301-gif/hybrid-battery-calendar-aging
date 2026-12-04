import numpy as np
import pandas as pd

R_GAS = 8.31446


def generate_synthetic_calendar_data(seed=42):
    rng = np.random.default_rng(seed)
    records = []

    socs = [45.0, 70.0, 97.0]
    temps = [25.0, 30.0, 40.0, 50.0, 60.0]
    rpt_days = np.array([0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330], dtype=float)

    cell_id = 1001
    for soc in socs:
        # Calibrated NMC Arrhenius kinetics (~80-88% SoH & ~140-185% DCIR at 15 yr, 30°C)
        Ea_soh = 42.0 - 0.04 * soc
        A_soh = 6.5e5 * (1.0 + 0.006 * soc)
        b_soh = 0.55

        Ea_dcir = 45.0 - 0.03 * soc
        A_dcir = 6.5e6 * (1.0 + 0.007 * soc)
        b_dcir = 0.60

        for temp_C in temps:
            T_K = temp_C + 273.15
            a_soh = A_soh * np.exp(-(Ea_soh * 1000.0) / (R_GAS * T_K))
            a_dcir = A_dcir * np.exp(-(Ea_dcir * 1000.0) / (R_GAS * T_K))

            # Accelerated non-linear SEI/electrolyte degradation above 50°C for GPR to learn
            high_temp_bonus = max(0.0, (temp_C - 50.0) / 10.0)

            for _ in range(2):
                cell_scale = rng.normal(1.0, 0.05)
                prev_soh = 100.0

                for d in rpt_days:
                    if d == 0:
                        soh = 100.0
                        res = 100.0
                    else:
                        nonlin_soh = 3.2 * high_temp_bonus * ((d / 330.0) ** 1.3)
                        nonlin_dcir = 8.0 * high_temp_bonus * ((d / 330.0) ** 1.3)

                        raw_soh = 100.0 - cell_scale * a_soh * (d ** b_soh) - nonlin_soh + rng.normal(0, 0.08)
                        soh = min(prev_soh - 0.02, raw_soh)
                        res = 100.0 + cell_scale * a_dcir * (d ** b_dcir) + nonlin_dcir + rng.normal(0, 0.35)

                    prev_soh = soh
                    records.append({
                        "soc": soc,
                        "cell_id": cell_id,
                        "temp_C": temp_C,
                        "days": d,
                        "soh_meas": round(soh, 4),
                        "res_meas": round(res, 4),
                    })
                cell_id += 1

    return pd.DataFrame(records)
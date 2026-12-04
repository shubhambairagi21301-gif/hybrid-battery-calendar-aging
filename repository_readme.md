# Grey-Box Calendar Aging Prognostics (Arrhenius Physics + GPR)

A physics-informed machine learning (Grey-Box) pipeline for forecasting **15-year Lithium-Ion calendar aging** across both **Capacity Fade (SoH)** and **Internal Resistance Growth (DCIR)**. 

By pairing an electrochemically grounded **Arrhenius power-law backbone** with a **Gaussian Process Regressor (GPR)** residual learner, this framework accurately captures high-temperature non-linearities ($60^\circ\text{C}$) while guaranteeing physically consistent, uncertainty-quantified extrapolation out to End-of-Warranty (8 years) and End-of-Life (15 years).

---

##  Model Architecture

Purely data-driven ML models (neural networks, tree ensembles, standalone RBF GPs) frequently overfit small laboratory RPT matrices or hallucinate unphysical plateaus during multi-year extrapolation. This hybrid architecture resolves both issues in three stages:

### 1. Physics Backbone (Arrhenius + Power-Law Kinetics)
Baseline degradation is modeled across time $t$ (days) and temperature $T$ (Kelvin) for each State-of-Charge ($\text{SoC}$):

$$\text{SoH}_{\text{phys}}(t, T) = 100\% - a(T) \cdot t^{b}$$

$$R_{\text{phys}}(t, T) = 100\% + a(T) \cdot t^{b}$$

where the temperature-dependent pre-exponential factor $a(T)$ follows the Arrhenius relation:

$$a(T) = A \cdot \exp\left(-\frac{E_a}{R \cdot T}\right)$$

* **$A, E_a, b$** are extracted via non-linear least-squares curve fitting across cells followed by log-linear Arrhenius regression against $1/T$.

### 2. Residual Learning via Gaussian Process Regression
A Gaussian Process Regressor with a `Matérn (ν=2.5) + WhiteKernel` covariance structure learns the systematic discrepancy $\Delta y$ between experimental RPT measurements and the physics baseline:

$$\Delta y(\text{SoC}, T, t) = y_{\text{meas}} - y_{\text{phys}}$$

* **Leakage-Free Validation:** Evaluated using `GroupKFold` grouped strictly by `cell_id` so the model is tested on completely unseen cells.
* **Data Hygiene:** Automated filtering removes Begin-of-Life ($t=0$) normalization artifacts, post-venting sudden-death points ($\text{SoH} \le 80\%$), and single-RPT sensor glitches.

### 3. Safe Multi-Year Extrapolation Guardrails
To prevent stationary kernels from decaying back to zero and causing artificial "S-bend" plateaus beyond the lab test window ($t > t_{\max}$):
* **Clamped Posterior Mean:** Evaluates the learned residual offset at $t_{\text{clamped}} = \min(t, t_{\max})$, preserving the physical Arrhenius decay/growth slope out to 15 years.
* **Unclamped Posterior Variance:** Evaluates $\sigma(t)$ at true unclamped time $t$, ensuring $\pm 2\sigma$ ($95\%$) confidence bounds widen realistically into the future.

---

##  Repository Structure

```text
hybrid-battery-calendar-aging/
├── notebooks/
│   └── demo_15yr_prognosis.ipynb      # End-to-end walkthrough, validation & 15-yr plots
├── src/
│   ├── __init__.py
│   ├── physics_models.py              # CalendarAgingModel (SoH) & CalendarAgingResistanceModel (DCIR)
│   ├── hybrid_gpr.py                  # Residual dataset builder, GroupKFold, clamped GPR prognosis
│   └── generate_synthetic_data.py     # Self-contained synthetic RPT data generator (25°C–60°C)
├── .gitignore
├── requirements.txt
└── README.md
```

---

##  Quick Start

1. **Clone the repository and install dependencies:**
   ```bash
   git clone https://github.com/<your-username>/hybrid-battery-calendar-aging.git
   cd hybrid-battery-calendar-aging
   pip install -r requirements.txt
   ```

2. **Run the interactive prognosis demo:**
   ```bash
   jupyter notebook notebooks/demo_15yr_prognosis.ipynb
   ```
   *(Note: Proprietary laboratory test datasets are excluded from this repository. `generate_synthetic_data.py` produces a realistic synthetic NMC RPT dataset across $25^\circ\text{C}\text{–}60^\circ\text{C}$ so all models, validation metrics, and 15-year plots run out of the box.)*
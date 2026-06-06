# Stochastic Interest Rate Modelling: CIR Model
### Finance Club, IIT Roorkee — Open Projects 2026

Implementing, calibrating, and extending the **Cox-Ingersoll-Ross (CIR)** short-rate model on real historical yield curve data. The core challenge: reconstruct the full yield curve (6M–2Y) using **only the 3-Month yield** as input.

---

## Results

| Maturity | Out-of-Sample R² | MAE (bps) |
|----------|:----------------:|:---------:|
| 6M       | **0.9944**       | 4.3       |
| 9M       | **0.9675**       | 9.7       |
| 1Y       | **0.9102**       | 14.7      |
| 2Y       | 0.3896           | 28.1      |
| **Overall** | **0.8931** ✅ | —      |

> Evaluation threshold: R² ≥ 0.85 — **PASS**

---

## Model Overview

The CIR model (Cox, Ingersoll & Ross, 1985) describes the instantaneous short rate via:

$$dr_t = \kappa(\theta - r_t)\,dt + \sigma\sqrt{r_t}\,dW_t$$

**Calibrated Parameters:**

| Parameter | Value | Interpretation |
|-----------|-------|----------------|
| κ (mean-reversion speed) | 0.166019 | Half-life ≈ 4.2 years |
| θ (long-run mean) | 0.024407 (2.44%) | Equilibrium rate level |
| σ (volatility) | 0.001003 | Scaled by √r — higher impact at low rates |
| Feller condition | ✅ Satisfied | 2κθ >> σ² → rates stay positive |

---

## Project Structure

```
stochastic-interest-rate-cir/
│
├── README.md
├── requirements.txt
│
├── notebook/
│   └── CIR_Yield_Curve_Modelling.ipynb    ← Main submission notebook
│
├── data/
│   └── README.md                           ← Data placement instructions
│
├── outputs/
│   ├── yield_history.png                   ← Training period yield curves
│   ├── insample_fit.png                    ← CIR fit at 6 sample dates
│   ├── base_cir_predictions.png            ← OOS predictions vs actuals
│   ├── model_comparison.png                ← Base CIR vs CIR++
│   ├── residual_analysis.png               ← Residuals + scatter plot
│   └── monte_carlo.png                     ← Simulated short-rate paths
│
└── src/
    ├── cir_model.py                        ← CIRModel class
    └── cir_plus_plus.py                    ← CIRPlusPlus class
```

---

## How to Run

### Option 1: Google Colab (Recommended)

1. Open [`notebook/CIR_Yield_Curve_Modelling.ipynb`](notebook/CIR_Yield_Curve_Modelling.ipynb) in [Google Colab](https://colab.research.google.com)
2. Upload the three data files when prompted:
   - `train_data.csv`
   - `test_data.csv`
   - `test_data_3M.csv`
3. Run all cells (`Runtime → Run all`)

> The calibration cell (Differential Evolution) takes ~60–90 seconds on Colab free tier.

### Option 2: Local

```bash
git clone https://github.com/<your-username>/stochastic-interest-rate-cir
cd stochastic-interest-rate-cir
pip install -r requirements.txt
# Place CSV files in the data/ folder
jupyter notebook notebook/CIR_Yield_Curve_Modelling.ipynb
```

---

## Notebook Contents

| Section | Description |
|---------|-------------|
| 1. Data Engineering | Column cleaning, date parsing, missing value check, outlier detection (IQR), yield history visualisation |
| 2. CIR Theory | Full SDE derivation, closed-form B(τ)/A(τ) bond pricing, Feller condition |
| 3. Calibration | `CIRModel` class, cross-sectional SSE objective, Differential Evolution global optimiser, parameter diagnostics |
| 4. Prediction Challenge | Yield curve reconstruction from 3M rate only, per-maturity R², residual analysis |
| 5. CIR++ Extension | Level-dependent shift φ(τ,r₀) = a(τ) + b(τ)·r₀, calibrated from training residuals, head-to-head comparison |
| 6. Evaluation | Final R² table, Monte Carlo simulation (Milstein scheme) |
| 7. Critical Analysis | Model limitations, regime-shift failures, real-world implications, recommended extensions |

---

## Key Visualisations

### Historical Yield Curves (Training Period)
![Yield History](outputs/yield_history.png)

### In-Sample CIR Fit
![In-Sample Fit](outputs/insample_fit.png)

### Out-of-Sample Predictions
![OOS Predictions](outputs/base_cir_predictions.png)

### Base CIR vs CIR++
![Model Comparison](outputs/model_comparison.png)

### Monte Carlo Simulation
![Monte Carlo](outputs/monte_carlo.png)

---

## Extension: CIR++

The base CIR model is augmented with a deterministic level-dependent shift:

$$\hat{y}^{\text{CIR++}}(\tau, r_t) = \hat{y}^{\text{CIR}}(\tau, r_t) + \underbrace{a(\tau) + b(\tau) \cdot r_t}_{\phi(\tau,\, r_t)}$$

Coefficients are calibrated by regressing training-period residuals on the short rate level — capturing the regime-dependent relationship between short-rate level and curve steepness. The base CIR model outperforms CIR++ overall (0.8931 vs 0.7895), demonstrating that the structural parsimony of the base model generalises better out-of-sample.

---

## Limitations & Future Work

- **2Y weakness (R²=0.39):** A single factor cannot independently capture the long end during yield curve inversion (2022–2024). A **Two-Factor CIR (Longstaff-Schwartz 1992)** model would address this.
- **No jump dynamics:** The model is blind to sudden central bank shocks. A **Jump-Diffusion extension (Duffie-Pan-Singleton 2000)** would improve fit during the 2022–2023 hiking cycle.
- **Static θ:** The long-run mean is a single number estimated over 2016–2024. A **time-dependent CIR++ (Brigo-Mercurio)** with a fully fitted initial term structure would eliminate systematic bias.

---

## Dependencies

```
numpy >= 1.24
pandas >= 2.0
scipy >= 1.10
scikit-learn >= 1.3
matplotlib >= 3.7
```

---

## References

- Cox, J.C., Ingersoll, J.E., Ross, S.A. (1985). *A Theory of the Term Structure of Interest Rates.* Econometrica, 53(2), 385–407.
- Brigo, D., Mercurio, F. (2001). *Interest Rate Models — Theory and Practice.* Springer.
- Longstaff, F.A., Schwartz, E.S. (1992). *Interest Rate Volatility and the Term Structure.* Journal of Finance, 47(4), 1259–1282.
- Duffie, D., Pan, J., Singleton, K. (2000). *Transform Analysis and Asset Pricing for Affine Jump-Diffusions.* Econometrica, 68(6), 1343–1376.

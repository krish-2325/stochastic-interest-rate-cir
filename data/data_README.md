# Data

The dataset used in this project was provided by the Finance Club, IIT Roorkee as part of Open Projects 2026 and is not publicly redistributable.

## Required Files

Place the following three CSV files in this directory before running the notebook:

| File | Description |
|------|-------------|
| `train_data.csv` | Daily zero-coupon yields, 9 maturities, ~1,976 days (2016–2024) |
| `test_data.csv` | Daily yields for maturities 3M–2Y, 495 days (2024–2026) |
| `test_data_3M.csv` | 3M yield only for the test period (the sole prediction input) |

## Dataset Schema

All yield files share the following column structure (with leading whitespace stripped):

| Column | Maturity |
|--------|----------|
| Date | Trading date (YYYY-MM-DD) |
| ZC025YR | 3 Month (0.25Y) |
| ZC050YR | 6 Month (0.50Y) |
| ZC075YR | 9 Month (0.75Y) |
| ZC100YR | 1 Year |
| ZC200YR | 2 Years |
| ZC500YR | 5 Years *(train only)* |
| ZC1000YR | 10 Years *(train only)* |
| ZC2000YR | 20 Years *(train only)* |
| ZC3000YR | 30 Years *(train only)* |

## Data Quality Notes

- No missing values detected in either train or test sets
- No outliers detected at IQR k=3 threshold
- Dataset contains trading days only — no weekend or holiday entries
- Yields are expressed as decimals (e.g. 0.05 = 5%)

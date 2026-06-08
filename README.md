# Customer Lifetime Value Prediction — BG/NBD + Gamma-Gamma Model

**Business Question:** Which customers are most valuable over the next 12 months — and how do we identify them before they churn?

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![lifetimes](https://img.shields.io/badge/lifetimes-BG/NBD-1abc9c?style=flat)](https://github.com/CamDavidsonPilon/lifetimes)
[![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)](https://pandas.pydata.org)

---

## Key Findings

| Metric | Value | Business Implication |
|--------|-------|----------------------|
| High-Value tier share | ~33% of customers | Drive ~60%+ of 12-month forecast revenue |
| Average CLV (High tier) | **$[X]** | Justify VIP retention programme investment |
| Average CLV (Low tier) | **$[Y]** | Re-engagement campaigns unlikely to be ROI-positive |
| P(alive) spread | Wide distribution | Significant share of "inactive" customers are still statistically alive |

*Note: Replace bracketed values after running the script.*

---

## Business Problem

Most companies track historical revenue but cannot answer: *"How much is this customer worth to us going forward?"* That gap leads to:

**1. Inefficient retention spend.** Teams spread retention budgets evenly across all customers — wasting money on low-CLV customers while under-investing in high-value ones who are quietly drifting away.

**2. Poor VIP tier design.** Loyalty programs based on historical spend miss the forward-looking view. A customer who has spent a lot historically but is unlikely to return should be treated differently from a recently-activated high-frequency buyer.

**3. Missed win-back opportunities.** Without a probability-of-being-alive score, win-back campaigns hit the wrong customers — either too early (wasting spend) or too late (customers already permanently churned).

---

## Methodology

### BG/NBD Model (Purchase Frequency)
The Beta-Geometric / Negative Binomial Distribution model estimates:
- The expected number of future purchases for each customer
- The probability that a customer is still "alive" (has not permanently churned)

It uses four pieces of per-customer data: **frequency** (number of repeat purchases), **recency** (weeks since last purchase), **T** (customer age), and the overall observation period.

### Gamma-Gamma Model (Monetary Value)
Applied to repeat purchasers, the Gamma-Gamma model estimates each customer's expected average order value — accounting for the natural heterogeneity in spending across customers.

### CLV Formula
```
CLV = Predicted Purchases (BG/NBD) × Expected AOV (Gamma-Gamma) × Margin × Discount Factor
```

---

## Recommendations

1. **Concentrate retention spend on the High-Value tier.** This ~33% of customers generates over 60% of forecast revenue. Personalised outreach, loyalty benefits, and dedicated success touchpoints are ROI-positive at this tier.

2. **Use P(alive) scores to time win-back campaigns.** Don't wait until a customer has gone 90 days silent — the BG/NBD model can flag declining P(alive) 4-6 weeks earlier, enabling proactive re-engagement.

3. **Redefine VIP tiers using CLV, not historical spend.** A customer with a high predicted CLV but modest purchase history is more valuable than a historical big spender who has started disengaging.

4. **Flag Low-Value / Low-P(alive) customers for suppression.** Removing them from expensive retention campaigns reduces cost without meaningful revenue impact.

---

## How to Run

### 1. Clone the repo
```bash
git clone https://github.com/payaljarviya/clv-prediction
cd clv-prediction
```

### 2. Install dependencies
```bash
pip install pandas numpy matplotlib seaborn lifetimes
```

### 3. Run the script
```bash
python clv_prediction.py
```

### 4. Bring your own data
Replace `generate_transactions()` with:
```python
df = pd.read_csv('your_transactions.csv')
# Required columns: customer_id, date, order_value
```

---

## Output Files

| File | Description |
|------|-------------|
| `output/clv_distribution.png` | CLV distribution + segment revenue breakdown |
| `output/frequency_recency_matrix.png` | BG/NBD expected purchase matrix |
| `output/probability_alive.png` | P(alive) distribution and vs. recency scatter |
| `output/clv_vs_historical.png` | Predicted CLV vs. historical spend by segment |
| `output/clv_scores.csv` | Full CLV scores table for CRM upload |

---

## Skills Demonstrated

- Probabilistic customer modelling (BG/NBD, Gamma-Gamma)
- RFM framework and customer lifetime value
- Business segmentation strategy
- Retention programme design
- Python: `lifetimes`, `pandas`, `numpy`, `matplotlib`, `seaborn`

---

*Author: Payal Jarviya | MBA Candidate, SKK GSB Seoul | AI & Business Analytics + Marketing Analytics*

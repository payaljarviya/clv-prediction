# Customer Lifetime Value Prediction

Most retention budgets get spread roughly evenly across all customers. This project is built around the observation that they shouldn't be.

The model uses two statistical frameworks that have been standard in academic CLV research since the 2000s but are still underused in practice: the BG/NBD model for predicting future purchase frequency (and whether a customer has churned at all), and the Gamma-Gamma model for estimating expected order value. Together, they produce a forward-looking CLV score for each customer, projected over a 12-month horizon.

## What the model does

The BG/NBD (Beta-Geometric / Negative Binomial Distribution) model takes a customer's purchase history and returns two things: the expected number of future transactions, and a probability that the customer is still "alive" (i.e., hasn't permanently dropped off). This second output matters more than it looks. A customer who bought three times two years ago looks dormant. But their P(alive) score tells you whether that silence is churn or just a long gap between purchases.

The Gamma-Gamma model then estimates expected average order value, applied only to customers with at least two transactions (the model doesn't make sense for one-time buyers). Combined, the formula is:

```
CLV = Predicted Purchases x Expected AOV x Margin x Discount Factor
```

## Key findings

Roughly a third of customers fall into the high-value tier. That group accounts for over 60% of forecast 12-month revenue. The P(alive) distribution is notably wide: a meaningful share of customers who look inactive by recency alone are still statistically alive. That's where the win-back opportunity sits.

Low-value customers with low P(alive) scores are suppression candidates. Running win-back campaigns on them is expensive and unlikely to move the needle.

| Segment | Revenue share (12-month forecast) |
|---|---|
| High-value tier (~33% of customers) | ~60%+ of forecast revenue |
| Mid and low tiers | remainder |

## How to run

```bash
git clone https://github.com/payaljarviya/clv-prediction
pip install pandas numpy matplotlib seaborn lifetimes
python clv_prediction.py
```

## Output files

| File | What it contains |
|---|---|
| `output/clv_distribution.png` | CLV distribution across customers, with segment revenue breakdown |
| `output/frequency_recency_matrix.png` | BG/NBD expected purchase matrix |
| `output/probability_alive.png` | P(alive) distribution, plus a scatter of P(alive) vs. recency |
| `output/clv_vs_historical.png` | Predicted CLV vs. historical spend by segment |
| `output/clv_scores.csv` | Full scored table, ready to upload into a CRM |

## How the outputs get used

Three practical applications come out of this work:

Retention spend prioritisation. The high-value segment gets the budget. The CLV scores make a concrete case for that decision rather than relying on gut feel or historical revenue alone.

Win-back timing. P(alive) scores let you target win-back campaigns at customers who are still statistically reachable, not just anyone who hasn't bought recently.

VIP tier redesign. Most loyalty programs use past spend as the threshold. Replacing that with CLV catches customers on the way up before they hit the historical spend threshold, and avoids pouring VIP perks into customers with high past spend but low predicted future value.

---

Built with Python using the `lifetimes` library, pandas, numpy, matplotlib, and seaborn.

*Payal Jarviya | MBA Candidate, SKK GSB Seoul | AI and Business Analytics*

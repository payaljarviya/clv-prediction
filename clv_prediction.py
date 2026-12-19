"""
Customer Lifetime Value Prediction — BG/NBD + Gamma-Gamma Model
================================================================
Author: Payal Jarviya
MBA Candidate | SKK GSB Seoul | AI & Business Analytics

Business Problem:
    Not all customers are equal. This analysis uses the BG/NBD (Beta-Geometric /
    Negative Binomial Distribution) model to predict future purchase behaviour,
    and the Gamma-Gamma model to estimate average order value — combining both
    into a full CLV score for every customer. The output drives smarter retention
    spend, VIP tier definition, and win-back targeting.

Dataset: Synthetic e-commerce transactions (generated internally — no download required)
    To adapt: replace `generate_transactions()` with your own CSV load.

Instructions:
    pip install pandas numpy matplotlib seaborn lifetimes
    python clv_prediction.py
    Charts saved to output/
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from lifetimes import BetaGeoFitter, GammaGammaFitter
from lifetimes.utils import summary_data_from_transaction_data
import warnings, os
warnings.filterwarnings('ignore')

# ─── PALETTE ───────────────────────────────────────────────────────────────────
NAVY   = "#1a3a5c"
BLUE   = "#2E75B6"
TEAL   = "#1abc9c"
ORANGE = "#E67E22"
RED    = "#C0392B"
GREEN  = "#27AE60"
GRAY   = "#666666"
BG     = "#f8f9fa"

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.facecolor': BG,
    'figure.facecolor': 'white',
    'axes.titlesize': 13,
    'axes.titleweight': 'bold',
    'axes.titlepad': 12,
})

os.makedirs('output', exist_ok=True)


# ─── 1. SYNTHETIC TRANSACTION DATA ────────────────────────────────────────────
def generate_transactions(n_customers=2000, seed=42):
    """
    Generate realistic e-commerce transaction history.
    Each customer has a random purchase frequency, recency, and order value.
    """
    np.random.seed(seed)
    records = []
    customer_ids = range(1001, 1001 + n_customers)

    for cid in customer_ids:
        # Heterogeneous purchase rates — power-law distributed
        lam = np.random.gamma(shape=0.8, scale=2.0)
        n_purchases = max(1, np.random.poisson(lam))
        # Spread purchases over last 365 days
        days = sorted(np.random.choice(365, size=n_purchases, replace=False))
        base_value = np.random.lognormal(mean=3.8, sigma=0.6)  # ~$44 avg
        for d in days:
            records.append({
                'customer_id': cid,
                'date': pd.Timestamp('2023-01-01') + pd.Timedelta(days=int(d)),
                'order_value': round(base_value * np.random.lognormal(0, 0.25), 2)
            })

    df = pd.DataFrame(records)
    print(f"\n{'='*60}")
    print(f"  Transactions generated: {len(df):,} rows | {n_customers:,} customers")
    print(f"{'='*60}\n")
    return df


# ─── 2. RFM SUMMARY ────────────────────────────────────────────────────────────
def build_rfm_summary(df):
    observation_period_end = df['date'].max()
    rfm = summary_data_from_transaction_data(
        df,
        customer_id_col='customer_id',
        datetime_col='date',
        monetary_value_col='order_value',
        observation_period_end=observation_period_end,
        freq='D'
    )
    # Keep only repeat purchasers for Gamma-Gamma (monetary_value > 0)
    rfm = rfm[rfm['frequency'] > 0].copy()
    print(f"RFM summary built: {len(rfm):,} repeat customers")
    print(rfm.describe().round(2))
    return rfm, observation_period_end


# ─── 3. BG/NBD MODEL ───────────────────────────────────────────────────────────
def fit_bgnbd(rfm):
    bgf = BetaGeoFitter(penalizer_coef=0.01)
    bgf.fit(rfm['frequency'], rfm['recency'], rfm['T'])
    print(f"\nBG/NBD fitted  |  params: r={bgf.params_['r']:.3f} alpha={bgf.params_['alpha']:.3f} a={bgf.params_['a']:.3f} b={bgf.params_['b']:.3f}")
    return bgf


# ─── 4. GAMMA-GAMMA MODEL ──────────────────────────────────────────────────────
def fit_ggf(rfm):
    ggf = GammaGammaFitter(penalizer_coef=0.001)
    ggf.fit(rfm['frequency'], rfm['monetary_value'])
    print(f"Gamma-Gamma fitted  |  params: p={ggf.params_['p']:.3f} q={ggf.params_['q']:.3f} v={ggf.params_['v']:.3f}")
    return ggf


# ─── 5. CLV SCORES ─────────────────────────────────────────────────────────────
def compute_clv(rfm, bgf, ggf, months=12, discount_rate=0.01):
    rfm = rfm.copy()
    rfm['predicted_purchases'] = bgf.conditional_expected_number_of_purchases_up_to_time(
        months * 30, rfm['frequency'], rfm['recency'], rfm['T']
    )
    rfm['expected_avg_value'] = ggf.conditional_expected_average_profit(
        rfm['frequency'], rfm['monetary_value']
    )
    rfm['clv_12m'] = ggf.customer_lifetime_value(
        bgf,
        rfm['frequency'],
        rfm['recency'],
        rfm['T'],
        rfm['monetary_value'],
        time=months,
        discount_rate=discount_rate,
        freq='D'
    )

    # Segment customers
    q33 = rfm['clv_12m'].quantile(0.33)
    q66 = rfm['clv_12m'].quantile(0.66)
    rfm['segment'] = pd.cut(
        rfm['clv_12m'],
        bins=[-np.inf, q33, q66, np.inf],
        labels=['Low Value', 'Mid Value', 'High Value']
    )

    print(f"\n{'─'*50}")
    print(f"  CLV 12-month Forecast Summary")
    print(f"{'─'*50}")
    print(rfm['clv_12m'].describe().round(2))
    print(f"\n  Segment Counts:\n{rfm['segment'].value_counts().to_string()}")

    return rfm


# ─── 6. VISUALISATIONS ─────────────────────────────────────────────────────────
def plot_clv_distribution(rfm):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Customer Lifetime Value — 12-Month Forecast', fontsize=15, fontweight='bold', y=1.01)

    # Left: CLV histogram
    ax = axes[0]
    ax.hist(rfm['clv_12m'].clip(upper=rfm['clv_12m'].quantile(0.95)),
            bins=40, color=BLUE, edgecolor='white', linewidth=0.5)
    ax.axvline(rfm['clv_12m'].median(), color=RED, linewidth=2, linestyle='--',
               label=f"Median: ${rfm['clv_12m'].median():.0f}")
    ax.axvline(rfm['clv_12m'].mean(), color=ORANGE, linewidth=2, linestyle='-.',
               label=f"Mean: ${rfm['clv_12m'].mean():.0f}")
    ax.set_xlabel('Predicted 12-Month CLV ($)', fontsize=11)
    ax.set_ylabel('Number of Customers')
    ax.set_title('CLV Distribution (95th pct. capped)')
    ax.legend()

    # Right: Segment breakdown
    ax = axes[1]
    seg_stats = rfm.groupby('segment', observed=True)['clv_12m'].agg(['count', 'sum', 'mean'])
    colors = [GREEN, ORANGE, RED]
    bars = ax.bar(seg_stats.index, seg_stats['sum'] / 1000, color=colors, width=0.5, edgecolor='white')
    for bar, (idx, row) in zip(bars, seg_stats.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"n={int(row['count'])}\n${row['mean']:.0f} avg",
                ha='center', va='bottom', fontsize=9, color=NAVY, fontweight='bold')
    ax.set_xlabel('Customer Segment')
    ax.set_ylabel('Total Predicted Revenue ($k)')
    ax.set_title('Revenue by Segment')

    plt.tight_layout()
    plt.savefig('output/clv_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: output/clv_distribution.png")


def plot_frequency_recency_matrix(rfm, bgf):
    fig, ax = plt.subplots(figsize=(10, 7))
    from lifetimes.plotting import plot_frequency_recency_matrix as pfr_matrix
    plt.sca(ax)   # older/newer lifetimes builds differ on whether ax= is accepted
    pfr_matrix(bgf, cmap='YlOrRd', max_frequency=20, max_recency=365)
    ax.set_title('Expected Future Purchases — Frequency × Recency Matrix\n'
                 '(Brighter = higher predicted purchases in next 90 days)', fontsize=12)
    plt.tight_layout()
    plt.savefig('output/frequency_recency_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: output/frequency_recency_matrix.png")


def plot_probability_alive(rfm, bgf):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # P(alive) distribution
    p_alive = pd.Series(np.asarray(bgf.conditional_probability_alive(
        rfm['frequency'], rfm['recency'], rfm['T']
    )).ravel(), index=rfm.index)
    ax = axes[0]
    ax.hist(p_alive, bins=30, color=TEAL, edgecolor='white')
    ax.set_xlabel('Probability Customer is Still Active')
    ax.set_ylabel('Number of Customers')
    ax.set_title('Distribution of P(Alive)')
    ax.axvline(p_alive.median(), color=RED, linestyle='--', linewidth=2,
               label=f"Median: {p_alive.median():.2f}")
    ax.legend()

    # P(alive) vs recency scatter
    ax = axes[1]
    scatter = ax.scatter(rfm['recency'], p_alive, c=rfm['frequency'],
                         cmap='Blues', alpha=0.4, s=10)
    plt.colorbar(scatter, ax=ax, label='Purchase Frequency')
    ax.set_xlabel('Recency (days since last purchase)')
    ax.set_ylabel('P(Customer is Alive)')
    ax.set_title('P(Alive) vs Recency\n(coloured by purchase frequency)')

    plt.tight_layout()
    plt.savefig('output/probability_alive.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: output/probability_alive.png")


def plot_clv_vs_historical(rfm, df):
    hist = df.groupby('customer_id')['order_value'].sum().reset_index()
    hist.columns = ['customer_id', 'historical_revenue']
    merged = rfm.reset_index().merge(hist, on='customer_id', how='left')

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = {'Low Value': GREEN, 'Mid Value': ORANGE, 'High Value': RED}
    for seg, grp in merged.groupby('segment', observed=True):
        ax.scatter(grp['historical_revenue'], grp['clv_12m'],
                   color=colors[seg], alpha=0.4, s=12, label=seg)

    # Trend line
    x = merged['historical_revenue']
    z = np.polyfit(x, merged['clv_12m'], 1)
    p = np.poly1d(z)
    x_line = np.linspace(x.min(), x.quantile(0.95), 100)
    ax.plot(x_line, p(x_line), color=NAVY, linewidth=2, linestyle='--', label='Trend')

    ax.set_xlabel('Historical Revenue ($)', fontsize=11)
    ax.set_ylabel('Predicted 12-Month CLV ($)', fontsize=11)
    ax.set_title('Predicted CLV vs Historical Revenue by Segment')
    ax.legend()

    plt.tight_layout()
    plt.savefig('output/clv_vs_historical.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: output/clv_vs_historical.png")


# ─── 7. BUSINESS SUMMARY ───────────────────────────────────────────────────────
def print_summary(rfm):
    total_customers = len(rfm)
    total_clv = rfm['clv_12m'].sum()
    high_val = rfm[rfm['segment'] == 'High Value']
    low_val  = rfm[rfm['segment'] == 'Low Value']

    print(f"\n{'='*60}")
    print(f"  BUSINESS INSIGHTS")
    print(f"{'='*60}")
    print(f"  Total customers analysed    : {total_customers:,}")
    print(f"  Total predicted 12M revenue : ${total_clv:,.0f}")
    print(f"  Average CLV per customer    : ${total_clv/total_customers:,.0f}")
    print(f"\n  High-Value Tier ({len(high_val):,} customers = {len(high_val)/total_customers:.0%} of base)")
    print(f"    → Accounts for ${high_val['clv_12m'].sum():,.0f} ({high_val['clv_12m'].sum()/total_clv:.0%} of total CLV)")
    print(f"    → Average CLV: ${high_val['clv_12m'].mean():,.0f}")
    print(f"\n  Low-Value Tier ({len(low_val):,} customers)")
    print(f"    → Average CLV: ${low_val['clv_12m'].mean():,.0f}")
    print(f"\n  Key Strategic Implication:")
    print(f"    Retention spend should be concentrated on the top {len(high_val)/total_customers:.0%}")
    print(f"    of the base — they generate {high_val['clv_12m'].sum()/total_clv:.0%} of forecast revenue.")
    print(f"{'='*60}\n")


# ─── MAIN ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\n  CLV Prediction — BG/NBD + Gamma-Gamma Model")
    print("  Author: Payal Jarviya | SKK GSB Seoul\n")

    df  = generate_transactions()
    rfm, obs_end = build_rfm_summary(df)
    bgf = fit_bgnbd(rfm)
    ggf = fit_ggf(rfm)
    rfm = compute_clv(rfm, bgf, ggf, months=12)

    print("\n  Generating charts...")
    plot_clv_distribution(rfm)
    plot_frequency_recency_matrix(rfm, bgf)
    plot_probability_alive(rfm, bgf)
    plot_clv_vs_historical(rfm, df)

    print_summary(rfm)
    rfm.to_csv('output/clv_scores.csv')
    print("  Customer CLV scores saved: output/clv_scores.csv")
    print("  Done.\n")

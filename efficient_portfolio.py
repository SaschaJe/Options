"""
==============================================================
  MODERN PORTFOLIO THEORY — Efficient Frontier Analyser
==============================================================
  HOW TO USE:
  1. Edit the PORTFOLIO SETTINGS section below.
  2. Run:  python portfolio_theory.py
  3. A plot of the efficient frontier will open and a CSV
     with the sampled portfolios will be saved.

  Requirements:
      pip install yfinance numpy pandas matplotlib scipy
==============================================================
"""

# ── Standard library ──────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

# ── Third-party ───────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import yfinance as yf
from scipy.optimize import minimize

# ==============================================================
#  ★  PORTFOLIO SETTINGS  —  EDIT THIS SECTION  ★
# ==============================================================

TICKERS = [
    "AAPL",   # Apple
    "MSFT",   # Microsoft
    "GOOGL",  # Alphabet
    "AMZN",   # Amazon
    "NVDA",   # NVIDIA
    "JPM",    # JPMorgan Chase
    "BRK-B",  # Berkshire Hathaway B
]

# Historical period to download  (e.g. "1y", "2y", "5y", "10y")
PERIOD = "5y"

# Annual risk-free rate (decimal).  Adjust to current T-bill / Euribor etc.
RISK_FREE_RATE = 0.045   # 4.5 %

# Number of random portfolios to simulate for the frontier cloud
N_SIMULATIONS = 20_000

# Output file names
OUTPUT_CSV  = "portfolio_simulations.csv"
OUTPUT_PNG  = "efficient_frontier.png"

# ==============================================================
#  DATA DOWNLOAD
# ==============================================================

def download_data(tickers: list[str], period: str) -> pd.DataFrame:
    print(f"\n📥  Downloading price data for: {', '.join(tickers)} …")
    raw = yf.download(tickers, period=period, auto_adjust=True, progress=False)

    # yfinance returns a MultiIndex when >1 ticker
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        prices = raw[["Close"]]
        prices.columns = tickers

    prices = prices.dropna(how="all").ffill()
    missing = [t for t in tickers if t not in prices.columns or prices[t].isna().all()]
    if missing:
        raise ValueError(f"No data found for ticker(s): {missing}")

    print(f"   ✔ Downloaded {len(prices)} trading days "
          f"({prices.index[0].date()} → {prices.index[-1].date()})")
    return prices


# ==============================================================
#  RETURN / RISK STATISTICS
# ==============================================================

def compute_statistics(prices: pd.DataFrame):
    """Daily log-returns → annualised mean & covariance."""
    log_returns = np.log(prices / prices.shift(1)).dropna()
    mean_returns = log_returns.mean() * 252          # annualised
    cov_matrix   = log_returns.cov()   * 252          # annualised
    return log_returns, mean_returns, cov_matrix


# ==============================================================
#  PORTFOLIO METRICS (vectorised)
# ==============================================================

def portfolio_metrics(weights: np.ndarray,
                      mean_returns: pd.Series,
                      cov_matrix: pd.DataFrame,
                      risk_free: float = 0.0):
    ret  = float(weights @ mean_returns)
    vol  = float(np.sqrt(weights @ cov_matrix.values @ weights))
    sr   = (ret - risk_free) / vol if vol > 0 else 0.0
    return ret, vol, sr


# ==============================================================
#  MONTE-CARLO SIMULATION
# ==============================================================

def simulate_portfolios(mean_returns, cov_matrix, n, risk_free):
    n_assets = len(mean_returns)
    results  = np.zeros((n, n_assets + 3))   # weights + ret, vol, sr

    for i in range(n):
        w = np.random.dirichlet(np.ones(n_assets))   # random weights sum to 1
        ret, vol, sr = portfolio_metrics(w, mean_returns, cov_matrix, risk_free)
        results[i, :n_assets] = w
        results[i, n_assets]  = ret
        results[i, n_assets+1] = vol
        results[i, n_assets+2] = sr

    cols = list(mean_returns.index) + ["Return", "Volatility", "Sharpe"]
    return pd.DataFrame(results, columns=cols)


# ==============================================================
#  SCIPY OPTIMISATION  (exact efficient frontier)
# ==============================================================

def _neg_sharpe(w, mean_ret, cov, rf):
    _, _, sr = portfolio_metrics(w, mean_ret, cov, rf)
    return -sr

def _portfolio_vol(w, _, cov, __):
    return float(np.sqrt(w @ cov.values @ w))

def _build_constraints_bounds(n):
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    bounds = tuple((0.0, 1.0) for _ in range(n))
    return constraints, bounds

def max_sharpe_portfolio(mean_returns, cov_matrix, risk_free):
    n = len(mean_returns)
    cons, bounds = _build_constraints_bounds(n)
    w0 = np.ones(n) / n
    res = minimize(_neg_sharpe, w0,
                   args=(mean_returns, cov_matrix, risk_free),
                   method="SLSQP", bounds=bounds, constraints=cons,
                   options={"ftol": 1e-12, "maxiter": 1000})
    return res.x

def min_volatility_portfolio(mean_returns, cov_matrix, risk_free):
    n = len(mean_returns)
    cons, bounds = _build_constraints_bounds(n)
    w0 = np.ones(n) / n
    res = minimize(_portfolio_vol, w0,
                   args=(mean_returns, cov_matrix, risk_free),
                   method="SLSQP", bounds=bounds, constraints=cons,
                   options={"ftol": 1e-12, "maxiter": 1000})
    return res.x

def efficient_return_portfolio(target_return, mean_returns, cov_matrix, risk_free):
    """Minimum-variance portfolio for a given target return."""
    n = len(mean_returns)
    cons, bounds = _build_constraints_bounds(n)
    cons = cons + [{"type": "eq",
                    "fun": lambda w: w @ mean_returns.values - target_return}]
    w0 = np.ones(n) / n
    res = minimize(_portfolio_vol, w0,
                   args=(mean_returns, cov_matrix, risk_free),
                   method="SLSQP", bounds=bounds, constraints=cons,
                   options={"ftol": 1e-12, "maxiter": 1000})
    return res.x if res.success else None

def build_efficient_frontier_curve(mean_returns, cov_matrix, risk_free, n_points=200):
    """Trace the exact efficient frontier."""
    w_min = min_volatility_portfolio(mean_returns, cov_matrix, risk_free)
    ret_min, _, _ = portfolio_metrics(w_min, mean_returns, cov_matrix)
    ret_max = float(mean_returns.max())

    frontier_vols, frontier_rets = [], []
    for target in np.linspace(ret_min, ret_max, n_points):
        w = efficient_return_portfolio(target, mean_returns, cov_matrix, risk_free)
        if w is not None:
            _, vol, _ = portfolio_metrics(w, mean_returns, cov_matrix)
            frontier_vols.append(vol)
            frontier_rets.append(target)
    return np.array(frontier_vols), np.array(frontier_rets)


# ==============================================================
#  PRETTY PRINTING
# ==============================================================

def print_portfolio(label, weights, mean_returns, cov_matrix, risk_free):
    ret, vol, sr = portfolio_metrics(weights, mean_returns, cov_matrix, risk_free)
    print(f"\n{'─'*52}")
    print(f"  {label}")
    print(f"{'─'*52}")
    print(f"  Expected Annual Return : {ret*100:>7.2f} %")
    print(f"  Annual Volatility      : {vol*100:>7.2f} %")
    print(f"  Sharpe Ratio           : {sr:>7.4f}")
    print(f"\n  Weights:")
    for ticker, w in zip(mean_returns.index, weights):
        bar = "█" * int(w * 40)
        print(f"    {ticker:>8s}  {w*100:>6.2f} %  {bar}")


# ==============================================================
#  PLOT
# ==============================================================

def plot_frontier(sim_df, frontier_vols, frontier_rets,
                  w_sharpe, w_minvol,
                  mean_returns, cov_matrix, risk_free, tickers):

    fig, ax = plt.subplots(figsize=(13, 8))
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#0f1117")

    # ── Simulated cloud ────────────────────────────────────────
    sc = ax.scatter(
        sim_df["Volatility"] * 100,
        sim_df["Return"]     * 100,
        c=sim_df["Sharpe"],
        cmap="plasma",
        alpha=0.35,
        s=6,
        linewidths=0,
        zorder=2,
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Sharpe Ratio", color="white", fontsize=11)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    # ── Efficient frontier line ─────────────────────────────────
    ax.plot(frontier_vols * 100, frontier_rets * 100,
            color="#00ffcc", lw=2.5, zorder=4, label="Efficient Frontier")

    # ── Max-Sharpe star ─────────────────────────────────────────
    rs, vs, _ = portfolio_metrics(w_sharpe, mean_returns, cov_matrix, risk_free)
    ax.scatter(vs * 100, rs * 100,
               marker="*", s=400, color="#FFD700", zorder=6,
               label=f"Max Sharpe  ({_:.3f})")

    # ── Min-Vol diamond ─────────────────────────────────────────
    rm, vm, _ = portfolio_metrics(w_minvol, mean_returns, cov_matrix, risk_free)
    ax.scatter(vm * 100, rm * 100,
               marker="D", s=180, color="#00bfff", zorder=6,
               label=f"Min Volatility  ({vm*100:.2f}%)")

    # ── Individual assets ───────────────────────────────────────
    colors = cm.tab10(np.linspace(0, 1, len(tickers)))
    for i, ticker in enumerate(tickers):
        w_single = np.zeros(len(tickers))
        w_single[i] = 1.0
        r_, v_, _ = portfolio_metrics(w_single, mean_returns, cov_matrix)
        ax.scatter(v_ * 100, r_ * 100,
                   marker="o", s=120, color=colors[i], zorder=5,
                   edgecolors="white", linewidths=0.6)
        ax.annotate(ticker, (v_ * 100, r_ * 100),
                    textcoords="offset points", xytext=(6, 4),
                    color=colors[i], fontsize=9, fontweight="bold")

    # ── Labels & styling ────────────────────────────────────────
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    ax.set_xlabel("Annual Volatility (%)", fontsize=12)
    ax.set_ylabel("Expected Annual Return (%)", fontsize=12)
    ax.set_title("Efficient Frontier — Modern Portfolio Theory", fontsize=15, pad=14)

    legend = ax.legend(facecolor="#1e2130", edgecolor="#444",
                       labelcolor="white", fontsize=10)

    ax.grid(True, color="#2a2a3a", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"\n📊  Plot saved → {OUTPUT_PNG}")
    plt.show()


# ==============================================================
#  MAIN
# ==============================================================

def main():
    print("=" * 60)
    print("  Modern Portfolio Theory — Efficient Frontier Analyser")
    print("=" * 60)

    # 1. Data
    prices = download_data(TICKERS, PERIOD)
    log_returns, mean_returns, cov_matrix = compute_statistics(prices)

    print(f"\n📈  Annualised Statistics (individual assets):")
    print(f"{'Ticker':>8}  {'Ret %':>8}  {'Vol %':>8}")
    print("  " + "─" * 30)
    for t in mean_returns.index:
        r = mean_returns[t] * 100
        v = np.sqrt(cov_matrix.loc[t, t]) * 100
        print(f"  {t:>8}  {r:>7.2f}%  {v:>7.2f}%")

    # 2. Monte-Carlo simulation
    print(f"\n🎲  Simulating {N_SIMULATIONS:,} random portfolios …")
    sim_df = simulate_portfolios(mean_returns, cov_matrix, N_SIMULATIONS, RISK_FREE_RATE)
    sim_df.to_csv(OUTPUT_CSV, index=False)
    print(f"   ✔ Saved → {OUTPUT_CSV}")

    # 3. Optimised portfolios
    print("\n⚙️   Optimising portfolios …")
    w_sharpe = max_sharpe_portfolio(mean_returns, cov_matrix, RISK_FREE_RATE)
    w_minvol = min_volatility_portfolio(mean_returns, cov_matrix, RISK_FREE_RATE)

    print_portfolio("Maximum Sharpe Ratio Portfolio",
                    w_sharpe, mean_returns, cov_matrix, RISK_FREE_RATE)
    print_portfolio("Minimum Volatility Portfolio",
                    w_minvol, mean_returns, cov_matrix, RISK_FREE_RATE)

    # 4. Efficient frontier curve
    print("\n📐  Tracing efficient frontier …")
    frontier_vols, frontier_rets = build_efficient_frontier_curve(
        mean_returns, cov_matrix, RISK_FREE_RATE)

    # 5. Plot
    plot_frontier(sim_df, frontier_vols, frontier_rets,
                  w_sharpe, w_minvol,
                  mean_returns, cov_matrix, RISK_FREE_RATE, TICKERS)

    print("\n✅  Done!\n")


if __name__ == "__main__":
    main()
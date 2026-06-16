"""
Option Stress Test Tool
========================
Inputs: Spot price, Strike price, Verhältnis (ratio), Option price,
        Number of contracts, Risk-free rate, Days to expiry,
        Option type (call/put), Dividend yield.

Outputs:
  - Implied Volatility
  - Greeks: Delta, Gamma, Theta, Vega, Rho
  - Stress test: option value tomorrow at ±0/5/10/15% spot moves
"""

import math


# ─────────────────────────────────────────────
# Math helpers
# ─────────────────────────────────────────────

def norm_cdf(x: float) -> float:
    """Cumulative standard normal distribution (Abramowitz & Stegun)."""
    a1, a2, a3, a4, a5 = 0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429
    p = 0.3275911
    sign = 1 if x >= 0 else -1
    x = abs(x)
    t = 1.0 / (1.0 + p * x)
    y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * math.exp(-x * x)
    return 0.5 * (1.0 + sign * y)


def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


# ─────────────────────────────────────────────
# Black-Scholes pricing & Greeks
# ─────────────────────────────────────────────

def black_scholes(S, K, T, r, q, sigma, option_type):
    """
    Returns dict with price and Greeks.
    S     - Spot price
    K     - Strike price
    T     - Time to expiry in years
    r     - Risk-free rate (decimal)
    q     - Dividend yield (decimal)
    sigma - Volatility (decimal)
    option_type - 'call' or 'put'
    """
    if T <= 0:
        intrinsic = max(S - K, 0) if option_type == "call" else max(K - S, 0)
        delta = (1.0 if S > K else 0.0) if option_type == "call" else (-1.0 if S < K else 0.0)
        return {"price": intrinsic, "delta": delta, "gamma": 0.0,
                "theta": 0.0, "vega": 0.0, "rho": 0.0}

    sqrt_T = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T

    disc_r = math.exp(-r * T)
    disc_q = math.exp(-q * T)

    if option_type == "call":
        price = S * disc_q * norm_cdf(d1) - K * disc_r * norm_cdf(d2)
        delta = disc_q * norm_cdf(d1)
        rho   = K * T * disc_r * norm_cdf(d2) * 0.01
    else:
        price = K * disc_r * norm_cdf(-d2) - S * disc_q * norm_cdf(-d1)
        delta = -disc_q * norm_cdf(-d1)
        rho   = -K * T * disc_r * norm_cdf(-d2) * 0.01

    gamma = disc_q * norm_pdf(d1) / (S * sigma * sqrt_T)

    # Theta per calendar day
    theta_raw = (
        -(S * disc_q * norm_pdf(d1) * sigma) / (2 * sqrt_T)
    )
    if option_type == "call":
        theta_raw += -r * K * disc_r * norm_cdf(d2) + q * S * disc_q * norm_cdf(d1)
    else:
        theta_raw +=  r * K * disc_r * norm_cdf(-d2) - q * S * disc_q * norm_cdf(-d1)
    theta = theta_raw / 365.0

    vega = S * disc_q * norm_pdf(d1) * sqrt_T * 0.01  # per 1% vol move

    return {"price": price, "delta": delta, "gamma": gamma,
            "theta": theta, "vega": vega, "rho": rho}


# ─────────────────────────────────────────────
# Implied Volatility (bisection)
# ─────────────────────────────────────────────

def implied_volatility(S, K, T, r, q, market_price, option_type,
                       lo=1e-5, hi=5.0, tol=1e-7, max_iter=300):
    """Bisection solver for IV."""
    intrinsic = max(S - K, 0) if option_type == "call" else max(K - S, 0)
    if market_price < intrinsic:
        raise ValueError(
            f"Market price ({market_price:.4f}) is below intrinsic value ({intrinsic:.4f}). "
            "Cannot compute IV."
        )
    if market_price <= 0:
        raise ValueError("Option price must be positive.")

    for _ in range(max_iter):
        mid = (lo + hi) / 2.0
        price = black_scholes(S, K, T, r, q, mid, option_type)["price"]
        if abs(price - market_price) < tol:
            return mid
        if price > market_price:
            hi = mid
        else:
            lo = mid

    return (lo + hi) / 2.0


# ─────────────────────────────────────────────
# Input helpers
# ─────────────────────────────────────────────

def get_float(prompt, default=None, positive=True):
    while True:
        raw = input(prompt).strip()
        if raw == "" and default is not None:
            return default
        try:
            val = float(raw)
            if positive and val <= 0:
                print("  ✗ Must be a positive number.")
                continue
            return val
        except ValueError:
            print("  ✗ Invalid input. Please enter a number.")


def get_option_type():
    while True:
        raw = input("Option type [call/put] (default: call): ").strip().lower()
        if raw in ("", "call"):
            return "call"
        if raw == "put":
            return "put"
        print("  ✗ Please enter 'call' or 'put'.")


# ─────────────────────────────────────────────
# Display helpers
# ─────────────────────────────────────────────

SEP  = "─" * 70
SEP2 = "═" * 70

def section(title):
    print(f"\n{SEP}")
    print(f"  {title}")
    print(SEP)


def row(label, value, unit="", width=30):
    print(f"  {label:<{width}} {value}  {unit}")


def pnl_arrow(value):
    if value > 0.005:
        return f"\033[32m▲ +{value:,.2f}\033[0m"   # green
    if value < -0.005:
        return f"\033[31m▼ {value:,.2f}\033[0m"    # red
    return f"  {value:,.2f}"


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    print(f"\n{SEP2}")
    print("  OPTION STRESS TEST  —  Black-Scholes (Generalised)")
    print(SEP2)

    # ── Inputs ──────────────────────────────
    print("\n  Enter position details (press Enter to use defaults shown):\n")

    S      = get_float("  Spot price (S)                     : ")
    K      = get_float("  Strike price (K)                   : ")
    opt_px = get_float("  Option price — market quote        : ")
    ratio  = get_float("  Verhältnis / Ratio (e.g. 100)      : ", default=100)
    n_con  = get_float("  Number of contracts                : ")
    r      = get_float("  Risk-free rate in %  (e.g. 4.5)   : ", positive=False) / 100.0
    q      = get_float("  Dividend yield in %  (e.g. 0)     : ", default=0.0, positive=False) / 100.0
    dte    = get_float("  Days to expiry                     : ")
    otype  = get_option_type()

    T = dte / 365.0

    # ── Implied Volatility ───────────────────
    print("\n  Computing implied volatility …")
    try:
        iv = implied_volatility(S, K, T, r, q, opt_px, otype)
    except ValueError as e:
        print(f"\n  ERROR: {e}")
        return
    except Exception as e:
        print(f"\n  ERROR: Could not solve for IV. {e}")
        return

    # ── Greeks at current spot ───────────────
    g = black_scholes(S, K, T, r, q, iv, otype)
    intrinsic = max(S - K, 0) if otype == "call" else max(K - S, 0)
    time_val  = opt_px - intrinsic
    pos_value = opt_px * ratio * n_con

    # ── Print IV & position summary ──────────
    section("IMPLIED VOLATILITY  &  POSITION SUMMARY")
    row("Implied Volatility (IV)",    f"{iv * 100:.4f}%", "(annualised)")
    row("Option price (market)",      f"{opt_px:.4f}")
    row("BS theoretical price",       f"{g['price']:.4f}")
    row("Intrinsic value",            f"{intrinsic:.4f}")
    row("Time value",                 f"{time_val:.4f}")
    row("Ratio (Verhältnis)",         f"{ratio:.0f}", "units per contract")
    row("Number of contracts",        f"{n_con:.0f}")
    row("Total position value",       f"{pos_value:,.2f}", "(market price × ratio × contracts)")

    # ── Greeks ───────────────────────────────
    section("GREEKS")
    row("Delta  (Δ)",   f"{g['delta']:+.6f}", "option price change per 1 pt spot move")
    row("Gamma  (Γ)",   f"{g['gamma']:+.6f}", "delta change per 1 pt spot move")
    row("Theta  (Θ)",   f"{g['theta']:+.6f}", "option price change per calendar day")
    row("Vega   (ν)",   f"{g['vega']:+.6f}",  "option price change per 1% vol move")
    row("Rho    (ρ)",   f"{g['rho']:+.6f}",   "option price change per 1% rate change")
    print()
    pos_delta = g["delta"] * ratio * n_con
    row("Position Delta",  f"{pos_delta:+,.2f}", "(Δ × ratio × contracts)")

    # ── Stress test ──────────────────────────
    section("STRESS TEST  —  OPTION VALUE TOMORROW")
    print(f"  Scenario: T − 1 day  |  IV held constant at {iv*100:.2f}%")
    print(f"  Spot moves are applied to the current spot of {S:.2f}\n")

    T1 = max(T - 1.0 / 365.0, 0.0)

    col = [14, 10, 12, 12, 16, 10, 10]
    hdr = (
        f"  {'Scenario':<{col[0]}}"
        f"{'New Spot':>{col[1]}}"
        f"{'Opt Price':>{col[2]}}"
        f"{'P&L/unit':>{col[3]}}"
        f"{'Position P&L':>{col[4]}}"
        f"{'New Delta':>{col[5]}}"
        f"{'New Theta':>{col[6]}}"
    )
    print(hdr)
    print("  " + "─" * (sum(col) + 2))

    moves_pct = [-15, -10, -5, 0, 5, 10, 15]
    for pct in moves_pct:
        S2     = S * (1 + pct / 100.0)
        g2     = black_scholes(S2, K, T1, r, q, iv, otype)
        pnl_u  = g2["price"] - opt_px
        pnl_p  = pnl_u * ratio * n_con

        if pct > 0:
            scen_label = f"▲ +{pct}%"
        elif pct < 0:
            scen_label = f"▼ {pct}%"
        else:
            scen_label = "  unchanged"

        # Colour the P&L column
        pnl_str = pnl_arrow(pnl_p)

        print(
            f"  {scen_label:<{col[0]}}"
            f"{S2:>{col[1]}.2f}"
            f"{g2['price']:>{col[2]}.4f}"
            f"{pnl_u:>{col[3]+1}.4f}"
            f"  {pnl_str}"
            f"{g2['delta']:>{col[5]+4}.4f}"
            f"{g2['theta']:>{col[6]+4}.4f}"
        )

    print(f"\n{SEP2}\n")


if __name__ == "__main__":
    main()
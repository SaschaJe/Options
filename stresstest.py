import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import brentq
from datetime import datetime


# ==========================
# BLACK-SCHOLES
# ==========================

def black_scholes_price(S, K, T, r, sigma, option_type="call", multiplier=1):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type.lower() == "call":
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

    return price * multiplier


# ==========================
# IMPLIED VOLATILITY
# ==========================

def implied_volatility(market_price, S, K, T, r, option_type="call", multiplier=1):

    # 1. Marktpreis zurück auf "pro Aktie"
    market_price_per_share = market_price / multiplier

    def objective(sigma):
        return black_scholes_price(
            S, K, T, r, sigma, option_type
        ) - market_price_per_share

    f_low = objective(0.0001)
    f_high = objective(5.0)

    if f_low * f_high > 0:
        raise ValueError(
            f"No IV solution: f(low)={f_low:.4f}, f(high)={f_high:.4f}. "
            "Check inputs or market price."
        )

    return brentq(objective, 0.0001, 5.0)


# ==========================
# GREEKS
# ==========================

def greeks(S, K, T, r, sigma, option_type="call"):

    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (
        sigma * np.sqrt(T)
    )

    d2 = d1 - sigma * np.sqrt(T)

    delta = (
        norm.cdf(d1)
        if option_type == "call"
        else norm.cdf(d1) - 1
    )

    gamma = norm.pdf(d1) / (
        S * sigma * np.sqrt(T)
    )

    vega = (
        S
        * norm.pdf(d1)
        * np.sqrt(T)
        / 100
    )

    if option_type == "call":
        theta = (
            -S * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
            - r * K * np.exp(-r * T) * norm.cdf(d2)
        ) / 365

    else:
        theta = (
            -S * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
            + r * K * np.exp(-r * T) * norm.cdf(-d2)
        ) / 365

    return {
        "Delta": delta,
        "Gamma": gamma,
        "Theta (pro Tag)": theta,
        "Vega": vega
    }


# ==========================
# USER INPUT
# ==========================

spot_price = 185
strike_price = 165

contract_size = 0.1  # Standard bei Aktienoptionen
num_contracts = 10

market_option_price = 6.25

risk_free_rate = 0.04
option_type = "call"

expiry_date = "2026-07-17"

# ==========================
# ZEIT BIS VERFALL
# ==========================

today = datetime.today()

expiry = datetime.strptime(
    expiry_date,
    "%Y-%m-%d"
)

T = (expiry - today).days / 365.0

intrinsic = max(spot_price - strike_price, 0)

print("Spot:", spot_price)
print("Strike:", strike_price)
print("Intrinsic value:", intrinsic)
print("Market price:", market_option_price)
print("Time to expiry:", T)

# ==========================
# IV BERECHNEN
# ==========================

iv = implied_volatility(
    market_option_price,
    spot_price,
    strike_price,
    T,
    risk_free_rate,
    option_type,
    multiplier=contract_size
)

print(f"\nImplied Volatility: {iv:.2%}")

# ==========================
# GREEKS
# ==========================

g = greeks(
    spot_price,
    strike_price,
    T,
    risk_free_rate,
    iv,
    option_type
)

print("\nGreeks")
print("-" * 30)

for key, value in g.items():
    print(f"{key:<20}: {value:.6f}")

# ==========================
# STRESSTEST
# ==========================

moves = np.array(
    [-15, -10, -5, 0, 5, 10, 15]
)

prices = []

for move in moves:

    new_spot = spot_price * (1 + move / 100)

    option_price = black_scholes_price(
        new_spot,
        strike_price,
        T,
        risk_free_rate,
        iv,
        option_type,
        multiplier=contract_size
)

    prices.append(option_price)

# ==========================
# PLOT
# ==========================

plt.figure(figsize=(10, 6))

plt.plot(
    moves,
    prices,
    marker="o"
)

plt.axvline(
    0,
    linestyle="--"
)

plt.xlabel("Aktienkurs Änderung (%)")
plt.ylabel("Theoretischer Optionspreis")
plt.title(
    "Optionspreis bei konstant gehaltener IV"
)

plt.grid(True)

for x, y in zip(moves, prices):
    plt.annotate(
        f"{y:.2f}",
        (x, y)
    )

plt.show()
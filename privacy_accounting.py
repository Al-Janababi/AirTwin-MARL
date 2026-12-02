"""Renyi-DP accounting for the (non-subsampled) Gaussian mechanism over R federated rounds.
z = noise multiplier = sigma / clip_norm.  eps(alpha) = R*alpha/(2 z^2); converted to (eps, delta)-DP by
eps = min_alpha [ R*alpha/(2 z^2) + ln(1/delta)/(alpha-1) ]  (Mironov 2017)."""
import numpy as np
def epsilon(z, rounds, delta=1e-5):
    a = np.linspace(1.01, 2000, 400000)
    return float((rounds * a / (2 * z**2) + np.log(1 / delta) / (a - 1)).min())
if __name__ == "__main__":
    R = 20  # 200 episodes / FedAvg every 10 episodes
    print("rounds =", R, " delta = 1e-5")
    for z in (0.05, 0.5, 1.0, 2.0, 4.0, 8.0):
        print(f"noise multiplier z={z:<4} -> epsilon = {epsilon(z, R):,.1f}")

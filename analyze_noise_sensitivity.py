
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# 1. Define project and result directories
ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results" / "noise_sensitivity"
OUTPUT_DIR = RESULTS_DIR / "analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_DESCRIPTION = (
    "Adds independent Gaussian noise to each source-point coordinate; "
    "noise_std is the standard deviation in normalized object units. "
    "Other experiment settings are held fixed."
)


# 2. Define experimental noise levels
experiments = {
    "noise_000": 0.000,
    "noise_0005": 0.005,
    "noise_0010": 0.010,
    "noise_0020": 0.020,
    "noise_0050": 0.050,
}


# 3. Load and combine experimental results
all_results = []

for folder, noise_level in experiments.items():

    csv_path = RESULTS_DIR / folder / "summary.csv"

    df = pd.read_csv(csv_path)

    df["noise_std"] = noise_level

    all_results.append(df)

combined = pd.concat(all_results, ignore_index=True)

combined.to_csv(
    OUTPUT_DIR / "noise_summary.csv",
    index=False
)


# 4. Define metrics to visualize
metrics = {
    "direct_inlier_rmse": "Direct-inlier RMSE (normalized object units)",
    "rotation_error_deg": "Rotation Error (degrees)",
    "translation_error": "Translation Error",
    "runtime_s": "Runtime (seconds)",
    "effective_samples": "Effective Sample Size",
}


# 5. Generate plots with error bars
for metric, ylabel in metrics.items():

    plt.figure(figsize=(9, 6))

    for method, group in combined.groupby("method"):

        group = group.sort_values("noise_std")

        mean_col = f"{metric}_mean"
        std_col = f"{metric}_std"

        if group[mean_col].isna().all():
            continue

        plt.errorbar(
            group["noise_std"],
            group[mean_col],
            yerr=group[std_col],
            marker="o",
            linewidth=2,
            capsize=4,
            label=method
        )

    plt.xlabel("Gaussian Noise Standard Deviation")
    plt.ylabel(ylabel)
    plt.title(f"Gaussian noise sensitivity - {ylabel}\nTest: {TEST_DESCRIPTION}")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{metric}.png",
        dpi=300
    )

    plt.close()


# 6. Plot registration success rate
plt.figure(figsize=(9, 6))

for method, group in combined.groupby("method"):

    group = group.sort_values("noise_std")

    plt.plot(
        group["noise_std"],
        group["success_rate"] * 100,
        marker="o",
        linewidth=2,
        label=method
    )

plt.xlabel("Gaussian Noise Standard Deviation")
plt.ylabel("Success Rate (%)")
plt.title(f"Gaussian noise sensitivity - Success rate\nTest: {TEST_DESCRIPTION}")
plt.ylim(0, 105)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "success_rate.png",
    dpi=300
)

plt.close()


# 7. Display consolidated RMSE results
rmse_table = combined.pivot(
    index="noise_std",
    columns="method",
    values="direct_inlier_rmse_mean"
)

print("\nGaussian noise sensitivity test:")
print(TEST_DESCRIPTION)
print("Mean direct-inlier RMSE (normalized object units), by noise level and method:")
print(rmse_table.to_string())

rmse_table.to_csv(OUTPUT_DIR / "rmse_comparison.csv")

print(f"\nAnalysis saved to: {OUTPUT_DIR}")

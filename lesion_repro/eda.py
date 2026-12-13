from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats

from .evaluation import plt, write_json


def describe_isic(data, output):
    columns = ["target", "iddx_1", "age_approx", "sex", "anatom_site_general"]
    frame = pd.read_csv(data / "train-metadata.csv", usecols=columns)
    age = frame["age_approx"].dropna()
    target = frame["target"]
    ages = [frame.loc[target == label, "age_approx"].dropna() for label in (0, 1)]
    site_counts = pd.crosstab(frame["anatom_site_general"], target)
    site_rates = (site_counts[1] / site_counts.sum(axis=1)).sort_values()
    normality = stats.normaltest(age)
    age_test = stats.mannwhitneyu(*ages, alternative="two-sided")
    site_test = stats.chi2_contingency(site_counts)
    result = {
        "rows": len(frame),
        "diagnostic_labels": dict(Counter(frame["iddx_1"].fillna("missing"))),
        "competition_target_counts": target.value_counts().sort_index().to_dict(),
        "age": {
            "n": len(age),
            "mean": float(age.mean()),
            "sample_std": float(age.std()),
            "skewness": float(age.skew()),
            "excess_kurtosis": float(age.kurt()),
            "dagostino_pearson_p_value": float(normality.pvalue),
            "benign_median": float(ages[0].median()),
            "malignant_median": float(ages[1].median()),
            "mann_whitney_two_sided_p_value": float(age_test.pvalue),
        },
        "sex_counts": frame["sex"].value_counts().to_dict(),
        "target_skewness": float(target.skew()),
        "target_excess_kurtosis": float(target.kurt()),
        "site_chi_square": {
            "statistic": float(site_test.statistic),
            "df": int(site_test.dof),
            "p_value": float(site_test.pvalue),
            "min_expected_cell_count": float(np.min(site_test.expected_freq)),
        },
    }
    write_json(output / "statistics.json", result)
    site_counts.assign(malignant_rate=site_rates).to_csv(output / "site_rates.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    axes[0].bar(["Benign", "Malignant"], [int((target == i).sum()) for i in range(2)])
    axes[0].set(yscale="log", ylabel="Image count", title="Competition target distribution")
    rng = np.random.default_rng(42)
    benign = rng.choice(ages[0], size=min(len(ages[0]), 10000), replace=False)
    axes[1].violinplot([benign, ages[1]], showmedians=True)
    axes[1].set(
        xticks=[1, 2],
        xticklabels=["Benign", "Malignant"],
        ylabel="Approximate age",
        title="Age by target",
    )
    axes[2].barh(site_rates.index, site_rates.values * 100)
    axes[2].set(xlabel="Malignant rate (%)", title="Rate by anatomical site")
    fig.tight_layout()
    fig.savefig(output / "eda.png", dpi=150)
    plt.close(fig)
    return result

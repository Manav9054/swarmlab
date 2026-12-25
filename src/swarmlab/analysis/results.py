"""Load and summarise the saved result tables, so the app can show them without re-running anything."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ALPHA = 0.05  # a difference counts as clear when the Holm-corrected p-value is below this


def _verdict(row) -> str:
    """Say which algorithm is better in one pair, or that the pair cannot be told apart."""
    if row["p (Holm)"] >= ALPHA:
        return "no clear difference"
    better = row["A"] if row["median A"] < row["median B"] else row["B"]  # lower score is better
    return f"{better} better"


def load_statistics(path: str | Path) -> pd.DataFrame:
    """The pairwise comparison table written by experiments/statistics_study.py, plus a verdict column."""
    df = pd.read_csv(path)
    df["verdict"] = df.apply(_verdict, axis=1)
    return df


def medians_by_algorithm(df: pd.DataFrame) -> pd.DataFrame:
    """One row per function and algorithm with its median final score (lower is better)."""
    left = df[["function", "A", "median A"]].set_axis(["function", "algorithm", "median"], axis=1)
    right = df[["function", "B", "median B"]].set_axis(["function", "algorithm", "median"], axis=1)
    both = pd.concat([left, right]).drop_duplicates(["function", "algorithm"])
    return both.reset_index(drop=True)


def best_per_function(df: pd.DataFrame) -> pd.DataFrame:
    """For each function: the algorithm with the lowest median, and whether that lead is clear."""
    meds = medians_by_algorithm(df)
    rows = []
    for function, group in meds.groupby("function", sort=False):
        best = group.loc[group["median"].idxmin(), "algorithm"]
        pairs = df[df["function"] == function]
        tied = []
        for other in group["algorithm"]:
            if other == best:
                continue
            pair = pairs[pairs["A"].isin([best, other]) & pairs["B"].isin([best, other])]
            if (pair["p (Holm)"] >= ALPHA).any():
                tied.append(other)
        note = "clearly best" if not tied else "cannot be told apart from " + " and ".join(tied)
        rows.append({"function": function, "best by median": best, "how sure": note})
    return pd.DataFrame(rows)


def load_leukemia(path: str | Path) -> pd.DataFrame:
    """The per-run table written by experiments/leukemia_study.py."""
    return pd.read_csv(path)


def summarise_leukemia(df: pd.DataFrame) -> pd.DataFrame:
    """Average over the repeats for each method, with the spread of the held-back accuracy."""
    out = df.groupby("method", sort=False).agg(
        runs=("seed", "count"),
        genes=("genes picked", "mean"),
        area=("area under curve", "mean"),
        cv=("CV accuracy", "mean"),
        held_back=("held-back accuracy", "mean"),
        spread=("held-back accuracy", "std"),
    )
    out.columns = ["runs", "genes picked", "area under curve", "CV accuracy", "held-back accuracy",
                   "held-back spread"]
    return out.reset_index()
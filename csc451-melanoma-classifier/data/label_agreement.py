"""Report how often two reviewers agree on the same 100 records (data/label-review-100.csv copies).

Each reviewer fills in their own copy without looking at the other's:
  include        yes / no   (is this a usable dermoscopic image of one lesion?)
  project_class  one of the five project class names, mapped from the archive diagnosis
"""

import argparse

import pandas as pd
from sklearn.metrics import cohen_kappa_score


def agreement(first: pd.DataFrame, second: pd.DataFrame, manifest: pd.DataFrame | None = None) -> dict:
    both = first.merge(second, on="isic_id", suffixes=("_a", "_b"), validate="one_to_one")
    if len(both) != len(first) or both[["include_a", "include_b"]].isna().any().any():
        raise ValueError("Both sheets need the same records with every include cell filled in.")
    include_a = both.include_a.str.strip().str.lower()
    include_b = both.include_b.str.strip().str.lower()
    kept = both[(include_a == "yes") & (include_b == "yes")]
    report = {
        "records": len(both),
        "include_agreement": float((include_a == include_b).mean()),
        "include_kappa": float(cohen_kappa_score(include_a, include_b)),
        "both_included": len(kept),
        "class_agreement": float((kept.project_class_a == kept.project_class_b).mean()),
        "class_kappa": float(cohen_kappa_score(kept.project_class_a, kept.project_class_b)),
        "disagreements": both.loc[(include_a != include_b) | (both.project_class_a != both.project_class_b),
                                  "isic_id"].tolist(),
    }
    if manifest is not None:
        proposed = kept.merge(manifest[["isic_id", "proposed_class"]], on="isic_id")
        report["reviewer_a_matches_dataset_label"] = float((proposed.project_class_a == proposed.proposed_class).mean())
        report["reviewer_b_matches_dataset_label"] = float((proposed.project_class_b == proposed.proposed_class).mean())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("first", help="Reviewer A's filled copy (label-review-*.xlsx or a CSV)")
    parser.add_argument("second", help="Reviewer B's filled copy")
    parser.add_argument("--manifest", help="Dataset manifest.csv, to compare with the dataset labels")
    args = parser.parse_args()
    manifest = pd.read_csv(args.manifest) if args.manifest else None
    def read(path):  # the reviewers fill the .xlsx copies; a CSV export works too
        return pd.read_excel(path, sheet_name="Review") if path.endswith(".xlsx") else pd.read_csv(path)
    for name, value in agreement(read(args.first), read(args.second), manifest).items():
        print(f"{name}: {value:.1%}" if isinstance(value, float) else f"{name}: {value}")


if __name__ == "__main__":
    main()

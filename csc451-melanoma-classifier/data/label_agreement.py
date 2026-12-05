"""Check the labels of the 100-record review sample (data/label-review-100.csv).

--live-audit re-downloads each record from the live ISIC API and re-derives its class from the
current diagnosis, to confirm the snapshot labels are still the archive's histopathology labels.
With two filled review copies, it reports how often two reviewers agree.

Each reviewer fills in their own copy without looking at the other's:
  include        yes / no   (is this a usable dermoscopic image of one lesion?)
  project_class  one of the five project class names, mapped from the archive diagnosis
"""

import argparse

import pandas as pd
import requests
from sklearn.metrics import cohen_kappa_score

from build_dataset import TERM_TO_CLASS

API = "https://api.isic-archive.com/api/v2/images/{}/"


def live_audit(sheet: pd.DataFrame, get=lambda url: requests.get(url, timeout=60).json()) -> dict:
    """Compare each record's snapshot class with the class its live archive record maps to."""
    rows = []
    for record in sheet.itertuples(index=False):
        live = get(API.format(record.isic_id)).get("metadata", {})
        clinical = live.get("clinical", {})
        rows.append({"isic_id": record.isic_id, "snapshot_class": TERM_TO_CLASS.get(record.diagnosis_3),
                     "live_class": TERM_TO_CLASS.get(clinical.get("diagnosis_3")),
                     "histopathology": clinical.get("diagnosis_confirm_type") == "histopathology",
                     "dermoscopic": live.get("acquisition", {}).get("image_type") == "dermoscopic"})
    rows = pd.DataFrame(rows)
    return {"records": len(rows), "class_agreement": float((rows.snapshot_class == rows.live_class).mean()),
            "still_histopathology": float(rows.histopathology.mean()), "still_dermoscopic": float(rows.dermoscopic.mean()),
            "changed": rows.loc[rows.snapshot_class != rows.live_class, "isic_id"].tolist()}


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
    parser.add_argument("first", help="label-review-100.csv for --live-audit, else reviewer A's filled copy")
    parser.add_argument("second", nargs="?", help="Reviewer B's filled copy")
    parser.add_argument("--manifest", help="Dataset manifest.csv, to compare with the dataset labels")
    parser.add_argument("--live-audit", action="store_true", help="Re-check the sample against the live archive")
    args = parser.parse_args()
    if args.live_audit:
        for name, value in live_audit(pd.read_csv(args.first)).items():
            print(f"{name}: {value:.1%}" if isinstance(value, float) else f"{name}: {value}")
        return
    if not args.second:
        parser.error("Give two filled review copies, or --live-audit.")
    manifest = pd.read_csv(args.manifest) if args.manifest else None
    def read(path):  # the reviewers fill the .xlsx copies; a CSV export works too
        return pd.read_excel(path, sheet_name="Review") if path.endswith(".xlsx") else pd.read_csv(path)
    for name, value in agreement(read(args.first), read(args.second), manifest).items():
        print(f"{name}: {value:.1%}" if isinstance(value, float) else f"{name}: {value}")


if __name__ == "__main__":
    main()

"""Collect a fresh test set after training: ISIC images published after the training snapshot.

Pages through the live ISIC API with the same filters and class mapping as build_dataset.py,
keeps only images that are missing from the March 9, 2026 snapshot (so the model never saw
them and they were not available when the data was built), skips any lesion or patient that
is already in the training collection, then resizes them exactly like the training images.
Few images are published each month, so each class is topped up to --per-class with archive
images that were never part of the 4,000-image collection (new patients and lesions).

  OUTPUT/images/ISIC_*.jpg   OUTPUT/fresh.csv (split = test)   OUTPUT/fresh-manifest.csv
Evaluate with:  python src/evaluate.py --fresh --manifest OUTPUT/fresh.csv ...
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from build_dataset import CLASS_TERMS, SEED, SNAPSHOT, TERM_TO_CLASS, fetch

API = "https://api.isic-archive.com/api/v2/images/search/"


def find(key, tree):
    """Return the first value stored under key anywhere in a nested metadata dict."""
    if isinstance(tree, dict):
        if tree.get(key):
            return tree[key]
        for value in tree.values():
            if (found := find(key, value)) is not None:
                return found
    return None


def new_records(known_ids, used_patients, used_lesions, per_class, max_pages):
    session = requests.Session()
    rows, pages = [], 0
    for label, terms in CLASS_TERMS.items():
        found = []
        for term in sorted(terms):
            url = API
            params = {"query": "image_type:dermoscopic AND diagnosis_confirm_type:histopathology"
                               f' AND diagnosis_3:"{term}"', "limit": 100}
            while url and len(found) < per_class and pages < max_pages:
                page = session.get(url, params=params, timeout=90)
                page.raise_for_status()
                page, params, pages = page.json(), None, pages + 1
                for record in page["results"]:
                    meta = record.get("metadata", {})
                    patient, lesion = find("patient_id", meta), find("lesion_id", meta)
                    if (record["isic_id"] in known_ids or "Keratoacanthoma" in (find("diagnosis_4", meta) or "")
                            or patient in used_patients or lesion in used_lesions
                            or not record.get("copyright_license") or len(found) >= per_class):
                        continue
                    found.append({"isic_id": record["isic_id"], "proposed_class": label, "patient_id": patient,
                                  "lesion_id": lesion, "diagnosis_3": term,
                                  "copyright_license": record["copyright_license"],
                                  "attribution": record.get("attribution")})
                url = page["next"]
        rows += found
    return pd.DataFrame(rows, columns=["isic_id", "proposed_class", "patient_id", "lesion_id", "diagnosis_3",
                                       "copyright_license", "attribution"]), pages


def unused_archive(meta, used_ids, used_patients, used_lesions, have, per_class):
    """Archive images with the training filters that were never collected: new patients and lesions."""
    meta = meta[(meta.image_type == "dermoscopic") & (meta.diagnosis_confirm_type == "histopathology")
                & meta.lesion_id.notna() & meta.copyright_license.notna()
                & ~meta.diagnosis_4.fillna("").str.contains("Keratoacanthoma")
                & ~meta.isic_id.isin(used_ids) & ~meta.patient_id.isin(used_patients)
                & ~meta.lesion_id.isin(used_lesions)]
    meta = meta.assign(proposed_class=meta.diagnosis_3.map(TERM_TO_CLASS)).dropna(subset=["proposed_class"])
    meta = meta.drop_duplicates("lesion_id")
    meta = meta[meta.patient_id.isna() | ~meta.patient_id.duplicated()]  # one lesion per new patient
    picks = []
    for label in CLASS_TERMS:
        pool = meta[meta.proposed_class == label]
        picks.append(pool.sample(min(len(pool), max(0, per_class - have.get(label, 0))), random_state=SEED))
    return pd.concat(picks)[["isic_id", "proposed_class", "patient_id", "lesion_id", "diagnosis_3",
                             "copyright_license", "attribution"]]


def collect(output: Path, training_manifest: Path, per_class: int, max_pages: int, snapshot: str = SNAPSHOT):
    if output.exists():
        raise FileExistsError(f"{output} already exists; choose a new folder.")
    images = output / "images"
    images.mkdir(parents=True)
    meta = pd.read_parquet(snapshot)
    used = pd.read_csv(training_manifest)
    patients, lesions = set(used.patient_id.dropna()), set(used.lesion_id.dropna())
    rows, pages = new_records(set(meta.isic_id), patients, lesions, per_class, max_pages)
    rows = rows[rows.lesion_id.isna() | ~rows.lesion_id.duplicated()]  # one image per lesion
    rows = rows.assign(source="published after the snapshot")
    extra = unused_archive(meta, set(used.isic_id), patients, lesions, rows.proposed_class.value_counts(), per_class)
    rows = pd.concat([rows, extra.assign(source="archive, never collected")], ignore_index=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        ok = {isic_id: info is not None for isic_id, info, _ in pool.map(lambda i: fetch(i, images), rows.isic_id)}
    rows = rows[rows.isic_id.map(ok)].copy()
    rows["relative_path"] = "images/" + rows.isic_id + ".jpg"
    rows["group_id"] = rows.patient_id.fillna(rows.lesion_id).fillna(rows.isic_id)
    rows["split"] = "test"
    rows[["relative_path", "proposed_class", "group_id", "split"]].to_csv(output / "fresh.csv", index=False)
    rows.to_csv(output / "fresh-manifest.csv", index=False)
    return {"api_pages_read": pages, "images": len(rows),
            "by_source": rows.groupby(["source", "proposed_class"]).size().unstack(0).fillna(0).astype(int).to_dict(),
            "licenses": rows.copyright_license.value_counts().to_dict()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="New private folder")
    parser.add_argument("--training-manifest", type=Path, required=True, help="manifest.csv from build_dataset.py")
    parser.add_argument("--per-class", type=int, default=10)
    parser.add_argument("--max-pages", type=int, default=600, help="Stop after this many API pages")
    args = parser.parse_args()
    print(json.dumps(collect(args.output, args.training_manifest, args.per_class, args.max_pages), indent=2))


if __name__ == "__main__":
    main()

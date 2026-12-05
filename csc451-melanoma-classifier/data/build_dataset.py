"""Build the cleaned, patient-split training set from the public ISIC metadata snapshot.

Run once in Colab (about 10 minutes): it filters the snapshot, picks one image per lesion,
downloads each full-size JPEG from the ISIC bucket, drops unreadable and duplicate images,
resizes each image once so its short side is 256 px, splits by patient, and writes:

  OUTPUT/images/ISIC_*.jpg        resized images (never committed: keep them in private storage)
  OUTPUT/reviewed.csv             relative_path, proposed_class, group_id, split  (trainer input)
  OUTPUT/manifest.csv             per-image source metadata, license and attribution
  OUTPUT/cleaning-report.json     counts removed at every step, class and split counts
  OUTPUT/label-review-100.csv     blank sheet for the two-person label agreement check
"""

import argparse
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold

SNAPSHOT = "https://isic-archive.s3.us-east-1.amazonaws.com/snapshots/ISIC_metadata.parquet"
IMAGE_URL = "https://isic-archive.s3.us-east-1.amazonaws.com/images/{}.jpg"
SEED = 451
PER_CLASS = 800
MAX_LESIONS_PER_PATIENT = 10   # stops a few heavily imaged patients from dominating a class
SHORT_SIDE = 256               # the trainer's Resize(256) + CenterCrop(224) then only crops
# 16x16 dHash distance (of 256 bits) treated as the same picture. On this collection the
# closest distinct lesions sit at 9+ bits (similar vignettes and framing), re-uploads at 0.
NEAR_DUPLICATE_BITS = 8
# Project class <- exact archive diagnosis_3 terms (see data/README.md).
CLASS_TERMS = {
    "Melanoma": {"Melanoma Invasive", "Melanoma, NOS"},
    "Basal cell carcinoma": {"Basal cell carcinoma"},
    "Squamous cell carcinoma": {"Squamous cell carcinoma, Invasive", "Squamous cell carcinoma, NOS"},
    "Benign melanocytic nevus": {"Nevus"},
    "Benign keratosis": {"Seborrheic keratosis"},
}
TERM_TO_CLASS = {term: label for label, terms in CLASS_TERMS.items() for term in terms}


def select(meta: pd.DataFrame, steps: dict) -> pd.DataFrame:
    """Filter the snapshot to labelled, licensed, one-image-per-lesion candidates."""
    def keep(name, frame):
        steps[name] = len(frame)
        return frame

    rows = keep("archive snapshot rows", meta)
    rows = keep("dermoscopic images", rows[rows.image_type == "dermoscopic"])
    rows = rows.assign(proposed_class=rows.diagnosis_3.map(TERM_TO_CLASS))
    rows = keep("diagnosis maps to a project class", rows[rows.proposed_class.notna()])
    rows = keep("confirmed by histopathology", rows[rows.diagnosis_confirm_type == "histopathology"])
    # Keratoacanthoma-type SCC is a distinct entity the team excluded.
    rows = keep("not keratoacanthoma-type SCC",
                rows[~rows.diagnosis_4.fillna("").str.contains("Keratoacanthoma")])
    rows = keep("has lesion ID, license and attribution",
                rows[rows.lesion_id.notna() & rows.copyright_license.notna() & rows.attribution.notna()])
    conflicting = rows.groupby("lesion_id").proposed_class.nunique()
    rows = keep("lesion has one consistent diagnosis",
                rows[rows.lesion_id.isin(conflicting[conflicting == 1].index)])

    rng = np.random.default_rng(SEED)
    rows = rows.assign(_order=rng.random(len(rows))).sort_values("_order")
    rows = keep("one image per lesion", rows.drop_duplicates("lesion_id"))
    has_patient = rows.patient_id.notna()
    rows = rows[~has_patient | (rows.groupby("patient_id").cumcount() < MAX_LESIONS_PER_PATIENT)]
    rows = keep(f"at most {MAX_LESIONS_PER_PATIENT} lesions per patient", rows)
    # Prefer patient-linked images so the patient-level split is as strict as possible.
    rows = rows.assign(_linked=rows.patient_id.notna()).sort_values(
        ["proposed_class", "_linked", "_order"], ascending=[True, False, True])
    rows = keep(f"sampled {PER_CLASS} per class", rows.groupby("proposed_class").head(PER_CLASS))
    return rows.drop(columns=["_order", "_linked"]).reset_index(drop=True)


def dhash(image: Image.Image) -> np.ndarray:
    """256-bit difference hash as four uint64 words (an 8x8 hash flagged distinct lesions)."""
    small = np.asarray(image.convert("L").resize((17, 16), Image.Resampling.BILINEAR), dtype=np.int16)
    return np.packbits(small[:, 1:] > small[:, :-1]).view(">u8").astype(np.uint64)


def fetch(isic_id: str, images: Path):
    """Download one archive JPEG, resize it once and return its hashes (None if unusable)."""
    target = images / f"{isic_id}.jpg"
    try:
        payload = urlopen(IMAGE_URL.format(isic_id), timeout=120).read()
        with Image.open(io.BytesIO(payload), formats=("JPEG",)) as source:
            source.draft("RGB", (SHORT_SIDE * 2, SHORT_SIDE * 2))  # fast JPEG downscale while decoding
            image = ImageOps.exif_transpose(source).convert("RGB")
        if min(image.size) < 224:
            return isic_id, None, "smaller than 224 px"
        scale = SHORT_SIDE / min(image.size)
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
        image.save(target, quality=95)
        return isic_id, (hashlib.sha256(payload).hexdigest(), dhash(image), image.size), None
    except Exception as error:  # noqa: BLE001 - any failure means the image is dropped and counted
        return isic_id, None, f"unreadable or missing ({type(error).__name__})"


def near_duplicate_clusters(hashes: np.ndarray) -> np.ndarray:
    """Union-find over image pairs whose dHashes (rows of uint64 words) differ in few bits."""
    parent = np.arange(len(hashes))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(hashes)):
        distance = np.bitwise_count(hashes[i + 1:] ^ hashes[i]).sum(axis=1)
        close = np.nonzero(distance <= NEAR_DUPLICATE_BITS)[0] + i + 1
        for j in close:
            parent[root(j)] = root(i)
    return np.array([root(i) for i in range(len(hashes))])


def split_by_patient(rows: pd.DataFrame) -> pd.Series:
    """70/15/15 split with each patient (or, without one, each lesion) in exactly one split."""
    groups = rows.patient_id.fillna(rows.lesion_id)
    folds = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    split = pd.Series("train", index=rows.index)
    for fold, (_, held) in enumerate(folds.split(rows, rows.proposed_class, groups)):
        if fold < 3:
            split.iloc[held] = "test"
        elif fold < 6:
            split.iloc[held] = "val"
    return groups, split


def build(output: Path, snapshot: str = SNAPSHOT):
    if output.exists():
        raise FileExistsError(f"{output} already exists; choose a new folder.")
    images = output / "images"
    images.mkdir(parents=True)
    steps = {}
    rows = select(pd.read_parquet(snapshot), steps)

    with ThreadPoolExecutor(max_workers=32) as pool:
        results = {isic_id: (info, error) for isic_id, info, error in
                   pool.map(lambda isic_id: fetch(isic_id, images), rows.isic_id)}
    failures = pd.Series([error for info, error in results.values() if error]).value_counts().to_dict()
    rows = rows[rows.isic_id.map(lambda isic_id: results[isic_id][0] is not None)].copy()
    steps["downloaded, decoded and at least 224 px"] = len(rows)
    rows["file_sha256"] = rows.isic_id.map(lambda isic_id: results[isic_id][0][0])
    rows["dhash"] = rows.isic_id.map(lambda isic_id: results[isic_id][0][1])
    rows["width_px"], rows["height_px"] = zip(*rows.isic_id.map(lambda isic_id: results[isic_id][0][2]))

    rows = rows.drop_duplicates("file_sha256")
    steps["exact duplicates removed (file SHA-256)"] = len(rows)
    rows["cluster"] = near_duplicate_clusters(np.stack(rows.dhash.to_list()))
    mixed = rows.groupby("cluster").proposed_class.transform("nunique") > 1
    near = int(rows.duplicated("cluster").sum())
    # Keep one image per look-alike cluster; drop clusters whose images disagree on the label.
    rows = rows[~mixed].drop_duplicates("cluster")
    steps["near-duplicates removed (dHash)"] = len(rows)
    for path in set(images.glob("*.jpg")) - {images / f"{i}.jpg" for i in rows.isic_id}:
        path.unlink()

    rows["group_id"], rows["split"] = split_by_patient(rows)
    rows["relative_path"] = "images/" + rows.isic_id + ".jpg"
    rows = rows.sort_values(["split", "proposed_class", "isic_id"])
    rows[["relative_path", "proposed_class", "group_id", "split"]].to_csv(output / "reviewed.csv", index=False)
    rows[["isic_id", "relative_path", "proposed_class", "split", "group_id", "patient_id", "lesion_id",
          "diagnosis_1", "diagnosis_2", "diagnosis_3", "diagnosis_4", "diagnosis_confirm_type",
          "copyright_license", "attribution", "file_sha256", "width_px", "height_px"]].to_csv(
        output / "manifest.csv", index=False)

    # 20 per class for the two-person review; the proposed class is hidden on purpose.
    review = rows.sample(frac=1, random_state=SEED).groupby("proposed_class").head(20)
    review = review.assign(image_url=review.isic_id.map(IMAGE_URL.format), include="", project_class="", notes="")
    review[["isic_id", "image_url", "diagnosis_1", "diagnosis_2", "diagnosis_3", "diagnosis_4",
            "include", "project_class", "notes"]].to_csv(output / "label-review-100.csv", index=False)

    report = {
        "snapshot": snapshot, "seed": SEED,
        "cleaning_steps": steps,
        "download_failures": failures,
        "near_duplicate_images_dropped": near,
        "mixed_label_near_duplicate_images_dropped": int(mixed.sum()),
        "patients": int(rows.patient_id.nunique()),
        "images_without_patient_id": int(rows.patient_id.isna().sum()),
        "class_counts": rows.proposed_class.value_counts().to_dict(),
        "split_counts": rows.split.value_counts().to_dict(),
        "class_by_split": rows.groupby(["split", "proposed_class"]).size().unstack(0).to_dict(),
        "licenses": rows.copyright_license.value_counts().to_dict(),
        "attributions": rows.attribution.value_counts().to_dict(),
    }
    assert rows.groupby("group_id").split.nunique().max() == 1, "a group crosses splits"
    (output / "cleaning-report.json").write_text(json.dumps(report, indent=2, default=int) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="New private folder")
    parser.add_argument("--snapshot", default=SNAPSHOT, help="Snapshot URL or local parquet path")
    args = parser.parse_args()
    print(json.dumps(build(args.output, args.snapshot)["cleaning_steps"], indent=2))


if __name__ == "__main__":
    main()

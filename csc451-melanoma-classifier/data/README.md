# Data collection, cleaning and splits

The dataset is **3,996 dermoscopic images in five classes**, built from raw ISIC Archive records by [`build_dataset.py`](build_dataset.py). The archive supplies each image's histopathology-confirmed diagnosis, and the team mapped those diagnoses to the project classes. No ready-made benchmark split or label file is used. The images stay in private storage (the team Google Drive). Only the scripts and summary counts are in this repo.

## Source and provenance

- **Source:** individual image records in the [ISIC Archive](https://www.isic-archive.com/), selected from the [March 9, 2026 public metadata snapshot](https://isic-archive.s3.us-east-1.amazonaws.com/snapshots/ISIC_metadata.parquet) (549,590 rows). Full-size JPEGs come from the archive's public S3 bucket.
- **Collected:** the candidate list on November 17 (Denis), then the final rebuild with cleaning and splits on December 4, 2026.
- **Licenses:** per image, recorded in the private `manifest.csv`. The final set has CC-BY-NC 1,860, CC-BY 1,186 and CC-0 950. The models and images are used for non-commercial coursework only.
- **Attribution:** 11 attribution names in the archive records. The largest are Memorial Sloan Kettering (713), Hospital Clínic de Barcelona (763 across two names), the MILK study team (637), Hospital Italiano de Buenos Aires (497) and Medical University of Vienna (221). Another 785 images are anonymous.
- **Consent:** the images are de-identified clinical images that their institutions published under Creative Commons licenses. For example, the [HIBA study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10584927/) reports an ethics-board waiver of individual consent. No faces or names are included, and the team collected no data from people.

## Labeling

Labels come from each record's `diagnosis_3` field, and only records confirmed by histopathology are kept. The team chose the class mapping below and the exclusions.

| Project class | Archive diagnosis (`diagnosis_3`) |
| --- | --- |
| Melanoma | Melanoma Invasive; Melanoma, NOS |
| Basal cell carcinoma | Basal cell carcinoma |
| Squamous cell carcinoma | Squamous cell carcinoma, Invasive; Squamous cell carcinoma, NOS |
| Benign melanocytic nevus | Nevus |
| Benign keratosis | Seborrheic keratosis |

The following are excluded: melanoma in situ and metastasis, actinic keratosis, SCC in situ, keratoacanthoma-type SCC, and lesions whose images disagree on the class.

**Label agreement check.** `build_dataset.py` writes `label-review-100.csv`, which has 20 random records per class with the project class hidden. Two team members fill in their own copies independently. For each image they mark whether it is usable (`include`) and map its archive diagnosis to a project class. Then run:

```bash
python data/label_agreement.py label-review-juan.xlsx label-review-tavoy.xlsx --manifest /path/to/isic/manifest.csv
```

This prints include and class agreement with Cohen's κ, the records they disagree on, and how often each reviewer matches the dataset label. The blank sheet is [`label-review-100.csv`](label-review-100.csv), and each reviewer gets an .xlsx copy of it with dropdowns. The script reads the .xlsx files or CSV exports. The project README reports the result.

## Cleaning steps with counts

All counts are produced by `build_dataset.py` (written to `cleaning-report.json`).

| Step | Records left | Removed |
| --- | ---: | ---: |
| Archive snapshot rows | 549,590 | |
| Dermoscopic images | 121,744 | 427,846 |
| Diagnosis maps to a project class | 70,373 | 51,371 |
| Confirmed by histopathology | 32,565 | 37,808 |
| Not keratoacanthoma-type SCC | 32,530 | 35 |
| Has a lesion ID, license and attribution | 27,045 | 5,485 |
| Lesion has one consistent diagnosis | 27,045 | 0 |
| **One image per lesion** (repeat views of a lesion are near-copies) | 14,630 | 12,415 |
| At most 10 lesions per patient (so no single patient dominates) | 14,592 | 38 |
| Random sample of 800 per class, preferring patient-linked records (seed 451) | 4,000 | 10,592 |
| Downloaded, decoded, and at least 224 px on the short side | 3,998 | 2 (too small) |
| Exact duplicates (file SHA-256) | 3,998 | 0 |
| Near-duplicates (256-bit dHash within 8 bits) | **3,996** | 2 |

**Near-duplicate threshold.** A first pass with a 64-bit (8 × 8) dHash at 4 bits flagged 781 images. A visual check showed these were *different* lesions that share a dermatoscope's framing and pink background. A 256-bit (16 × 16) hash separates them cleanly. Two pairs were identical re-uploads (distance 0), and the closest distinct lesions were 9 or more bits apart, so the threshold is 8 bits.

**Preprocessing.** Each kept image is decoded, EXIF-rotated, converted to RGB and resized **once** so its short side is 256 px (Lanczos, JPEG quality 95). The trainer and app then apply ResNet-18's ImageNet transform: resize 256, center-crop 224 and normalize. Augmentation, when used, is applied only to training images.

## Final class counts and splits

| Class | Train | Val | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| Melanoma | 561 | 105 | 132 | 798 |
| Basal cell carcinoma | 557 | 117 | 125 | 799 |
| Squamous cell carcinoma | 541 | 135 | 124 | 800 |
| Benign melanocytic nevus | 565 | 121 | 113 | 799 |
| Benign keratosis | 558 | 121 | 121 | 800 |
| **Total** | **2,782** | **599** | **615** | **3,996** |

**Split method and leakage checks.** The split is made once, before any training, scaling or balancing, with `StratifiedGroupKFold` (20 folds, seed 451). Three folds go to test, three to validation and fourteen to train.

- **Groups.** Each patient is one group (1,741 patients). The 1,726 images without a patient ID are grouped by lesion. After the one-image-per-lesion step, that makes each of them its own group. `train.py` refuses any manifest where a group crosses splits.
- **No timestamps.** The data has no usable timestamps, so there is no time-ordered split.
- **Inputs.** The model sees only pixels. Metadata such as age, site and source institution is never a feature.
- **Remaining risk.** A patient without an ID could have lesions in two splits. The README lists this as a limitation.

## Fresh test set

[`fetch_fresh.py`](fetch_fresh.py) runs after training. It applies the same filters and class mapping to two sources:

- **Images published to the ISIC Archive after the March 9 snapshot.** The script pages through the live API (328 pages) and found 20: 10 seborrheic keratoses, 7 BCCs and 3 nevi. No new melanomas or SCCs had been published.
- **Archive images that were never part of the 4,000-image collection.** These fill each class up to 10, giving 30 more.

None of the 50 images comes from a patient or lesion already in the dataset, and all are resized the same way as the training images. The results are in the project README and in [`docs/results/fresh.json`](../docs/results/fresh.json).

## Reproduce

```bash
python data/build_dataset.py --output /content/isic   # about 6 minutes in Colab; needs ~0.1 GB
python data/fetch_fresh.py --output /content/fresh --training-manifest /content/isic/manifest.csv   # after training
```

The older [`prepare_pilot.py`](prepare_pilot.py) and [`restore_collection.py`](restore_collection.py) reproduce the November 250-image engineering pilot from the team's private candidate manifest ([pilot report](../docs/pilot-results.md)).

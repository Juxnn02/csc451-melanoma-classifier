# Skin Lesion Classification (CSC 451 Final Project)

> **Educational project, not a medical device.** The model classifies a single dermoscopic image into one of five
> categories for learning and research. It does not diagnose a person, and it cannot rule out cancer.
> Anyone worried about a skin spot should see a dermatologist.

**Team:** Denis Borta, Juan Capelo, Tavoy Arnett · CSC 451 Fundamentals of Deep Learning, Fall 2026
**Live app:** https://csc451-skin-lesion-244994980632.us-east4.run.app (Google Cloud Run, CPU only, scales to zero, so the first load takes about 30 s)

| Status | Milestone |
|---|---|
| ☑ | Proposal, repo, 20 raw samples, pilot timing (Wed 11/04) |
| ☑ | Progress presentation (Wed 11/18) |
| ☑ | Training: the November pilot, then the final runs on 12/4 after the leakage check found the pilot split could not be shown to be patient-disjoint (the one exception the timeline allows) |
| ☐ | Final presentation + live demo (Mon 12/7) |

## What is in this repo

The layout follows the [course starter](https://github.com/dsc-scsu/csc451-project-starter): notebooks to run, shared code in `src/`, and the Streamlit app in `app/`.

```
csc451-melanoma-classifier/
├── README.md                         this report
├── requirements.txt                  exact versions for data, training and evaluation
├── Dockerfile, .dockerignore         the app image (built from the repo root; used by Cloud Run)
├── .streamlit/config.toml            Streamlit settings (port, upload limit, theme)
├── notebooks/
│   ├── 00_pilot_timing.ipynb         November pilot: 20 raw samples and one timed epoch
│   └── 01_build_train_evaluate.ipynb the full pipeline in Colab: data, experiments, test, fresh data, figures
├── src/
│   ├── build_dataset.py              download, clean, de-duplicate and split the ISIC images
│   ├── fetch_fresh.py                collect the fresh test set after training
│   ├── label_agreement.py            label audit against the live archive / two-reviewer agreement
│   ├── labels.py, model.py           the five classes; ResNet-18, preprocessing, checkpoints, prediction
│   ├── dataset.py                    safe image paths and the dataset audit
│   ├── train.py                      training, baselines, experiment history
│   ├── evaluate.py                   the one-time test evaluation and per-image predictions
│   ├── make_figures.py               learning curves, confusion matrices, error grid
│   └── prepare_pilot.py, restore_collection.py   the November pilot tools
├── app/
│   ├── app.py                        the Streamlit app (top-3 scores, About this model)
│   ├── model_card.json               training data, test score and weakness shown in the app
│   ├── requirements.txt              packages the app needs (plus CPU PyTorch)
│   └── README.md                     running the app and training inside Docker
├── docs/
│   ├── data.md                       the data guide: sources, cleaning counts, labels, splits
│   ├── label-review-100.csv          the 100-record label-check sample
│   ├── figures/                      the figures in this README
│   ├── results/                      every training history, test result and prediction file
│   └── pilot-results.md              the November engineering pilot
└── tests/                            unit tests: python -m unittest
```

Images, the private manifest and model weights are not in the repo. They stay in the team Google Drive and the public weights file on Cloud Storage.

## Problem and intended user

The app is an **educational tool for students and researchers**. They upload one **dermoscopic** image of a skin lesion (a close-up taken through a dermatoscope) and see the model's top three classes with scores. The five classes are the common lesions a dermatology trainee learns to tell apart:

| Class | Group | Test images |
|---|---|---:|
| Melanoma | malignant | 132 |
| Basal cell carcinoma (BCC) | malignant | 125 |
| Squamous cell carcinoma (SCC) | malignant | 124 |
| Benign melanocytic nevus (mole) | benign | 113 |
| Benign keratosis (seborrheic keratosis) | benign | 121 |

The classes are balanced, so the main metric is **macro-F1**. We also report **melanoma recall**, because a missed melanoma is the most costly mistake, and **top-3 accuracy**, because the app shows three choices. Ordinary phone photos are out of scope.

## Data

The full write-up is in the [data guide](docs/data.md): source, every cleaning count, the labeling rules and the split method. Cleaning counts are in [`docs/results/cleaning-report.json`](docs/results/cleaning-report.json).

- **Source and collection.** Raw image records come from the [ISIC Archive](https://www.isic-archive.com/), selected from its March 9, 2026 public metadata snapshot of 549,590 records. [`src/build_dataset.py`](src/build_dataset.py) downloads each full-size JPEG from the archive's bucket. No benchmark dataset or prepared split is used. Denis built the candidate list on 11/17, and the final cleaned build ran on 12/4. Twenty raw samples are in the [team Drive folder](https://drive.google.com/drive/folders/1CiY8FonLVLWGpRWi8mduOkxCdu79h6dy?usp=drive_link).
- **Cleaning steps.** Each step and the number of records left:

  | Step | Records left |
  |---|---:|
  | Archive records in the snapshot | 549,590 |
  | Dermoscopic images | 121,744 |
  | Diagnosis maps to one of our classes | 70,373 |
  | Confirmed by histopathology | 32,565 |
  | Keratoacanthoma-type SCC removed | 32,530 |
  | Has a lesion ID, license and attribution | 27,045 |
  | **One image per lesion** | 14,630 |
  | At most 10 lesions per patient | 14,592 |
  | 800 sampled per class (seed 451) | 4,000 |
  | Downloaded, readable and at least 224 px | 3,998 |
  | Exact duplicates removed | 3,998 |
  | Near-duplicates removed | **3,996** |

  Near-duplicates are found with a 256-bit perceptual hash. Our first 64-bit version flagged 781 images. We checked those pairs by eye: they were *different* lesions that share a dermatoscope's framing. We switched to the larger hash, which found the two true re-uploads.
- **Labeling.** Labels come from each record's histopathology-confirmed diagnosis, mapped to our classes by fixed rules. For example, "Melanoma Invasive" and "Melanoma, NOS" count as Melanoma, while melanoma in situ is excluded. The full table is in the data guide.
- **Label check.** The team did **not** hand-label any images. Every label is a biopsy (histopathology) diagnosis recorded by the contributing hospital, mapped to our five classes by the fixed rules in [`src/build_dataset.py`](src/build_dataset.py). The spec's two-labeler agreement step is for teams that label data themselves, so it does not apply to this mapping. Instead we audited a random 100-record sample, 20 per class ([`docs/label-review-100.csv`](docs/label-review-100.csv)). On 12/5 we re-downloaded each record from the live ISIC archive and re-derived its class from its current diagnosis:
  - **100 of 100** still map to the same class.
  - **100 of 100** are still histopathology-confirmed dermoscopic images.
  - **None** were relabeled after our snapshot ([`docs/results/label-audit.json`](docs/results/label-audit.json)).

  This confirms the labels came through the pipeline unchanged. It does not re-judge the pathology or image quality. To rerun it: `python src/label_agreement.py --live-audit docs/label-review-100.csv`. The same script also scores a human two-reviewer check from two filled copies of the sheet, if one is ever needed.
- **Class counts:** Melanoma 798, BCC 799, SCC 800, Nevus 799, seborrheic keratosis 800.
- **Split.** The split is made once, before any training: 2,782 train, 599 validation and 615 test. It uses `StratifiedGroupKFold` **grouped by patient** across 1,741 patients. The 1,726 images with no patient ID are grouped by lesion, and there is only one image per lesion. `train.py` refuses any split where a group crosses splits.
- **Leakage checks.** The model sees pixels only. Age, body site and source hospital are never used as features. Images are resized once before splitting, and augmentation is applied to training images only. No time-ordered split is needed because the archive has no usable timestamps.
- **Licenses.** CC-BY-NC 1,860 images, CC-BY 1,186 and CC-0 950, all used non-commercially. Attribution is stored for every image.
- **Consent.** The images are de-identified clinical images that the contributing institutions published under Creative Commons licenses. There are no faces or names, and the team collected nothing from people. The images stay in private storage (the team Drive), never in this repo. The one exception is the 16 thumbnails in the error-analysis figure, which are named by their ISIC ID.

## Model

- **Architecture.** ImageNet-pretrained **ResNet-18** from torchvision, with its last layer replaced by a 512 → 5 linear head. It has **11,179,077 parameters**, under the course's 25M limit for fine-tuning. Input is 224 × 224 RGB: resize to 256, center-crop 224, ImageNet normalization.
- **Why this model.** Transfer learning works with a few hundred images per class. A full ResNet-18 run takes about 5 minutes on a free T4, and the model is small enough to answer quickly on the CPU-only Cloud Run app.
- **Baselines.** (1) Always predict the most common training class. (2) Logistic regression on 32 × 32 RGB pixels, with a scaler fitted on training data only.

## Training setup

- **Hardware.** Google Colab with an NVIDIA T4 (15 GB) and 2 vCPUs. PyTorch 2.14 (CUDA) with mixed precision. Image decoding on the CPU is the bottleneck: about 9 s per epoch without augmentation and about 20 s with it.
- **Time.** About 27 minutes of training for the eight experiments, plus about 10 minutes for the two extra seeds of the final configuration. Building the dataset takes about 6 minutes.
- **Final settings (experiment E5).**
  - Fine-tune **all layers** of the ImageNet ResNet-18.
  - AdamW, learning rate 1e-4, weight decay 0.01, batch size 32, 15 epochs.
  - Augmentation: random resized crop (scale 0.6 to 1), horizontal and vertical flips, color jitter.
  - Cross-entropy loss.
  - Keep the epoch with the best validation macro-F1.
- **Reproducibility.**
  - Fixed seeds for Python, NumPy and PyTorch (451 unless noted).
  - Pinned versions in [`requirements.txt`](requirements.txt).
  - The whole pipeline is in [`notebooks/01_build_train_evaluate.ipynb`](notebooks/01_build_train_evaluate.ipynb), which runs top to bottom in Colab.

## Experiment log

Each run changes **one thing** from the run named in "From". All runs use ImageNet weights, batch size 32 and seed 451. Each run is scored on **validation** at its best epoch. Histories are in [`docs/results/runs/`](docs/results/runs).

| Run | From | Change | Trainable params | Best epoch / run | Val accuracy | Val macro-F1 | Val melanoma recall | Time |
|---|---|---|---:|---:|---:|---:|---:|---:|
| B0 | – | Majority-class baseline | 0 | – | 0.202 | 0.067 | 0.000 | – |
| B1 | – | Logistic regression on 32×32 pixels | – | – | 0.389 | 0.388 | 0.467 | – |
| E1 | – | Frozen backbone, train the head only, lr 1e-3 | 2,565 | 14 / 15 | 0.538 | 0.531 | 0.514 | 132 s |
| E2 | E1 | **Learning rate** 1e-3 → 1e-4 | 2,565 | 14 / 15 | 0.474 | 0.472 | 0.543 | 128 s |
| E3 | E2 | **Unfreeze** layer4 | 8,396,293 | 15 / 15 | 0.619 | 0.612 | 0.657 | 127 s |
| E4 | E2 | **Unfreeze** every layer | 11,179,077 | 8 / 15 | 0.659 | 0.658 | 0.781 | 139 s |
| **E5** | E4 | **Augmentation** (crop, flips, color jitter) | 11,179,077 | 12 / 15 | **0.664** | **0.661** | 0.762 | 310 s |
| E6 | E5 | **Weight decay** 0.01 → 0.05 | 11,179,077 | 15 / 15 | 0.649 | 0.645 | 0.762 | 304 s |
| E7 | E5 | **Optimizer**: SGD with momentum 0.9 (lr 1e-2) | 11,179,077 | 9 / 15 | 0.553 | 0.551 | 0.590 | 314 s |
| E8 | E5 | **Early stopping** (up to 30 epochs, patience 5) | 11,179,077 | 3 / 8 (stopped) | 0.636 | 0.638 | 0.733 | 160 s |

**What we learned.**
- **Frozen features are not enough.** With the backbone frozen (E1, E2), ImageNet features alone reach only about 0.5 macro-F1. At lr 1e-4 the head barely trains in 15 epochs.
- **Unfreezing helps most.** Training layer4 (E3) or every layer (E4) is the biggest jump, but those runs memorize the training set within 4 epochs: training loss goes to about 0 while validation loss climbs.
- **Augmentation fixes most of the overfitting.** E5 keeps training loss near 0.25 and validation loss much lower, and it gives the best validation macro-F1, so it is the final configuration.
- **What didn't help.** More weight decay (E6), SGD (E7) and early stopping (E8) did not help. SGD at lr 1e-2 was unstable. Validation macro-F1 jumps by ±0.03 from epoch to epoch, so a patience of 5 stopped E8 at epoch 8 before its later best.

The test set was never used to make any of these choices.

## Results

All numbers below come from the **615 held-out test images, used once** at the end. Result files are in [`docs/results/`](docs/results).

**Test metrics vs. baselines.** The deployed model is the final configuration with seed 453, chosen because it had the best validation macro-F1 of the three seeds (0.665). The baselines are refit on the training set and scored on the same test images.

| Model | Accuracy | Macro-F1 | Melanoma recall | Top-3 accuracy |
|---|---:|---:|---:|---:|
| Majority class | 0.184 | 0.062 | 0.000 | – |
| Logistic regression (32×32 pixels) | 0.361 | 0.361 | 0.326 | – |
| **ResNet-18, final (seed 453)** | **0.637** (392/615) | **0.634** | **0.674** | **0.966** |

The 95% confidence interval for the accuracy is 0.60 to 0.67.

**Three seeds.** The same final configuration with seeds 451, 452 and 453, each tested once:

| Seed | Val macro-F1 | Test accuracy | Test macro-F1 | Test melanoma recall | Test top-3 |
|---|---:|---:|---:|---:|---:|
| 451 | 0.661 | 0.620 | 0.619 | 0.621 | 0.954 |
| 452 | 0.641 | 0.581 | 0.580 | 0.545 | 0.948 |
| 453 | 0.665 | 0.637 | 0.634 | 0.674 | 0.966 |
| **Mean ± std** | 0.656 ± 0.013 | **0.612 ± 0.029** | **0.611 ± 0.028** | **0.614 ± 0.065** | **0.956 ± 0.009** |

**Per class** (seed 453)

| Class | Precision | Recall | F1 | Test images |
|---|---:|---:|---:|---:|
| Melanoma | 0.695 | 0.674 | 0.685 | 132 |
| Basal cell carcinoma | 0.669 | 0.648 | 0.659 | 125 |
| Squamous cell carcinoma | 0.630 | 0.702 | 0.664 | 124 |
| Benign melanocytic nevus | 0.598 | 0.673 | 0.633 | 113 |
| Benign keratosis | 0.584 | 0.488 | 0.532 | 121 |

**Confusion matrix** (seed 453; rows are the actual class)

![Confusion matrix on the test set](docs/figures/confusion-test-seed453.png)

**Learning curves**

![Training and validation loss per epoch for every run](docs/figures/learning-curves.png)

The curves show how each change behaved:
- **E1 and E2** underfit: both losses stay close together and high.
- **E3 and E4** overfit: training loss reaches about 0 by epoch 4 while validation loss rises.
- **E5 and the final seed** keep the gap smaller.
- **E7 (SGD)** jumps around.

The dotted line marks the epoch kept for each run.

**Fresh data after training.** After training was finished, [`src/fetch_fresh.py`](src/fetch_fresh.py) collected **50 new images**, 10 per class. None of their patients or lesions are in our dataset. They come from two sources:
- **20 images published to the ISIC Archive after our March 9 snapshot.** Paging through the live archive found 10 seborrheic keratoses, 7 BCCs and 3 nevi, but no new melanomas or SCCs.
- **30 archive images that were never part of our 4,000-image collection.** These fill each class up to 10.

| Set | Accuracy | Macro-F1 | Melanoma recall | Top-3 |
|---|---:|---:|---:|---:|
| Test set (seed 453) | 0.637 | 0.634 | 0.674 | 0.966 |
| **Fresh set, all 50** | **0.580** (29/50) | **0.587** | **0.600** | **0.900** |
| Fresh: published after the snapshot (20) | 0.500 | – | – | – |
| Fresh: never-collected archive images (30) | 0.633 | – | – | – |

![Confusion matrix on the fresh images](docs/figures/confusion-fresh.png)

**Why the score drops.**
1. **New camera and clinic.** Nine of the 20 newly published images come from a contributor, Dr. Cristian Navarrete et al., who has **no images in our training data**. Their camera, lighting and framing are new to the model. On those 20 images it scores 50%, against 63% on the never-collected images from contributors it already knew. That is a small example of the source shift the model would face in a new clinic.
2. **The weakest class is overrepresented.** Half of the newly published images are seborrheic keratosis, which is also the weakest class on the test set (49% recall).
3. **Small sample.** With only 50 images, the 95% confidence interval for 58% accuracy is 44% to 71%, which overlaps the test result. The drop points the right way but is not precise.

## Error analysis and limitations

These are the **16 test images the model got wrong with the highest confidence** (seed 453). Each title gives the actual class, then the predicted class and its confidence.

![The 16 most confident test mistakes](docs/figures/errors.png)

1. **Look-alike pigmented lesions.**
   - Irregular, multicolored benign lesions are called melanoma with 99% or more confidence: two nevi (ISIC_4000026, ISIC_7441957) and a large seborrheic keratosis (ISIC_0055365).
   - In the other direction, 28 of the 132 test melanomas are called nevus, the most frequent and most dangerous error in the confusion matrix.
   - Melanoma and nevus are both melanocytic lesions with pigment networks, and this is also the hardest call for clinicians.
2. **Pink, non-pigmented keratinocyte lesions are mixed up.** BCC, SCC and keratosis are confused with each other. Examples:
   - SCC → BCC: ISIC_7560813, ISIC_3211877, ISIC_3124231.
   - SCC ↔ seborrheic keratosis: ISIC_0057121, ISIC_2769033, ISIC_6893147.

   These lesions share pink backgrounds, visible vessels and scale. Benign keratosis is the weakest class (49% recall), and its errors spread across SCC, nevus and BCC.
3. **Artifacts and framing.**
   - Several mistakes have purple ink marks, pen arrows or rulers beside the lesion: ISIC_0013054, ISIC_3751908, ISIC_4000026.
   - One image shows two lesions (ISIC_6974497), and one is a nearly featureless pink patch (ISIC_8976859).
   - The model has no way to know which spot to look at, and it may react to ink that clinicians add to suspicious lesions.
4. **Overconfidence.** All 16 mistakes carry 98% or more confidence, and 24% of all wrong test predictions score above 90%. Validation loss rises after a few epochs even while F1 holds, so the scores are poorly calibrated. Users should read the top three, not the top score.

**What we would try next:**
- Temperature scaling or label smoothing to fix calibration.
- Training at a higher resolution, or on lesion crops.
- Erasing or randomly adding ink marks during augmentation.
- More data per class, especially seborrheic keratosis.

**Limitations**
- **Dermoscopy only.** Phone photos look very different, and the app tells users this.
- **Skin tones.** ISIC images come mostly from fair-skinned patients in Europe, the United States and Australia. The model was not tested on darker skin, and its scores there should not be trusted.
- **Patients without IDs.** 1,726 images have no patient ID, so we grouped them by lesion. If two of these lesions belong to the same unrecorded person, that person could appear in two splits.
- **Labels are only as good as the archive's.** The labels come from the archive's pathology reports. Our audit confirms they reached our dataset unchanged, but no one on the team re-reviewed the biopsies or the images.
- **Real-world prevalence.** The classes are balanced 1:1, but in a clinic, nevi far outnumber melanomas. The scores are therefore not the chance that a given person's lesion is cancer.
- **Small fresh set.** The fresh-data test has only 50 images, and no new melanoma or SCC had been published after the snapshot.

## How to run

**Install** (Python 3.12):

```bash
pip install -r requirements.txt        # exact versions used for data, training and evaluation in Colab
```

**Build the data, train and evaluate.** Use Colab with a T4 or any CUDA GPU. [`notebooks/01_build_train_evaluate.ipynb`](notebooks/01_build_train_evaluate.ipynb) runs every step, including all experiments and figures. The core commands are:

```bash
python src/build_dataset.py --output /content/isic                      # about 6 min
python src/train.py --manifest /content/isic/reviewed.csv --device cuda --pretrained --fine-tune-all \
  --lr 1e-4 --epochs 15 --augment --batch-size 32 --num-workers 2 --seed 451 \
  --output /content/model.pt --history /content/model.json --baselines
python src/evaluate.py --checkpoint /content/model.pt --manifest /content/isic/reviewed.csv \
  --output /content/test.json --predictions /content/test.csv --baselines      # the test set, once
python src/fetch_fresh.py --output /content/fresh --training-manifest /content/isic/manifest.csv
python src/evaluate.py --fresh --checkpoint /content/model.pt --manifest /content/fresh/fresh.csv --output /content/fresh.json
python src/make_figures.py --runs <histories> --evaluation /content/test.json --out docs/figures
```

**Launch the app** (Docker, CPU). On first start, the app downloads the published weights from `CSC451_MODEL_URL`, which the Dockerfile sets:

```bash
docker build -t csc451-skin .
docker run --rm -p 127.0.0.1:8501:8501 csc451-skin          # open http://localhost:8501
```

To use your own checkpoint instead, add `-v /path/to/model.pt:/models/resnet18.pt:ro`.

**Without Docker** (from the repo root):

```bash
pip install -r app/requirements.txt torch torchvision
CSC451_MODEL_URL=https://storage.googleapis.com/csc451-capelo-models/resnet18-skin-lesion.pt CSC451_MODEL_PATH=models/resnet18.pt streamlit run app/app.py
```

**Tests:**
- `python -m unittest`, run from the repo root (31 tests).

## Deployed app

**https://csc451-skin-lesion-244994980632.us-east4.run.app**

**How it is hosted.**
- **Service.** Google Cloud Run (project `csc451-capelo`, region `us-east4`), built by Cloud Build from the root [`Dockerfile`](Dockerfile) with CPU-only PyTorch.
- **Resources.** 1 vCPU and 2 GiB of memory, with **a minimum of 0 and a maximum of 1 instance**, so it costs nothing when idle and cannot scale past one container.
- **Weights.** They are not in this repo. They are served from a public Cloud Storage object, `https://storage.googleapis.com/csc451-capelo-models/resnet18-skin-lesion.pt` (45 MB). The app downloads them once per container start.
- **First visit.** After a quiet period it takes about 30 seconds while the container starts. Later requests take well under a second.
- **About section.** The "About this model" section shows the training data, the test score and the main weakness, read from [`app/model_card.json`](app/model_card.json).

The deploy command, run from the repo root:

```bash
gcloud storage cp --cache-control=no-cache model.pt gs://csc451-capelo-models/resnet18-skin-lesion.pt
gcloud run deploy csc451-skin-lesion --source . --region us-east4 --port 8501 \
  --cpu 1 --memory 2Gi --min-instances 0 --max-instances 1 --allow-unauthenticated
```

## Team contributions

- **Denis Borta:**
  - The candidate collection pipeline and private manifest tools (`prepare_pilot.py`, `restore_collection.py`).
  - The Docker Streamlit app, with upload validation and the dataset audit view.
  - The checkpoint format and validation.
  - The November engineering pilot and its [report](docs/pilot-results.md).
  - Most of the unit tests.
- **Juan Capelo:**
  - The ResNet-18 transfer-learning plan and the pilot timing notebook in Colab.
  - For the final project:
    - The dataset rebuild, with cleaning counts, near-duplicate checks, the patient-level split and the label audit.
    - The baselines, experiments E1–E8 and the three-seed final runs.
    - The one-time test evaluation, the fresh-data test, the error analysis and the figures.
    - The model card and weight download in the app, and the Cloud Run deployment.
    - This README.
- **Tavoy Arnett:**
  - Gathered the raw sample data (the 20-image class sample in the team Drive).
- **Everyone:** the proposal and both presentations.

## AI tool use
Per the course policy, every AI tool and what it was used for:
- Claude: drafted the repository starter (folder layout, README skeleton, requirements, `.gitignore`) and the pilot
  notebook that pulls the raw samples and times one epoch. The team reviewed, ran and is responsible for all of it.
- Codex helped collect and validate candidate images, implement and test the Docker app, run the engineering pilot, and document the workflows and observed results.

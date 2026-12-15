# Recyclable Waste Classification with Lightweight CNNs (TrashNet)

We compare a lightweight Custom CNN trained from scratch with three pretrained CNNs (MobileNetV2, EfficientNetB0, ResNet50) on TrashNet (2,527 images, 6 classes). We measure the effect of class weighting and augmentation on under-represented classes, especially **trash**.

**Run order:** `01` (once) → `02`, `03`, `06` (in parallel, separate Colab accounts) → `04` → `05`.

**Due: 15 December.** Deliverables: code and notebooks, dependencies and run instructions, dataset source and split details, model weights (or a link), report, training curves, comparison table, sample predictions, slides, a working demo and an **individual contribution table**.

## Submission

### Links

| Item | Link |
|---|---|
| Report (PDF) | `<REPORT_LINK>` |
| Slides | `<SLIDES_LINK>` |
| Presentation video | `<VIDEO_LINK>` |
| Final model weights (Drive, view access) | `<MODELS_DRIVE_LINK>` |

### Final model weights

The `.keras` files are not stored in git because of their size. Download them from the Drive link above into `models/`:

| File | Model | Pretrained weights |
|---|---|---|
| `customcnn_best.keras` | Custom CNN trained from scratch | none |
| `mobilenetv2_best.keras` | MobileNetV2 | ImageNet (`keras.applications`) |
| `efficientnetb0_best.keras` | EfficientNetB0, fine-tuned | ImageNet (`keras.applications`) |
| `resnet50_best.keras` | ResNet50, frozen backbone | ImageNet (`keras.applications`) |

Each file has a `.json` file next to it that records the source run and the `preprocess_mode` the demo needs.

### How to reproduce

1. Copy this repository to `MyDrive/TrashNet_Project/` in Google Drive. To run it locally instead, use `pip install -r requirements.txt` (TensorFlow ≥ 2.15).
2. **Dataset:** TrashNet ([garythung/trashnet](https://github.com/garythung/trashnet), `dataset-resized.zip`, 2,527 images, 6 classes). `du.prepare_data()` downloads it automatically. The fixed train/val/test split (1766/379/379, stratified 70/15/15, seed 42, 3 cross-class duplicates removed) is in `splits/*.csv`.
3. **Demo only (no training):** put the weights in `models/` and run `notebooks/05_demo_template.ipynb` in Colab. Then upload a photo to get the predicted class.
4. **Full pipeline:** `01` → `02`, `03`, `06` → `04` → `05`. A T4 GPU is recommended. Each training notebook takes about 30–60 minutes.

### Individual contributions

| Member | Role | Main contributions |
|---|---|---|
| Pınar Karakoyun (K1) | Coordinator, data pipeline | `data_utils.py`, notebook 01 (EDA, duplicate check, split), notebook 06 (EfficientNetB0 + ResNet50 FE/FT), slides |
| Ada (K2) | Custom CNN | notebook 02: baseline and lightweight CNN, aug × class-weight experiments |
| Yaren (K3) | MobileNetV2 | notebook 03: frozen backbone vs fine-tuning, aug × class-weight experiments |
| Şevval (K4) | Evaluation | `eval_utils.py`, notebook 04: final comparison, confusion matrices, bootstrap CIs, Grad-CAM |
| Tuğba (K5) | Demo, report merge | notebook 05: upload demo, real-photo and background tests, report merge |

### Acknowledgements

The dataset is TrashNet by Gary Thung and Mindy Yang. The pretrained backbones are ImageNet weights from `tf.keras.applications`. Notebooks from a previous term were used only as a reference and are not included in this repository.

## Folder structure (Drive: `MyDrive/TrashNet_Project/`)

```
data_utils.py          # shared data pipeline (K1): download, split, tf.data, augmentation, class weights
eval_utils.py          # shared evaluation (K4): evaluate_model, model_size, inference_time, log_result
notebooks/
  01_data_pipeline_pinar.ipynb   # EDA + split (run once)
  02_custom_cnn_template.ipynb   # K2: template → copy as 02_custom_cnn_<name>.ipynb
  03_mobilenetv2_template.ipynb  # K3: template → copy as 03_mobilenetv2_<name>.ipynb
  04_evaluation_template.ipynb   # K4: template → copy as 04_evaluation_<name>.ipynb
  05_demo_template.ipynb         # K5: template → copy as 05_demo_<name>.ipynb
  06_pretrained_comparison_template.ipynb  # EfficientNetB0 + ResNet50 (FE → FT), same protocol as 03
splits/   train.csv  val.csv  test.csv   # EVERYONE USES THESE
real_photos/<class>/*.jpg                # K5 real-world experiment (taken by the team)
results/  results.csv                    # each experiment = 1 row
figures/  models/  data/
reference/                               # notebooks from a previous term (local only, not in the repo)
```

## Getting started (first cell of every notebook)

```python
from google.colab import drive; drive.mount("/content/drive")
PROJECT_DIR = "/content/drive/MyDrive/TrashNet_Project"
import sys; sys.path.append(PROJECT_DIR)
import data_utils as du, eval_utils as eu
du.set_seed()

data_root = du.prepare_data(PROJECT_DIR)        # extracts the zip to /content (~10 s)
train_ds, val_ds, test_ds = du.get_datasets(PROJECT_DIR, data_root,
                                            mode="custom",      # "mobilenet" for MobileNetV2
                                            augment=True)       # False for aug=0 experiments
class_weights = du.get_class_weights(PROJECT_DIR)               # cw=1 → model.fit(class_weight=class_weights)
```

After training:

```python
model.save(f"{PROJECT_DIR}/models/customcnn_aug1_cw0.keras")
res = eu.evaluate_model(model, test_ds, name="customcnn")
eu.log_result(PROJECT_DIR, model, res, model_path=f"{PROJECT_DIR}/models/customcnn_aug1_cw0.keras",
              aug=1, cw=0)
```

## Shared rules

| Rule | Value |
|---|---|
| SEED | 42 (`du.set_seed()`) |
| Image | 224×224×3 |
| Split | stratified 70/15/15, `splits/*.csv`. Do not make your own split |
| Preprocessing | handled by the `mode=` parameter: `custom` → `/255`, `mobilenet` → [-1,1], `efficientnet` → [0,255] (normalized inside the model), `resnet` → BGR + mean subtraction |
| Augmentation | applied to train only (`augment=True` does not affect val/test) |
| Test set | used only for the final evaluation. Epochs/LR are chosen on val |
| Main metric | macro-F1 (accuracy is secondary) |
| Inference time | batch=1, 10 warm-up + mean over 100 images, device recorded (`eu.inference_time`) |
| Label format | sparse int → `loss="sparse_categorical_crossentropy"`, `Dense(6, softmax)` |

**Class order:** `cardboard, glass, metal, paper, plastic, trash` (index 0–5, `du.CLASS_NAMES`)

## How model size is measured

`eu.model_size()` measures a clean copy without the optimizer. `.keras` files left from training also hold the Adam state, so they look ~3 times larger (the 982K-parameter model is 11.9 MB on disk, 4.0 MB when clean). In the report, use `size_mb` from `results.csv`, not the file size.

## K2 · Custom CNN template

`02_custom_cnn_template.ipynb` is ready end to end. Steps:
1. The reference CNN (7.45M params) and the lightweight CNN (0.98M params) are compared (aug0/cw0, **val** macro-F1).
2. Four experiments are run with the selected architecture (aug × cw).
3. The test evaluation is run and the results are written to `results.csv`.
4. The best model is saved as `models/customcnn_best.keras`, with a `.json` file next to it (source run, `preprocess_mode`).

First run 2 epochs with `QUICK_TEST = True` to check that the code works, then set it to `False` for the real training. It takes roughly 30–60 min on a T4. The "Comment" and "Report notes" markdown cells are filled in after training.

## K3 · MobileNetV2 template

`03_mobilenetv2_template.ipynb` is ready end to end. Steps:
1. Preprocessing check: an assert fails if the input is not in [-1,1].
2. On the baseline, FE (frozen base, LR 1e-3) and then FT (first 100 layers and all BatchNorm layers frozen, LR 1e-5). The two are compared on val macro-F1.
3. Four experiments are run with the winning phase. If Colab time runs out, the `COMBOS` list can be shortened.
4. The test evaluation is run (both FE and FT baselines are logged) and the results are written to `results.csv`.
5. `models/mobilenetv2_best.keras` and `.json` are saved. The reloaded model is checked to give the same predictions.

If the same model name is logged again in `results.csv`, the old row is updated. Re-running a notebook does not clutter the table.

## 06 · Pretrained comparison (EfficientNetB0 + ResNet50)

The project workflow requires at least **3 pretrained CNNs**. MobileNetV2 is trained in 03, the other two here. Steps:
1. The preprocessing range of each backbone is checked with an assert.
2. For each backbone, FE (frozen base, LR 1e-3) and then FT (BN frozen, LR 1e-5). Layers are unfrozen from `block6a` in EfficientNetB0 and from `conv5` in ResNet50. The epoch limit and callbacks are the same as in 03.
3. The default setting is `COMBOS = [(0, 0)]`, the same as the FE/FT baseline in 03. Add `(1, 1)` if time allows.
4. All runs are tested and written to `results.csv`. `results/pretrained_comparison.csv` collects 3 backbones × FE/FT in one table.
5. The best run on validation is saved as `models/<backbone>_best.keras` + `.json`. Notebook 04 picks these up automatically.

## K4 · Evaluation template

`04_evaluation_template.ipynb` is run after K2 and K3 are done. It does no training and takes a few minutes. Contents:
1. Evaluates the final models (Custom CNN + available pretrained models, up to 4) on the same test set. Writes the results to `results/final_comparison.csv`. Re-measures latency in the same session on both **GPU and CPU**.
2. Plots: macro-F1 of all experiments, size vs macro-F1 scatter (log scale), per-class F1.
3. 95% bootstrap confidence intervals (macro-F1 and trash recall).
4. Aug × CW effect: trash precision and recall per model family.
5. Normalized confusion matrix and two-way confusion rates for similar pairs (glass↔plastic and paper↔cardboard are marked).
6. Error gallery: the 12 most confident wrong predictions, plus a list of files that all models get wrong.
7. Grad-CAM for correct and wrong examples.

The tables and "Comment" cells in the markdown are filled in from the results.

## K5 · Demo template

`05_demo_template.ipynb` is run after K4. Contents:
1. **Upload demo:** a photo is uploaded with `files.upload()` and the top-3 probability charts of the three models (Custom CNN, MobileNetV2, EfficientNetB0) are shown side by side. The EXIF orientation of phone photos is corrected; otherwise the model sees the photo rotated by 90°.
2. **Real-world experiment:** photos go into `real_photos/<class>/`. The comparison with test accuracy is written to `results/real_photos_results.csv`. HEIC is not supported, use JPG.
3. **Controlled background test:** the white background of the test images is replaced with gray, wood and colored texture. The object stays the same, so a drop in performance can be linked directly to the background. ⚠️ The mask may also treat white paper as background, so part of the drop in the paper class may come from the method.
4. **Gradio** (optional, `RUN_GRADIO = True`): creates a shareable browser link.
5. Discussion and Conclusion drafts: the blanks are filled in with the numbers.

## Note: few trash images in the test set

Of the ~137 images in the trash class, only **about 20** are in the test set. A single image therefore changes trash recall by ~5 points. The report must mention this uncertainty when interpreting the effect of class weights / augmentation. If possible, repeat the best settings with 2–3 different seeds.

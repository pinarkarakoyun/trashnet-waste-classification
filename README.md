# Recyclable Waste Classification with Lightweight CNNs (TrashNet)

CS4011 Deep Learning group project. We compare a lightweight Custom CNN trained from scratch with three ImageNet-pretrained CNNs (MobileNetV2, EfficientNetB0, ResNet50) on TrashNet (6 classes). We also measure how class weights and augmentation affect the smallest class, **trash**, and test the models on our own photos and on replaced backgrounds.

## Links

| Item | Link |
|---|---|
| Report | [Google Docs](https://docs.google.com/document/d/1YueESlMUxRjg7QarnIL_WjDSEcgn3FEihBuIHdNWWNw/view) |
| Slides | [Google Slides](https://docs.google.com/presentation/d/15dmJCOkR-qbbs8qgHrFZcDoFBAh1VKtwT9NXmB7zWGQ/view) |
| Demo video (backup for the live demo) | [Google Drive](https://drive.google.com/file/d/1079LAfc5ltCKnjUjOHmp43-g-_GuHBO9/view) |
| Model weights | [Google Drive, `models/`](https://drive.google.com/drive/folders/1wclaaY92MwqO58TTJ82pQQkHTzIq8vmA) |

## Results (test set, 379 images)

| Model | Selected run | Accuracy | Macro-F1 | Trash recall | Params | Size | CPU ms / image |
|---|---|---|---|---|---|---|---|
| Custom CNN | from scratch, aug0/cw0 | 0.829 | 0.809 | 12/21 | 0.98 M | 4.0 MB | 33 |
| MobileNetV2 | fine-tuned, aug1/cw0 | 0.850 | 0.840 | 16/21 | 2.27 M | 9.6 MB | 46 |
| **EfficientNetB0** | fine-tuned, aug0/cw0 | **0.916** | **0.902** | 15/21 | 4.06 M | 17.1 MB | 74 |
| ResNet50 | frozen backbone, aug0/cw0 | 0.902 | 0.899 | 18/21 | 23.6 M | 95.1 MB | 142 |

Each final model was chosen by **validation** macro-F1; the test set was used only once. On 15 photos we took ourselves, the models got only 4–6 right, and replacing the white background with wood lowered the Custom CNN's macro-F1 from 0.81 to 0.25 (notebook 05).

## Repository contents

```
data_utils.py            shared data pipeline: download, duplicate check, split, tf.data, augmentation, class weights
eval_utils.py            shared evaluation: metrics, model size, inference time, results logging
notebooks/
  01_data_pipeline.ipynb          EDA, duplicate removal, stratified split
  02_custom_cnn.ipynb             Custom CNN: architecture choice, aug × class-weight experiments
  03_mobilenetv2.ipynb            MobileNetV2: frozen backbone vs fine-tuning, aug × class-weight experiments
  06_pretrained_comparison.ipynb  EfficientNetB0 and ResNet50, same protocol as 03
  04_evaluation.ipynb             final comparison, confidence intervals, confusion matrices, error gallery, Grad-CAM
  05_demo.ipynb                   upload demo, real-photo test, background test
splits/    train.csv  val.csv  test.csv     the fixed split used by every notebook
results/   results.csv                      all 13 runs
           final_comparison.csv             the 4 final models (table above)
           real_photos_results.csv          real-photo test
           background_test.csv              background test
figures/   all plots used in the report
```

All notebooks are saved with their outputs, so they can be read without running them.

## How to reproduce

1. **Dataset:** TrashNet ([garythung/trashnet](https://github.com/garythung/trashnet), `dataset-resized.zip`, 2,527 images, 6 classes). `du.prepare_data()` downloads it. We removed 3 byte-identical images filed under two classes, leaving 2,524. The split (stratified 70/15/15, seed 42: 1766 / 379 / 379) is in `splits/*.csv`.
2. **Setup:** copy this repository to `MyDrive/TrashNet_Project/` in Google Drive and open the notebooks in Colab (T4 GPU). To run locally instead: `pip install -r requirements.txt` (TensorFlow ≥ 2.15).
3. **Run order:** `01` → `02`, `03`, `06` → `04` → `05`. Each training notebook takes about 30–60 minutes on a T4.
4. **Demo only, no training:** download the four `*_best.keras` files and their `.json` files from the model weights link into `models/`, then run `05_demo.ipynb`.

### Final model weights

The `.keras` files are too large for git. The Drive folder also keeps every experiment run; the final models are:

| File | Model |
|---|---|
| `customcnn_best.keras` | Custom CNN, trained from scratch |
| `mobilenetv2_best.keras` | MobileNetV2, ImageNet weights, fine-tuned |
| `efficientnetb0_best.keras` | EfficientNetB0, ImageNet weights, fine-tuned |
| `resnet50_best.keras` | ResNet50, ImageNet weights, frozen backbone |

The `.json` file next to each model records its source run and the preprocessing it needs.

## Individual contributions

| Member | Role | Main contributions |
|---|---|---|
| Pınar Karakoyun | Coordinator, data pipeline | `data_utils.py`, `eval_utils.py`, notebook 01 (EDA, duplicate check, split), notebook 06 (EfficientNetB0, ResNet50), slides |
| Zehra Ada Özkan | Custom CNN | notebook 02: reference vs lightweight CNN, aug × class-weight experiments |
| Yaren Ertuğrul | MobileNetV2 | notebook 03: frozen backbone vs fine-tuning, aug × class-weight experiments |
| Şevval Bozlar | Evaluation | notebook 04: final comparison, bootstrap CIs, confusion matrices, Grad-CAM |
| Tuğba Akdoğan | Demo, report | notebook 05: upload demo, real-photo and background tests, demo video, report editing |

## Acknowledgements

Dataset: TrashNet by Gary Thung and Mindy Yang (2016). Pretrained backbones: ImageNet weights from `tf.keras.applications`.

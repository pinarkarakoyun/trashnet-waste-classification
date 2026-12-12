# Recyclable Waste Classification with Lightweight CNNs (TrashNet)

Sıfırdan eğitilen hafif bir Custom CNN'i üç pretrained CNN ile (MobileNetV2, EfficientNetB0, ResNet50) TrashNet üzerinde karşılaştırıyoruz (2.527 görüntü, 6 sınıf). Class weighting ve augmentation'ın az örnekli sınıflara (özellikle **trash**) etkisini ölçüyoruz.

**Çalıştırma sırası:** `01` (bir kez) → `02`, `03`, `06` (paralel, ayrı Colab hesapları) → `04` → `05`.

**Teslim: 15 Aralık.** Hocanın workflow'undaki teslim listesi: kod ve notebook'lar, bağımlılıklar ve çalıştırma adımları, dataset kaynağı ve split bilgisi, model ağırlıkları (ya da link), rapor, eğitim eğrileri, karşılaştırma tablosu, örnek tahminler, slaytlar, çalışan demo ve **bireysel katkı tablosu**.

## Klasör yapısı (Drive: `MyDrive/TrashNet_Project/`)

```
data_utils.py          # ortak veri hattı (K1): indirme, split, tf.data, augmentation, class weight
eval_utils.py          # ortak değerlendirme (K4): evaluate_model, model_size, inference_time, log_result
notebooks/
  01_data_pipeline_pinar.ipynb   # EDA + split (bir kez çalıştırılır)
  02_custom_cnn_template.ipynb   # K2: hazır şablon → 02_custom_cnn_<isim>.ipynb olarak kopyalayın
  03_mobilenetv2_template.ipynb  # K3: hazır şablon → 03_mobilenetv2_<isim>.ipynb olarak kopyalayın
  04_evaluation_template.ipynb   # K4: hazır şablon → 04_evaluation_<isim>.ipynb olarak kopyalayın
  05_demo_template.ipynb         # K5: hazır şablon → 05_demo_<isim>.ipynb olarak kopyalayın
  06_pretrained_comparison_template.ipynb  # EfficientNetB0 + ResNet50 (FE → FT), 03 ile aynı protokol
splits/   train.csv  val.csv  test.csv   # HERKES BUNLARI KULLANIR
real_photos/<sınıf>/*.jpg                # K5 gerçek ortam deneyi (ekip çeker)
results/  results.csv                    # her deney = 1 satır
figures/  models/  data/
reference/                               # önceki dönemin notebook'ları (sadece yerel, repoda yok)
```

## Başlangıç (her notebook'un ilk hücresi)

```python
from google.colab import drive; drive.mount("/content/drive")
PROJECT_DIR = "/content/drive/MyDrive/TrashNet_Project"
import sys; sys.path.append(PROJECT_DIR)
import data_utils as du, eval_utils as eu
du.set_seed()

data_root = du.prepare_data(PROJECT_DIR)        # zip'i /content'e açar (~10 sn)
train_ds, val_ds, test_ds = du.get_datasets(PROJECT_DIR, data_root,
                                            mode="custom",      # MobileNetV2 için "mobilenet"
                                            augment=True)       # aug=0 deneyleri için False
class_weights = du.get_class_weights(PROJECT_DIR)               # cw=1 → model.fit(class_weight=class_weights)
```

Eğitimden sonra:

```python
model.save(f"{PROJECT_DIR}/models/customcnn_aug1_cw0.keras")
res = eu.evaluate_model(model, test_ds, name="customcnn")
eu.log_result(PROJECT_DIR, model, res, model_path=f"{PROJECT_DIR}/models/customcnn_aug1_cw0.keras",
              aug=1, cw=0)
```

## Ortak kurallar

| Kural | Değer |
|---|---|
| SEED | 42 (`du.set_seed()`) |
| Görüntü | 224×224×3 |
| Split | stratified 70/15/15, `splits/*.csv`. Kendi split'inizi yapmayın |
| Ön işleme | `mode=` parametresi halleder: `custom` → `/255`, `mobilenet` → [-1,1], `efficientnet` → [0,255] (normalizasyon model içinde), `resnet` → BGR + ortalama çıkarma |
| Augmentation | sadece train'e uygulanır (`augment=True` val/test'i etkilemez) |
| Test seti | sadece final değerlendirmede kullanılır. Epoch/LR seçimi val ile yapılır |
| Ana metrik | macro-F1 (accuracy ikincil) |
| Inference time | batch=1, 10 warm-up + 100 görüntü ortalaması, cihaz not edilir (`eu.inference_time`) |
| Label formatı | sparse int → `loss="sparse_categorical_crossentropy"`, `Dense(6, softmax)` |

**Sınıf sırası:** `cardboard, glass, metal, paper, plastic, trash` (indeks 0–5, `du.CLASS_NAMES`)

## Model boyutu nasıl ölçülüyor

`eu.model_size()` boyutu optimizer'sız temiz bir kopyadan ölçer. Eğitimden kalan `.keras` dosyaları Adam durumunu da içerdiği için ~3 kat büyük görünür (982K parametrelik model dosyada 11.9 MB, temiz hali 4.0 MB). Raporda `results.csv`'deki `size_mb` değerini kullanın, dosya boyutunu değil.

## K2 · Custom CNN şablonu

`02_custom_cnn_template.ipynb` uçtan uca hazır. Akışı şöyle:
1. Referans CNN (7.45M param) ile hafif CNN (0.98M param) karşılaştırılır (aug0/cw0, **val** macro-F1).
2. Seçilen mimariyle 4 deney yapılır (aug × cw).
3. Test değerlendirmesi yapılır ve sonuçlar `results.csv`'ye yazılır.
4. En iyi model `models/customcnn_best.keras` olarak kaydedilir, yanına bir `.json` dosyası (kaynak deney, `preprocess_mode`) yazılır.

Önce `QUICK_TEST = True` ile 2 epoch çalıştırıp kodun çalıştığını görün, sonra `False` yapıp gerçek eğitimi başlatın. T4'te tahminen 30–60 dk sürer. Markdown hücrelerindeki "Yorum" ve "Rapor notları" kısımları eğitimden sonra doldurulacak.

## K3 · MobileNetV2 şablonu

`03_mobilenetv2_template.ipynb` uçtan uca hazır. Akışı şöyle:
1. Ön işleme kontrolü: girdi [-1,1] değilse assert hatası verir.
2. Baseline'da FE (base donuk, LR 1e-3) ve ardından FT (ilk 100 katman ve tüm BatchNorm'lar donuk, LR 1e-5). İkisi val macro-F1 ile karşılaştırılır.
3. Kazanan ayarla 4 deney yapılır. Colab süresi yetmezse `COMBOS` listesi kısaltılabilir.
4. Test değerlendirmesi yapılır (FE ve FT baseline'larının ikisi de loglanır), sonuçlar `results.csv`'ye yazılır.
5. `models/mobilenetv2_best.keras` ve `.json` kaydedilir. Yeniden yüklenen modelin aynı tahmini verdiği kontrol edilir.

`results.csv`'de aynı model adı tekrar loglanırsa eski satır güncellenir. Notebook'u yeniden çalıştırmak tabloyu kirletmez.

## 06 · Pretrained karşılaştırma (EfficientNetB0 + ResNet50)

Hocanın workflow'u en az **3 pretrained CNN** istiyor. MobileNetV2 03'te eğitiliyor, diğer ikisi burada. Akış:
1. Her backbone'un ön işleme aralığı assert ile kontrol edilir.
2. Her backbone için FE (base donuk, LR 1e-3) ve ardından FT (BN donuk, LR 1e-5) yapılır. EfficientNetB0'da `block6a`'dan, ResNet50'de `conv5`'ten itibaren katmanlar açılır. Epoch sınırı ve callback'ler 03 ile aynı.
3. Varsayılan ayar `COMBOS = [(0, 0)]`, yani 03'teki FE/FT baseline'ıyla aynı. Zaman kalırsa `(1, 1)` eklenir.
4. Tüm koşular test edilip `results.csv`'ye yazılır. `results/pretrained_comparison.csv`'de 3 backbone × FE/FT tek tabloda toplanır.
5. Validation'a göre en iyisi `models/<backbone>_best.keras` + `.json` olarak kaydedilir. 04 bunları otomatik alır.

## K4 · Değerlendirme şablonu

`04_evaluation_template.ipynb` K2 ve K3 bittikten sonra çalıştırılır. Eğitim yapmaz, birkaç dakika sürer. İçeriği:
1. Final modelleri (Custom CNN + bulunan pretrained'ler, en fazla 4) aynı test setinde değerlendirir. Sonuçları `results/final_comparison.csv`'ye yazar. Süreleri aynı oturumda **GPU ve CPU'da** yeniden ölçer.
2. Grafikler: tüm deneylerin macro-F1'i, boyut ile macro-F1 scatter (log ölçek), sınıf bazında F1.
3. Bootstrap ile %95 güven aralıkları (macro-F1 ve trash recall).
4. Aug × CW etkisi: trash precision ve recall, model ailesi bazında.
5. Normalize confusion matrix, iki yönlü benzer çift karışma oranları (glass↔plastic, paper↔cardboard işaretli).
6. Hata galerisi: en emin olunan 12 yanlış tahmin. Ayrıca iki modelin birlikte yanıldığı dosyaların listesi.
7. Grad-CAM, doğru ve yanlış örnekler için.

Markdown'daki tablo ve "Yorum" kısımları sonuçlara göre doldurulacak.

## K5 · Demo şablonu

`05_demo_template.ipynb` K4'ten sonra çalıştırılır. İçeriği:
1. **Upload demo:** `files.upload()` ile fotoğraf yüklenir, üç modelin (Custom CNN, MobileNetV2, EfficientNetB0) top-3 olasılık grafiği yan yana gösterilir. Telefon fotoğraflarının EXIF yönü düzeltiliyor; düzeltilmezse model fotoğrafı 90° dönük görür.
2. **Gerçek ortam deneyi:** fotoğraflar `real_photos/<sınıf>/` klasörüne konur. Test doğruluğuyla karşılaştırma `results/real_photos_results.csv`'ye yazılır. HEIC desteklenmez, JPG kullanın.
3. **Kontrollü arka plan testi:** test görüntülerinin beyaz zemini gri, ahşap ve renkli dokuyla değiştirilir. Nesne aynı kaldığı için başarıdaki düşüş doğrudan arka plana bağlanabilir. ⚠️ Maske beyaz kağıdı da arka plan sanabilir, bu yüzden paper sınıfındaki düşüşün bir kısmı yöntemden kaynaklanıyor olabilir.
4. **Gradio** (opsiyonel, `RUN_GRADIO = True`): paylaşılabilir bir tarayıcı linki üretir.
5. Discussion ve Conclusion taslakları: boşluklar sayılarla doldurulacak.

## Dikkat: trash test setinde az

Trash sınıfının ~137 görüntüsünden test setine yalnızca **~20 tane** düşüyor. Yani tek bir görüntü trash recall'unu ~5 puan değiştirir. Class weight / augmentation etkisini yorumlarken bu belirsizlik raporda belirtilmeli. Mümkünse en iyi ayarları 2–3 farklı seed ile tekrarlayın.

# Stereo Görüntülerde Domates ve Hasat Kesim Noktası Tespiti (Görsel Dil Modeli + OpenCV)

Hasat robotu için, stereo kamera çiftinin sol ve sağ görüntülerinde **domatesin merkezini** ve **hasat için kesim noktasını** (meyvenin kendi sapı üzerindeki nokta) bulan Python uygulaması. Görsel analiz bir görsel dil modeline (OpenAI Vision) yaptırılır; model yalnızca yapılandırılmış JSON koordinatları döndürür, tüm çizim ve doğrulama yerelde **OpenCV** ve **Pydantic** ile yapılır.

<p align="center">
  <img src="docs/images/yakin_plan.jpg" width="55%" alt="Tespit edilen merkez ve kesim noktası">
</p>
<p align="center"><sub>Kırmızı: meyve merkezi · Yeşil: kesim noktası (meyvenin sapı / çanak yaprak bölgesi)</sub></p>

## Yaklaşım

```
sol + sağ görüntü ──► OpenCV ile yükle, gerçek W×H oku ──► base64
        │
        ▼
TEK API çağrısı (iki görüntü birlikte; 1 = sol, 2 = sağ, detail = original)
  yapılandırılmış çıktı: Pydantic şeması (StereoDetectionResult)
        │
        ▼
Python'da doğrulama
  - merkez, sınır kutusundan yeniden hesaplanır: c = ((x_min + x_max)/2, (y_min + y_max)/2)
  - görüntü dışındaki kutu / merkez / kesim noktaları reddedilir
  - kesim noktası meyveye yakın olmalı (meyvenin üstünde ek pay tanınır)
        │
        ▼
orijinal pikseller üzerine OpenCV ile işaretleme ──► *_marked.jpg + detections.json
```

- **Model görüntü üretmez, yalnızca koordinat verir.** İşaretleme her zaman orijinal görüntü üzerinde yapılır; koordinatlar orijinal piksel sisteminde (sol üst köşe başlangıç) tutulur, sabit çözünürlük varsayılmaz.
- **Stereo eşleme:** Aynı fiziksel domates sol ve sağ görüntüde aynı `id` ile döner; çıktı şeması ileride derinlik modülü eklenecek şekilde tasarlanmıştır.
- **Kesim noktası kuralları:** Nokta kırmızı meyve kabuğunda değil, meyvenin kendi kısa yeşil sapında (pedicel/çanak) olmalı; uzak dal uçları ve masa yansımaları dışlanır. Bu kurallar, ilk denemelerde noktanın meyvenin üstüne ya da yanlış dal parçasına düşmesi üzerine istem (prompt) iyileştirmeleriyle oluşturuldu.

## Sonuçlar

Aynı sahne üç farklı ışık koşulunda çekildi:

<p align="center">
  <img src="docs/images/isik_testleri.jpg" width="90%" alt="Üç ışık koşulunda sol ve sağ kamera sonuçları">
</p>

| Test | Işık | Güven (sol / sağ) | Merkez sol → sağ (px) | Kesim noktası sol → sağ (px) |
|---|---|---|---|---|
| test1 | Aydınlık | 0,99 / 0,99 | (246, 240) → (328, 258) | (281, 214) → (368, 230) |
| test2 | Karanlık | 0,98 / 0,98 | (246, 244) → (325, 258) | (279, 216) → (358, 230) |
| test3 | Masa lambası | 0,99 / 0,99 | (244, 240) → (325, 258) | (281, 210) → (365, 226) |

- **Işıktan bağımsız tutarlılık:** Aynı sahne için 6 çalıştırmada (3 ışık testi + 3 model karşılaştırması) meyve merkezi sol görüntüde ±2 px, sağ görüntüde ±2 px; kesim noktası sol görüntüde ±4 px, sağ görüntüde ±8 px aralığında kaldı.
- **Stereo:** Sol ve sağ merkezler arasındaki yatay fark (disparite) yaklaşık 80 px. Dikey farkın ~16 px olması, görüntülerin henüz doğrultulmadığını (rectification) gösterir; derinlik hesabından önce stereo kalibrasyon gerekir.

**Hız karşılaştırması** (test1, aynı görüntüler):

| Mod | Model | Süre |
|---|---|---|
| Stereo (2 görüntü tek istekte) | `gpt-5.6-sol` (varsayılan) | ~15 s |
| Stereo | `gpt-5.6-terra` | ~14 s |
| Stereo | `gpt-5.6-luna` | ~13 s |
| Tek görüntü | `gpt-5.6-sol` | ~7 s |
| Tek görüntü | `gpt-5.6-terra` | ~3 s |
| Tek görüntü | `gpt-5.6-luna` | ~5 s |

Sürenin neredeyse tamamı API çağrısıdır; yerel OpenCV işlemleri 50 ms'nin altındadır. Bu nedenle hızlanma dil değiştirmekle değil, model seçimi, ilgi bölgesi (ROI) kırpma veya yerel bir algılama modeliyle sağlanabilir. Koordinat doğruluğu için görüntüler küçültülmeden gönderilir.

## İki uygulama

| Klasör | Amaç |
|---|---|
| [`single_cut/`](single_cut) | Çalışan sistem: meyve merkezi + **tek** kesim noktası |
| [`three_cuts/`](three_cuts) | Deney: merkez + dal üzerinde **üç** aday kesim noktası (sol · orta · sağ) |

`three_cuts`, `single_cut` ile aynı mimariyi kullanır; yalnızca şema, istem ve işaretleme farklıdır.

## Kurulum ve çalıştırma

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r single_cut/requirements.txt
cp .env.example .env                                   # OPENAI_API_KEY değerini girin
```

```bash
python single_cut/src/main.py             # input/left.png + input/right.png → output/
python single_cut/run_batch_tests.py      # test1, test2, test3 → output/testN/
python three_cuts/src/main.py             # üç kesim noktası deneyi
```

Çıktı biçimi (`detections.json`, nesne başına):

```json
{
  "id": 1, "label": "tomato", "confidence": 0.99,
  "bbox": { "x_min": 199, "y_min": 203, "x_max": 294, "y_max": 278 },
  "center": { "x": 246, "y": 240 },
  "stem_point": { "x": 281, "y": 214 },
  "uncertain": false, "stem_uncertain": false
}
```

## Dosyalar

| Dosya | İçerik |
|---|---|
| `src/config.py` | Yollar, model adı, görüntü detayı, işaretleme stili, API anahtarının `.env`'den okunması |
| `src/models.py` | Pydantic şeması: `Point`, `BoundingBox`, `TomatoObject`, `StereoDetectionResult` |
| `src/openai_detector.py` | Stereo tespit istemi ve yapılandırılmış çıktı çağrısı; yedek model desteği |
| `src/image_processor.py` | Görüntü yükleme/kodlama, koordinat doğrulama, OpenCV ile işaretleme |
| `src/main.py`, `run_batch_tests.py` | Tek çalıştırma ve ışık testleri için toplu çalıştırma |
| `test1/`, `test2/`, `test3/` | Aydınlık, karanlık ve masa lambası koşullarında stereo görüntü çiftleri (640×480) |

## Sonraki adımlar

- Stereo kalibrasyon, doğrultma ve üçgenleme ile kesim noktasının 3B konumu
- ROI kırpma ile gecikmenin azaltılması (koordinatlar orijinal görüntüye geri eşlenerek)
- Canlı kamera akışı ve robot kol ile entegrasyon

> API anahtarı yalnızca yerel `.env` dosyasında tutulur ve depoya eklenmez (`.gitignore`).

---

**[Hazal Kara](https://github.com/hazalkara)**

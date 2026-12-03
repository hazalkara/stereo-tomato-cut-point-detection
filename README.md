# Stereo Görüntülerde Domates ve Hasat Kesim Noktası Tespiti (Görsel Dil Modeli + OpenCV)

Hasat robotu için, stereo kamera çiftinin sol ve sağ görüntülerinde **domatesin merkezini** ve **hasat için kesim noktasını** (meyvenin kendi sapı üzerindeki nokta) bulan Python uygulaması. Görsel analiz bir görsel dil modeline (OpenAI Vision) yaptırılır; model yalnızca yapılandırılmış JSON koordinatları döndürür, tüm çizim ve doğrulama yerelde **OpenCV** ve **Pydantic** ile yapılır.

<p align="center">
  <img src="docs/images/yakin_plan.jpg" width="55%" alt="Tespit edilen merkez ve kesim noktası">
</p>
<p align="center"><sub>Kırmızı: meyve merkezi · Yeşil: kesim noktası (meyvenin sapı / çanak yaprak bölgesi)</sub></p>

## Yaklaşım

Uygulama ile görsel dil modeli API'si arasındaki iletişim tek bir istek–yanıt döngüsüdür. Görüntüler bir kez gönderilir, geri yalnızca koordinatlar gelir; geri kalan her adım yereldir.

```mermaid
sequenceDiagram
    autonumber
    participant K as Stereo kamera
    participant U as Uygulama (Python + OpenCV)
    participant A as OpenAI Responses API
    participant D as Doğrulama (Pydantic + kurallar)

    K->>U: sol.png ve sağ.png
    U->>U: OpenCV ile yükle, gerçek W×H oku, base64 kodla
    U->>A: TEK istek - sistem istemi + W×H bilgisi + IMAGE 1 sol + IMAGE 2 sağ (detail original)
    Note over A: Sadece algı - meyve kutusu, kesim noktası, sol-sağ ortak id
    A-->>U: Şemaya bağlı JSON (StereoDetectionResult)
    alt Model hesapta yok
        U->>A: Aynı istek yedek modelle
        A-->>U: Şemaya bağlı JSON
    end
    U->>D: Ham tespitler
    D->>D: Merkezi kutudan yeniden hesapla, görüntü dışını reddet
    D->>D: Kesim noktası asimetrik pencerede mi? Değilse stem_uncertain
    D-->>U: Doğrulanmış tespitler
    U->>U: Orijinal piksellere OpenCV ile işaretle
    Note over U: Çıktı - left_marked.jpg, right_marked.jpg, detections.json
```

Doğrulama kuralları kısaca:
- Merkez sınır kutusundan yeniden hesaplanır: c = ((x_min + x_max)/2, (y_min + y_max)/2).
- Görüntü dışındaki kutu, merkez ve kesim noktaları reddedilir.
- Kesim noktası meyveye yakın olmalıdır; meyvenin üstünde ek pay tanınır.

## Yöntemdeki özgün noktalar

**1. Algı ile geometri ayrımı.** Görsel dil modeli yalnızca *algı* işini yapar: meyveyi bulur, sınır kutusunu ve kesim noktasını seçer. Sayısal ve geometrik her şey yerelde, deterministik olarak yapılır. Modelin döndürdüğü merkez kullanılmaz; merkez sınır kutusundan `round((x_min + x_max)/2), round((y_min + y_max)/2)` ile yeniden hesaplanır. Böylece modelin aritmetik hatası sonuca girmez ve merkez tekrarlanabilir olur. Model görüntü üretmez ve çizim yapmaz; işaretleme her zaman orijinal pikseller üzerinde OpenCV ile yapılır.

**2. İki görüntü tek istekte (ortak stereo bağlam).** Sol ve sağ görüntü, sırası etiketlenerek (`IMAGE 1 — LEFT`, `IMAGE 2 — RIGHT`) aynı istekte gönderilir. Model iki görünümü birlikte gördüğü için aynı fiziksel domatese iki görüntüde aynı `id`'yi verir, yani stereo eşlemeyi kendisi yapar. İstemde örnek bir sol→sağ koordinat çifti verilerek (sağda x'in büyüdüğü bir kayma) beklenen geometri gösterilir. Eşleme belirsizse `id = null` ve `uncertain = true` döner; uydurma eşleşme yerine "bilmiyorum" tercih edilir.

**3. Şemaya bağlı çıktı.** Yanıt serbest metin olarak ayrıştırılmaz. `responses.parse(..., text_format=StereoDetectionResult)` ile doğrudan Pydantic şemasına bağlanır. Şema düzeyinde kurallar vardır: `confidence ∈ [0, 1]`, `x_min < x_max`, `y_min < y_max`, genişlik ve yükseklik > 0. Geçersiz yanıt sessizce kullanılmaz, hata olarak yükselir.

**4. Orijinal piksel koordinat sistemi.** Görüntü boyutları OpenCV ile gerçek dosyadan okunur ve isteme yazılır. Görüntüler `detail = "original"` ile küçültülmeden gönderilir. Modelin bildirdiği W×H gerçek boyutla uyuşmazsa uyarı verilir ve doğrulama gerçek boyuta göre yapılır. Sabit çözünürlük ya da normalize koordinat varsayılmaz.

**5. Asimetrik tolerans penceresi (kesim noktası denetimi).** Kesim noktası meyvenin *üstündeki* sapta olduğu için meyve kutusunun etrafında asimetrik bir pencere tanımlanır: yatayda ±50 px, aşağıda 40 px, yukarıda 90 px. Nokta bu pencerenin dışına düşerse atılmaz, `stem_uncertain = true` olarak işaretlenir. Bu yumuşak bir denetimdir: robot o meyveyi atlayabilir ya da yeniden görüntü alabilir.

**6. İki ayrı belirsizlik bayrağı.** `uncertain` stereo eşlemenin, `stem_uncertain` kesim noktasının güvenilirliğini ayrı ayrı taşır. Meyve doğru bulunmuş ama sapı görünmüyor olabilir; bu durum eşleme hatasından ayrı ele alınabilir.

**7. Hata durumlarından türetilen istem tasarımı.** İlk denemelerde nokta kırmızı kabuğa, uzak dal uçlarına, komşu kurumuş çanaklara ya da masadaki yansımaya düştü. İstem bu hatalara göre yeniden yazıldı:
- **Anatomik tanım:** nokta, meyvenin kendi kısa pedicel/çanak bağlantısında olmalı ve meyvenin üstünden yalnızca ~40 px'e kadar yukarıda aranmalı.
- **Açık "yapma" listesi:** kabuk, uzak düğüm, komşu meyve, boşluk ve yansıma.
- **Öz denetim listesi:** "Yeşil doku mu? Bu meyvenin bağlantısı mı? Kabukta değil mi?" Cevaplardan biri hayırsa model koordinatı düzeltir.
- **Kopmuş meyve için yedek kural:** dal yoksa nokta sap izine konur.

**8. Yalnızca model bulunamazsa yedek model.** Varsayılan model hesapta yoksa (`model_not_found` vb.) belgelenmiş yedek modele geçilir. Zaman aşımı, bağlantı ve HTTP hataları yedekle gizlenmez, ayrı mesajlarla raporlanır.

**9. Üç aday kesim noktası deneyi (`three_cuts`).** Aynı mimariyle her meyve için dal boyunca üç ayrı aday nokta istenir: `cut_left`, `cut_middle` ve `cut_right`. Kısıt `cut_left.x < cut_middle.x < cut_right.x` şeklindedir ve noktalar birbirinden ayrık, yeşil doku üzerinde olmalıdır. `cut_middle` meyvenin doğal hasat bağlantısıdır. Amaç, tek nokta yerine robotun erişebileceği alternatif kesim konumlarını test etmektir.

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

**Sınırlamalar ve notlar**
- `confidence` modelin kendi beyanıdır, kalibre edilmiş bir olasılık değildir. Karar için asıl ölçüt tekrarlanabilirlik (±px) ve belirsizlik bayraklarıdır.
- Testler tek bir sahne ve tek bir meyve üzerindedir. Kalabalık salkım ve örtüşen meyvelerde eşleme henüz denenmedi.
- Görüntüler doğrultulmamış (dikey fark ~16 px). Derinlik için önce stereo kalibrasyon ve rectification gerekir.
- 13–15 s'lik gecikme gerçek zamanlı hasat için yüksektir. Sistem şu haliyle kesim noktası seçimini doğrulayan bir prototiptir.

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

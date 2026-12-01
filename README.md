# Word2Vec ve RNN ile Sonraki Kelime Tahmini (Akıllı Klavye)

Kullanıcı yazarken bir sonraki kelime için en olası 3 öneriyi gösteren, akıllı telefon klavyesinin öneri çubuğuna benzeyen bir sonraki kelime tahmin sistemi.

## Özet

Bu proje, İngilizce bir cümlenin sonraki kelimesini tahmin eden bir dil modeli geliştirir. İki temel NLP tekniği kullanılır: kelimeleri vektör olarak temsil etmek için **Word2Vec**, kelime dizilerini öğrenmek için ise **Tekrarlayan Sinir Ağı (LSTM)**.

Model, WikiText-2 veri seti üzerinde sıfırdan eğitilir. Ön işlemeden sonra 15.000 kelimelik sözlükteki her kelime, Skip-gram Word2Vec modeliyle 100 boyutlu bir vektöre dönüştürülür. Böylece benzer bağlamlarda kullanılan kelimeler birbirine benzer vektörler alır. Bu vektörler 2 katmanlı bir LSTM'in embedding katmanını başlatmak için kullanılır. LSTM önceki 5 kelimeyi okur ve sözlükteki her kelime için bir olasılık üretir. En olası 3 kelime öneri olarak gösterilir.

Model, eğitimde hiç görülmemiş test seti üzerinde top-1, top-3 ve top-5 doğruluk ile perplexity ölçülerek değerlendirilir. İki karşılaştırma yapılır: her zaman en sık kelimeleri öneren basit bir frekans modeli (baseline) ve önceden eğitilmiş vektörlerin katkısını göstermek için Word2Vec olmadan (rastgele embedding'lerle) eğitilen aynı LSTM. Ana metrik top-3 doğruluktur, çünkü klavye aynı anda 3 öneri gösterir ve bir cümle çoğu zaman birden fazla doğru kelimeyle devam edebilir.

Eğitilen model sözlüğü ve ayarlarıyla birlikte kaydedilir. Böylece küçük bir demo uygulaması modeli yeniden eğitmeden yükleyip canlı öneriler verebilir.

**Teknolojiler:** Python, PyTorch, Gensim, Hugging Face Datasets, Matplotlib, Google Colab (GPU), Tkinter (demo uygulaması)

## İş Akışı

1. **Veri seti:** WikiText-2 (Wikipedia makalelerinden ~2M kelime; train / validation / test ayrımlarıyla)
2. **Ön işleme:** küçük harfe çevirme, başlıkları kaldırma, aksanlı harfleri düz ASCII'ye çevirme (`Senjō` → `senjo`), bölünmüş kısaltmaları birleştirme (`game 's` → `game's`), noktalı kısaltmaları tek kelime olarak tutma (`U.S.` → `u.s`), sayıları (`1985`, `19th`, `1990s`, `1,000`) `<num>` token'ı ile değiştirme, paragrafları cümlelere bölme, noktalama işaretlerini kaldırma, tokenization
3. **Sözlük:** en sık geçen 15.000 kelime; nadir kelimeler `<unk>` ile eşlenir. `<num>` girdi bağlamı olarak kullanılır ancak hiçbir zaman önerilmez
4. **Word2Vec:** Gensim ile sıfırdan eğitilen 100 boyutlu Skip-gram embedding'ler
5. **Model:** Embedding katmanı (Word2Vec ile başlatılır) → 2 katmanlı LSTM (256 gizli birim) → Linear + Softmax
6. **Eğitim:** model önceki 5 kelimeyi okuyup sonrakini tahmin eder (cross-entropy loss, Adam optimizer, validation loss iyileşmeyi bıraktığında öğrenme oranı yarıya düşürülür; validation setindeki en iyi epoch saklanır)
7. **Değerlendirme:** test setinde top-1 / top-3 / top-5 doğruluk ve perplexity; frekans baseline'ı ve rastgele başlatılmış embedding'lerle eğitilen aynı LSTM ile karşılaştırma (Word2Vec'in katkısını ölçmek için)
8. **Kaydetme:** eğitilmiş ağırlıklar (CPU üzerinde), sözlük, model ayarları, tokenizer kalıbı ve özel token indeksleri arayüzde kullanılmak üzere `models/model.pt` dosyasına kaydedilir

## Proje Yapısı

```
word2vec-rnn-next-word-prediction/
├── notebooks/
│   └── next_word_prediction.ipynb   tüm kod (Colab çıktılarıyla birlikte)
├── app/
│   ├── app.py                       demo uygulaması (Tkinter)
│   └── predictor.py                 model.pt'yi yükler, metni işler, öneri üretir
├── models/
│   └── model.pt                     eğitilmiş ağırlıklar, sözlük, ayarlar (~25 MB)
├── results/
│   ├── results.txt                  test sonuçları ve örnek tahminler
│   ├── egitim_grafikleri.png        eğitim grafikleri
│   ├── app_1.png                    demo uygulaması ekran görüntüsü
│   └── app_2.png                    demo uygulaması ekran görüntüsü
├── report.pdf                       proje raporu
├── requirements.txt
└── README.md
```

## Çalıştırma

1. `notebooks/next_word_prediction.ipynb` dosyasını Google Colab'da açın.
2. Runtime → Change runtime type → **T4 GPU** seçin.
3. Tüm hücreleri baştan sona çalıştırın.

Son hücre eğitilen modeli `model.pt` olarak kaydeder. Dosyayı indirip `models/` klasörüne koyun.

## Demo Uygulaması

Yazarken sonraki kelime önerilerini gösteren, telefon klavyesinin öneri çubuğuna benzer küçük bir masaüstü uygulaması. Eğitilmiş `models/model.pt` dosyasını CPU üzerinde kullanır ve yalnızca Python, PyTorch ve Tkinter (Python ile birlikte gelir) gerektirir.

```bash
pip install torch
python3 app/app.py
```

- **Öneriler:** en olası 3 (veya 5) kelime metin kutusunun altında görünür ve her tuş vuruşunda güncellenir. Birine tıklayınca metne eklenir.
- **Kelime tamamlama:** bir kelimenin ortasındayken (ör. `in the fi`), aynı modelin tahminleri o harflerle başlayan kelimelere göre filtrelenir (*first*, *final*, *fifth*).
- **3 / 5:** kaç öneri gösterileceğini seçer.
- **Debug:** her önerinin olasılığını kelimenin altında gösterir ve mevcut metin için arka planda neler olduğunu gösteren bir panel açar: token'lar, mod (sonraki kelime veya tamamlama), sözlük id'leriyle birlikte 5 token'lık bağlam penceresi (boş pozisyonlar için `<pad>`, bilinmeyen kelimeler `<unk>` olarak işaretlenir), olasılıklarıyla birlikte en iyi 8 aday (ve yazılan önekle başlayan kelimeler arasındaki payları), gösterilen önerilerin toplam olasılığı ve çıkarım (inference) süresi.

Uygulama metni notebook ile tamamen aynı şekilde işler (sayılar için `<num>`, ASCII harfler, kısaltmalar) ve model tek cümleler üzerinde eğitildiği için bağlam olarak yalnızca mevcut cümleyi kullanır. `<pad>`, `<unk>` ve `<num>` hiçbir zaman önerilmez.

### Örnek Ekran Görüntüleri

**Örnek 1:** *the city is located on the east* → **side** (%37,6), branch, coast, end, wall

![Demo uygulaması - örnek 1](results/app_1.png)

**Örnek 2:** *the album was released in the united states on september and received positive* → **reviews** (%90,3), reception, responses, feedback, response

![Demo uygulaması - örnek 2](results/app_2.png)

Her iki örnekte de 5 öneri modu ve Debug paneli açıktır. Panelde token'lar, son 5 token'lık bağlam penceresi, modelin en olası 8 adayı ve yaklaşık 3–4 ms'lik CPU çıkarım süresi görülmektedir.

Aşağıdaki tüm sayılar, ön işleme v2 ile yapılan ikinci Colab çalıştırmasından gelmektedir (sayılar `<num>` ile değiştirildi, aksanlı harfler ASCII'ye çevrildi, noktalı kısaltmalar tek kelime olarak tutuldu). İlk çalıştırma (v1) *Ön İşleme v1 ve v2* bölümünde özetlenmiştir.

## Veri

| Ayrım | Cümle | Kelime | Eğitim örneği | Atlanan (`<unk>` / `<num>` hedef) |
|---|---|---|---|---|
| Train | 76.071 | 1.708.847 | 1.478.719 | 154.057 (%9,4) |
| Validation | 7.990 | 179.236 | 150.956 | 20.290 (%11,8) |
| Test | 9.288 | 201.638 | 167.532 | 24.818 (%12,9) |

15.000 kelimelik sözlük eğitim metninin %93,8'ini kapsar ve `<num>` 53.014 kez geçer. 15.000 kelimenin 14.998'i bir Word2Vec vektörü aldı. En yakın komşular, vektörlerin anlamlı ilişkiler öğrendiğini gösteriyor; ör. *king → emperor, ruler, henry, edward* ve *war → outbreak, ii, civil, soviet*.

## Eğitim

Colab T4 GPU üzerinde eğitildi: 6 epoch, epoch başına yaklaşık 46 saniye, 6,2M parametre.

![Eğitim grafikleri](results/egitim_grafikleri.png)

| Epoch | Train loss | Val loss | Val perplexity | Val top-1 | Val top-3 |
|---|---|---|---|---|---|
| 1 | 6.447 | 5.813 | 335 | %18,0 | %27,6 |
| 2 | 5.734 | 5.572 | 263 | %19,5 | %29,7 |
| 3 | 5.458 | 5.483 | 241 | %20,1 | %30,5 |
| 4 | 5.289 | 5.440 | 230 | %20,5 | %31,0 |
| 5 | 5.168 | 5.427 | 228 | %20,6 | %31,2 |
| 6 | 5.074 | 5.419 | 226 | %20,7 | %31,4 |

*(Word2Vec + LSTM. Validation loss her epoch'ta iyileştiği için öğrenme oranı 2e-3'te kaldı; 6. epoch'un ağırlıkları kaydedildi.)*

## Sonuçlar

Test seti (167.532 örnek, eğitim sırasında hiç görülmedi):

| Yöntem | Top-1 | Top-3 | Top-5 | Perplexity |
|---|---|---|---|---|
| Frekans baseline | %8,5 | %15,9 | %21,5 | 1066 |
| Rastgele embedding + LSTM | %20,8 | %31,7 | %36,8 | 227 |
| **Word2Vec + LSTM** | **%21,1** | **%32,2** | **%37,4** | **216** |

Hedefi `<unk>` veya `<num>` olan test örnekleri (test setinin %12,9'u) hariç tutulmuştur. Noktalama kaldırıldığı, sözlük 15.000 kelime ve bağlam 5 kelime olduğu için perplexity, yayımlanmış WikiText-2 sonuçlarıyla doğrudan karşılaştırılabilir değildir.

## Örnek Tahminler

| Girdi | Öneriler (olasılık) |
|---|---|
| the united states of | the (%38,4), ireland (%3,0), australia (%1,9) |
| he was born in | the (%19,3), a (%3,3), london (%1,9) |
| the game was released | in (%26,3), on (%25,6), as (%11,9) |
| she is one of the | most (%12,8), best (%7,8), few (%4,0) |
| in the first half of the | season (%19,3), year (%7,5), war (%5,1) |
| the city is located in the | town (%5,7), city (%4,3), village (%3,2) |
| the band released their first | album (%8,4), week (%5,1), single (%4,6) |
| the war ended in | the (%26,0), october (%3,9), a (%3,4) |
| he scored goals in the | first (%14,3), final (%11,1), quarter (%8,0) |

Her adımda en olası kelimeyi seçerek (greedy) cümle tamamlama:

- *the history of the* → book of the book of the book of
- *after the war the* → british government had been destroyed by the british
- *the album was* → released on september on september and the storm

## Ön İşleme v1 ve v2

| | v1 (sayılar silindi) | v2 (`<num>` token'ı) |
|---|---|---|
| Word2Vec + LSTM, test top-1 / top-3 / top-5 | %20,7 / %31,8 / %36,9 | %21,1 / %32,2 / %37,4 |
| Word2Vec + LSTM, test perplexity | 226 | 216 |
| Rastgele embedding + LSTM, test top-3 / perplexity | %31,5 / 233 | %31,7 / 227 |
| En iyi validation loss | 5.453 | 5.419 |
| Eğitim metninde kalan `s` / `th` / `st` / `u` parçalarının sayısı | 2.487 / – / – / – (`th` sözlükteydi ve öneriliyordu) | 606 / 2 / 443 / 246 |
| *first half of the* | season, **th**, year | season, year, war |

v2 tüm metriklerde daha iyidir. İki çalıştırma tam olarak aynı test örnekleri üzerinde ölçülmediği için (v2 ayrıca `<num>` hedeflerini de atlar), doğruluktaki küçük farklar "en az onun kadar iyi" şeklinde okunmalıdır; daha temiz sözlük ve öneriler ise açık bir iyileşmedir.

## Değerlendirme

**Model dili açıkça öğrendi.** Top-3 doğruluk frekans baseline'ının yaklaşık iki katıdır (%32,2'ye karşı %15,9) ve perplexity 1066'dan 216'ya düşer. Kabaca her üç denemenin birinde doğru sonraki kelime 3 öneri arasında, her beş denemenin birinde ise ilk öneridir. Tahminler bağlama uygundur: *released → in / on*, *one of the → most / best / few*, *scored goals in the → first / final / quarter*, *band released their first → album / single*.

**Word2Vec katkı sağlıyor, ama az.** Word2Vec modeli tüm metriklerde rastgele embedding'lerden daha iyidir: top-3'te +0,5 puan ve perplexity 216'ya karşı 227 (−%5). Fark eğitimin başında en büyüktür (1. epoch sonrası val top-3: %27,6'ya karşı %26,8) ve her epoch'ta Word2Vec lehine kalır; yani önceden eğitilmiş vektörler esas olarak öğrenmeyi hızlandırır ve küçük ama kalıcı bir kazanç sağlar. ~1,5M eğitim örneğiyle embedding katmanı iyi vektörleri kendi başına da öğrenebilir; bu da Word2Vec'in katkısını sınırlar. Her iki model de aynı seed ile bir kez eğitildi, bu yüzden farkın büyüklüğü birkaç farklı seed ile doğrulanmalıdır.

**Eğitim sınırına yakın.** Son epoch'larda validation loss çok az iyileşirken (5.427 → 5.419) training loss düşmeye devam ediyor (5.074). Model overfit olmaya başlıyor, dolayısıyla aynı ayarlarla daha fazla epoch az kazanç getirir. Asıl sınırlar 5 kelimelik bağlam ve model boyutudur.

**Kalan zayıflıklar:**
- **Sık geçen fonksiyon kelimeleri baskın:** *the united states of → the* (%38), *he was born in → the*, *the war ended in → the*. Wikipedia metninde çoğu zaman doğrudurlar (ör. "born in the town of"), ancak klavye önerisi olarak pek kullanışlı değiller; beklenen kelime (*america*, bir yıl → `<num>`) ya nadirdir ya da hiç önerilmez.
- **Bazı artık parçalar kalıyor:** `st` (çoğunlukla *St. Louis*'teki gibi *St.*), `s`, `t`, `u`. v1'e göre çok daha nadirler ve örnek önerilerde görülmediler.
- **Bazı tuhaf öneriler:** *their first → week* ("their first week of sales" gibi ifadelerden).
- **Greedy üretim kendini tekrar ediyor** (*book of the book of the …*); her zaman en olası kelimeyi seçmenin bilinen bir zayıflığı. Sampling veya beam search bunu azaltır.

**Olası iyileştirmeler:** daha uzun bağlam kullanmak (ör. 10–20 kelime); daha büyük bir modeli veya daha fazla veriyle eğitmek (ör. WikiText-103); önerileri sıralarken çok sık geçen kelimelerin ağırlığını düşürmek; Word2Vec ve rastgele embedding karşılaştırmasını birkaç seed ile tekrarlamak.

## Yol Haritası

- [x] Proje yapısı
- [x] Notebook: ön işleme, Word2Vec, LSTM, eğitim, değerlendirme, model kaydetme
- [x] Modeli Colab'da eğitmek ve `model.pt` dosyasını `models/` klasörüne indirmek
- [x] Sonuçları ve örnek tahminleri doldurmak
- [x] Ön işlemeyi iyileştirmek (v2): `<num>` token'ı, ASCII harfler, noktalı kısaltmalar
- [x] Ön işleme v2 ile yeniden eğitmek ve sonuçları güncellemek
- [x] Mini demo uygulaması (`app/`): `models/model.pt`'yi yükler, yazarken en iyi 3 / 5 sonraki kelime önerisini gösterir, kelime tamamlama, olasılık gösterimi, debug paneli
- [x] Rapor (`report.pdf`)

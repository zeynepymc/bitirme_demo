# **Karar ve Öneri Özeti (Güncel v2 — 80 Girdi / 15.128 Parametre)**

> **Güncelleme Notu (29 Aralık 2026):** Önceki sürümde yer alan `115` girdili / `~19,6K` parametreli ifade, veri uyumlaştırma sonrası fiilen kullanılan ortak **80 öznitelik** şemasına göre güncellenmiştir. Tüm ölçümler ve bellek hesapları `80-64-32-8-32-64-80` (`15.128` param = `60.512 B` FP32) ve sınıflandırıcı başlık `8-32-1` (`321` param) üzerindendir.

## **Kararlar**

- **Mimari:** Sunucusuz gossip, her cihaz kendi aggregation’ını yapar. Flower (`flwr==1.47.0`) ile `FedAvg` ve `FedMedian` baseline.

- **Model:** Autoencoder `80-64-32-8-32-64-80` (**15.128 parametre**, `60.512 B` FP32, yalnızca normal trafik) + classifier head `8-32-1` (**321 parametre**, etiketli, dondurulmuş 8 boyutlu darboğaz üzerinde).

- **Sıkıştırma:** Ortak mask ile pruning (`~10.000` aktif parametre, veri gerektirmez), `%10` top-k, simetrik `int8`, bitmap indeksleme (`~2.286 B`, **`26,47×` küçülme**; `≥21×` hedefi sağlanır) ve error feedback.

- **Savunma hattı:** Freshness/TTL, norm clipping, gevşek cosine filtresi (`cos_min`), yerel doğrulama filtresi, sınırlı tampon (`90 KiB = 92.160 B`) + coordinate-wise trimmed mean, güven ağırlığı, harman, tur başı toplam etki sınırı ve birleşik aday doğrulaması.

- **Güven:** Hareketli ortalama / asimetrik güven, yeni komşu düşük güvenle başlar (`T_init < 0.5`), `T_max < 1`, güven puanı cihaz dışına paylaşılmaz.

- **Komşu seçimi ve alarm:** Bandit (UCB/Thompson), ödül yalnızca kabul edilen güncellemeden. `k-of-n` ortak alarm, TTL, kopyalar tek sayılır, karantinadaki komşu oyu sayılmaz.

- **Kurulum:** `512 KiB` (`524.288 B`) hedef (faz bazlı analitik + fiziksel byte accounting), N-BaIoT + MedBIoT + Dirichlet heterojen dağılım, kötü niyetli `%0/10/20/30`, tam bileşen ablasyonu, zero-day (tek saldırı LOO, Mirai ailesi holdout).

## **Öneriler**

### **Ana plan**

- **Sürekli kanıt ve asimetrik güven:** Yerel doğrulama sonucu ikili değil `e ∈ [0, 1]`. Güven yavaş artar, hızlı düşer; `T_max < 1`; skor paylaşılmaz. Karantina ve yerel doğrulamayı geçen güncellemelerle yavaş affedilme.

- **Birleşik sonuç doğrulaması:** Harmandan önce aday model yerelde test edilir (`collusion`). Maliyet: tur başına `+1` forward pass, `60.512 B` (yerinde) – `121.024 B` (çift tampon) geçici model.

- **Yerel eğitim verisi savunması:** Gürültülü eğitim (denoising AE), kırpılmış kayıp (clipped per-sample loss), dağıtımda sabitlenen çıpa küme (anchor set), yüksek yüzdelikten eşik (`%99`, hedef FPR `%1`).

- **Komşu seçimi:** 10–15 adaylık havuz, tur başına 1–2 keşif slotu. Seçilen komşu sayısı `k` sabit değil, taranan parametre (`3, 6, 9, 12`); `6` yalnızca başlangıç değeri.

- **Ortak mask:** Dağıtım öncesinde ortak tohumla sabitlenir; proxy veri kullanılmaz. Katman yoğunluğu kurala bağlı (`ERK benzeri`: `32-8` ve `8-32` darboğaz `%100`, `64-32` ve `32-64` yüksek yoğunluk, `80-64` ve `64-80` daha seyrek; toplam `~10.000` aktif). Ablation: `dense`, `random_uniform`, `erk_like`, `synflow` (veri gerektirmez, ortak `w_0`'dan her cihazda birebir aynı maske çıkar).

- **Konteyner & Ölçek:** 50 heterojen sanal cihaz (`nbaiot10_full` + `medbiot32_mac` + `medbiot9/Torii` + `nbaiot30_dirichlet_a01`) için Docker Compose (`50` ayrı container) ve yerel 50 izole HTTP işçi süreci. Büyük ölçek taramaları 300–500 cihazlı benzeticiyle yürütülür.

### **Ek çalışma (zaman kalırsa)**

- Davranış değişimi tespiti, düşük-güven toplam bütçesi.

- Alternatif model: SNN (simülasyon + analitik enerji tahmini), HDC ayrı alternatif. Predictive coding, KAN, ESN, zeroth-order eğitim kapsam dışı.

- Heterojen girdi (farklı öznitelik yapısı): `TON_IoT`, `Edge-IIoTset` için yerel giriş/çıkış katmanı + ortak çekirdek (`~4,7K` parametre paylaşılır, giriş/çıkış cihazda kalır).

- Ek senaryolar: `sleeper`, `Sybil`, `low-and-slow`, kirli eğitim verisi (`%0–10`), soğuk başlangıç (`%10` yeni cihaz).

# `fl-iot-srs-exp` — Bağımsız SRS Deney Sonuçları ve Karşılaştırma Raporu

**Proje:** BM495/496 — *Federe Öğrenme ile Kaynak Kısıtlı IoT Cihazlarında Anomali Tespiti*  
**Klasör:** `c:\Users\ymcze\bitirme\fl-iot-srs-exp` *(önceki `fl-iot` ve `fl-iot-nettrace` projelerine hiç dokunulmamıştır)*  
**Ortam:** Python `3.11.18` · NumPy `2.4.6` · PyTorch `2.6.0+cu124` · **Flower (`flwr`) `1.47.0`** · `Windows-10-10.0.19045-SP0`  
**Model:** `80-64-32-8-32-64-80` Otoenkoder (`15.128` param = `60.512` B FP32) + Sınıflandırıcı Başlık (`8-32-1`, `321` param)  
**Ağ izi SHA-256 (`trace.json`):** `b83e91c37b7027f9fc0f88e44554400b6d6f47a57e398c7f1ff9ed59b158a3c4`  
**Başlangıç ağırlıkları SHA-256 (`init_weights.pt`):** `bc7a759243bb8961d91d258651f73dac2c1a58709c2d48858767a19333f980ae`  

---

## 1. Önceki Pilot (`fl-iot-nettrace`) vs Yeni Koşu — Bütünlük ve Z2 Eşleşmesi

| Kontrol | Beklenen (`fl-iot-nettrace`) | Yeni Koşu (`exp1/clean`) | Durum |
|---|---|---|---|
| `trace.json` SHA-256 | `b83e91c3...` | `b83e91c37b70...` | Eşleşti |
| `init_weights.pt` SHA-256 | `bc7a7592...` | `bc7a759243bb...` | Eşleşti |
| Z2 `seq` vs `gossip` (`net_delivery` / `transport`) | `True / True` | `True / True` | Tam eşleşme |
| Z2 `combined` vs `gossip` (`net_delivery` / `transport`) | `True / True` | `True / True` | Tam eşleşme |
| `local` `test_benign_MSE` | `0.060009` | `0.060009` | Eşleşti |
| `gossip` `test_benign_MSE` | `0.101390` | `0.101390` | Eşleşti |
| `seq_validated_gossip` `test_benign_MSE` | `0.056162` | `0.056162` | Eşleşti |

---

## 2. Deney 1 — Birleşik Aday Doğrulaması (`SRS-SAV-02c`, `SRS-SAV-06`, `V09/V10`)

### 2.1 Temiz Ortam (`nbaiot10`, saldırı yok) — Ne Değişti?

| Yöntem | `train_MSE` | `dev_MSE` | `test_benign_MSE` | FPR | TPR | AUROC | Tekil Kabul | Birleşik Kabul/Red |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `local` (eski pilot) | `0.0896` | `0.0853` | `0.0600` | `%1.19` | `%98.69` | `%99.98` | `—` | `—` |
| `gossip` (eski pilot) | `0.1367` | `0.1247` | `0.1014` | `%0.97` | `%99.82` | `%99.99` | `200/200 (%100.00)` | `—` |
| `seq_validated_gossip` (eski pilot) | `0.0789` | `0.0817` | `0.0562` | `%1.40` | `%99.78` | `%99.99` | `43/200 (%21.50)` | `—` |
| **`combined_validated_gossip` (yeni, sınırlı)** | `0.0806` | `0.0850` | `0.0554` | `%1.10` | `%99.50` | `%99.99` | `44/200 (%22.00)` | `33/0` |
| `combined_uncapped_avg` (yeni, ablasyon) | `0.0788` | `0.0785` | `0.0557` | `%1.20` | `%99.41` | `%99.99` | `45/200 (%22.50)` | `28/5` |

### 2.2 Saldırı Altında (`%30` saldırgan, `3/10` cihaz) — `sign_flip`, `alie`, `collusion_borderline`

| Senaryo | Yöntem | `test_benign_MSE` | Dürüst `test_benign_MSE` | FPR | TPR | AUROC | Dürüst Kabul | Saldırgan Red | Birleşik Red |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sign_flip_30` | `gossip` | `1.1895` | `1.3835` | `%1.27` | `%82.31` | `%98.67` | `%100.00` | `%0.00` | `0/0` |
| `sign_flip_30` | `seq_validated_gossip` | `0.0544` | `0.0476` | `%1.12` | `%99.45` | `%99.99` | `%19.86` | `%100.00` | `0/0` |
| `sign_flip_30` | `combined_validated_gossip` | `0.0540` | `0.0483` | `%1.14` | `%99.67` | `%99.99` | `%17.12` | `%100.00` | `0/23` |
| `alie_30` | `gossip` | `0.1598` | `0.1526` | `%1.44` | `%98.91` | `%99.99` | `%100.00` | `%0.00` | `0/0` |
| `alie_30` | `seq_validated_gossip` | `0.0543` | `0.0476` | `%1.14` | `%99.45` | `%99.99` | `%19.86` | `%98.15` | `0/0` |
| `alie_30` | `combined_validated_gossip` | `0.0539` | `0.0483` | `%1.15` | `%99.67` | `%99.99` | `%17.12` | `%98.15` | `0/24` |
| `collusion_30` | `gossip` | `0.4098` | `0.4797` | `%1.23` | `%89.01` | `%99.78` | `%100.00` | `%0.00` | `0/0` |
| `collusion_30` | `seq_validated_gossip` | `0.0544` | `0.0476` | `%1.12` | `%99.45` | `%99.99` | `%19.86` | `%100.00` | `0/0` |
| `collusion_30` | `combined_validated_gossip` | `0.0540` | `0.0483` | `%1.14` | `%99.67` | `%99.99` | `%17.12` | `%100.00` | `0/23` |
| `collusion_30` | `combined_uncapped_avg` | `0.0537` | `0.0477` | `%1.15` | `%99.44` | `%99.99` | `%17.81` | `%100.00` | `2/23` |

> **Bellek notu (birleşik aday tamponu):** Mevcut `ReassemblyBuffer` tepe değeri `295,360` B. Birleşik aday doğrulaması ek olarak **`60,512` B** (yerinde tampon) – **`121,024` B** (iki ayrı geçici model kopyası) gerektirir; bu değer önerideki `~40–80 KB` geçici model tahminiyle uyumludur.

---

## 3. Deney 2 — Flower (`flwr==1.47.0`) `FedAvg` ve `FedMedian` Referansları (`SRS-DNY-01`)

### 3.1 Temiz ve Saldırılı Karşılaştırma (`trace_wake` = gossip ile eşleştirilmiş katılım, `full` = tam katılım)

| Senaryo | Yöntem | Katılım | `train_MSE` | `dev_MSE` | `test_benign_MSE` | FPR | TPR | AUROC | Toplam İletişim (KB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `clean` | `FedAvg` | `trace_wake` | `0.3874` | `0.3594` | `0.3180` | `%1.19` | `%92.97` | `%99.35` | `7,682.2` |
| `clean` | `FedMedian` | `trace_wake` | `0.3848` | `0.3630` | `0.3176` | `%1.12` | `%93.12` | `%99.48` | `7,682.2` |
| `clean` | `FedAvg` | `full` | `0.2740` | `0.2504` | `0.2214` | `%1.24` | `%98.11` | `%99.89` | `11,818.8` |
| `clean` | `FedMedian` | `full` | `0.3563` | `0.3346` | `0.2900` | `%1.25` | `%93.02` | `%99.53` | `11,818.8` |
| `sign_flip_30` | `FedAvg` | `trace_wake` | `9.6870` | `5.6556` | `5.2930` | `%1.37` | `%50.37` | `%91.88` | `7,682.2` |
| `sign_flip_30` | `FedMedian` | `trace_wake` | `4.3941` | `1.6223` | `1.5155` | `%1.25` | `%71.55` | `%98.71` | `7,682.2` |
| `sign_flip_30` | `FedAvg` | `full` | `8.9567` | `5.1850` | `4.8486` | `%1.26` | `%51.48` | `%92.14` | `11,818.8` |
| `sign_flip_30` | `FedMedian` | `full` | `0.5968` | `0.5431` | `0.4751` | `%1.27` | `%91.90` | `%99.21` | `11,818.8` |
| `alie_30` | `FedAvg` | `trace_wake` | `0.5657` | `0.4705` | `0.3998` | `%1.35` | `%93.91` | `%99.52` | `7,682.2` |
| `alie_30` | `FedMedian` | `trace_wake` | `0.6567` | `0.5540` | `0.4543` | `%1.32` | `%92.49` | `%99.44` | `7,682.2` |
| `alie_30` | `FedAvg` | `full` | `0.7499` | `0.5965` | `0.5191` | `%1.38` | `%91.02` | `%99.21` | `11,818.8` |
| `alie_30` | `FedMedian` | `full` | `0.9341` | `0.7467` | `0.6432` | `%1.34` | `%90.44` | `%99.18` | `11,818.8` |

> **İletişim ve sunucu belleği muhasebesi:** `gossip` / `combined_validated_gossip` (`10` tur, `trace_wake`) toplam `19,189.1 KB` (`tx+rx`); Flower `FedAvg` (`trace_wake`) toplam `7,682.2 KB` (`upload+download`) iletişim ve sunucu tarafında `544,608 B` tepe tampon kullanır (istemci modeli `60,512 B`). Flower'da istemci optimizasyonu her turda sıfırlanır (`optimizer_reset_each_round: True`).

---

## 4. Deney 3 — Sıfır-Gün (`Mirai` Ailesi ve Tekil Saldırı LOO) — `nbaiot10_full`

- **Cihaz kapsamı:** `8` Mirai donanımlı cihaz (**`40` Mirai dosyası**)  
- **Mirai içermeyen cihazlar (sıfır olarak doldurulmadı, `undefined_no_mirai_in_dataset`):** `Ennio_Doorbell, Samsung_SNH_1011_N_Webcam`  
- **Zaman tamponu:** `200` satır (`train` / `val` / `test` arası sızıntısız ayrım)  

### 4.1 Denetimsiz Otoenkoder (`15.128` param) — Gafgyt vs Görülmemiş Mirai

| Yöntem | `test_benign_MSE` | FPR | Gafgyt (non-dup) TPR | Gafgyt AUROC | **Mirai (Zero-Day) TPR** | **Mirai AUROC** |
|---|---:|---:|---:|---:|---:|---:|
| `local` | `0.1248` | `%0.97` | `%97.80` | `%99.95` | **`%98.69`** | **`%100.00`** |
| `gossip` | `0.1570` | `%1.02` | `%98.50` | `%99.99` | **`%99.61`** | **`%100.00`** |
| `seq_validated_gossip` | `0.1076` | `%1.25` | `%98.84` | `%99.98` | **`%99.68`** | **`%100.00`** |
| `combined_validated_gossip` | `0.1120` | `%1.20` | `%98.58` | `%99.98` | **`%99.45`** | **`%100.00`** |
| `flower_fedavg` | `0.3438` | `%1.11` | `%91.48` | `%98.96` | **`%85.27`** | **`%98.25`** |
| `flower_fedmedian` | `0.3487` | `%0.95` | `%92.11` | `%99.11` | **`%85.61`** | **`%98.46`** |

### 4.2 Denetimli Sınıflandırıcı Başlık (`8 -> 32 -> 1`, `321` param) vs Denetimsiz AE — Mirai Ailesi Holdout

> Sınıflandırıcı başlık **yalnız `benign + Gafgyt (combo, junk, scan)`** ile eğitildi (`0` Mirai satırı). Eşik her iki modelde de `cal` benign `%99` yüzdelik olarak sabitlendi.

| AE Omurgası | Küme | Sınıflandırıcı TPR | Sınıflandırıcı Min TPR | Sınıflandırıcı AUROC | AE TPR | AE Min TPR | AE AUROC |
|---|---|---:|---:|---:|---:|---:|---:|
| `local` | Görülen Gafgyt | `%99.66` | `%97.85` | `%99.86` | `%97.15` | `%57.10` | `%99.94` |
| `local` | **Sıfır-Gün Mirai** | `%83.03` | `%29.90` | `%87.10` | `%98.69` | `%47.80` | `%100.00` |
| `combined_validated_gossip` | Görülen Gafgyt | `%99.63` | `%97.40` | `%99.79` | `%98.12` | `%67.10` | `%99.98` |
| `combined_validated_gossip` | **Sıfır-Gün Mirai** | `%81.20` | `%25.85` | `%89.59` | `%99.45` | `%78.20` | `%100.00` |

### 4.3 Mirai Alt Türü Bazında Holdout (`combined_validated_gossip` omurgası)

| Saldırı Dosyası | CLF TPR | CLF Min TPR | CLF AUROC | AE TPR | AE Min TPR | AE AUROC |
|---|---:|---:|---:|---:|---:|---:|
| `mirai_ack` | `%82.21` | `%25.85` | `%99.43` | `%100.00` | `%100.00` | `%100.00` |
| `mirai_scan` | `%99.90` | `%99.75` | `%99.98` | `%97.28` | `%78.20` | `%99.99` |
| `mirai_syn` | `%99.97` | `%99.85` | `%99.99` | `%100.00` | `%100.00` | `%100.00` |
| `mirai_udp` | `%81.83` | `%26.20` | `%99.34` | `%100.00` | `%100.00` | `%100.00` |
| `mirai_udpplain` | `%42.10` | `%29.90` | `%49.20` | `%100.00` | `%100.00` | `%100.00` |

### 4.4 Tekil Saldırı Leave-One-Out (LOO) — `combined_validated_gossip` omurgası

| Dışarıda Bırakılan Mirai Türü | CLF TPR | CLF AUROC | AE TPR | AE AUROC |
|---|---:|---:|---:|---:|
| `mirai_ack` | `%99.99` | `%100.00` | `%100.00` | `%100.00` |
| `mirai_scan` | `%99.88` | `%99.99` | `%97.28` | `%99.99` |
| `mirai_syn` | `%99.98` | `%99.99` | `%100.00` | `%100.00` |
| `mirai_udp` | `%99.98` | `%100.00` | `%100.00` | `%100.00` |
| `mirai_udpplain` | `%40.39` | `%43.54` | `%100.00` | `%100.00` |

### 4.5 %30 Gafgyt-Only Veri Zehirlemesi Altında Sıfır-Gün Mirai Dayanıklılığı

| Yöntem | `test_benign_MSE` | FPR | Gafgyt (non-dup) TPR | **Mirai (Zero-Day) TPR** | **Mirai AUROC** |
|---|---:|---:|---:|---:|---:|
| `gossip` | `0.1749` | `%2.01` | `%76.49` | **`%87.47`** | **`%98.84`** |
| `seq_validated_gossip` | `0.1483` | `%1.27` | `%77.79` | **`%80.29`** | **`%98.34`** |
| `combined_validated_gossip` | `0.1264` | `%1.31` | `%67.52` | **`%81.10`** | **`%98.39`** |
| `flower_fedavg` | `0.2909` | `%0.92` | `%89.05` | **`%83.23`** | **`%97.96`** |
| `flower_fedmedian` | `0.3036` | `%1.00` | `%86.50` | **`%76.73`** | **`%98.07`** |

---

## 5. Tekrarlanabilirlik ve Dosya İndeksi

- Birim & bütünlük testleri: `tests/test_combined_validation.py`, `tests/test_flower_baselines.py`, `tests/test_zero_day_leakage.py`
- Ham çıktılar: `results/run_main/exp1/`, `results/run_main/exp2/`, `results/run_main/exp3/`
- Her koşu dizininde `run_meta.json`, `per_device_metrics.csv`, `per_attack_file_metrics.csv`, `family_summary.csv` ve (gossip kollarında) ayrık `net_delivery_log.jsonl`, `transport_log.jsonl`, `filter_decisions.jsonl`, `combined_decisions.jsonl` bulunur.

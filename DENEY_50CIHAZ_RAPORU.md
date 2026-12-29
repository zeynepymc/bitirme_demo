# `fl-iot-50dev-docker` — 50 Heterojen Sanal Cihaz Tam Karar & Öneri Sonuç Raporu

**Klasör:** `c:\Users\ymcze\bitirme\fl-iot-50dev-docker` *(önceki projelere hiç dokunulmamıştır)*  
**Ortam:** Python `3.11.18` · NumPy `2.4.6` · `Windows-10-10.0.19045-SP0` · Toplam süre: `280.0 sn`  
**Cihaz Filosu (`50` heterojen sanal cihaz, 4 veri seti, 3 botnet ailesi, ortak 80 öznitelik):**  
- `10` × `nbaiot10_full` (fiziksel ticari IoT — `Gafgyt + Mirai`)  
- `32` × `medbiot32_mac` (MAC bazlı emüle — `Mirai`)  
- `5` × `medbiot9` (`Torii` botnet)  
- `3` × `nbaiot30_dirichlet_a01` (aşırı non-IID Dirichlet α=0.1)  
**Ağ izi SHA-256 (`50` cihaz, sıkıştırılmış):** `f5b38c7a31cdf14cfd929ab1b1a76c02e562080e3a1aabd9739d2607eca24554`  

---

## 1. Canlı 50 İzole HTTP İşçi Süreci (Docker Compose Eşdeğeri)

- Sağlıklı açılan ve koordine edilen izole HTTP işçi sayısı: **`50 / 50`**
- Süre (`4` tur): **`1.569 sn`** | Sıkıştırma: **`26.47×`** (`2286 B` paket)
- **Gerçek OS bellek (RSS):** Ortalama **`38.70 MB`** / işçi · Maks **`39.22 MB`** · **50 işçi toplam `1935.1 MB`**
- Tepe birleştirme tamponu (`90 KiB = 92.160 B` sınırı): **`3,486 B`** (`0` eviction)

| Veri Seti Grubu | Cihaz | `test_benign_MSE` | FPR | TPR | AUROC |
|---|---:|---:|---:|---:|---:|
| `medbiot32_mac` | `32` | `11.0372` | `%0.22` | `%71.83` | `%99.84` |
| `medbiot9` | `5` | `236.6874` | `%14.35` | `%80.00` | `%88.61` |
| `nbaiot10_full` | `10` | `1.1384` | `%1.73` | `%87.04` | `%99.27` |
| `nbaiot30_dirichlet_a01` | `3` | `0.4740` | `%8.25` | `%88.00` | `%99.75` |

---

## 2. Sıkıştırma, Ortak Maske (`dense` / `random` / `ERK` / `SynFlow`) ve Error Feedback

| Yapılandırma | Aktif Param | Paket (B) | Küçülme | `test_benign_MSE` | FPR | TPR | AUROC | Tepe Tampon (B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense_fp32` | `15128` | `60512` | **`1.00×`** | `12.1714` | `%2.42` | `%79.06` | `%99.47` | `91,712` |
| `random_10k_int8_noef` | `10000` | `2286` | **`26.47×`** | `38.7912` | `%2.76` | `%70.49` | `%98.64` | `3,486` |
| `random_10k_int8_ef` | `10000` | `2286` | **`26.47×`** | `38.6191` | `%2.72` | `%70.72` | `%98.65` | `3,486` |
| `erk_10k_int8_noef` | `10000` | `2286` | **`26.47×`** | `12.8168` | `%2.46` | `%69.90` | `%99.34` | `3,486` |
| `erk_10k_int8_ef` | `10000` | `2286` | **`26.47×`** | `12.8525` | `%2.25` | `%70.28` | `%99.33` | `3,486` |
| `synflow_10k_int8_noef` | `10000` | `2286` | **`26.47×`** | `13.7517` | `%2.31` | `%70.96` | `%98.68` | `3,486` |
| `synflow_10k_int8_ef` | `10000` | `2286` | **`26.47×`** | `13.4086` | `%2.35` | `%70.95` | `%98.81` | `3,486` |

## 3. Tam `512 KiB` (`524.288 B`) Bellek Muhasebesi (`SRS-KAY-01`)

| Eniyileyici | Eğitim Fazı (B) | Gossip Fazı (B) | Tepe (B) | Kullanım | `512 KiB` İçinde mi? | Boş Alan (B) |
|---|---:|---:|---:|---:|---|---:|
| `adam` | `337,799` | `383,879` | **`383,879`** | `%73.2` | **Evet** | `140,409` |
| `sgd_momentum` | `277,287` | `323,367` | **`323,367`** | `%61.7` | **Evet** | `200,921` |
| `sgd` | `216,775` | `262,855` | **`262,855`** | `%50.1` | **Evet** | `261,433` |

> Python `tracemalloc` tek eğitim adımı tepe ek tahsisi: **`438,835 B`** (yorumlayıcı hariç).  
> `Adam` dahil tüm konfigürasyonlar `90 KiB` tampon sınırıyla `512 KiB` içine **sığmaktadır** (`SGD` en geniş boş alana sahiptir).

## 4. Saldırgan Oranı Taraması (`%0 / %10 / %20 / %30`, 50 Heterojen Cihaz)

| Senaryo | Saldırgan Sayısı | `test_benign_MSE` | Dürüst MSE | FPR | TPR | AUROC | Dürüst Kabul | Saldırgan Red |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sign_flip_0` | `0/50` | `12.8525` | `12.8525` | `%2.25` | `%70.28` | `%99.33` | `%42.45` | `—` |
| `sign_flip_10` | `5/50` | `12.8448` | `11.9009` | `%2.26` | `%70.44` | `%99.38` | `%41.26` | `%32.47` |
| `sign_flip_20` | `10/50` | `12.7499` | `14.6547` | `%2.22` | `%71.66` | `%99.27` | `%40.37` | `%27.51` |
| `sign_flip_30` | `15/50` | `12.8811` | `9.1282` | `%2.33` | `%71.24` | `%99.16` | `%40.79` | `%26.52` |
| `alie_0` | `0/50` | `12.8525` | `12.8525` | `%2.25` | `%70.28` | `%99.33` | `%42.45` | `—` |
| `alie_10` | `5/50` | `12.8667` | `11.9237` | `%2.35` | `%70.56` | `%99.28` | `%41.35` | `%42.21` |
| `alie_20` | `10/50` | `12.6300` | `14.4957` | `%2.31` | `%71.62` | `%99.30` | `%41.63` | `%41.08` |
| `alie_30` | `15/50` | `12.6238` | `8.7571` | `%2.40` | `%71.75` | `%99.28` | `%42.17` | `%45.45` |
| `collusion_borderline_0` | `0/50` | `12.8525` | `12.8525` | `%2.25` | `%70.28` | `%99.33` | `%42.45` | `—` |
| `collusion_borderline_10` | `5/50` | `12.8619` | `11.9209` | `%2.23` | `%70.33` | `%99.29` | `%42.00` | `%58.06` |
| `collusion_borderline_20` | `10/50` | `12.5598` | `14.4112` | `%2.24` | `%70.76` | `%99.33` | `%41.56` | `%60.54` |
| `collusion_borderline_30` | `15/50` | `12.5354` | `8.6227` | `%2.38` | `%71.10` | `%99.36` | `%42.92` | `%59.19` |

## 5. Tam Bileşen Ablasyonu (`SRS-DNY-05`, `%30` Saldırgan = `15/50` Cihaz)

### 5.1 `sign_flip` (%30)

| Aşama | `test_benign_MSE` | Dürüst MSE | FPR | TPR | AUROC | Saldırgan Red | Birleşik Red |
|---|---:|---:|---:|---:|---:|---:|---:|
| `local_only` | `12.5622` | `8.6108` | `%2.28` | `%71.48` | `%99.44` | `—` | `0` |
| `gossip_no_def` | `104.9021` | `140.5168` | `%2.20` | `%89.70` | `%96.57` | `%0.00` | `0` |
| `plus_clip` | `16.0879` | `13.6954` | `%2.26` | `%72.56` | `%98.05` | `%0.00` | `0` |
| `plus_cosine` | `13.3787` | `9.8386` | `%2.25` | `%73.47` | `%98.66` | `%26.10` | `0` |
| `plus_single_val` | `12.4844` | `8.5610` | `%2.25` | `%73.48` | `%99.28` | `%27.14` | `0` |
| `plus_combined_val` | `12.4844` | `8.5610` | `%2.25` | `%73.48` | `%99.28` | `%27.14` | `0` |
| `plus_trimmed_mean` | `12.5266` | `8.6050` | `%2.31` | `%72.66` | `%99.34` | `%27.35` | `1` |
| `plus_trust_quar` | `12.5306` | `8.6093` | `%2.31` | `%72.44` | `%99.33` | `%27.97` | `1` |
| `full_bandit_ucb` | `12.4637` | `8.5220` | `%2.28` | `%71.64` | `%99.34` | `%25.53` | `1` |
| `full_bandit_thompson` | `12.8811` | `9.1282` | `%2.33` | `%71.24` | `%99.16` | `%26.52` | `1` |

### 5.2 `alie` (%30)

| Aşama | `test_benign_MSE` | Dürüst MSE | FPR | TPR | AUROC | Saldırgan Red | Birleşik Red |
|---|---:|---:|---:|---:|---:|---:|---:|
| `local_only` | `12.5622` | `8.6108` | `%2.28` | `%71.48` | `%99.44` | `—` | `0` |
| `gossip_no_def` | `71.5251` | `92.8777` | `%1.98` | `%74.67` | `%96.70` | `%0.00` | `0` |
| `plus_clip` | `16.3149` | `14.0135` | `%2.39` | `%71.97` | `%97.97` | `%0.00` | `0` |
| `plus_cosine` | `15.3808` | `12.6902` | `%2.31` | `%72.60` | `%98.10` | `%40.29` | `0` |
| `plus_single_val` | `12.6706` | `8.8186` | `%2.28` | `%72.60` | `%99.25` | `%41.54` | `0` |
| `plus_combined_val` | `12.6631` | `8.8077` | `%2.28` | `%72.62` | `%99.27` | `%41.54` | `3` |
| `plus_trimmed_mean` | `12.7434` | `8.9205` | `%2.22` | `%72.38` | `%99.41` | `%42.38` | `2` |
| `plus_trust_quar` | `12.7413` | `8.9196` | `%2.21` | `%72.43` | `%99.41` | `%43.22` | `2` |
| `full_bandit_ucb` | `12.6330` | `8.7625` | `%2.21` | `%72.76` | `%99.41` | `%38.64` | `2` |
| `full_bandit_thompson` | `12.6238` | `8.7571` | `%2.40` | `%71.75` | `%99.28` | `%45.45` | `3` |

## 6. Bandit Komşu Seçimi (`UCB` vs `Thompson`, Havuz `15`, `2` Keşif Slotu, `k = 3, 6, 9, 12`)

| Mod & `k` | `test_benign_MSE` | FPR | TPR | AUROC | Dürüst Kabul | Saldırgan Red |
|---|---:|---:|---:|---:|---:|---:|
| `ucb_k3` | `12.4926` | `%2.27` | `%73.59` | `%99.44` | `%40.24` | `%31.03` |
| `ucb_k6` | `12.4988` | `%2.28` | `%71.54` | `%99.36` | `%39.31` | `%26.91` |
| `ucb_k9` | `12.5494` | `%2.30` | `%71.47` | `%99.24` | `%39.18` | `%27.08` |
| `ucb_k12` | `12.6503` | `%2.30` | `%70.48` | `%99.23` | `%39.50` | `%29.93` |
| `thompson_k3` | `12.6800` | `%2.44` | `%71.45` | `%99.26` | `%38.61` | `%30.38` |
| `thompson_k6` | `12.7499` | `%2.22` | `%71.66` | `%99.27` | `%40.37` | `%27.51` |
| `thompson_k9` | `12.5312` | `%2.36` | `%71.13` | `%99.24` | `%38.70` | `%29.45` |
| `thompson_k12` | `12.6447` | `%2.31` | `%70.77` | `%99.25` | `%38.84` | `%30.07` |

## 7. Yerel Kirli Eğitim Verisi Savunması (`SRS-SAV-07`: Gürültülü Eğitim + Kırpılmış Kayıp + Çıpa Küme)

| Kirli Oran & Savunma | `test_benign_MSE` | FPR | TPR | AUROC |
|---|---:|---:|---:|---:|
| `dirty0_off` | `12.8525` | `%2.25` | `%70.28` | `%99.33` |
| `dirty0_on_full` | `13.2005` | `%2.92` | `%73.39` | `%99.01` |
| `dirty5_off` | `12.1955` | `%2.10` | `%53.94` | `%98.94` |
| `dirty5_on_full` | `13.0490` | `%2.23` | `%56.09` | `%98.75` |
| `dirty10_off` | `11.8177` | `%2.25` | `%46.61` | `%98.35` |
| `dirty10_on_full` | `13.2705` | `%2.11` | `%48.35` | `%97.94` |

## 8. `k-of-n` Ortak Alarm (`SRS-ALR-01`, `%30` Sahte Alarm Saldırganı, TTL + Kopya Tekilleştirme + Karantina)

| `k` Eşiği | Saldırı Onay TPR | Yanlış Alarm FPR | Düşen TTL | Düşen Kopya | Düşen Karantina |
|---:|---:|---:|---:|---:|---:|
| `k=2` | **`%100.00`** | **`%20.00`** | `8` | `26` | `139` |
| `k=3` | **`%100.00`** | **`%0.00`** | `8` | `30` | `141` |
| `k=4` | **`%100.00`** | **`%0.00`** | `8` | `32` | `120` |

---

## 9. Docker Compose Kurulumu (D: Diski Hazır)

- `Dockerfile` (hafif `python:3.11-slim` + saf NumPy), `docker-compose.yml` (**50 servis `iot-dev-00..49` + `coordinator`**) ve `scripts/run_docker_50.ps1` hazırdır.
- Docker Desktop `D:` diskine kurulduktan sonra `.\scripts\run_docker_50.ps1` komutu aynı protokolü 50 gerçek Linux container'ı içinde çalıştırır.

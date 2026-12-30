# P0 Kapanış ve P1 Analiz Raporu (Linux Dual-Boot)

**Tarih:** 29 Aralık 2026  
**Ortam:** Ubuntu 26.04 LTS (`7.0.0-48-generic`, `16` CPU, `30 GiB` RAM) · Docker `29.1.3` · Docker Compose `2.40.3` · Python `3.11.18` (`.venv`)  
**Veri:** `/dev/nvme0n1p6` → `/mnt/d` (**salt-okunur `ro`**; hiçbir `.npz` veya `meta.json` dosyasına yazılmadı)  
**Mimari Kurallar:** `SRS-ICI-02`, `SRS-DNY-03`, AST RNG hijyeni (`iot50/*.py`) ve LF satır sonları eksiksiz korundu.

---

## 1. P0 Kapanış Özeti (`docker_50dev_stats.txt` + `docker_mesh_summary.json`)

- **Container sayısı:** `50/50` gerçek Linux container (`iot-dev-00..49`) + `iot-coordinator` (`52` satır: başlık + `51` container)
- **Docker cgroup bellek (`results/docker_50dev_stats.txt`):**
  - `iot-dev-*` (50 container): min **`23.79 MiB`**, ort **`34.56 MiB`**, medyan **`30.81 MiB`**, maks **`56.52 MiB`** (`< 128 MiB`), toplam **`1.727,93 MiB`**
  - `iot-coordinator`: **`81.08 MiB`**, CPU `%80.79`
  - `iot-dev-*` CPU%: min `%0.21`, ort **`%9.11`**, maks `%11.79`
- **Protokol metrikleri (`5` tur, `2.048 sn`):** `erk_like` (`10.000` aktif), sıkıştırma **`26.471×`** (`2.286 B`), tepe tampon **`3.486 B`** (`≤ 92.160 B`, `0` eviction), genel `AUROC=%98.88`, `TPR=%70.65`, `FPR=%2.71`.
- **Düzeltilen altyapı sorunları:**
  - `scripts/generate_compose.py` ve `docker-compose.yml`: 50 `PROFILE_JSON` satırındaki YAML `ScannerError` tırnaklama hatası giderildi.
  - `Dockerfile`: `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` eklendi.

---

## 2. P1.2 — `medbiot9` (Torii) Ölçek Anomalisi İncelemesi

Salt-okunur `meta.json` ve `.npz` bölmeleri incelendiğinde `medbiot9`'daki yüksek MSE'nin **üç birleşik nedeni** saptandı:

1. **İki baskın uç sütun (`col 39` ve `col 79`; ikincil `col 36`/`col 76`):**  
   `scaler` içinde `iqr_min=0.01` tabanına çarpan sütun yoktur (`0/80`), ancak `medbiot9`'da `iqr_p10=0.0146` gibi küçük ölçekleyiciler nedeniyle ham dağılımda seyrek uç noktalar `|x| = 230–586.72` aralığına fırlamaktadır. MSE kareli hata kullandığı için tek bir `485`'lik değer kaybı binlerce kat şişirir.
2. **Bölmeler arası kronolojik kayma (drift):**  
   - `torii_lock`: `train mean_sq=0.64` iken `dev mean_sq=2660.12` (`%24.2` satır `|x| > 50`), `cal`/`test_benign` ise `0.28`.
   - `torii_switch`: `cal`/`dev mean_sq=0.27`, `test_benign mean_sq=666.34` (`%19.5` satır `|x| > 50`, `col 39/79 max=474.15`).
   - `torii_fan`: `dev mean_sq=0.29`, `test_benign mean_sq=277.44` (`%38.8` satır `|x| > 50`).
3. **`torii_raspberry2` ölçek terslenmesi:**  
   `train/dev/cal/test_benign` satırlarının **`%95.8–%99.8`'inde `|x| > 50`** (`mean_sq ≈ 10.189–10.880`), buna karşın `test_attack` daha küçük ölçektedir (`mean_sq = 2.393`).

| Veri Seti Grubu | Cihaz | `dev mean_sq` | `cal mean_sq` | `test_benign mean_sq` | `test_attack mean_sq` | `test_benign` satır `|x|>50` |
|---|---:|---:|---:|---:|---:|---:|
| `nbaiot10_full` | `10` | `6.52` | `6.12` | `5.08` | `54.08` | `%2.55` |
| `nbaiot30_dirichlet_a01` | `3` | `2.53` | `1.50` | `1.85` | `36.25` | `%0.00` |
| `medbiot32_mac` | `32` | `0.45` | `134.47` | `10.33` | `16.712.91` | `%0.99` |
| **`medbiot9` (Torii)** | **`5`** | **`2.672.80`** | **`2.149.78`** | **`2.364.77`** | **`1.768.17`** | **`%31.60`** |

> **Raporlama kuralı:** `medbiot9` (`5` cihaz) ve diğer `45` cihaz (`non_medbiot9_45`) aşağıda hem birlikte hem ayrı raporlanmıştır.

---

## 3. P1.3 — Yalnız `dev` Bölmesinde Savunma Eşiği Optimizasyonu

- **Sızıntı yasağı:** Seçim adımı (`14` aday × `3` saldırı = `42` koşu, `6` tur) **yalnız `dev_mse`, `honest_accept_rate` ve `attacker_reject_rate`** metriklerini gördü; `test_benign`, `test_attack`, `FPR`, `TPR`, `AUROC` seçim sırasında okunmadı.
- **Seçim kuralı:** `mean_dev_mse <= 1.02 * baseline_dev_mse` (`53.27`) ve `mean_honest_accept_rate >= 0.18` kısıtı altında en yüksek ortalama saldırgan reddi.
- **Kazanan (`c00_t10_r05_q22`):** `cos_min=0.00`, `clip_tau=10.0`, `rel_tol=0.05`, `combined_rel_tol=0.05`, `quarantine_enter=0.22`, `quarantine_exit=0.27`.

### Tek Seferlik Held-Out `test` Karşılaştırması (`baseline` vs `c00_t10_r05_q22`)

| Yapılandırma | Senaryo (`%`) | `MSE` (50) | Dürüst `MSE` | `TPR` | `FPR` | `AUROC` (50) | `non_medbiot9` (45) `AUROC` | `medbiot9` (5) `AUROC` | Saldırgan Red |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | `none` (`0`) | `12.85` | `12.85` | `%70.28` | `%2.26` | `%99.33` | `%99.70` | `%95.95` | `—` |
| `dev_winner` | `none` (`0`) | **`12.63`** | **`12.63`** | **`%72.06`** | **`%2.24`** | **`%99.44`** | `%99.70` | **`%97.13`** | `—` |
| `baseline` | `sign_flip` (`30`) | `12.88` | `9.13` | `%71.24` | `%2.33` | `%99.16` | `%99.74` | `%93.92` | `%26.52` |
| `dev_winner` | `sign_flip` (`30`) | **`12.63`** | **`8.78`** | **`%73.87`** | **`%2.30`** | **`%99.44`** | `%99.70` | **`%97.13`** | **`%88.25`** |
| `baseline` | `alie` (`30`) | `12.62` | `8.76` | `%71.75` | `%2.40` | `%99.28` | `%99.71` | `%95.36` | `%45.45` |
| `dev_winner` | `alie` (`30`) | **`12.51`** | **`8.58`** | **`%74.02`** | **`%2.26`** | **`%99.44`** | `%99.70` | **`%97.13`** | **`%78.96`** |
| `baseline` | `collusion` (`30`) | `12.54` | `8.62` | `%71.10` | `%2.38` | `%99.36` | `%99.71` | `%96.16` | `%59.19` |
| `dev_winner` | `collusion` (`30`) | `12.57` | `8.67` | **`%73.11`** | `%2.51` | **`%99.44`** | `%99.70` | **`%97.13`** | **`%83.55`** |

> **Ödünleşim notu:** `cos_min=0.00` sıkılaştırması ortalama dürüst kabul oranını `%42.0 → %19.7` bandına çekti; ancak aşırı non-IID 50-cihaz filosunda bu seçicilik **hem saldırgan reddini `%43.7 → %83.6` ortalamasına taşıdı hem de `TPR`, `AUROC` ve `medbiot9` kararlılığını iyileştirdi**.

---

## 4. P1.1 — Saldırılı 50-Süreç HTTP & Docker Mesh Altyapısı

- **`iot50/container_worker.py`:** `quarantine_enter`/`quarantine_exit` yapılandırması, isteğe bağlı `post_b64`, yerel `per_peer` ve `quarantined_peers` telemetrisi eklendi (`SRS-ICI-02` korundu — işçi hiçbir zaman saldırgan kimliği almaz).
- **`iot50/local_50proc_runner.py` & `iot50/cli.py`:** `run-live-50` ve `run-docker-mesh` komutlarına `--attack-type`, `--attacker-ratio`, `--cos-min`, `--clip-tau`, `--rel-tol`, `--combined-rel-tol`, `--quarantine-enter`, `--quarantine-exit`, `--alarm-k` ve canlı `k-of-n` alarm değerlendirmesi eklendi.
- **Canlı 50-süreç HTTP doğrulaması (`sign_flip`, `%30`, `5` tur, `c00_t10_r05_q22`):**
  - Sağlıklı işçi: **`50/50`**, süre **`1.73 sn`**, RSS ort **`62.61 MB`**
  - Dürüst kabul: **`%20.46`**, saldırgan red: **`%86.59`**, `AUROC`: **`%99.19`**
  - Cihaz başına ortalama yerel karantina: **`15.88`**
  - **Yerel karantina ile `k-of-n` alarm bulgusu (gerçekçi kısıt):**

| `k` | Saldırı Onay `TPR` | Yanlış Alarm `FPR` | Düşen TTL | Düşen Kopya | Düşen Karantina |
|---:|---:|---:|---:|---:|---:|
| `k=2` | `%85.00` | `%85.00` | `8` | `25` | `157` |
| `k=3` | `%85.00` | `%55.00` | `8` | `28` | `163` |
| `k=4` | `%75.00` | `%25.00` | `8` | `31` | `172` |

> **Önemli tez bulgusu:** Önceki sentetik `alarm.py` testinde `%85` küresel karantina kâhini varsayıldığı için `k=3/4`'te `FPR=%0.00` elde ediliyordu. Yalnız `5` seyrek gossip turu sonrasında her cihazın kendi yerel karantina kümesiyle çalışıldığında (`SRS-SAV-04`), henüz hiç gözlemlenmemiş saldırganlar o cihazın karantinasında olmadığı için `k=3` yanlış alarmı `%55`'e, `k=4` `%25`'e geriler. Daha fazla tur veya daha yüksek `k`/kalıcı yerel itibar gereklidir.

### 50 Gerçek Linux Docker Container'ında 4 Senaryoyu Çalıştırma
```bash
cd /home/zeynep/Downloads/bitirme_demo-main
sudo bash scripts/run_docker_50_attacks.sh /mnt/d/fliot_data/processed
```
Çıktılar `results/docker_50dev_attacks/{clean,sign_flip_30,alie_30,collusion_borderline_30}/docker_mesh_summary.json` ve `results/docker_50dev_attacks_stats.txt` altına kaydedilir.

Ham özet veri: [p1_summary.json](file:///home/zeynep/Downloads/bitirme_demo-main/results/p1_analysis/p1_summary.json).

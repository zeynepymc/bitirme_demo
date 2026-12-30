# HANDOVER — Windows → Linux Dual-Boot Devir Belgesi (`BM495/496 FL-IoT`)

**Tarih:** 30 Aralık 2026 (Linux Nihai Sürüm Tamamlandı & Push Edildi)  
**Proje:** BM495/496 — *Federe Öğrenme ile Kaynak Kısıtlı IoT Cihazlarında Anomali Tespiti* (Gazi Üniversitesi)  
**Ekip:** Kerem Kapısız · Zeynep Yamaç · Mehmet Arhan Efe · **Danışman:** Dr. Muhammet Ünal  
**GitHub Repo:** `https://github.com/zeynepymc/bitirme_demo.git` (branch: `main`)

> **Güncel Durum (30 Aralık 2026):** Linux tarafındaki P0, P1 ve P2 maddelerinin tamamı, 50 gerçek Linux Docker container'ında 6 senaryo (Temiz, `%30 sign_flip` savunma kapalı/açık, `%30 alie`, `%30 sleeper`, `%30 collusion_borderline`), `medbiot9` (Torii) `train`-bazlı normalizasyon (`MSE 57,34 → 0,12`), `10 → 50 → 300 → 500` ölçek taraması, 8 yayın kalitesinde grafik (`presentation_figures/`) ve canlı jüri demo paneli (`dashboard/` + `scripts/run_jury_demo.sh`) **tamamlandı ve `main` dalına push edildi**.  
> Windows tarafında `git pull origin main` ile tüm raporlara ([docs/LINUX_FINAL_RAPORU.md](docs/LINUX_FINAL_RAPORU.md)), grafiklere ve dashboard'a hemen erişilebilir.

---

## 1. Hızlı Jüri Demosu & Windows'ta İnceleme

```bash
# Linux'ta canlı 50 Docker container + http://localhost:8500 paneli:
bash scripts/run_jury_demo.sh /mnt/d/fliot_data/processed

# Windows'ta güncel çıktıları çekmek için:
git pull origin main
python dashboard/server.py   # Replay modunda gerçek kayıtlı koşularla açılır
```

---

## 2. Mimari Sabitler ve Güncel Model Bilgisi

| Kalem | Değer |
|---|---|
| Ortak öznitelik şeması | **`80` girdi** (`ALIGNED_80_COLS`; eski belgedeki `115` girdi güncellenmiştir) |
| Otoenkoder (AE) | **`80-64-32-8-32-64-80`**, **`15.128` parametre**, **`60.512 B` (FP32)** |
| Sınıflandırıcı başlık (`ClassifierHead`) | **`8-32-1`**, **`321` parametre** (dondurulmuş `8` boyutlu darboğaz üzerinde) |
| Container içi eğitim motoru | **Saf NumPy FP32** (`iot50/numpy_ae.py`) — `Adam`, `SGD-momentum`, `SGD` destekler; PyTorch `nn.Sequential` + `Adam` ile **`< 1e-5`** sayısal eşdeğerlik testlidir |
| Canlı işçi belleği | Ortalama **`38,70 MB` RSS / işçi** (50 işçi ≈ **`1,93 GB`** RAM; PyTorch olsa `~18–22 GB` tüketirdi) |
| Sıkıştırma | Veri gerektirmeyen ortak maske (`~10.000` aktif) + `%10` top-k + simetrik `int8` + bitmap + Error Feedback = **`2.286 B`** (**`26,47×` küçülme**, `2` parça × `1.200 B`) |
| Birleştirme tamponu | Sert üst sınır **`90 KiB` (`92.160 B`)** (`BoundedReassemblyBuffer`, eviction + drop destekli) |
| `512 KiB` (`524.288 B`) bellek hedefi | Tüm eniyileyiciler sığar: `Adam=383.879 B (%73,2)`, `SGD-m=323.367 B (%61,7)`, `SGD=262.855 B (%50,1)` |
| Rastgelelik izolasyonu | 5 tam sayılı `np.random.SeedSequence([root, stream, a, b, c])` (`iot50/rng_streams.py`); global `random`, `np.random.*`, `torch.manual_seed` ve Python `hash()` **yasaktır** (AST testiyle doğrulanır) |
| Flower sürümü (`fl-iot-srs-exp`) | `flwr==1.47.0` (`FedAvg` ve `FedMedian`) |

---

## 3. Klasör Haritası (Windows vs GitHub)

| Klasör / Dosya | Konum | GitHub (`bitirme_demo.git`) İçinde mi? | Açıklama |
|---|---|---|---|
| `fl-iot/` | Windows `C:\Users\ymcze\bitirme\fl-iot` | Hayır (korundu, dokunulmadı) | İlk temel proje & veri adaptörleri |
| `fl-iot-nettrace/` | Windows `C:\Users\ymcze\bitirme\fl-iot-nettrace` | Hayır (korundu, dokunulmadı) | Değişmez ağ izi (`Z1/Z2/Z3/M7`) referans pilotu |
| `fl-iot-srs-exp/` | Windows `C:\Users\ymcze\bitirme\fl-iot-srs-exp` | Raporu `docs/SRS_EXP_DENEY_SONUCLARI_RAPORU.md` içinde | Deney 1 (birleşik aday), Deney 2 (Flower `FedAvg`/`FedMedian`), Deney 3 (Sıfır-gün `Mirai` + `ClassifierHead` holdout/LOO) |
| **`fl-iot-50dev-docker/`** | Windows + GitHub kökü | **EVET (ana repo içeriği)** | 50 heterojen cihaz + Docker Compose + sıkıştırma/maske/EF + `90 KiB` / `512 KiB` + kosinüs + trimmed mean + sürekli kanıt/asimetrik güven/karantina + bandit (UCB/Thompson) + kirli veri savunması + `k-of-n` alarm |
| `Karar_ve_Oneri_Ozeti_guncel_v2.md` | Windows kök + repo `docs/` | **EVET (`docs/`)** | `80` girdi / `15.128` param güncel karar ve öneri özeti |
| `D:\fliot_data\processed\*` | Windows `D:` NTFS diski | Hayır (büyük veri) | **Salt-okunur** işlenmiş `.npz` veri setleri (`174,78 GB` boş alan olan `D:` diskinde) |

> **Önemli Windows notu:** `C:` diskinde yalnızca **`4,94 GB`** boş alan olduğu için Docker Desktop Windows'a kurulmadı; kullanıcı Linux dual-boot ortamına geçme kararı aldı. Windows'ta `D:\Docker*` klasörü oluşturulduysa silinebilir.

---

## 4. Veri Setleri ve 50 Heterojen Sanal Cihaz Filosu

Tüm veri setleri `D:\fliot_data\processed` altında **ortak 80 öznitelik şemasında** hazır ve **salt-okunur (`:ro`)** tüketilir:

| İndeks | Sayı | Veri Seti | Saldırı Aileleri | Açıklama |
|---|---:|---|---|---|
| `dev_00..dev_09` | `10` | `nbaiot10_full` | `Gafgyt` + `Mirai` | 10 fiziksel ticari IoT cihazı (`Ennio_Doorbell` ve `Samsung_SNH_1011_N_Webcam`'de Mirai yok) |
| `dev_10..dev_41` | `32` | `medbiot32_mac` | `Mirai` | 32 MAC bazlı emüle cihaz (8 fan, 8 light, 8 lock, 8 switch) |
| `dev_42..dev_46` | `5` | `medbiot9` | `Torii` | `torii_fan`, `torii_light`, `torii_lock`, `torii_raspberry2`, `torii_switch` |
| `dev_47..dev_49` | `3` | `nbaiot30_dirichlet_a01` | `Gafgyt` + `Mirai` | Aşırı non-IID Dirichlet `α=0.1` (`dev_00`, `dev_01`, `dev_02`) |

**Donanım/uyanma profilleri (`iot50/hetero_data.py`, dönüşümlü atanır):**
- `mcu_constrained` (`p_wake=0.55`, `local_epochs=1`, `batch_size=32`, `mem_limit_kb=512`)
- `sensor_sleepy` (`p_wake=0.50`, `local_epochs=2`, `batch_size=32`, `mem_limit_kb=512`)
- `edge_camera` (`p_wake=0.75`, `local_epochs=2`, `batch_size=32`, `mem_limit_kb=512`)
- `smart_hub` (`p_wake=0.85`, `local_epochs=2`, `batch_size=32`, `mem_limit_kb=512`)

### Linux Dual-Boot NTFS Bağlama Notu
1. Windows'tan *Kapat* yerine **Yeniden Başlat (Restart)** diyerek Linux'a geç (Hızlı Başlatma NTFS kilidini önler).
2. `D:` diskinin Linux'ta bağlandığı yolu bul:
   ```bash
   lsblk -f
   # Örn: /media/$USER/DATA/fliot_data/processed veya /mnt/d/fliot_data/processed
   # Otomatik bağlanmadıysa salt-okunur bağla:
   sudo mkdir -p /mnt/d
   sudo mount -o ro /dev/nvme0n1pX /mnt/d
   ```
3. Doğrula:
   ```bash
   ls /mnt/d/fliot_data/processed/nbaiot10_full/meta.json
   ```

---

## 5. Windows'ta Tamamlanan ve Doğrulanan Tüm İşler

### 5.1 `fl-iot-nettrace` (Referans Pilot — Değişmez Ağ İzi)
- `trace.json` SHA-256: `b83e91c37b7027f9fc0f88e44554400b6d6f47a57e398c7f1ff9ed59b158a3c4`
- `init_weights.pt` SHA-256: `bc7a759243bb8961d91d258651f73dac2c1a58709c2d48858767a19333f980ae`
- `nbaiot10` (`10` cihaz, `10` tur, `51` parça, `60.512 B` FP32):
  - `local`: `test_benign_MSE=0.060009`, `FPR=%1.19`, `TPR=%98.70`, `AUROC=%99.98`
  - `gossip`: `test_benign_MSE=0.101390`, `FPR=%0.97`, `TPR=%99.82`, `AUROC=%99.99`
  - `validated_gossip`: `test_benign_MSE=0.056162`, `FPR=%1.40`, `TPR=%99.79`, `AUROC=%99.99` (`43/200` kabul)
  - Ölçülen tepe birleştirme tamponu: `295.360 B` (`90 KiB` sınırı henüz yoktu).

### 5.2 `fl-iot-srs-exp` (`10/10` pytest PASSED — Ayrıntılar: `docs/SRS_EXP_DENEY_SONUCLARI_RAPORU.md`)
- **Deney 1 — Birleşik Aday Doğrulaması (`SRS-SAV-02c`, `SRS-SAV-06`, `V09/V10`):**
  - `fl-iot-nettrace` ile 6 ondalık birebir eşleşme (`0.060009`, `0.101390`, `0.056162`) ve tüm senaryolarda Z2 exact match (`True / True`).
  - Temiz `nbaiot10`: `combined_validated_gossip` `test_benign_MSE=0.0554`, `FPR=%1.10`, `TPR=%99.50`, `AUROC=%99.99`.
  - Geçici aday tamponu: `60.512 B` (yerinde) – `121.024 B` (çift tampon).
  - `%30` saldırıda `gossip` → `combined_validated_gossip`:
    - `sign_flip_30`: `1.1895 → 0.0540` (`%100.00` saldırgan reddi)
    - `alie_30`: `0.1598 → 0.0539` (`%98.15` saldırgan reddi)
    - `collusion_30`: `0.4098 → 0.0540` (`%100.00` saldırgan reddi)
    - `combined_uncapped_avg` ablasyonunda gerçek birleşik ret tetiklendi (temizde `5`, `collusion_30`'da `2`).
- **Deney 2 — Flower (`flwr==1.47.0`) `FedAvg` ve `FedMedian` (`SRS-DNY-01`):**
  - `trace_wake` iletişim: Flower **`7.682,2 KB`** vs gossip `19.189,1 KB` (`~2.5×` daha az iletişim; sunucu tepe tamponu `544.608 B`).
  - Temiz `test_benign_MSE` (`trace_wake`): `FedAvg=0.3180`, `FedMedian=0.3176` (non-IID + stateless `Adam` sıfırlanması nedeniyle gossip'ten kötü).
  - `sign_flip_30`: `FedMedian`, `FedAvg`'yi açık farkla geçti (`trace_wake`: `1.5155` vs `5.2930`; `full`: `0.4751` vs `4.8486`).
  - `alie_30`: `FedMedian` (`0.4543`), `FedAvg`'yi (`0.3998`) **geçemedi**.
- **Deney 3 — Sıfır-Gün `Mirai` (`nbaiot10_full`, `8` Mirai cihaz / `40` Mirai dosyası; `Ennio` & `Samsung` `undefined_no_mirai_in_dataset`):**
  - Denetimsiz AE (`combined_validated_gossip`): **`%99.45` Mirai TPR / `%100.00` AUROC**.
  - Denetimli `ClassifierHead` (`8-32-1`, `321` param, yalnız `benign + Gafgyt` eğitildi): Görülen Gafgyt `%99.63` TPR, ama **görülmemiş Mirai `%81.20` TPR / `%89.59` AUROC**. En çarpıcı açık: **`mirai_udpplain`** (holdout `%42.10` TPR / `%49.20` AUROC; LOO `%40.39` TPR / `%43.54` AUROC; AE aynı dosyayı **`%100.00`** yakaladı).
  - `%30` Gafgyt-only veri zehirlemesi: `combined` Mirai TPR `%99.45 → %81.10`'a, `seq` `%80.29`'a, `FedMedian` `%76.73`'e düştü (SRS 5.2 riski doğrulandı).

### 5.3 `fl-iot-50dev-docker` (`15/15` pytest PASSED — Ayrıntılar: `DENEY_50CIHAZ_RAPORU.md`)
- **Canlı `50/50` izole HTTP işçi süreci (`4` tur, `1.569 sn`, `0` artık süreç):**
  - Gerçek OS RSS: ortalama **`38,70 MB`**, maks **`39,22 MB`**, toplam **`1.935,1 MB`**.
  - Sıkıştırma: **`26,47×`** (`2.286 B`), tepe tampon **`3.486 B`** (`<= 92.160 B`, `0` eviction).
  - Veri seti grubu bazında: `nbaiot10_full` (`AUROC %99,27`), `medbiot32_mac` (`AUROC %99,84`), `nbaiot30_dirichlet_a01` (`AUROC %99,75`), **`medbiot9`/Torii (`MSE=236,69`, `AUROC %88,61`)**.
- **Ortak Maske & Error Feedback (`~10.000` aktif, `2.286 B`, `26,47×`):**
  - `dense_fp32` (`60.512 B`, tepe tampon `91.712 B`): `MSE=12.17`, `TPR=%79.06`, `AUROC=%99.47`.
  - `ERK-like + EF`: `MSE=12.85`, `TPR=%70.28`, `AUROC=%99.33`, tepe tampon `3.486 B`.
  - `SynFlow + EF`: `MSE=13.41`, `TPR=%70.95`, `AUROC=%98.81`.
  - `random_uniform + EF`: `MSE=38.62`, `TPR=%70.72`, `AUROC=%98.65` (**`ERK` ve `SynFlow`, düz rastgele maskeden `~3×` daha düşük MSE verdi**).
- **`512 KiB` (`524.288 B`) bellek muhasebesi:** `Adam=383.879 B (%73,2)`, `SGD-momentum=323.367 B (%61,7)`, `SGD=262.855 B (%50,1)` — üçü de sığar. Python `tracemalloc` tek adım ek tahsisi `438.835 B` (yorumlayıcı hariç).
- **Tam bileşen ablasyonu (`%30` = `15/50` saldırgan):**
  - `sign_flip_30`: `gossip_no_def MSE=104.90` → `+clip 16.09` → `+cosine 13.38` → `+single_val 12.48` → `full_bandit_ucb 12.46` (`AUROC %99.34`).
  - `alie_30`: `gossip_no_def MSE=71.53` → `full_bandit_thompson 12.62` (dürüst `MSE=8.76`, saldırgan reddi `%45.45`, `3` birleşik ret).
- **`%0/10/20/30` saldırgan oranı taraması:** `sign_flip`, `alie`, `collusion_borderline` tamamlandı (`collusion_borderline` red oranı `%58–61`, `alie` `%41–45`, `sign_flip` `%27–32`).
- **Bandit `k = 3, 6, 9, 12` (havuz `15`, `2` keşif slotu):** En iyi `ucb_k3` (`TPR=%73.59`, `AUROC=%99.44`).
- **Yerel kirli eğitim verisi savunması (`SRS-SAV-07`, `%0/%5/%10`):** Savunma TPR'yi her seviyede yükseltti (`%0: 70.28→73.39`, `%5: 53.94→56.09`, `%10: 46.61→48.35`), ancak `%5–10`'da benign MSE/AUROC'ta hafif takas oluştu.
- **`k-of-n` ortak alarm (`SRS-ALR-01`, `%30` sahte alarm saldırganı):** `k=2` (`TPR=%100`, `FPR=%20` — yetersiz); **`k=3` ve `k=4` (`TPR=%100`, `FPR=%0.00` — `8` TTL, `30–32` kopya, `120–141` karantina oyu düşürüldü)**.
- **Son commit'ler (`bitirme_demo.git`):**
  - `4abcc7e` — 50-device heterogeneous FL-IoT Docker Compose suite (Linux ready)
  - `31edd0c` — `.gitattributes` (LF), `docs/` kopyaları ve repo URL güncellemesi
  - Bu belgeyi ekleyen commit (`HANDOVER_LINUX.md`).

---

## 6. Linux'ta Yapılması Gerekenler (Öncelik Sıralı)

### P0 — İlk Yapılacaklar (50 Gerçek Linux Docker Container Doğrulaması)
1. Repoyu klonla ve testleri doğrula:
   ```bash
   git clone https://github.com/zeynepymc/bitirme_demo.git ~/fl-iot-50dev-docker
   cd ~/fl-iot-50dev-docker
   python3 -m pytest -v tests/   # (numpy, pyyaml, pytest, torch kurulu değilse venv aç)
   ```
2. Docker Engine kur:
   ```bash
   bash scripts/setup_linux_docker.sh
   newgrp docker
   ```
3. Windows `D:` diskindeki `fliot_data/processed` yolunu verip **50 gerçek Linux Docker container'ını** başlat:
   ```bash
   bash scripts/run_docker_50.sh /media/$USER/<DISK_ADI>/fliot_data/processed
   ```
4. Ayrı bir terminalde container'lar çalışırken gerçek Docker bellek/CPU ölçümünü kaydet:
   ```bash
   docker stats --no-stream --format "table {{.Name}}\t{{.MemUsage}}\t{{.CPUPerc}}" > results/docker_50dev_stats.txt
   docker ps --filter "name=iot-dev-" | wc -l   # 51 (50 container + header) olmalı
   ```
5. `results/docker_50dev/docker_mesh_summary.json` çıktısını Windows'taki `live_50proc` sonuçlarıyla (`38.70 MB` RSS, `26.47×` sıkıştırma, `AUROC`) karşılaştır ve bitince `docker compose down` ile temizle.

### P1 — Açık Teknik İyileştirmeler (Tez Kalitesini Çok Yükseltir)
1. **Saldırılı 50-container Docker koşusu:** `iot50/local_50proc_runner.py` içindeki `run_docker_mesh_coordinator`'a `attack_type` / `attacker_ratio` / `k-of-n alarm` parametreleri ekleyip temiz koşuya ek olarak `%30 sign_flip`, `%30 alie`, `%30 collusion` senaryolarını gerçek 50 Docker container'ında çalıştır.
2. **`medbiot9` (Torii) ölçek anomalisi incelemesi:** 5 Torii cihazında `test_benign_MSE=236.69` çıkmasının nedenini incele (özellik dağılımı / ölçekleyici farkı). Ayrı ve ortak metrik raporlamaya devam et.
3. **50 heterojen + `int8` sıkıştırma altında saldırgan reddi optimizasyonu:** 10 cihaz yoğun modelde `%98–100` olan saldırgan reddi 50 heterojen sıkıştırılmış cihazda `%26–45`'e düştü. `cos_min`, `clip_tau`, `rel_tol` ve `quarantine_enter` değerlerini **yalnız `dev` bölmesinde** tarayıp iyileştir (test verisine dokunma!).
4. **Genişletilmiş Flower / Dirichlet karşılaştırması:** Gerekirse `FedAvg`/`FedMedian` referanslarını `%10` ve `%20` saldırgan oranlarıyla ve 30 istemcili Dirichlet (`nbaiot30_dirichlet_a01`/`a05`/`a20`/`iid`) üzerinde çalıştır.

### P2 — Kalan Karar Dosyası Maddeleri (Ölçek ve Ek Çalışmalar)
1. **300–500 cihazlık ölçek koşuları:** *500 ayrı Docker container açma!* Aynı Docker imajı içinde `iot50/simulator.py` kullanarak bellek içi 300 ve 500 cihaz koşuları yap.
2. **Ek saldırı & ortam senaryoları:** `sleeper`, `Sybil`, `low-and-slow`, soğuk başlangıç (`%10` yeni cihaz), davranış değişimi tespiti + düşük-güven toplam bütçesi.
3. **Danışman onayına bağlı alternatifler:** SNN (simülasyon + analitik enerji tahmini), HDC, heterojen giriş/çıkış katmanı + `~4,7K` ortak çekirdek (`TON_IoT` / `Edge-IIoTset`).

---

## 7. Bozulmaması Gereken Kurallar ve Bilinen Tuzaklar

- **`SRS-ICI-02` (Bilgi sızdırmazlık):** Saldırgan kimlikleri (`attacker_ids`) ve test etiketleri **hiçbir zaman** savunma, güven, bandit veya alarm modüllerine parametre olarak verilmez; yalnız değerlendirme sonunda metrik raporlamak için kullanılır.
- **`SRS-DNY-03` (Sıfır-gün sızıntı yasağı):** `Mirai` holdout veya LOO deneylerinde `poison_pool` kullanılmaz (çünkü `nbaiot10_full`'deki `poison_pool` Gafgyt+Mirai karışıktır).
- **Eksik Mirai cihazları:** `Ennio_Doorbell` ve `Samsung_SNH_1011_N_Webcam` cihazlarında Mirai dosyası yoktur; ortalama alırken sıfır doldurulmaz (`undefined_no_mirai_in_dataset`).
- **AST hijyeni:** `iot50/*.py` içinde `import random`, global `np.random.*` (yalnız `default_rng`, `SeedSequence`, `Generator` serbest) ve yerleşik `hash()` kullanma — `tests/test_50dev_and_compose.py` bunu denetler.
- **Satır sonları:** `.gitattributes` ile `.sh`, `.yml`, `.yaml`, `.py`, `Dockerfile` dosyaları `LF` olarak zorlanır; değiştirme.
- **Veri setleri salt-okunur:** `fliot_data/processed` içindeki hiçbir `.npz` veya `meta.json` dosyasına yazma.
- **Docker temizliği:** Her büyük Docker koşusu sonunda `docker compose down` çalıştırarak 50 container'ı kapat.
- **Önemli dosya bağlantıları (repo içi):**
  - `DENEY_50CIHAZ_RAPORU.md`
  - `docs/Karar_ve_Oneri_Ozeti_guncel_v2.md`
  - `docs/SRS_EXP_DENEY_SONUCLARI_RAPORU.md`
  - `docker-compose.yml` · `Dockerfile` · `devices_manifest.json`
  - `scripts/setup_linux_docker.sh` · `scripts/run_docker_50.sh` · `scripts/generate_compose.py`
  - `iot50/numpy_ae.py` · `iot50/hetero_data.py` · `iot50/compression.py` · `iot50/transport.py` · `iot50/memory.py` · `iot50/defense.py` · `iot50/trust_bandit.py` · `iot50/alarm.py` · `iot50/container_worker.py` · `iot50/local_50proc_runner.py` · `iot50/simulator.py` · `iot50/suite.py`

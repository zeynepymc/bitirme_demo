# FL-IoT 50 Heterojen Cihaz — Linux Nihai Teknik Rapor ve Jüri Demo Paketi

**Tarih:** 30 Aralık 2026  
**Ortam:** Ubuntu 26.04 LTS · Docker `29.1.3` · Docker Compose `2.40.3` · Python `3.11.18` (`.venv`) · `matplotlib 3.11.2`  
**Veri:** `/dev/nvme0n1p6` → `/mnt/d/fliot_data/processed` (**salt-okunur `:ro`**; hiçbir `.npz` veya `meta.json` değiştirilmedi)  
**Bilimsel Kurallar:** `SRS-ICI-02` (saldırgan ID/test etiketi izolasyonu), `SRS-DNY-03` (sıfır-gün sızıntı yasağı), AST RNG hijyeni (`iot50/*.py` — global `random`, `np.random.*`, `hash()` yok), LF satır sonları eksiksiz korundu.

---

## 1. Yönetici Özeti

- **50/50 gerçek Linux Docker container** (`iot-dev-00..49`, `128 MiB` limit) üzerinde **6 senaryo** (Temiz, `%30 sign_flip` savunma kapalı/açık, `%30 alie`, `%30 sleeper`, `%30 collusion_borderline`) çalıştırıldı.
- **Gerçek cgroup bellek (`docker stats`):** ort. **`35,96 MiB`**, medyan `32,14 MiB`, min `29,00 MiB`, maks `58,22 MiB`, 50 container toplam **`1.798,23 MiB`** (`< 128 MiB` limit).
- **`%30 sign_flip` (gerçek 50 Docker container):** savunma kapalıyken `MSE=110,78` (`dürüst=141,65`, `AUROC=%96,81`, `red=%0,0`) iken `dev`-ayarlı tam savunmayla **`MSE=28,56` (`dürüst=24,63`, `5,75×` düşüş), `AUROC=%99,13`, saldırgan reddi `%90,99`**.
- **İki açık sayısal bulgu kapatıldı:**
  1. `medbiot9` (Torii) ölçek anomalisi: yalnız `train` bölmesine oturtulan `device_robust_asinh` ile Torii `MSE` **`57,34 → 0,12`**, Torii `AUROC` **`%97,13 → %98,54`**; tüm 50 cihazda `all50_robust_asinh` **`MSE=0,07` / `AUROC=%99,71`**.
  2. `int8` sıkıştırılmış 50 heterojen cihazda saldırgan reddi: `dev`-ayarlı `c00_t10_r05_q22` (`cos_min=0,00`, `clip_tau=10,0`, `rel_tol=0,05`, `q_enter=0,22`, `q_exit=0,27`) ile **`%26–45 → %80,2–%91,0`**.
- **Gelişmiş saldırı & saha senaryoları eklendi:** `Sleeper`, `Low-and-Slow`, `Sybil` + **`low_trust_budget` (`≤ %20`)**, **`%10` soğuk başlangıç**, **davranış değişimi tespiti (`Δe`)**.
- **`10 → 50 → 300 → 500` cihaz ölçek taraması** tek Docker imajı (`fl-iot-50dev:latest`) içinde tamamlandı (`O(1)` kişi başı iletişim `13.716 B/tur`, `512 KiB` bütçe içinde).
- **Canlı Jüri Demo Paneli (`dashboard/`, `http://localhost:8500`)**, tek komutlu başlatıcı (`scripts/run_jury_demo.sh`) ve **8 yayın kalitesinde grafik (`presentation_figures/`, 300 DPI PNG + SVG)** üretildi.

---

## 2. `medbiot9` (Torii) Ölçek Anomalisi — Yalnız `train` Normalizasyonu (`0` Test Sızıntısı)

Önceki raporda ([P1_ANALIZ_RAPORU.md](file:///home/zeynep/Downloads/bitirme_demo-main/docs/P1_ANALIZ_RAPORU.md)) saptanan `col 39 / col 79` uç değerleri ve bölmeler arası kayma için `median` ve `IQR` değerleri **yalnız her cihazın `train` bölmesinde** hesaplanıp (`iqr_floor=1,0`) `arcsinh` ile kuyruk sıkıştırması uygulandı:

| Normalizasyon Modu | `medbiot9` (5) `MSE` | `medbiot9` (5) `AUROC` | `non_medbiot9` (45) `AUROC` | Tüm 50 `MSE` | Tüm 50 `AUROC` | Tüm 50 `TPR` | Tüm 50 `FPR` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `raw` (öncesi) | `57,34` | `%97,13` | `%99,70` | `12,63` | `%99,44` | `%72,53` | `%2,24` |
| `medbiot9_robust_iqr` | `55,14` | `%98,26` | `%99,70` | `12,41` | `%99,56` | `%73,93` | `%2,20` |
| `medbiot9_robust_asinh` | **`0,12`** | **`%98,54`** | `%99,70` | `6,91` | `%99,58` | `%72,78` | `%2,13` |
| **`all50_robust_asinh`** | **`0,13`** | **`%98,55`** | **`%99,84`** | **`0,07`** | **`%99,71`** | **`%79,04`** | **`%1,82`** |

---

## 3. 50 Gerçek Linux Docker Container — 6 Senaryo & `docker stats`

`docker_stats_midrun.txt` (`50/50` container, `128 MiB` sınır, `docs/docker_50_stats_summary.json`):
- Bellek: min **`29,00 MiB`**, ort. **`35,96 MiB`**, medyan **`32,14 MiB`**, maks **`58,22 MiB`**, toplam **`1.798,23 MiB`**
- Sıkıştırma: **`26,471×`** (`2.286 B`), tepe birleştirme tamponu **`≤ 3.486 B`** (`0` eviction, sert sınır `92.160 B`)

| Docker Senaryosu | Tur | Süre | `MSE` (50) | Dürüst `MSE` | `AUROC` (50) | `TPR` | `FPR` | Dürüst Kabul | Saldırgan Red | Birleşik Ret | `Δe` Uyarı | Ort. Karantina |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `clean` | `6` | `2,37 s` | `28,52` | `28,52` | `%99,11` | `%71,28` | `%2,68` | `%21,32` | `—` | `6` | `6` | `17,82` |
| `sign_flip_30_no_def` | `6` | `2,58 s` | `110,78` | `141,65` | `%96,81` | `%85,21` | `%2,56` | `%100,0` | **`%0,00`** | `0` | `0` | `0,00` |
| **`sign_flip_30_full_def`** | `6` | `2,60 s` | **`28,56`** | **`24,63`** | **`%99,13`** | `%71,78` | `%2,69` | `%20,90` | **`%90,99`** | `6` | `7` | `18,34` |
| **`alie_30_full_def`** | `6` | `2,66 s` | **`28,53`** | **`24,57`** | **`%99,14`** | `%72,86` | `%2,70` | `%21,21` | **`%80,17`** | `5` | `8` | `17,66` |
| **`sleeper_30_full_def`** (`T4+`) | `8` | `3,50 s` | **`28,32`** | **`24,32`** | **`%99,14`** | `%72,50` | `%3,04` | `%16,96` | **`%85,32`** | `6` | `7` | `21,54` |
| **`collusion_30_full_def`** | `6` | `2,60 s` | **`28,56`** | **`24,63`** | **`%99,12`** | `%71,81` | `%2,80` | `%21,06` | **`%83,84`** | `10` | `9` | `18,16` |

### Gerçek 50-Container Yerel Karantina ile `k-of-n` Alarm (`sign_flip_30_full_def`, 40 pencere)

| `k` | Saldırı Onay `TPR` | Yanlış Alarm `FPR` | Düşen TTL | Düşen Kopya | Düşen Karantina | Not |
|---:|---:|---:|---:|---:|---:|---|
| `k=2` | `%85,0` | `%70,0` | `8` | `23` | `172` | Yetersiz eşik |
| `k=3` | `%70,0` | `%65,0` | `8` | `24` | `191` | Yerel karantina seyrekliği (6 tur) |
| `k=4` | `%75,0` | `%30,0` | `8` | `28` | `185` | Yanlış alarm keskin düşüyor |

> *Not:* Sentetik `%85` küresel karantina referansında `k=3` ve `k=4` `TPR=%100 / FPR=%0` verir. Gerçek 50 container'da 6 seyrek gossip turu sonrasında her cihaz yalnız kendi gördüğü saldırganları karantinaya alabildiğinden `FPR` `%30`'a kadar iner; bu gerçekçi kısıt [fig8_k_of_n_alarm_matrix.png](file:///home/zeynep/Downloads/bitirme_demo-main/presentation_figures/fig8_k_of_n_alarm_matrix.png) üzerinde yan yana gösterilmiştir.

---

## 4. Gelişmiş Saldırı ve Saha Senaryoları (50 Heterojen Cihaz, Gerçek Veri)

| Senaryo | Kol | `MSE` (50) | Dürüst `MSE` | `AUROC` | Saldırgan Red | Ek Metrik |
|---|---|---:|---:|---:|---:|---|
| **Sleeper** (12 tur, `T5+`) | `drift_off` | `11,56` | `7,35` | `%99,42` | `%89,46` | `0` sapma uyarısı |
| **Sleeper** (12 tur, `T5+`) | `drift_on` | `11,56` | `7,35` | `%99,42` | `%89,13` | `26` `Δe` (`5` sald. / `21` dürüst) |
| **Sleeper** (16 tur, `T5–T8`) | `repentant_16r` | `9,91` | `5,03` | `%99,48` | `%90,64` | `40` `Δe` (`8` sald. / `32` dürüst) |
| **Low-and-Slow** (10 tur, `%30`) | `no_def` | `47,29` | `58,33` | `%96,73` | `%0,00` | `0` birleşik ret |
| **Low-and-Slow** (10 tur, `%30`) | `single_val_only` | `12,01` | `7,98` | `%99,44` | `%14,50` | `0` birleşik ret |
| **Low-and-Slow** (10 tur, `%30`) | **`full_def_drift`** | **`11,74`** | **`7,58`** | `%99,41` | **`%89,25`** | **`3` birleşik ret** |
| **Sybil** (8 tur, `%30` dönen ID) | `budget_off` | `12,17` | `8,17` | `%99,38` | `%89,17` | `0` bütçe kısıtı |
| **Sybil** (8 tur, `%30` dönen ID) | **`budget_on_20pct`** | **`11,72`** | **`7,55`** | `%99,37` | `%88,53` | **`99` kez `%20` bütçe devreye girdi** |
| **Soğuk Başlangıç** (`%10` = `5` yeni cihaz, `T4`) | `cold_start_10pct` | `11,75` | `—` | `%99,44` | `—` | Yeni cihaz `MSE`: `0,75 → 0,29`, `AUROC`: `%99,04 → %99,86` |

---

## 5. `10 → 50 → 300 → 500` Cihaz Ölçeklenme Taraması (Tek Docker İmajı)

`fl-iot-50dev:latest` içinde tek container'da (`scripts/run_scale_10_to_500.py`, `5` tur, `k=6`, `area ~ sqrt(n/50)`):

| Cihaz (`n`) | Alan | Tur Süresi | Kişi Başı İletişim / Tur | `512 KiB` (`Adam`) | Temiz `AUROC` | `%20 sign_flip` `AUROC` | Saldırgan Red |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `10` | `100×100` | `0,074 s` | `13.716 B` (`2.286×6`) | `%72,85` | `%99,42` | `%99,43` | `%70,59` |
| `50` | `100×100` | `0,474 s` | `13.716 B` (`2.286×6`) | `%73,22` | `%98,26` | `%98,25` | `%82,77` |
| `300` | `245×245` | `1,959 s` | `13.716 B` (`2.286×6`) | `%75,51` | `%95,79` | `%95,78` | `%81,64` |
| `500` | `316×316` | `3,255 s` | `13.716 B` (`2.286×6`) | `%77,34` | `%95,82` | `%95,82` | `%81,17` |

---

## 6. Yayın Kalitesinde 8 Sunum Grafiği (`presentation_figures/`, 300 DPI PNG + SVG)

1. [fig1_architecture_pipeline.png](file:///home/zeynep/Downloads/bitirme_demo-main/presentation_figures/fig1_architecture_pipeline.png) — 50 container heterojen mesh + 7 katmanlı savunma hattı
2. [fig2_compression_and_512kb.png](file:///home/zeynep/Downloads/bitirme_demo-main/presentation_figures/fig2_compression_and_512kb.png) — `60.512 B → 2.286 B` (`26,47×`), `90 KiB` tampon, `512 KiB` bellek kırılımı
3. [fig3_component_ablation.png](file:///home/zeynep/Downloads/bitirme_demo-main/presentation_figures/fig3_component_ablation.png) — `SRS-DNY-05` bileşen ablasyon merdiveni + `dev`-ayarlı iyileştirme
4. [fig4_sleeper_trust_quarantine.png](file:///home/zeynep/Downloads/bitirme_demo-main/presentation_figures/fig4_sleeper_trust_quarantine.png) — `TrustManager` mekanizma kanıtı + gerçek 50 cihaz `Δe` / karantina oranı
5. [fig5_flower_vs_gossip_pareto.png](file:///home/zeynep/Downloads/bitirme_demo-main/presentation_figures/fig5_flower_vs_gossip_pareto.png) — Flower `FedAvg`/`FedMedian` vs Merkeziyetsiz Gossip Pareto
6. [fig6_zeroday_mirai_shock.png](file:///home/zeynep/Downloads/bitirme_demo-main/presentation_figures/fig6_zeroday_mirai_shock.png) — Sıfır-gün `Mirai` (`mirai_udpplain`: `%42,1` vs **`%100,0`**)
7. [fig7_scale_10_to_500.png](file:///home/zeynep/Downloads/bitirme_demo-main/presentation_figures/fig7_scale_10_to_500.png) — `10 → 50 → 300 → 500` ölçeklenme grafiği
8. [fig8_k_of_n_alarm_matrix.png](file:///home/zeynep/Downloads/bitirme_demo-main/presentation_figures/fig8_k_of_n_alarm_matrix.png) — `k=2, 3, 4` ortak alarm matrisi & düşürülen oy dağılımı

---

## 7. Canlı Jüri Demosu (`http://localhost:8500`)

```bash
bash scripts/run_jury_demo.sh /mnt/d/fliot_data/processed
```
- `50` gerçek Docker container'ını başlatır ve `dashboard/server.py` (saf Python stdlib, sıfır CDN bağımlılığı) üzerinden koyu-modern telemetri konsolunu açar.
- Replay modu tüm gerçek kayıtlı senaryoları (`Temiz`, `%30 Sign-Flip`, `%30 Sleeper`, `%30 Sybil + Bütçe`, `%10 Soğuk Başlangıç`, `k-of-n Ortak Alarm`) tur tur oynatır; 50 container aktifken **"Canlı Koşu Başlat"** düğmesi doğrudan Docker mesh üzerinde canlı koşu yürütür.
- `Ctrl+C` ile `docker compose down` çalışarak tüm container'lar temizlenir.

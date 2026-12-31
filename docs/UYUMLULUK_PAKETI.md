# Kerem ↔ Zeynep Uyumluluk ve Ortak Sözleşme Paketi (`fl-iot-50dev-docker`)

**Tarih:** 31 Aralık 2026  
**Amaç:** Gelecekte iki çalışmadan bağımsız oluşturulacak **ayrı birleştirme reposu** için kesin şema, ön işleme, bölme, model ve sürümleme sözleşmesini sabitlemek. *(Bu belge Kerem'in veya Zeynep'in mevcut kaynak kodlarını değiştirmez.)*

---

## 1. Doğrulanmış 80-Sütun Şema Eşleşmesi (KRİTİK BULGU)

Kerem'in `kerem/configs/sema_adaylari.json` dosyasındaki üç şema, Zeynep'in aktif `fl-iot/fliot/data/schema.py` → `ALIGNED_80_COLS` şemasıyla doğrudan karşılaştırıldı (kural: LF ile ayrılmış UTF-8 sıralı sütun adlarının SHA-256 özeti, son LF/BOM yok):

| Şema | Sütun Sayısı | SHA-256 | Zeynep `ALIGNED_80_COLS` ile Eşleşme |
|---|---:|---|---|
| `original_115` | `115` | `63d8217ee933e38ad9dabbd5e94e08ae92bae0acc505b3e2cc35d20ffdf768cb` | Kaynak üst küme |
| `aligned_80_h` | `80` | `8dc9600bb4c6ae75868a8ff300631dfd4db9a75a77711052514b6656ec067f58` | **HAYIR** (15 sütun farklı: `H_*` vs `HH_jit_*`) |
| **`aligned_80_jit`** | **`80`** | **`210354d0b70be223593708effc315a1f54a4119f78f9d7a13a252a7346b9d10a`** | **BİREBİR EŞİT (`True`)** |

> **Birleştirme uyarısı:** Kerem'in `optional/ae.py` dosyası şu an `SETTINGS["schema"] = "aligned_80_h"` (`8dc9600bb...`) tanımlıdır. MedBIoT-100 ve Kitsune-100 veri setlerinde **`H_*` sütunları bulunmadığı** için tüm gerçek 4 veri setiyle uyumlu tek ortak şema **`aligned_80_jit` (`210354d0b70b...`)**'dir. Ayrı entegrasyon reposunda iki tarafın da `aligned_80_jit` üzerine kilitlenmesi gerekir.

**Çıkarılan 35 sütun (`115 → 80`):**
- `H_*` (`15` sütun — 5 lambda × weight/mean/variance)
- `HH_*_covariance`, `HH_*_pcc` (`10` sütun)
- `HpHp_*_covariance`, `HpHp_*_pcc` (`10` sütun)

**Korunan 80 sütun sırası:** `MI_dir` (`15`) + `HH` (`25`: weight, mean, std, magnitude, radius) + `HH_jit` (`15`) + `HpHp` (`25`: weight, mean, std, magnitude, radius).

---

## 2. Ön İşleme ve Normalizasyon Formülleri (Tümü Yalnız `train` Bölmesine Oturtulur)

| Yöntem | Formül | `iqr_floor` | Kırpma | Kaynak |
|---|---|---:|---|---|
| `fliot_robust` | `(x - med_train) / max(iqr_train, 0.01)` | `0.01` | Yok | `fl-iot/fliot/data/scale.py` |
| `device_robust_asinh` | `arcsinh((x - med_train) / max(iqr_train, 1.0))` | `1.0` | Doğal yumuşak kuyruk sıkıştırması | `iot50/hetero_data.py` |
| `signed_log_robust_clip8` | `u = sign(x)·log1p(\|x\|)` → `(u - med_u) / (iqr_u if iqr_u >= 1e-6 else 1.0)` | `1e-6` | `[-8.0, +8.0]` | Kerem `optional/ae.py` |

- **Sızıntı yasağı:** `med` ve `iqr` **kesinlikle** yalnız cihazın `train` (veya `warmup_train`) bölmesinden hesaplanır; `dev`, `accept_val`, `cal`, `test_benign` ve `test_attack` bölmeleri bu sabit parametrelerle dönüştürülür.

---

## 3. Kronolojik Veri Bölme ve Tampon Kuralları

- **Tampon boşluğu (`buffer_rows`):** **`200` satır** (`train` / `dev` / `accept_val` / `cal` / `test_benign` ve saldırı dosyası kesimleri arasında).
- **Saldırı verisi ayrımı:**
  - Denetimsiz Otoenkoder (`AE`): yalnız benign trafik ile eğitilir.
  - Eşik kalibrasyonu: benign `cal` bölmesinin **`%99` yüzdeliği** (`fpr_target = 0.01`), `score > threshold` kuralı.
  - Sıfır-gün (`Mirai` holdout / LOO): `poison_pool` kullanılmaz (`nbaiot10_full`'de karışıktır); `Ennio_Doorbell` ve `Samsung_SNH_1011_N_Webcam` cihazlarında Mirai yoktur (`undefined_no_mirai_in_dataset`).

---

## 4. Model, Tensör Düzeni ve Sıkıştırma Sözleşmesi

| Alan | Zeynep (`iot50/numpy_ae.py`) | Kerem (`optional/ae.py`) | Ortak Entegrasyon Önerisi |
|---|---|---|---|
| Katmanlar | `80-64-32-8-32-64-80` (`15.128` param) | `80-64-32-8-32-64-80` (`15.128` param) | Aynı (`60.512 B` FP32) |
| Ağırlık matris düzeni | `(out_dim, in_dim)` (`a @ W.T + b`) | `(in_dim, out_dim)` (`x @ w + b`) | Adaptörde tek `.T` dönüşümü |
| Tensör adları | `net.0.weight`, `net.0.bias`, ..., `net.10.bias` | Düz vektör `theta (15128,)` | Canonical sıra + SHA-256 doğrulama |
| Aktivasyon | `ReLU` (opsiyonel `tanh` eklendi) | `tanh` | Deneysel sonuç → `docs/MODEL_KARSILASTIRMA_RAPORU.md` |
| Başlangıç | `±1/√fan_in` (opsiyonel `xavier_uniform` eklendi) | Xavier uniform, `bias=0` | `model_seed` + `state_sha256` sabitlenecek |
| Optimizer | `Adam` / `SGD-m` / `SGD` | Düz `SGD` (`lr=0.03`, online `0.005`) | `512 KiB` + doğruluk dengesi → rapor |
| İletişim paketi | `ERK-like 10K` + `%10` top-k + `int8` + bitmap + EF (`2.286 B`, `26,47×`) | Henüz bağlı değil | Gossip katmanında `2.286 B` paket |

---

## 5. `VersionedUpdate` & Tek-Yazıcı Sözleşmesi

Ayrı birleştirme reposunda cihaz içi güvenilirlik katmanı (`src/engine.py`, `src/versions.py`, `src/stream_core.py` — **saf Python + SQLite**, Linux container uyumlu) ile dağıtık gossip katmanı şu 8 alanlık sözleşmeyle konuşur:

`update_id`, `experiment`, `device`, `contract`, `base_version`, `new_version`, `kind`, `state_sha256`

- **İşletim sistemi notu:** `kerem/a01.py` Windows dosya kilitlerine bağlıdır; Docker/Linux entegrasyonunda `a01.py` yerine **saf Python + SQLite çekirdeği** (`engine.py` / `versions.py` / `stream_core.py`) kullanılmalıdır.
- **Tek-yazıcı kuralı:** `iot50/adaptive_scheduler.py` içindeki `model_version` kontrolü, `expected_base_version != model_version` olduğunda eski gossip deltasını reddeder (`stale_base_rejected`) ve yerel eğitimin güncellemesini asla sessizce ezmez.

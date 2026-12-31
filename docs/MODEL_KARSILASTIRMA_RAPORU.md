# 6'lı Model Karşılaştırma Matrisi (`50` Heterojen Cihaz, Gerçek Veri)

**Kapsam:** `Tanh/ReLU` × `SGD/Adam` × `SignedLog±8 / RobustAsinh` — yalnız `train` bölmesine oturtulan ölçekleyiciler (`0` test sızıntısı), `ERK-like 10K` ortak maske + `%10` top-k + `int8` + EF (`26,47×`), `8` tur, `dev_winner` savunması.

| Yapılandırma | `512 KiB` RAM | Temiz `MSE` | Temiz `AUROC` | Temiz `TPR` | Temiz `FPR` | `medbiot9` `AUROC` | `%30 SF` Red | Unutma `Δdev` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Kerem (Tanh/SGD/SignedLog±8) | `262,855 B` (`%50.1`) | `1.2147` | **`%96.59`** | `%72.49` | `%1.97` | `%97.35` | `%93.01` | `0.0000` |
| Zeynep (ReLU/Adam/Asinh) | `383,879 B` (`%73.2`) | `0.0516` | **`%99.73`** | `%78.99` | `%1.85` | `%98.76` | `%93.72` | `0.0000` |
| Alt-1 (ReLU/SGD/SignedLog±8) | `262,855 B` (`%50.1`) | `1.0998` | **`%96.69`** | `%73.96` | `%2.04` | `%96.96` | `%78.52` | `0.0000` |
| Alt-2 (Tanh/Adam/SignedLog±8) | `383,879 B` (`%73.2`) | `0.6516` | **`%97.32`** | `%75.35` | `%1.95` | `%98.03` | `%96.53` | `0.0000` |
| Alt-3 (Tanh/SGD/Asinh) | `262,855 B` (`%50.1`) | `0.2035` | **`%98.74`** | `%77.09` | `%1.96` | `%97.50` | `%91.47` | `0.0000` |
| Alt-4 (ReLU/SGD/Asinh) | `262,855 B` (`%50.1`) | `0.3620` | **`%97.99`** | `%76.22` | `%1.80` | `%97.49` | `%81.61` | `0.0000` |

## Değerlendirme Notları
- **`512 KiB` bellek:** `SGD` (`262.855 B`, `%50,1`) en geniş boş alana sahiptir (`+121.024 B` avantaj); `Adam` (`383.879 B`, `%73,2`) de `90 KiB` tampon sınırıyla `512 KiB` içine rahatça sığar.
- **Kararlılık (`Unutma Δdev = r7_dev_MSE − min_dev_MSE`):** `0.0000` değeri 8 tur boyunca sürekli öğrenmede gerileme (forgetting) olmadığını gösterir.
- **Ayrı birleştirme reposu önerisi:** Kazanan model + `aligned_80_jit` (`SHA-256 = 210354d0b70b...`) sözleşmesiyle kilitlenmelidir.
- Ham veri: `docs/demo_data/model_comparison_6way.json` (toplam süre `85.29 sn`).

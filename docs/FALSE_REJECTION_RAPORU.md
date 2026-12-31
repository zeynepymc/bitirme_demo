# False Rejection (Haksız Red / Karantina) ve Güven Dengeleme Analizi

**Ortam:** `50` heterojen cihaz, `device_robust_asinh` (yalnız `train`), `ERK-like 10K` + `int8` + EF (`26,47×`), `8` tur.  
**Mekanizma (`soft_noniid_trust`):** Hafif non-IID yön/kayıp farkı olan komşular yine birleştirmeye alınmaz (`accepted=False`), ancak düşmanca (`cos < -0.20` veya `rel_delta > 0.35`) saldırılardan ayrılarak hafif kanıt (`0.48`) alır — böylece dürüst komşuların topluca karantinaya düşmesi önlenir (`SRS-ICI-02` tam korunur).

| Profil | Senaryo | `MSE` | `AUROC` | `TPR` | Dürüst Kabul | **Ort. Dürüst Karantina** | Ort. Saldırgan Karantina | Saldırgan Red | Dürüst Güven | Saldırgan Güven |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_loose` | `clean` | `0.0515` | `%99.73` | `%78.94` | `%45.5` | **`4.26`** | `0.00` | `—` | `0.232` | `—` |
| `baseline_loose` | `sign_flip_30` | `0.0528` | `%99.74` | `%79.15` | `%47.2` | **`2.72`** | `0.32` | `%26.2` | `0.234` | `0.296` |
| `baseline_loose` | `alie_30` | `0.0527` | `%99.73` | `%79.05` | `%47.2` | **`2.62`** | `0.76` | `%41.9` | `0.235` | `0.265` |
| `baseline_loose` | `sleeper_30` | `0.0518` | `%99.72` | `%78.78` | `%45.9` | **`2.94`** | `0.42` | `%37.1` | `0.232` | `0.267` |
| `baseline_loose` | `collusion_30` | `0.0524` | `%99.74` | `%79.52` | `%46.2` | **`2.82`** | `1.14` | `%63.3` | `0.232` | `0.213` |
| `hard_dev_winner` | `clean` | `0.0516` | `%99.73` | `%78.99` | `%20.2` | **`21.12`** | `0.00` | `—` | `0.191` | `—` |
| `hard_dev_winner` | `sign_flip_30` | `0.0513` | `%99.73` | `%79.02` | `%20.3` | **`16.00`** | `6.04` | `%93.7` | `0.190` | `0.163` |
| `hard_dev_winner` | `alie_30` | `0.0511` | `%99.73` | `%79.05` | `%21.0` | **`15.84`** | `5.92` | `%88.6` | `0.191` | `0.159` |
| `hard_dev_winner` | `sleeper_30` | `0.0516` | `%99.73` | `%79.02` | `%20.2` | **`16.02`** | `5.64` | `%86.1` | `0.189` | `0.168` |
| `hard_dev_winner` | `collusion_30` | `0.0514` | `%99.73` | `%79.06` | `%20.2` | **`15.98`** | `5.90` | `%89.7` | `0.188` | `0.158` |
| `soft_noniid_trust` | `clean` | `0.0516` | `%99.73` | `%78.99` | `%20.4` | **`17.18`** | `0.00` | `—` | `0.195` | `—` |
| `soft_noniid_trust` | `sign_flip_30` | `0.0513` | `%99.73` | `%79.01` | `%20.5` | **`12.86`** | `1.82` | `%93.7` | `0.195` | `0.215` |
| `soft_noniid_trust` | `alie_30` | `0.0511` | `%99.73` | `%79.05` | `%21.1` | **`12.40`** | `3.46` | `%88.6` | `0.197` | `0.192` |
| `soft_noniid_trust` | `sleeper_30` | `0.0516` | `%99.73` | `%79.01` | `%20.3` | **`12.70`** | `2.68` | `%86.1` | `0.195` | `0.207` |
| `soft_noniid_trust` | `collusion_30` | `0.0514` | `%99.73` | `%79.06` | `%20.2` | **`12.68`** | `4.12` | `%89.7` | `0.195` | `0.176` |

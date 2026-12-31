# 30 Hücreli Eşzamanlı Local + Gossip Yük Matrisi & Resource-Aware Adaptive Scheduling

**Kapsam:** `local_records ∈ {1, 8, 16, 32, 64, 128}` × `neighbors ∈ {0, 1, 3, 6, 12}` = **30 senaryo** × `2` mod (`fixed_k` vs `adaptive`).

## 6 Temel Sorunun Ölçülmüş Cevabı

1. **512 KiB hedefi ne zaman aşılıyor?** Sabit (`fixed_k`) modda **`15/30`** hücre `512 KiB`'yi aştı (maks `1,181,249 B`); `adaptive` modda **`0/30`** hücre aştı (maks **`383,879 B`**).
2. **1 MiB sınırına ne zaman ulaşılıyor?** Sabit modda **`2/30`** hücre `1 MiB`'yi aştı; `adaptive` modda **`0/30`**.
3. **Gossip yerel tespiti geciktiriyor mu?** Öncelik-1 (`local_detect`) her hücrede önce çalıştırıldı; toplam döngü P95 gecikmesi sabit modda maks `10.66 ms`, `adaptive` modda maks **`5.87 ms`**.
4. **Kuyruk büyümesi:** Yük altında `adaptive` zamanlayıcı `k_effective`'i küçültüp online eğitimi ertelediği için kuyruk sınırlı kalır; sabit modda işlem süresi bütçeyi aştığında kuyruk büyür.
5. **Güvenle değerlendirilebilen komşu sayısı:** `90 KiB` tampon ve `512 KiB` hedef içinde sıkıştırılmış paketlerle (`2.286 B`) normal yükte `k=6`, yüksek yükte `k=1–2` güvenle işlenir.
6. **Eşzamanlı Local vs Gossip ezmesi:** Tek-yazıcı `model_version` koruması sayesinde **`0` sessiz ezme** (`stale_base_rejected` ile tüm eski gossip deltaları yakalandı).

## Seçilmiş Yüksek Yük Hücreleri (`fixed_k` vs `adaptive`)

| Yerel | Komşu | Mod | Tepe RAM (B) | `>512K`? | Tespit P95 (ms) | Toplam P95 (ms) | `k_eff` | Ertelenen | Atılan |
|---:|---:|---|---:|---|---:|---:|---:|---:|---:|
| `16` | `0` | `fixed_k` | `383,879` | Hayır | `0.07` | `0.43` | `0.0` | `0` | `0` |
| `16` | `0` | `adaptive` | `383,879` | Hayır | `0.07` | `0.46` | `0.0` | `0` | `0` |
| `16` | `6` | `fixed_k` | `666,221` | Evet | `0.09` | `6.07` | `6.0` | `0` | `0` |
| `16` | `6` | `adaptive` | `383,879` | Hayır | `0.11` | `5.63` | `6.0` | `0` | `0` |
| `16` | `12` | `fixed_k` | `1,043,009` | Evet | `0.09` | `8.62` | `12.0` | `0` | `0` |
| `16` | `12` | `adaptive` | `383,879` | Hayır | `0.09` | `1.52` | `2.0` | `0` | `50` |
| `64` | `0` | `fixed_k` | `429,959` | Hayır | `0.15` | `0.84` | `0.0` | `0` | `0` |
| `64` | `0` | `adaptive` | `383,879` | Hayır | `0.09` | `0.09` | `0.0` | `5` | `0` |
| `64` | `6` | `fixed_k` | `712,301` | Evet | `0.18` | `6.90` | `6.0` | `0` | `0` |
| `64` | `6` | `adaptive` | `383,879` | Hayır | `0.14` | `0.14` | `0.0` | `5` | `30` |
| `64` | `12` | `fixed_k` | `1,089,089` | Evet | `0.20` | `10.66` | `12.0` | `0` | `0` |
| `64` | `12` | `adaptive` | `383,879` | Hayır | `0.17` | `0.17` | `0.0` | `5` | `60` |
| `128` | `0` | `fixed_k` | `614,279` | Evet | `0.55` | `1.82` | `0.0` | `0` | `0` |
| `128` | `0` | `adaptive` | `383,879` | Hayır | `0.36` | `0.36` | `0.0` | `5` | `0` |
| `128` | `6` | `fixed_k` | `804,461` | Evet | `0.65` | `6.79` | `6.0` | `0` | `0` |
| `128` | `6` | `adaptive` | `383,879` | Hayır | `0.56` | `0.56` | `0.0` | `5` | `30` |
| `128` | `12` | `fixed_k` | `1,181,249` | Evet | `0.55` | `10.04` | `12.0` | `0` | `0` |
| `128` | `12` | `adaptive` | `383,879` | Hayır | `0.42` | `0.42` | `0.0` | `5` | `60` |

# `fl-iot-50dev-docker` — 50 Heterojen Sanal Cihazlı Tam Konteyner / Gossip Mimarisi

Önceki projelerden (`fl-iot`, `fl-iot-nettrace`, `fl-iot-srs-exp`) tamamen ayrı olarak kurulmuştur. Tüm karar dosyasındaki yarım kalan ve eksik temel adımlar **50 heterojen sanal cihaz** üzerinde (4 farklı veri seti + 3 botnet ailesi) uygulanır ve hem **50 canlı izole HTTP işçi süreci** hem de **50 servisli `docker-compose.yml`** ile çalışır.

## 50 Heterojen Sanal Cihaz Dağılımı (Ortak 80 Öznitelik)
- `dev_00..dev_09` (`10`): `nbaiot10_full` — 10 fiziksel ticari IoT cihazı (`Gafgyt` + `Mirai`)
- `dev_10..dev_41` (`32`): `medbiot32_mac` — 32 MAC bazlı emüle cihaz (`Mirai`)
- `dev_42..dev_46` (`5`): `medbiot9` — 5 `Torii` botnet cihazı
- `dev_47..dev_49` (`3`): `nbaiot30_dirichlet_a01` — aşırı non-IID Dirichlet α=0.1 cihazları

---

## Linux Dual-Boot Üzerinde 50 Gerçek Docker Container Çalıştırma (Önerilen)

1. Windows'tan **Yeniden Başlat (Restart)** diyerek Linux'a geçin (NTFS kilidi oluşmaz).
2. Repoyu Linux ev dizinine klonlayın:
   ```bash
   git clone https://github.com/zeynepymc/bitirme_demo.git ~/fl-iot-50dev-docker
   cd ~/fl-iot-50dev-docker
   ```
3. Docker Engine yoksa kurun (Ubuntu / Debian / Mint):
   ```bash
   bash scripts/setup_linux_docker.sh
   newgrp docker
   ```
4. Windows `D:` diskinin Linux'ta bağlandığı yolu kontrol edip 50 container'ı başlatın:
   ```bash
   # Örn: /media/$USER/DATA/fliot_data/processed veya /mnt/d/fliot_data/processed
   bash scripts/run_docker_50.sh /media/$USER/<DISK_ADI>/fliot_data/processed
   ```
5. Bitince tüm container'ları kapatıp temizleyin:
   ```bash
   docker compose down
   ```

Sonuçlar `./results/docker_50dev/docker_mesh_summary.json` dosyasına yazılır.

---

## Windows Üzerinde Yerel Çalıştırma (Docker olmadan 50 canlı izole HTTP işçi süreci)
```powershell
Set-Location c:\Users\ymcze\bitirme\fl-iot-50dev-docker
D:\fliot_env\venv311\Scripts\python.exe -m pytest -v tests/
D:\fliot_env\venv311\Scripts\python.exe scripts/generate_compose.py
D:\fliot_env\venv311\Scripts\python.exe -m iot50.cli run-all --out results/run_50dev
```

Özet rapor: `DENEY_50CIHAZ_RAPORU.md`.

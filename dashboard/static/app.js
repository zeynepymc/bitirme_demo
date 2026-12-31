/* FL-IoT 50-Device Live Telemetry & Jury Demo Console (Zero external deps, HiDPI Canvas) */
(function () {
  "use strict";

  const C = {
    bg: "#0e161f",
    grid: "#1d2938",
    axis: "#3a4f66",
    ink: "#e6edf5",
    muted: "#8b9eb0",
    accent: "#2dd4bf",
    honest: "#10b981",
    attacker: "#ef4444",
    quarantine: "#f59e0b",
    cold: "#38bdf8",
  };

  const state = {
    scenarios: [],
    currentId: "sleeper_30",
    data: null,
    roundIdx: 0,
    playing: false,
    playTimer: null,
    pulsePhase: 0,
    selectedNode: null,
    dockerLive: null,
    dockerRef: null,
    nodeScreenPos: [],
    livePollTimer: null,
  };

  const els = {
    tabs: document.getElementById("scenarioTabs"),
    dockerBadge: document.getElementById("dockerBadge"),
    dataSourceBadge: document.getElementById("dataSourceBadge"),
    kpiContainers: document.getElementById("kpiContainers"),
    kpiRamSub: document.getElementById("kpiRamSub"),
    kpiRatio: document.getElementById("kpiRatio"),
    kpiRej: document.getElementById("kpiRej"),
    kpiAuroc: document.getElementById("kpiAuroc"),
    kpiCombSub: document.getElementById("kpiCombSub"),
    btnPlay: document.getElementById("btnPlayPause"),
    btnLive: document.getElementById("btnLiveRun"),
    slider: document.getElementById("roundSlider"),
    roundLabel: document.getElementById("roundLabel"),
    roundTotal: document.getElementById("roundTotal"),
    liveBanner: document.getElementById("liveBanner"),
    scenarioTitle: document.getElementById("scenarioTitle"),
    scenarioDesc: document.getElementById("scenarioDesc"),
    inspector: document.getElementById("nodeInspector"),
    mseTitle: document.getElementById("mseChartTitle"),
    mseSub: document.getElementById("mseChartSub"),
    alarmTitle: document.getElementById("alarmChartTitle"),
    alarmSub: document.getElementById("alarmChartSub"),
    topoCanvas: document.getElementById("topoCanvas"),
    trustCanvas: document.getElementById("trustCanvas"),
    mseCanvas: document.getElementById("mseCanvas"),
    alarmCanvas: document.getElementById("alarmCanvas"),
  };

  function setupHiDPI(canvas) {
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(100, Math.floor(rect.width));
    const h = Math.max(80, Math.floor(rect.height));
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function fmtPct(v, digits = 1) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return "%" + (Number(v) * 100).toFixed(digits).replace(".", ",");
  }

  function fmtNum(v, digits = 2) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return Number(v).toFixed(digits).replace(".", ",");
  }

  function getRoundsList() {
    if (!state.data) return [];
    if (Array.isArray(state.data.round_stats) && state.data.round_stats.length) return state.data.round_stats;
    if (state.data.summary && Array.isArray(state.data.summary.round_history)) return state.data.summary.round_history;
    if (state.data.budget_on && Array.isArray(state.data.budget_on.round_history)) return state.data.budget_on.round_history;
    return [];
  }

  function getNodesList() {
    if (!state.data) return [];
    if (Array.isArray(state.data.nodes)) return state.data.nodes;
    return [];
  }

  function showBanner(msg, isError = false) {
    if (!msg) {
      els.liveBanner.classList.add("hidden");
      return;
    }
    els.liveBanner.textContent = msg;
    els.liveBanner.style.borderColor = isError ? "rgba(239,68,68,0.55)" : "rgba(245,158,11,0.45)";
    els.liveBanner.style.background = isError ? "rgba(239,68,68,0.12)" : "rgba(245,158,11,0.10)";
    els.liveBanner.style.color = isError ? "#fca5a5" : "#fcd34d";
    els.liveBanner.classList.remove("hidden");
  }

  async function fetchJson(url, opts) {
    const r = await fetch(url, opts);
    if (!r.ok) {
      let msg = "HTTP " + r.status;
      try {
        const j = await r.json();
        if (j.error) msg = j.error;
      } catch (_) {}
      throw new Error(msg);
    }
    return r.json();
  }

  function renderTabs() {
    els.tabs.innerHTML = "";
    state.scenarios.forEach((sc) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "tab-btn" + (sc.id === state.currentId ? " active" : "");
      b.textContent = sc.label;
      b.disabled = !sc.available;
      b.addEventListener("click", () => loadScenario(sc.id));
      els.tabs.appendChild(b);
    });
  }

  async function loadScenario(id) {
    stopPlay();
    state.currentId = id;
    renderTabs();
    try {
      const data = await fetchJson(`/api/scenario/${id}`);
      state.data = data;
      const rounds = getRoundsList();
      state.roundIdx = Math.max(0, rounds.length - 1);
      els.slider.max = String(Math.max(0, rounds.length - 1));
      els.slider.value = String(state.roundIdx);
      els.roundLabel.textContent = String(state.roundIdx + (rounds.length ? 1 : 0));
      els.roundTotal.textContent = String(rounds.length);
      els.scenarioTitle.textContent = data.title || id;
      els.scenarioDesc.textContent = data.description || "Gerçek 50 cihaz verisiyle elde edilmiş deney kaydı";
      els.dataSourceBadge.textContent = "Kaynak: " + (data.source || "docs/demo_data");
      updateKpis();
      renderInspector();
      drawAll();
      showBanner("");
    } catch (err) {
      showBanner("Senaryo yüklenemedi: " + err.message, true);
    }
  }

  function updateKpis() {
    const d = state.data;
    if (!d) return;
    if (d.compression_ratio_mean) {
      els.kpiRatio.textContent = fmtNum(d.compression_ratio_mean, 2);
    }
    const ov = d.overall || (d.summary && d.summary.overall) || (d.budget_on && d.budget_on.overall) || null;
    const rej = d.attacker_reject_rate !== undefined
      ? d.attacker_reject_rate
      : (d.budget_on ? d.budget_on.attacker_reject_rate : null);
    const combRej = d.combined_rejected !== undefined
      ? d.combined_rejected
      : (d.summary ? d.summary.combined_rejected : (d.budget_on ? d.budget_on.combined_rejected : null));
    els.kpiRej.textContent = rej !== null && rej !== undefined ? fmtPct(rej, 1) : "—";
    els.kpiAuroc.textContent = ov ? ("AUROC " + fmtPct(ov.auroc, 2)) : "AUROC —";
    els.kpiCombSub.textContent = "Birleşik ret: " + (combRej !== null && combRej !== undefined ? combRej : "—");
  }

  function renderInspector() {
    const nodes = getNodesList();
    if (state.selectedNode === null || !nodes[state.selectedNode]) {
      els.inspector.innerHTML = '<p class="muted">Topolojideki 50 düğümden birine tıklayarak gerçek container bilgilerini, donanım profilini ve metriklerini inceleyin.</p>';
      return;
    }
    const n = nodes[state.selectedNode];
    const r = getRoundsList()[state.roundIdx] || {};
    const qSet = new Set(r.quarantined_nodes || []);
    const isQ = qSet.has(n.device_idx);
    const roleLabel = isQ ? "Karantinada" : (n.is_attacker ? "Saldırgan" : (n.is_cold_start ? "Soğuk Başlangıç" : "Dürüst"));
    const roleColor = isQ ? C.quarantine : (n.is_attacker ? C.attacker : (n.is_cold_start ? C.cold : C.honest));
    const liveInfo = state.dockerLive && state.dockerLive.per_container_mib
      ? state.dockerLive.per_container_mib[n.container_name]
      : null;
    const memStr = liveInfo ? `${fmtNum(liveInfo.mem_mib, 1)} MiB (${liveInfo.cpu})` : (n.docker_mem_mib ? `${fmtNum(n.docker_mem_mib, 1)} MiB` : `${fmtNum(n.rss_mb, 1)} MB`);

    els.inspector.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <strong>${n.container_name || ("iot-dev-" + String(n.device_idx).padStart(2, "0"))}</strong>
        <span style="color:${roleColor};font-weight:600;font-size:12px;">${roleLabel}</span>
      </div>
      <div style="color:${C.muted};font-size:11.5px;margin-top:2px;">${n.device_id || ""}</div>
      <div class="kv-grid">
        <div class="kv-item"><span class="kv-k">Veri Seti</span><span class="kv-v">${n.dataset || "—"}</span></div>
        <div class="kv-item"><span class="kv-k">Profil</span><span class="kv-v">${n.profile || "—"}</span></div>
        <div class="kv-item"><span class="kv-k">RAM (Gerçek)</span><span class="kv-v">${memStr}</span></div>
        <div class="kv-item"><span class="kv-k">Uyanma (p_wake)</span><span class="kv-v">${n.p_wake !== undefined ? fmtPct(n.p_wake, 0) : "—"}</span></div>
        <div class="kv-item"><span class="kv-k">test_benign_MSE</span><span class="kv-v">${n.test_benign_mse !== undefined ? fmtNum(n.test_benign_mse, 3) : "—"}</span></div>
        <div class="kv-item"><span class="kv-k">AUROC / TPR</span><span class="kv-v">${n.auroc !== undefined ? fmtPct(n.auroc, 1) : "—"} / ${n.tpr !== undefined ? fmtPct(n.tpr, 1) : "—"}</span></div>
      </div>
    `;
  }

  function drawShape(ctx, x, y, r, dataset) {
    ctx.beginPath();
    if (dataset === "medbiot32_mac") {
      ctx.rect(x - r * 0.85, y - r * 0.85, r * 1.7, r * 1.7);
    } else if (dataset === "medbiot9") {
      ctx.moveTo(x, y - r * 1.15);
      ctx.lineTo(x + r * 1.05, y + r * 0.9);
      ctx.lineTo(x - r * 1.05, y + r * 0.9);
      ctx.closePath();
    } else if (dataset === "nbaiot30_dirichlet_a01") {
      ctx.moveTo(x, y - r * 1.15);
      ctx.lineTo(x + r * 1.05, y);
      ctx.lineTo(x, y + r * 1.15);
      ctx.lineTo(x - r * 1.05, y);
      ctx.closePath();
    } else {
      ctx.arc(x, y, r, 0, Math.PI * 2);
    }
  }

  function drawTopology() {
    const { ctx, w, h } = setupHiDPI(els.topoCanvas);
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, w, h);

    // subtle coordinate grid
    ctx.strokeStyle = C.grid;
    ctx.lineWidth = 1;
    for (let i = 1; i < 6; i++) {
      const gx = (w * i) / 6;
      const gy = (h * i) / 6;
      ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, h); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(w, gy); ctx.stroke();
    }

    const rounds = getRoundsList();
    const cur = rounds[state.roundIdx] || {};
    const nodes = getNodesList();
    const positions = cur.node_positions || (state.data && state.data.default_positions) || [];
    const pad = 28;

    const screenPts = [];
    for (let i = 0; i < 50; i++) {
      const p = positions[i] || [((i * 19 + 11) % 90) + 5, ((i * 31 + 17) % 86) + 7];
      const sx = pad + (p[0] / 100) * (w - pad * 2);
      const sy = pad + (p[1] / 100) * (h - pad * 2);
      screenPts.push([sx, sy]);
    }
    state.nodeScreenPos = screenPts;

    // Edges + animated 2.28 KB packet pulses
    const edges = cur.active_edges || [];
    edges.forEach((e, idx) => {
      const a = screenPts[e[0]];
      const b = screenPts[e[1]];
      if (!a || !b) return;
      const acc = e[2] === 1;
      ctx.strokeStyle = acc ? "rgba(16,185,129,0.22)" : "rgba(239,68,68,0.22)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
      ctx.stroke();

      if (idx < 38) {
        const t = (state.pulsePhase + idx * 0.13) % 1;
        const px = a[0] + (b[0] - a[0]) * t;
        const py = a[1] + (b[1] - a[1]) * t;
        ctx.fillStyle = acc ? "rgba(45,212,191,0.9)" : "rgba(239,68,68,0.85)";
        ctx.beginPath();
        ctx.arc(px, py, 2.1, 0, Math.PI * 2);
        ctx.fill();
      }
    });

    const qSet = new Set(cur.quarantined_nodes || []);
    const atkSet = new Set((state.data && state.data.attacker_indices) || []);
    const coldSet = new Set((state.data && state.data.cold_start_indices) || []);

    for (let i = 0; i < 50; i++) {
      const n = nodes[i] || { device_idx: i, dataset: i < 10 ? "nbaiot10_full" : (i < 42 ? "medbiot32_mac" : (i < 47 ? "medbiot9" : "nbaiot30_dirichlet_a01")) };
      const [x, y] = screenPts[i];
      const isAtk = Boolean(n.is_attacker || atkSet.has(i));
      const isCold = Boolean(n.is_cold_start || coldSet.has(i));
      const isQ = qSet.has(i);
      const isSel = state.selectedNode === i;
      const color = isQ ? C.quarantine : (isAtk ? C.attacker : (isCold ? C.cold : C.honest));

      if (isQ || isSel) {
        ctx.strokeStyle = isSel ? C.accent : "rgba(245,158,11,0.75)";
        ctx.lineWidth = isSel ? 2.4 : 1.8;
        ctx.beginPath();
        ctx.arc(x, y, isSel ? 12 : 10.5, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.fillStyle = color;
      drawShape(ctx, x, y, 6.2, n.dataset);
      ctx.fill();
      ctx.strokeStyle = "#081018";
      ctx.lineWidth = 1;
      ctx.stroke();
    }

    // Round status badge in canvas corner
    const phaseText = cur.attack_active
      ? `Tur ${state.roundIdx + 1} · SALDIRI AKTİF · Karantina: ${fmtNum(cur.mean_quarantined_total || 0, 1)}`
      : `Tur ${state.roundIdx + 1} · Normal / Isınma · Kabul: ${cur.honest_accept_rate !== undefined && cur.honest_accept_rate !== null ? fmtPct(cur.honest_accept_rate, 1) : "—"}`;
    ctx.fillStyle = "rgba(12,18,25,0.82)";
    ctx.fillRect(10, 10, Math.min(w - 20, 320), 24);
    ctx.strokeStyle = cur.attack_active ? "rgba(239,68,68,0.5)" : C.axis;
    ctx.strokeRect(10, 10, Math.min(w - 20, 320), 24);
    ctx.fillStyle = cur.attack_active ? "#fca5a5" : C.ink;
    ctx.font = "600 11.5px system-ui, sans-serif";
    ctx.fillText(phaseText, 18, 26);
  }

  function drawLineSeries(ctx, w, h, seriesList, yMin, yMax, hlines = [], labels = []) {
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, w, h);
    const pl = 42, pr = 14, pt = 18, pb = 26;
    const pw = Math.max(10, w - pl - pr);
    const ph = Math.max(10, h - pt - pb);
    const n = Math.max(1, labels.length);
    const xAt = (i) => pl + (n === 1 ? pw / 2 : (i / (n - 1)) * pw);
    const yAt = (v) => pt + ph - ((v - yMin) / Math.max(yMax - yMin, 1e-6)) * ph;

    // grid
    ctx.strokeStyle = C.grid;
    ctx.lineWidth = 1;
    for (let g = 0; g <= 4; g++) {
      const y = pt + (ph * g) / 4;
      ctx.beginPath(); ctx.moveTo(pl, y); ctx.lineTo(pl + pw, y); ctx.stroke();
      const val = yMax - ((yMax - yMin) * g) / 4;
      ctx.fillStyle = C.muted;
      ctx.font = "10.5px system-ui, sans-serif";
      ctx.fillText(val >= 10 ? val.toFixed(0) : val.toFixed(2), 4, y + 3.5);
    }

    // threshold lines
    hlines.forEach((hl) => {
      const y = yAt(hl.value);
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = hl.color;
      ctx.lineWidth = 1.1;
      ctx.beginPath(); ctx.moveTo(pl, y); ctx.lineTo(pl + pw, y); ctx.stroke();
      ctx.restore();
      ctx.fillStyle = hl.color;
      ctx.font = "10px system-ui, sans-serif";
      ctx.fillText(hl.label, pl + 4, y - 3);
    });

    // current round cursor
    if (state.roundIdx < n) {
      const cx = xAt(state.roundIdx);
      ctx.strokeStyle = "rgba(45,212,191,0.35)";
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(cx, pt); ctx.lineTo(cx, pt + ph); ctx.stroke();
    }

    seriesList.forEach((s) => {
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      let started = false;
      s.values.forEach((v, i) => {
        if (v === null || v === undefined || Number.isNaN(Number(v))) return;
        const x = xAt(i), y = yAt(Number(v));
        if (!started) { ctx.moveTo(x, y); started = true; }
        else ctx.lineTo(x, y);
      });
      ctx.stroke();

      s.values.forEach((v, i) => {
        if (v === null || v === undefined || Number.isNaN(Number(v))) return;
        ctx.fillStyle = s.color;
        ctx.beginPath(); ctx.arc(xAt(i), yAt(Number(v)), i === state.roundIdx ? 4 : 2.5, 0, Math.PI * 2); ctx.fill();
      });
    });

    // x labels
    ctx.fillStyle = C.muted;
    ctx.font = "10px system-ui, sans-serif";
    labels.forEach((lb, i) => {
      if (n > 10 && i % 2 === 1 && i !== n - 1) return;
      ctx.fillText(lb, xAt(i) - 5, h - 8);
    });

    // compact top legend
    let lx = pl;
    seriesList.forEach((s) => {
      ctx.fillStyle = s.color;
      ctx.fillRect(lx, 5, 10, 3);
      ctx.fillStyle = C.ink;
      ctx.font = "10.5px system-ui, sans-serif";
      ctx.fillText(s.label, lx + 14, 10);
      lx += ctx.measureText(s.label).width + 28;
    });
  }

  function drawBars(ctx, w, h, groups, yMax, legendItems) {
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, w, h);
    const pl = 44, pr = 14, pt = 22, pb = 28;
    const pw = Math.max(10, w - pl - pr);
    const ph = Math.max(10, h - pt - pb);
    ctx.strokeStyle = C.grid;
    for (let g = 0; g <= 4; g++) {
      const y = pt + (ph * g) / 4;
      ctx.beginPath(); ctx.moveTo(pl, y); ctx.lineTo(pl + pw, y); ctx.stroke();
      const val = yMax - (yMax * g) / 4;
      ctx.fillStyle = C.muted;
      ctx.font = "10.5px system-ui, sans-serif";
      ctx.fillText(val >= 10 ? val.toFixed(0) : val.toFixed(1), 4, y + 3.5);
    }

    const gw = pw / Math.max(groups.length, 1);
    groups.forEach((grp, gi) => {
      const bw = Math.min(26, (gw * 0.72) / Math.max(grp.bars.length, 1));
      const startX = pl + gi * gw + (gw - bw * grp.bars.length) / 2;
      grp.bars.forEach((b, bi) => {
        const bh = Math.max(2, (Math.max(0, b.val) / Math.max(yMax, 1e-6)) * ph);
        const x = startX + bi * bw;
        const y = pt + ph - bh;
        ctx.fillStyle = b.color;
        ctx.fillRect(x, y, bw - 2, bh);
        ctx.fillStyle = C.ink;
        ctx.font = "9.5px system-ui, sans-serif";
        ctx.fillText(b.text || "", x, y - 3);
      });
      ctx.fillStyle = C.muted;
      ctx.font = "10.5px system-ui, sans-serif";
      ctx.fillText(grp.label, pl + gi * gw + gw * 0.16, h - 9);
    });

    let lx = pl;
    legendItems.forEach((li) => {
      ctx.fillStyle = li.color;
      ctx.fillRect(lx, 7, 9, 9);
      ctx.fillStyle = C.ink;
      ctx.font = "10.5px system-ui, sans-serif";
      ctx.fillText(li.label, lx + 13, 15);
      lx += ctx.measureText(li.label).width + 26;
    });
  }

  function drawTrustChart() {
    const { ctx, w, h } = setupHiDPI(els.trustCanvas);
    const rounds = getRoundsList();
    if (!rounds.length) {
      drawLineSeries(ctx, w, h, [], 0, 1, [], []);
      return;
    }
    const labels = rounds.map((r) => "T" + (r.round + 1));
    const hon = rounds.map((r) => r.honest_mean_trust ?? null);
    const atk = rounds.map((r) => r.attacker_mean_trust ?? null);
    const series = [{ label: "Dürüst Güven", color: C.honest, values: hon }];
    if (atk.some((v) => v !== null)) {
      series.push({ label: "Saldırgan / Sleeper", color: C.attacker, values: atk });
    }
    if (rounds.some((r) => r.cold_start_mean_trust_received !== undefined && r.cold_start_mean_trust_received !== null)) {
      series.push({ label: "Yeni Cihaz", color: C.cold, values: rounds.map((r) => r.cold_start_mean_trust_received ?? null) });
    }
    drawLineSeries(ctx, w, h, series, 0.0, 0.95, [
      { value: 0.22, color: C.quarantine, label: "Karantina (0,22)" },
    ], labels);
  }

  function drawMseChart() {
    const { ctx, w, h } = setupHiDPI(els.mseCanvas);
    const d = state.data;
    if (!d) return;

    if (d.compare_bars) {
      els.mseTitle.textContent = "Savunma Kapalı vs Tam Savunma (Gerçek 50 Container)";
      els.mseSub.textContent = "test_benign_MSE (düşük daha iyi)";
      const groups = d.compare_bars.map((b) => ({
        label: b.label,
        bars: [
          { val: b.mse, color: b.color || C.accent, text: fmtNum(b.mse, 1) },
        ],
      }));
      const mx = Math.max(...d.compare_bars.map((b) => b.mse), 1) * 1.2;
      drawBars(ctx, w, h, groups, mx, [{ label: "test_benign_MSE", color: C.accent }]);
      return;
    }

    if (d.id === "sybil_30" && d.budget_off && d.budget_on) {
      els.mseTitle.textContent = "Sybil: Düşük-Güven Bütçesi Kapalı vs Açık (%20)";
      els.mseSub.textContent = "Kimlik döndürmeli %30 Sybil saldırısında dürüst MSE ve red oranı";
      const groups = [
        { label: "Bütçe Kapalı", bars: [{ val: d.budget_off.honest_overall.test_benign_mse, color: C.attacker, text: fmtNum(d.budget_off.honest_overall.test_benign_mse, 1) }] },
        { label: "Bütçe Açık (%20)", bars: [{ val: d.budget_on.honest_overall.test_benign_mse, color: C.honest, text: fmtNum(d.budget_on.honest_overall.test_benign_mse, 1) }] },
      ];
      const mx = Math.max(d.budget_off.honest_overall.test_benign_mse, d.budget_on.honest_overall.test_benign_mse, 1) * 1.25;
      drawBars(ctx, w, h, groups, mx, [{ label: "Dürüst MSE", color: C.honest }]);
      return;
    }

    const rounds = getRoundsList();
    if (rounds.length && rounds[0].overall_dev_mse !== undefined) {
      els.mseTitle.textContent = "Geliştirme MSE & Yeni Cihaz Isınma Eğrisi";
      els.mseSub.textContent = "Tur bazında dev_MSE gelişimi";
      const labels = rounds.map((r) => "T" + (r.round + 1));
      const vals = rounds.map((r) => r.overall_dev_mse ?? null);
      const csVals = rounds.map((r) => r.cold_start_dev_mse ?? null);
      const allV = vals.concat(csVals).filter((v) => v !== null);
      const mx = Math.max(...allV, 1) * 1.15;
      const series = [{ label: "Genel dev_MSE", color: C.accent, values: vals }];
      if (csVals.some((v) => v !== null)) {
        series.push({ label: "Soğuk Başlangıç (5)", color: C.cold, values: csVals });
      }
      drawLineSeries(ctx, w, h, series, 0, mx, [], labels);
      return;
    }

    if (rounds.length) {
      els.mseTitle.textContent = "Eğitim Kaybı & Saldırgan Reddi";
      els.mseSub.textContent = "Tur bazında gerçek container metrikleri";
      const labels = rounds.map((r) => "T" + (r.round + 1));
      const lossV = rounds.map((r) => r.mean_train_loss ?? null);
      const mx = Math.max(...lossV.filter((v) => v !== null), 1) * 1.2;
      drawLineSeries(ctx, w, h, [{ label: "Eğitim MSE", color: C.cold, values: lossV }], 0, mx, [], labels);
      return;
    }

    els.mseTitle.textContent = "k-of-n Alarm Özeti";
    els.mseSub.textContent = "Saldırı onay TPR vs Yanlış alarm FPR";
    const ref = d.synthetic_ref || [];
    const groups = ref.map((r) => ({
      label: "k=" + r.k_required,
      bars: [
        { val: r.attack_confirm_tpr * 100, color: C.honest, text: (r.attack_confirm_tpr * 100).toFixed(0) },
        { val: r.false_alarm_fpr * 100, color: C.attacker, text: (r.false_alarm_fpr * 100).toFixed(0) },
      ],
    }));
    drawBars(ctx, w, h, groups, 115, [
      { label: "Saldırı Onay TPR (%)", color: C.honest },
      { label: "Yanlış Alarm FPR (%)", color: C.attacker },
    ]);
  }

  function drawAlarmChart() {
    const { ctx, w, h } = setupHiDPI(els.alarmCanvas);
    const d = state.data;
    if (!d) return;

    const alarmRows = d.alarm_summary || d.synthetic_ref || null;
    if (d.id === "k_of_n_alarm" && d.synthetic_ref) {
      els.alarmTitle.textContent = "Düşürülen Oy Dağılımı (k=2, 3, 4)";
      els.alarmSub.textContent = "TTL süresi dolan, kopya ve karantinadaki oylar";
      const groups = d.synthetic_ref.map((r) => ({
        label: "k=" + r.k_required,
        bars: [
          { val: r.dropped_ttl, color: C.cold, text: String(r.dropped_ttl) },
          { val: r.dropped_duplicate, color: C.quarantine, text: String(r.dropped_duplicate) },
          { val: r.dropped_quarantined, color: C.attacker, text: String(r.dropped_quarantined) },
        ],
      }));
      const mx = Math.max(...d.synthetic_ref.map((r) => r.dropped_quarantined), 10) * 1.2;
      drawBars(ctx, w, h, groups, mx, [
        { label: "TTL", color: C.cold },
        { label: "Kopya", color: C.quarantine },
        { label: "Karantina", color: C.attacker },
      ]);
      return;
    }

    const rounds = getRoundsList();
    if (rounds.length) {
      els.alarmTitle.textContent = "Tur Bazında Birleşik Ret & Davranış Sapması";
      els.alarmSub.textContent = "50 cihaz genelinde tetiklenen toplam ret ve sapma uyarıları";
      const groups = rounds.map((r) => ({
        label: "T" + (r.round + 1),
        bars: [
          { val: r.combined_rejected || 0, color: C.quarantine, text: String(r.combined_rejected || 0) },
          { val: r.drift_alerts_round || 0, color: C.attacker, text: String(r.drift_alerts_round || 0) },
        ],
      }));
      const mx = Math.max(5, ...rounds.map((r) => Math.max(r.combined_rejected || 0, r.drift_alerts_round || 0))) * 1.25;
      drawBars(ctx, w, h, groups, mx, [
        { label: "Birleşik Ret", color: C.quarantine },
        { label: "Sapma Uyarısı (Δe)", color: C.attacker },
      ]);
      return;
    }

    if (alarmRows && alarmRows.length) {
      const groups = alarmRows.map((r) => ({
        label: "k=" + r.k_required,
        bars: [
          { val: r.attack_confirm_tpr * 100, color: C.honest, text: (r.attack_confirm_tpr * 100).toFixed(0) },
          { val: r.false_alarm_fpr * 100, color: C.attacker, text: (r.false_alarm_fpr * 100).toFixed(0) },
        ],
      }));
      drawBars(ctx, w, h, groups, 115, [
        { label: "TPR (%)", color: C.honest },
        { label: "FPR (%)", color: C.attacker },
      ]);
    }
  }

  function drawAll() {
    drawTopology();
    drawTrustChart();
    drawMseChart();
    drawAlarmChart();
  }

  function stopPlay() {
    state.playing = false;
    els.btnPlay.textContent = "Oynat";
    if (state.playTimer) {
      clearInterval(state.playTimer);
      state.playTimer = null;
    }
  }

  function togglePlay() {
    const rounds = getRoundsList();
    if (!rounds.length) return;
    if (state.playing) {
      stopPlay();
      return;
    }
    state.playing = true;
    els.btnPlay.textContent = "Duraklat";
    if (state.roundIdx >= rounds.length - 1) state.roundIdx = 0;
    state.playTimer = setInterval(() => {
      const list = getRoundsList();
      if (state.roundIdx >= list.length - 1) {
        stopPlay();
        return;
      }
      state.roundIdx += 1;
      els.slider.value = String(state.roundIdx);
      els.roundLabel.textContent = String(state.roundIdx + 1);
      renderInspector();
      drawAll();
    }, 950);
  }

  async function refreshDockerStatus() {
    try {
      const st = await fetchJson("/api/docker/status");
      state.dockerLive = st.live;
      state.dockerRef = st.reference;
      if (st.live && st.live.active_workers > 0) {
        els.dockerBadge.className = "status-pill online";
        els.dockerBadge.textContent = `Canlı Docker: ${st.live.active_workers}/50 aktif`;
        els.kpiContainers.textContent = String(st.live.active_workers);
        els.kpiRamSub.textContent = `canlı RAM: ${fmtNum(st.live.mean_mem_mib, 1)} MiB ort · ${fmtNum(st.live.total_mem_mib, 0)} MiB top`;
        els.btnLive.disabled = Boolean(st.live_run && st.live_run.running);
      } else {
        els.dockerBadge.className = "status-pill offline";
        els.dockerBadge.textContent = "Replay Modu (Gerçek Veri)";
        els.kpiContainers.textContent = "50";
        if (st.reference) {
          els.kpiRamSub.textContent = `kayıtlı RAM: ${fmtNum(st.reference.worker_mem_mib_mean, 1)} MiB ort · ${fmtNum(st.reference.worker_mem_mib_total, 0)} MiB top`;
        }
        els.btnLive.disabled = false;
      }
      if (st.live_run && st.live_run.running && !state.livePollTimer) {
        pollLiveRun();
      }
    } catch (_) {}
  }

  async function startLiveRun() {
    const sc = ["clean", "sign_flip_30", "sleeper_30", "sybil_30"].includes(state.currentId)
      ? state.currentId
      : "sleeper_30";
    try {
      const res = await fetchJson("/api/live/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scenario: sc }),
      });
      showBanner(`Canlı 50-container koşusu başlatıldı: ${res.scenario}`);
      pollLiveRun();
    } catch (err) {
      showBanner(err.message, true);
    }
  }

  function pollLiveRun() {
    if (state.livePollTimer) clearInterval(state.livePollTimer);
    state.livePollTimer = setInterval(async () => {
      try {
        const st = await fetchJson("/api/live/state");
        if (st.progress && Array.isArray(st.progress.round_stats) && st.progress.round_stats.length) {
          state.data = {
            ...(state.data || {}),
            title: `Canlı 50 Container — ${st.scenario}`,
            source: "canli_docker_mesh",
            attacker_indices: st.progress.attacker_indices || [],
            round_stats: st.progress.round_stats,
          };
          const rl = st.progress.round_stats.length;
          state.roundIdx = rl - 1;
          els.slider.max = String(Math.max(0, rl - 1));
          els.slider.value = String(state.roundIdx);
          els.roundLabel.textContent = String(rl);
          els.roundTotal.textContent = String(st.progress.rounds_total || rl);
          drawAll();
          showBanner(`Canlı koşu sürüyor (${st.scenario}): Tur ${st.progress.round_done}/${st.progress.rounds_total}`);
        }
        if (!st.running) {
          clearInterval(state.livePollTimer);
          state.livePollTimer = null;
          els.btnLive.disabled = false;
          if (st.error) {
            showBanner("Canlı koşu hatası: " + st.error, true);
          } else {
            showBanner(`Canlı 50-container koşusu tamamlandı (${st.scenario}).`);
          }
        }
      } catch (_) {}
    }, 900);
  }

  els.btnPlay.addEventListener("click", togglePlay);
  els.btnLive.addEventListener("click", startLiveRun);
  els.slider.addEventListener("input", () => {
    stopPlay();
    state.roundIdx = Number(els.slider.value) || 0;
    const rl = getRoundsList().length;
    els.roundLabel.textContent = String(rl ? state.roundIdx + 1 : 0);
    renderInspector();
    drawAll();
  });

  els.topoCanvas.addEventListener("click", (ev) => {
    const rect = els.topoCanvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;
    let best = -1, bestD = 16;
    state.nodeScreenPos.forEach((pt, idx) => {
      const d = Math.hypot(mx - pt[0], my - pt[1]);
      if (d < bestD) { bestD = d; best = idx; }
    });
    state.selectedNode = best >= 0 ? best : null;
    renderInspector();
    drawTopology();
  });

  window.addEventListener("resize", drawAll);

  // Subtle animation loop solely for active gossip packet pulses
  function animate() {
    state.pulsePhase = (state.pulsePhase + 0.009) % 1;
    if (state.data) drawTopology();
    requestAnimationFrame(animate);
  }

  async function refreshStreamState(actionPayload) {
    try {
      const st = actionPayload
        ? await fetchJson("/api/stream-state", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(actionPayload),
          })
        : await fetchJson("/api/stream-state");
      const pill = document.getElementById("streamStatusPill");
      if (pill) {
        pill.textContent = st.status;
        pill.className = "status-pill " + (st.status === "ACTIVE" ? "active" : "waiting");
      }
      const setTxt = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
      setTxt("stVersion", "v" + st.model_version);
      setTxt("stEvents", `${st.events_processed} / ${st.alerts_raised}`);
      setTxt("stStale", String(st.stale_base_rejected));
      setTxt("stDefer", `${st.deferred_training} (atılan: ${st.shed_peers})`);
    } catch (_) {}
  }

  async function loadAnalysisPanels() {
    const mmEl = document.getElementById("modelMatrixSummary");
    if (mmEl) {
      try {
        const mm = await fetchJson("/api/model-comparison");
        const rowsHtml = (mm.configs || []).map((r) =>
          `<tr><td>${r.label.split(" (")[0]}</td><td>%${r.memory_pct_512kib.toFixed(0)}</td><td>${fmtPct(r.clean_overall.auroc, 2)}</td><td>${fmtPct(r.sf30_attacker_reject, 1)}</td></tr>`
        ).join("");
        mmEl.innerHTML = `<table class="mini-table"><thead><tr><th>Model</th><th>512K</th><th>AUROC</th><th>SF30 Red</th></tr></thead><tbody>${rowsHtml}</tbody></table>`;
      } catch (_) {
        mmEl.textContent = "Veri henüz üretilmedi.";
      }
    }
    const flEl = document.getElementById("frLoadSummary");
    if (flEl) {
      try {
        const [fr, lm] = await Promise.all([fetchJson("/api/false-rejection"), fetchJson("/api/load-matrix")]);
        const cleanHard = (fr.rows || []).find((x) => x.profile === "hard_dev_winner" && x.scenario === "clean");
        const cleanSoft = (fr.rows || []).find((x) => x.profile === "soft_noniid_trust" && x.scenario === "clean");
        const sfSoft = (fr.rows || []).find((x) => x.profile === "soft_noniid_trust" && x.scenario === "sign_flip_30");
        const sm = lm.summary || {};
        flEl.innerHTML = `
          <div class="kv-grid">
            <div class="kv-item"><span class="kv-k">Temiz Karantina (Hard → Soft)</span><span class="kv-v">${cleanHard ? fmtNum(cleanHard.mean_quarantined_honest, 1) : "—"} → ${cleanSoft ? fmtNum(cleanSoft.mean_quarantined_honest, 1) : "—"}</span></div>
            <div class="kv-item"><span class="kv-k">Soft SF30 Sald. Red</span><span class="kv-v">${sfSoft ? fmtPct(sfSoft.attacker_reject_rate, 1) : "—"}</span></div>
            <div class="kv-item"><span class="kv-k">&gt;512 KiB Hücre (Sabit → Adapt.)</span><span class="kv-v">${sm.fixed_exceeds_512kib_cells ?? "—"}/30 → ${sm.adaptive_exceeds_512kib_cells ?? "—"}/30</span></div>
            <div class="kv-item"><span class="kv-k">Sessiz Model Ezme</span><span class="kv-v">${sm.silent_overwrites_total ?? 0}</span></div>
          </div>`;
      } catch (_) {
        flEl.textContent = "Veri henüz üretilmedi.";
      }
    }
  }

  async function init() {
    try {
      const info = await fetchJson("/api/scenarios");
      state.scenarios = info.scenarios || [];
      state.dockerRef = info.docker_stats_ref || null;
      renderTabs();
      await refreshDockerStatus();
      await refreshStreamState();
      await loadAnalysisPanels();
      const bP = document.getElementById("btnStreamPause");
      const bI = document.getElementById("btnStreamInject");
      const bB = document.getElementById("btnStreamBurst");
      if (bP) bP.addEventListener("click", () => refreshStreamState({ action: "pause_to_waiting" }));
      if (bI) bI.addEventListener("click", () => refreshStreamState({ action: "inject_traffic", n_events: 8, n_peers: 3, n_anomalies: 1 }));
      if (bB) bB.addEventListener("click", () => refreshStreamState({ action: "inject_traffic", n_events: 64, n_peers: 12, n_anomalies: 2, trigger_stale_gossip: true }));
      const firstAvail = state.scenarios.find((s) => s.id === "sleeper_30" && s.available)
        || state.scenarios.find((s) => s.available);
      if (firstAvail) await loadScenario(firstAvail.id);
      setInterval(refreshDockerStatus, 6000);
      requestAnimationFrame(animate);
    } catch (err) {
      showBanner("Sunucu bağlantısı kurulamadı: " + err.message, true);
    }
  }

  init();
})();

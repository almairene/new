(() => {
  const state = {
    scenario: "normal",
    climate: "temperate",
    horizon_hours: 48,
    seed: 107,
    simData: null,
    selectedIdx: 0,
    playTimer: null,
    debounceTimer: null,
  };

  const els = {
    scenarioBtns: document.querySelectorAll(".pill-btn[data-scenario]"),
    climateSelect: document.getElementById("climateSelect"),
    horizonSelect: document.getElementById("horizonSelect"),
    retrainBtn: document.getElementById("retrainBtn"),
    newSeedBtn: document.getElementById("newSeedBtn"),
    roofArea: document.getElementById("roofArea"),
    runoffCoeff: document.getElementById("runoffCoeff"),
    firstFlush: document.getElementById("firstFlush"),
    tankACap: document.getElementById("tankACap"),
    tankBCap: document.getElementById("tankBCap"),
    initFill: document.getElementById("initFill"),
    minReserve: document.getElementById("minReserve"),
    residents: document.getElementById("residents"),
    gardenArea: document.getElementById("gardenArea"),
    hourScrubber: document.getElementById("hourScrubber"),
    playPauseBtn: document.getElementById("playPauseBtn"),
    logFilterSelect: document.getElementById("logFilterSelect"),
    rainChart: document.getElementById("rainChart"),
    storageChart: document.getElementById("storageChart"),
    rainTooltip: document.getElementById("rainTooltip"),
    storageTooltip: document.getElementById("storageTooltip"),
  };

  function updateSliderLabels() {
    document.getElementById("valRoofArea").textContent = `${els.roofArea.value} m²`;
    document.getElementById("valFirstFlush").textContent = `${Number(els.firstFlush.value).toFixed(1)} mm`;
    document.getElementById("valTankACap").textContent = `${Number(els.tankACap.value).toLocaleString()} L`;
    document.getElementById("valTankBCap").textContent = `${Number(els.tankBCap.value).toLocaleString()} L`;
    document.getElementById("valInitFill").textContent = `${els.initFill.value}%`;
    document.getElementById("valMinReserve").textContent = `${els.minReserve.value}%`;
    document.getElementById("valResidents").textContent = els.residents.value;
    document.getElementById("valGardenArea").textContent = `${els.gardenArea.value} m²`;
  }

  function buildPayload() {
    const capA = Number(els.tankACap.value);
    const capB = Number(els.tankBCap.value);
    const fillFrac = Number(els.initFill.value) / 100;
    return {
      climate: state.climate,
      scenario: state.scenario,
      horizon_hours: Number(els.horizonSelect.value),
      seed: state.seed,
      roof_area_m2: Number(els.roofArea.value),
      runoff_coeff: Number(els.runoffCoeff.value),
      first_flush_mm: Number(els.firstFlush.value),
      tank_a_capacity_l: capA,
      tank_b_capacity_l: capB,
      tank_a_initial_l: Math.round(capA * fillFrac),
      tank_b_initial_l: Math.round(capB * fillFrac),
      min_reserve_pct: Number(els.minReserve.value),
      residents: Number(els.residents.value),
      garden_area_m2: Number(els.gardenArea.value),
    };
  }

  async function runSimulation() {
    updateSliderLabels();
    const payload = buildPayload();
    const res = await fetch("/api/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) return;
    state.simData = await res.json();
    const maxIdx = Math.max(0, state.simData.steps.length - 1);
    els.hourScrubber.max = String(maxIdx);
    if (state.selectedIdx > maxIdx) state.selectedIdx = 0;
    renderAll();
  }

  function scheduleSimulation() {
    updateSliderLabels();
    clearTimeout(state.debounceTimer);
    state.debounceTimer = setTimeout(runSimulation, 140);
  }

  function renderOriginTelemetry(w) {
    document.getElementById("t0Temp").textContent = `${w.temperature_c.toFixed(1)} °C`;
    document.getElementById("t0Humidity").textContent = `${w.humidity_pct.toFixed(0)}%`;
    document.getElementById("t0Pressure").textContent = `${w.pressure_hpa.toFixed(1)} hPa`;
    const sign = w.pressure_delta_3h > 0 ? "+" : "";
    document.getElementById("t0DeltaP").textContent = `${sign}${w.pressure_delta_3h.toFixed(1)} hPa`;
    document.getElementById("t0Clouds").textContent = `${w.cloud_cover_pct.toFixed(0)}%`;
    document.getElementById("t0Wind").textContent = `${w.wind_speed_kmh.toFixed(0)} km/h`;
  }

  function renderKPIs(data) {
    const s = data.summary;
    const m = data.model_metrics;

    document.getElementById("kpiSelfSuff").textContent = `${s.ai_self_sufficiency_pct.toFixed(1)}%`;
    document.getElementById("kpiSelfSuffSub").textContent =
      `Baseline: ${s.base_self_sufficiency_pct.toFixed(1)}% • Utilized: ${Math.round(s.ai_rain_utilized_l).toLocaleString()} L`;

    document.getElementById("kpiOverflowRed").textContent = `${s.overflow_reduction_pct.toFixed(1)}%`;
    document.getElementById("kpiOverflowSub").textContent =
      `AI: ${Math.round(s.ai_overflow_l).toLocaleString()} L vs Baseline: ${Math.round(s.base_overflow_l).toLocaleString()} L`;

    document.getElementById("kpiSavings").textContent = `$${s.cost_saved_usd.toFixed(2)}`;
    document.getElementById("kpiSavingsSub").textContent =
      `Inflow: ${Math.round(s.total_inflow_l).toLocaleString()} L • Pre-releases: ${s.pre_storm_releases_count}`;

    document.getElementById("kpiModelR2").textContent = `R² ${m.r2_score.toFixed(2)}`;
    document.getElementById("kpiModelSub").textContent =
      `RMSE: ${m.rmse_mm.toFixed(2)} mm/h • Storm F1: ${m.storm_f1.toFixed(2)}`;
  }

  function renderFeatureImportance(metrics) {
    const container = document.getElementById("featureImportanceList");
    document.getElementById("modelSampleBadge").textContent = `${metrics.train_samples} train pts`;
    container.innerHTML = "";
    const entries = Object.entries(metrics.feature_importance).slice(0, 8);
    const maxVal = entries.length ? entries[0][1] : 1;

    for (const [name, pct] of entries) {
      const row = document.createElement("div");
      row.className = "feature-row";
      const label = name.replace(/_/g, " ");
      row.innerHTML = `
        <span class="feature-name" title="${label}">${label}</span>
        <div class="feature-bar-bg">
          <div class="feature-bar-fill" style="width:${Math.max(4, (pct / maxVal) * 100)}%"></div>
        </div>
        <span class="feature-pct">${pct.toFixed(1)}%</span>
      `;
      container.appendChild(row);
    }
  }

  function renderDecisionLog(steps) {
    const container = document.getElementById("decisionLogList");
    const filter = els.logFilterSelect.value;
    container.innerHTML = "";

    const filtered = steps.filter((st, idx) => {
      if (filter === "all") return true;
      return (
        idx === 0 ||
        st.ai_action !== "HARVEST_NORMAL" ||
        st.actual_rain_mm >= 1.5 ||
        st.ai_overflow_l > 0
      );
    });

    for (const st of filtered) {
      const idx = st.lead_hour - 1;
      const item = document.createElement("div");
      item.className = `log-item${idx === state.selectedIdx ? " active" : ""}`;
      item.innerHTML = `
        <div class="log-top">
          <span class="log-hour">Hour +${st.lead_hour} (${String(st.hour_of_day).padStart(2, "0")}:00)</span>
          <span class="log-action ${st.ai_action}">${st.ai_action}</span>
        </div>
        <div class="log-reason">${st.ai_reason}</div>
      `;
      item.addEventListener("click", () => {
        state.selectedIdx = idx;
        els.hourScrubber.value = String(idx);
        renderTwinAtSelectedHour();
        drawRainChart();
        drawStorageChart();
        highlightActiveLog();
      });
      container.appendChild(item);
    }
  }

  function highlightActiveLog() {
    const items = document.querySelectorAll(".log-item");
    items.forEach((el) => el.classList.remove("active"));
    // Re-render only active class cleanly when needed
    const activeHourText = `Hour +${state.selectedIdx + 1} `;
    items.forEach((el) => {
      if (el.textContent.includes(activeHourText)) {
        el.classList.add("active");
      }
    });
  }

  function renderTwinAtSelectedHour() {
    const data = state.simData;
    if (!data || !data.steps.length) return;
    const step = data.steps[state.selectedIdx];
    const cfg = data.config;

    els.hourScrubber.value = String(state.selectedIdx);
    document.getElementById("currentHourBadge").textContent =
      `Hour +${step.lead_hour} / ${data.steps.length}`;

    // Inspector text
    const actionEl = document.getElementById("inspectorAction");
    actionEl.textContent = step.ai_action;
    actionEl.className = "action-pill";
    if (step.ai_action === "PRE_STORM_RELEASE") actionEl.classList.add("is-prerelease");
    else if (step.ai_action === "FIRST_FLUSH_DIVERT") actionEl.classList.add("is-firstflush");
    else if (step.ai_action === "MAINS_BACKUP") actionEl.classList.add("is-mains");

    document.getElementById("inspectorStormProb").textContent =
      `Storm Risk: ${step.storm_probability_pct.toFixed(0)}%`;
    document.getElementById("inspectorReason").textContent = step.ai_reason;
    document.getElementById("insPredRain").textContent = `${step.predicted_rain_mm.toFixed(2)} mm/h`;
    document.getElementById("insActRain").textContent = `${step.actual_rain_mm.toFixed(2)} mm/h`;
    document.getElementById("insInflow").textContent = `${step.inflow_l.toFixed(0)} L/h`;
    document.getElementById("insDemand").textContent =
      `${(step.indoor_demand_l + step.outdoor_demand_l).toFixed(0)} L/h`;
    document.getElementById("insPreRelease").textContent = `${step.ai_pre_release_l.toFixed(0)} L/h`;
    document.getElementById("insMains").textContent = `${step.ai_mains_backup_l.toFixed(0)} L/h`;

    // SVG Rain & Roof
    const rainGroup = document.getElementById("svgRainGroup");
    if (step.actual_rain_mm > 0.25) {
      rainGroup.setAttribute("opacity", String(Math.min(1, 0.35 + step.actual_rain_mm / 8)));
      rainGroup.classList.add("raining");
    } else {
      rainGroup.setAttribute("opacity", "0.18");
      rainGroup.classList.remove("raining");
    }
    document.getElementById("svgRainText").textContent = `${step.actual_rain_mm.toFixed(1)} mm/h`;
    document.getElementById("svgDemandText").textContent =
      `Demand: ${(step.indoor_demand_l + step.outdoor_demand_l).toFixed(0)} L/h`;

    // Tank A Water Level (y: 102..248, h: 146)
    const fracA = Math.min(1, Math.max(0, step.ai_tank_a_l / cfg.tank_a_capacity_l));
    const fillHA = 146 * fracA;
    const fillYA = 248 - fillHA;
    const rectA = document.getElementById("svgTankAFill");
    rectA.setAttribute("y", fillYA.toFixed(1));
    rectA.setAttribute("height", fillHA.toFixed(1));
    document.getElementById("svgTankAText").textContent = `${Math.round(step.ai_tank_a_l).toLocaleString()} L`;
    document.getElementById("svgTankAPct").textContent = `${(fracA * 100).toFixed(0)}%`;

    // Tank B Water Level (y: 118..248, h: 130)
    const fracB = Math.min(1, Math.max(0, step.ai_tank_b_l / cfg.tank_b_capacity_l));
    const fillHB = 130 * fracB;
    const fillYB = 248 - fillHB;
    const rectB = document.getElementById("svgTankBFill");
    rectB.setAttribute("y", fillYB.toFixed(1));
    rectB.setAttribute("height", fillHB.toFixed(1));
    document.getElementById("svgTankBText").textContent = `${Math.round(step.ai_tank_b_l).toLocaleString()} L`;
    document.getElementById("svgTankBPct").textContent = `${(fracB * 100).toFixed(0)}%`;

    // Active Pipe Highlights
    document.getElementById("pipeInflow").setAttribute("stroke", step.inflow_l > 5 ? "#38bdf8" : "#334155");
    document.getElementById("pipeFirstFlush").setAttribute("stroke", step.first_flush_diverted_l > 1 ? "#a78bfa" : "#334155");
    document.getElementById("valveFirstFlush").setAttribute("stroke", step.first_flush_diverted_l > 1 ? "#a78bfa" : "#64748b");
    document.getElementById("svgFFText").textContent = `${Math.round(step.first_flush_diverted_l)} L`;

    document.getElementById("pipeCascade").setAttribute(
      "stroke",
      step.ai_action === "CASCADE_TO_B" || (step.inflow_l > 10 && fracA > 0.96) ? "#38bdf8" : "#334155"
    );

    const preActive = step.ai_pre_release_l > 5;
    document.getElementById("pipePreRelease").setAttribute("stroke", preActive ? "#f59e0b" : "#334155");
    document.getElementById("valvePreRelease").setAttribute("stroke", preActive ? "#f59e0b" : "#64748b");
    document.getElementById("svgPreRelText").textContent = `${Math.round(step.ai_pre_release_l)} L/h`;

    document.getElementById("pipeOverflow").setAttribute("stroke", step.ai_overflow_l > 1 ? "#fb7185" : "#334155");
    document.getElementById("svgOverflowText").textContent = `${Math.round(step.ai_overflow_l)} L`;
  }

  function setupCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(320, Math.round(rect.width));
    const h = 240;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    return { ctx, w, h };
  }

  function drawRainChart() {
    const data = state.simData;
    if (!data) return;
    const { ctx, w, h } = setupCanvas(els.rainChart);
    const pts = data.forecast;
    const pad = { l: 42, r: 16, t: 18, b: 28 };
    const cw = w - pad.l - pad.r;
    const ch = h - pad.t - pad.b;

    const maxRain = Math.max(
      4,
      ...pts.map((p) => Math.max(p.p90_rain_mm, p.actual_rain_mm, p.predicted_rain_mm))
    );

    const xAt = (i) => pad.l + (i / Math.max(1, pts.length - 1)) * cw;
    const yAt = (v) => pad.t + ch - (v / maxRain) * ch;

    ctx.clearRect(0, 0, w, h);

    // Grid lines
    ctx.strokeStyle = "rgba(148,163,184,0.12)";
    ctx.lineWidth = 1;
    ctx.font = "11px Inter, sans-serif";
    ctx.fillStyle = "#64748b";
    for (let k = 0; k <= 4; k++) {
      const val = (maxRain * k) / 4;
      const y = yAt(val);
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();
      ctx.fillText(val.toFixed(1), 6, y + 4);
    }

    // P10-P90 uncertainty band
    ctx.beginPath();
    pts.forEach((p, i) => {
      const x = xAt(i);
      const y = yAt(p.p90_rain_mm);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    for (let i = pts.length - 1; i >= 0; i--) {
      ctx.lineTo(xAt(i), yAt(pts[i].p10_rain_mm));
    }
    ctx.closePath();
    ctx.fillStyle = "rgba(56, 189, 248, 0.16)";
    ctx.fill();

    // Actual rain bars
    const barW = Math.max(3, cw / pts.length - 2);
    ctx.fillStyle = "rgba(16, 185, 129, 0.72)";
    pts.forEach((p, i) => {
      const bh = (p.actual_rain_mm / maxRain) * ch;
      if (bh > 0.5) {
        ctx.fillRect(xAt(i) - barW / 2, pad.t + ch - bh, barW, bh);
      }
    });

    // ML predicted line
    ctx.beginPath();
    pts.forEach((p, i) => {
      const x = xAt(i);
      const y = yAt(p.predicted_rain_mm);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2.2;
    ctx.stroke();

    // Selected hour cursor
    const cx = xAt(state.selectedIdx);
    ctx.beginPath();
    ctx.moveTo(cx, pad.t);
    ctx.lineTo(cx, pad.t + ch);
    ctx.strokeStyle = "rgba(248, 250, 252, 0.55)";
    ctx.setLineDash([4, 3]);
    ctx.stroke();
    ctx.setLineDash([]);

    // X axis labels
    ctx.fillStyle = "#64748b";
    const step = Math.max(6, Math.round(pts.length / 6));
    for (let i = 0; i < pts.length; i += step) {
      ctx.fillText(`+${pts[i].lead_hour}h`, xAt(i) - 10, h - 8);
    }
  }

  function drawStorageChart() {
    const data = state.simData;
    if (!data) return;
    const { ctx, w, h } = setupCanvas(els.storageChart);
    const steps = data.steps;
    const totalCap = data.config.tank_a_capacity_l + data.config.tank_b_capacity_l;
    const pad = { l: 50, r: 16, t: 18, b: 28 };
    const cw = w - pad.l - pad.r;
    const ch = h - pad.t - pad.b;

    const xAt = (i) => pad.l + (i / Math.max(1, steps.length - 1)) * cw;
    const yAt = (v) => pad.t + ch - (Math.min(totalCap, Math.max(0, v)) / totalCap) * ch;

    ctx.clearRect(0, 0, w, h);

    // Grid & Capacity line
    ctx.strokeStyle = "rgba(148,163,184,0.12)";
    ctx.lineWidth = 1;
    ctx.font = "11px Inter, sans-serif";
    ctx.fillStyle = "#64748b";
    for (let k = 0; k <= 4; k++) {
      const val = (totalCap * k) / 4;
      const y = yAt(val);
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();
      ctx.fillText(`${(val / 1000).toFixed(1)}k`, 6, y + 4);
    }

    // Baseline total storage (dashed slate)
    ctx.beginPath();
    steps.forEach((st, i) => {
      const tot = st.base_tank_a_l + st.base_tank_b_l;
      const x = xAt(i);
      const y = yAt(tot);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#94a3b8";
    ctx.lineWidth = 1.8;
    ctx.setLineDash([5, 4]);
    ctx.stroke();
    ctx.setLineDash([]);

    // AI MPC total storage (solid cyan)
    ctx.beginPath();
    steps.forEach((st, i) => {
      const tot = st.ai_tank_a_l + st.ai_tank_b_l;
      const x = xAt(i);
      const y = yAt(tot);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2.4;
    ctx.stroke();

    // Markers for Pre-Storm Release (amber) and Baseline Overflow (rose)
    steps.forEach((st, i) => {
      const x = xAt(i);
      if (st.ai_pre_release_l > 15) {
        const y = yAt(st.ai_tank_a_l + st.ai_tank_b_l);
        ctx.fillStyle = "#f59e0b";
        ctx.beginPath();
        ctx.arc(x, y, 4, 0, Math.PI * 2);
        ctx.fill();
      }
      if (st.base_overflow_l > 10) {
        ctx.fillStyle = "#fb7185";
        ctx.fillRect(x - 2.5, pad.t + 2, 5, 10);
      }
    });

    // Selected hour cursor
    const cx = xAt(state.selectedIdx);
    ctx.beginPath();
    ctx.moveTo(cx, pad.t);
    ctx.lineTo(cx, pad.t + ch);
    ctx.strokeStyle = "rgba(248, 250, 252, 0.55)";
    ctx.setLineDash([4, 3]);
    ctx.stroke();
    ctx.setLineDash([]);

    // X axis labels
    ctx.fillStyle = "#64748b";
    const step = Math.max(6, Math.round(steps.length / 6));
    for (let i = 0; i < steps.length; i += step) {
      ctx.fillText(`+${steps[i].lead_hour}h`, xAt(i) - 10, h - 8);
    }
  }

  function attachChartInteraction(canvas, tooltip, mode) {
    canvas.addEventListener("mousemove", (ev) => {
      if (!state.simData) return;
      const rect = canvas.getBoundingClientRect();
      const padL = mode === "rain" ? 42 : 50;
      const padR = 16;
      const relX = ev.clientX - rect.left - padL;
      const cw = rect.width - padL - padR;
      const list = state.simData.steps;
      const frac = Math.min(1, Math.max(0, relX / Math.max(1, cw)));
      const idx = Math.round(frac * (list.length - 1));
      const st = list[idx];
      const fp = state.simData.forecast[idx];

      if (mode === "rain") {
        tooltip.innerHTML = `
          <strong>Hour +${st.lead_hour}</strong><br/>
          ML Pred: ${fp.predicted_rain_mm.toFixed(2)} mm/h (P90: ${fp.p90_rain_mm.toFixed(2)})<br/>
          Actual: ${fp.actual_rain_mm.toFixed(2)} mm/h • Risk: ${fp.storm_probability_pct.toFixed(0)}%
        `;
      } else {
        const aiTot = st.ai_tank_a_l + st.ai_tank_b_l;
        const baseTot = st.base_tank_a_l + st.base_tank_b_l;
        tooltip.innerHTML = `
          <strong>Hour +${st.lead_hour}</strong> (${st.ai_action})<br/>
          AI Total: ${Math.round(aiTot).toLocaleString()} L (Pre-rel: ${Math.round(st.ai_pre_release_l)} L)<br/>
          Baseline: ${Math.round(baseTot).toLocaleString()} L (Overflow: ${Math.round(st.base_overflow_l)} L)
        `;
      }

      tooltip.style.left = `${Math.min(rect.width - 210, Math.max(8, ev.clientX - rect.left + 12))}px`;
      tooltip.style.top = `${Math.max(8, ev.clientY - rect.top - 52)}px`;
      tooltip.classList.remove("hidden");
    });

    canvas.addEventListener("mouseleave", () => {
      tooltip.classList.add("hidden");
    });

    canvas.addEventListener("click", (ev) => {
      if (!state.simData) return;
      const rect = canvas.getBoundingClientRect();
      const padL = mode === "rain" ? 42 : 50;
      const padR = 16;
      const relX = ev.clientX - rect.left - padL;
      const cw = rect.width - padL - padR;
      const frac = Math.min(1, Math.max(0, relX / Math.max(1, cw)));
      state.selectedIdx = Math.round(frac * (state.simData.steps.length - 1));
      renderTwinAtSelectedHour();
      drawRainChart();
      drawStorageChart();
      highlightActiveLog();
    });
  }

  function renderAll() {
    if (!state.simData) return;
    renderOriginTelemetry(state.simData.origin_weather);
    renderKPIs(state.simData);
    renderFeatureImportance(state.simData.model_metrics);
    renderDecisionLog(state.simData.steps);
    renderTwinAtSelectedHour();
    drawRainChart();
    drawStorageChart();
  }

  // Event Wiring
  els.scenarioBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      els.scenarioBtns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.scenario = btn.dataset.scenario;
      state.selectedIdx = 0;
      runSimulation();
    });
  });

  els.climateSelect.addEventListener("change", () => {
    state.climate = els.climateSelect.value;
    state.selectedIdx = 0;
    runSimulation();
  });

  els.horizonSelect.addEventListener("change", () => {
    state.selectedIdx = 0;
    runSimulation();
  });

  els.newSeedBtn.addEventListener("click", () => {
    state.seed = Math.floor(Math.random() * 9000) + 100;
    state.selectedIdx = 0;
    runSimulation();
  });

  els.retrainBtn.addEventListener("click", async () => {
    els.retrainBtn.textContent = "Training...";
    els.retrainBtn.disabled = true;
    try {
      await fetch("/api/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ climate: state.climate, seed: state.seed }),
      });
      await runSimulation();
    } finally {
      els.retrainBtn.textContent = "Retrain ML";
      els.retrainBtn.disabled = false;
    }
  });

  [
    els.roofArea,
    els.runoffCoeff,
    els.firstFlush,
    els.tankACap,
    els.tankBCap,
    els.initFill,
    els.minReserve,
    els.residents,
    els.gardenArea,
  ].forEach((input) => input.addEventListener("input", scheduleSimulation));

  els.hourScrubber.addEventListener("input", () => {
    state.selectedIdx = Number(els.hourScrubber.value);
    renderTwinAtSelectedHour();
    drawRainChart();
    drawStorageChart();
    highlightActiveLog();
  });

  els.logFilterSelect.addEventListener("change", () => {
    if (state.simData) renderDecisionLog(state.simData.steps);
  });

  els.playPauseBtn.addEventListener("click", () => {
    if (state.playTimer) {
      clearInterval(state.playTimer);
      state.playTimer = null;
      els.playPauseBtn.textContent = "▶ Play Cycle";
      return;
    }
    els.playPauseBtn.textContent = "❚❚ Pause";
    state.playTimer = setInterval(() => {
      if (!state.simData) return;
      state.selectedIdx = (state.selectedIdx + 1) % state.simData.steps.length;
      renderTwinAtSelectedHour();
      drawRainChart();
      drawStorageChart();
      highlightActiveLog();
    }, 320);
  });

  attachChartInteraction(els.rainChart, els.rainTooltip, "rain");
  attachChartInteraction(els.storageChart, els.storageTooltip, "storage");
  window.addEventListener("resize", () => {
    drawRainChart();
    drawStorageChart();
  });

  runSimulation();
})();

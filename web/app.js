(() => {
  "use strict";

  const PAGE_META = {
    overview: {
      title: "Lab Overview & Sweet-Spot Finder",
      eyebrow: "MULTI-BACKEND PARETO FRONTIER · QUALITY GATES",
    },
    before_after: {
      title: "Before vs After: Baseline vs Candidate",
      eyebrow: "PAIRED STATISTICAL ANALYSIS",
    },
    run_experiment: {
      title: "Run Experiment",
      eyebrow: "MULTI-BACKEND SUBPROCESS EXECUTION",
    },
    output_inspector: {
      title: "Output Inspector",
      eyebrow: "PER-INPUT QUALITATIVE & FAITHFULNESS AUDIT",
    },
    history: {
      title: "Run History & CSV Export",
      eyebrow: "APPEND-ONLY SQLITE ARCHIVE",
    },
  };

  const CHART_COLORS = {
    base: "#75B8FF",
    baseFill: "rgba(117, 184, 255, 0.14)",
    cand: "#A78BFA",
    candFill: "rgba(167, 139, 250, 0.14)",
    periwinkle: "#8B9DFF",
  };

  const state = {
    page: "overview",
    source: "real",
    groupId: null,
    candidate: null,
    paretoYMode: "rougeL",
    inspectorFilter: "all",
    inspectorSearch: "",
    selectedInputId: null,
    historyConfig: "All",
    historyTier: "All",
    historyStatus: "All",
    expSelectedConfigs: null,
    expForm: null,
    pollTimer: null,
  };

  // --- Helpers ---
  function esc(val) {
    if (val === null || val === undefined) return "";
    return String(val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtVal(val, suffix = "", digits = 2) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "UNAVAILABLE";
    const num = Number(val).toFixed(digits);
    return suffix ? `${num} ${suffix}` : num;
  }

  function fmtMeanSd(summary, unit = "", digits = 2) {
    if (!summary || summary.mean === null || summary.mean === undefined) return "UNAVAILABLE";
    const m = Number(summary.mean).toFixed(digits);
    const u = unit ? ` ${unit}` : "";
    if (summary.n >= 2 && summary.sd !== null && summary.sd !== undefined) {
      return `${m} ± ${Number(summary.sd).toFixed(digits)}${u}`;
    }
    return `${m}${u}`;
  }

  function tierBadge(tier) {
    const t = String(tier || "unknown").toLowerCase();
    if (t === "pilot") return "PILOT — NOT FINAL";
    if (t === "synthetic") return "SYNTHETIC DEMO";
    return t.toUpperCase();
  }

  function toast(msg) {
    const container = document.getElementById("toast-container");
    const el = document.createElement("div");
    el.className = "toast";
    el.textContent = msg;
    container.appendChild(el);
    setTimeout(() => el.remove(), 3600);
  }

  async function apiGet(path) {
    const res = await fetch(path);
    if (!res.ok) {
      const txt = await res.text();
      throw new Error(`API ${res.status}: ${txt}`);
    }
    return res.json();
  }

  async function apiPost(path, body) {
    const res = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || `API ${res.status}`);
    }
    return data;
  }

  function plotlyLayoutBase(title, xaxisTitle, yaxisTitle, height = 380) {
    return {
      title: {
        text: title,
        font: { family: "Space Grotesk, sans-serif", size: 15, color: "#F4F7FF" },
        x: 0.01,
        y: 0.96,
        yanchor: "top",
      },
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(8, 15, 32, 0.45)",
      font: { family: "Inter, sans-serif", size: 12, color: "#A5B2C8" },
      height,
      margin: { l: 58, r: 22, t: 78, b: 64 },
      xaxis: {
        title: xaxisTitle || "",
        automargin: true,
        gridcolor: "rgba(255,255,255,0.06)",
        zerolinecolor: "rgba(255,255,255,0.10)",
      },
      yaxis: {
        title: yaxisTitle || "",
        automargin: true,
        gridcolor: "rgba(255,255,255,0.06)",
        zerolinecolor: "rgba(255,255,255,0.10)",
      },
      legend: {
        orientation: "h",
        yanchor: "bottom",
        y: 1.03,
        xanchor: "left",
        x: 0,
        bgcolor: "rgba(0,0,0,0)",
      },
      hoverlabel: {
        bgcolor: "#101D35",
        bordercolor: "rgba(117,184,255,0.4)",
        font: { family: "Inter, sans-serif", size: 12, color: "#F4F7FF" },
      },
    };
  }

  const PLOTLY_CONFIG = { responsive: true, displaylogo: false };

  function renderKpi(label, value, { delta = null, tone = "neutral", provenance = null, subtext = null } = {}) {
    return `
      <div class="kpi-card">
        <div class="kpi-top">
          <span class="kpi-label">${esc(label)}</span>
          ${provenance ? `<span class="kpi-prov">${esc(provenance)}</span>` : ""}
        </div>
        <div class="kpi-value">${esc(value)}</div>
        ${delta ? `<span class="kpi-delta ${esc(tone)}">${esc(delta)}</span>` : ""}
        ${subtext ? `<div class="kpi-sub">${esc(subtext)}</div>` : ""}
      </div>
    `;
  }

  function renderEmptyState(dbName) {
    return `
      <div class="glass-card stack">
        <div>
          <div class="section-eyebrow">NO BENCHMARK TELEMETRY YET</div>
          <h2 class="section-title">Database <code>${esc(dbName)}</code> has no recorded runs</h2>
          <p class="section-desc">Execute one of the CLI commands below or launch an experiment from the Run Experiment tab.</p>
        </div>
        <pre class="terminal-log"># Run all 5 optimization strategies in counterbalanced schedule
python run_benchmark.py --config all --n 30 --reps 3

# Run specific strategies
python run_benchmark.py --config fp16_baseline,fp16_batched,gguf_q4km --n 30 --reps 2</pre>
        <div>
          <button class="btn-primary" onclick="window.__ztGoRun()">▷ Open Run Experiment</button>
        </div>
      </div>
    `;
  }

  window.__ztGoRun = () => switchPage("run_experiment");

  // --- Shell Sync ---
  function updateShellChrome(dbName, isSynthetic, activeLock) {
    document.getElementById("sidebar-db-name").textContent = dbName;
    document.getElementById("top-db-pill").textContent = `DB: ${dbName}`;
    const banner = document.getElementById("synthetic-banner");
    banner.classList.toggle("hidden", !isSynthetic);

    const lockEl = document.getElementById("sidebar-lock-state");
    const liveDot = document.getElementById("nav-live-dot");
    if (activeLock) {
      lockEl.textContent = `PID ${activeLock.pid}`;
      lockEl.className = "status-pill running";
      liveDot.classList.remove("hidden");
    } else {
      lockEl.textContent = "IDLE";
      lockEl.className = "status-pill idle";
      liveDot.classList.add("hidden");
    }
  }

  // --- VIEW 1: OVERVIEW ---
  async function renderOverview(root) {
    const q = new URLSearchParams({ source: state.source });
    if (state.groupId) q.set("group_id", state.groupId);
    const data = await apiGet(`/api/overview?${q.toString()}`);
    updateShellChrome(data.db_name, data.is_synthetic, null);

    if (!data.total_runs_count) {
      const envChecks = (data.env_fallback?.checks || [])
        .map((c) => `<div class="kv-row"><span class="kv-key">${esc(c.name)} (${esc(c.status)})</span><span class="kv-val">${esc(c.detail)}</span></div>`)
        .join("");
      root.innerHTML = `
        <div class="stack">
          <div class="grid-3">
            ${renderKpi("Stored Runs", "0", { subtext: "Awaiting first benchmark run" })}
            ${renderKpi("Baseline Model", data.model_registry.qwen1_5b?.model_id || "Qwen/Qwen2.5-1.5B-Instruct", { provenance: "Apache-2.0" })}
            ${renderKpi("Active Strategies", String(data.default_active_configs.length), { subtext: "Registry configs ready" })}
          </div>
          ${envChecks ? `<div class="glass-card"><div class="section-eyebrow">GATE A ENVIRONMENT REPORT</div><div class="kv-list">${envChecks}</div></div>` : ""}
          ${renderEmptyState(data.db_name)}
        </div>
      `;
      return;
    }

    state.groupId = data.selected_group_id;
    const latest = data.latest_run || {};
    const env = data.environment || {};
    const multi = data.multi || {};
    const summaries = multi.config_summaries || {};
    const winnerName = multi.sweet_spot_winner;
    const winner = winnerName ? summaries[winnerName] : null;
    const baseline = summaries[data.baseline_config] || {};

    const groupOpts = (data.groups || [])
      .map((g) => {
        const lbl = `${g.experiment_group_id} | ${tierBadge(g.run_tier)} | n=${g.dataset_size} | configs=${Object.keys(g.config_counts || {}).length}`;
        return `<option value="${esc(g.experiment_group_id)}" ${g.experiment_group_id === state.groupId ? "selected" : ""}>${esc(lbl)}</option>`;
      })
      .join("");

    let winnerStrip = "";
    if (winner) {
      const eChg = winner.energy_delta_vs_baseline_pct;
      const bTps = baseline.decode_tokens_per_s;
      const wTps = winner.decode_tokens_per_s;
      const spdDelta = bTps && wTps && bTps > 0 ? `${(wTps / bTps).toFixed(2)}x baseline` : null;
      const vChg = winner.vram_delta_vs_baseline_pct;
      const ret = winner.rougeL_retention_pct;

      winnerStrip = `
        <div class="grid-5">
          ${renderKpi("Sweet-Spot Winner", winnerName, { delta: "QUALITY GATE PASS", tone: "good", subtext: winner.strategy_label })}
          ${renderKpi("Net Energy / Summary", fmtVal(winner.effective_energy_j, "J"), {
            delta: eChg !== null && eChg !== undefined ? `${eChg >= 0 ? "+" : ""}${eChg.toFixed(2)}% vs baseline` : null,
            tone: eChg !== null && eChg < 0 ? "good" : "neutral",
            provenance: "DERIVED",
          })}
          ${renderKpi("Decode Throughput", fmtVal(wTps, "tok/s", 1), { delta: spdDelta, tone: spdDelta ? "good" : "neutral", provenance: "DERIVED" })}
          ${renderKpi("NVML Peak VRAM", fmtVal(winner.nvml_vram_used_peak_mb, "MiB", 0), {
            delta: vChg !== null && vChg !== undefined ? `${vChg >= 0 ? "+" : ""}${vChg.toFixed(1)}% vs baseline` : null,
            tone: vChg !== null && vChg < 0 ? "good" : "neutral",
            provenance: "MEASURED",
          })}
          ${renderKpi("ROUGE-L & Faithfulness", winner.mean_rougeL !== null ? winner.mean_rougeL.toFixed(4) : "N/A", {
            delta: ret !== null && ret !== undefined ? `${ret.toFixed(1)}% baseline retained` : null,
            tone: "good",
            provenance: "DERIVED",
            subtext: winner.mean_faithfulness_proxy !== null ? `Faithfulness: ${winner.mean_faithfulness_proxy.toFixed(4)}` : null,
          })}
        </div>
      `;
    }

    const matrixRows = (multi.configs_present || [])
      .map((cfgName) => {
        const s = summaries[cfgName];
        let pillClass = "mg-pill-bad";
        let statusLbl = "DISQUALIFIED";
        if (s.is_sweet_spot) {
          pillClass = "mg-pill-blue";
          statusLbl = "★ SWEET SPOT";
        } else if (s.is_pareto_optimal && s.passes_quality_gate) {
          pillClass = "mg-pill-good";
          statusLbl = "PARETO · PASS";
        } else if (s.passes_quality_gate) {
          pillClass = "mg-pill-good";
          statusLbl = "PASS";
        }
        const eDelta = s.energy_delta_vs_baseline_pct;
        const eDeltaTxt = eDelta !== null && eDelta !== undefined ? `${eDelta >= 0 ? "+" : ""}${eDelta.toFixed(2)}%` : "0.00%";
        const gateNotes = s.quality_gate_failures?.length ? s.quality_gate_failures.join("; ") : "All gates passed";
        return `
          <tr>
            <td class="cell-strong cell-mono">${esc(cfgName)}</td>
            <td>${esc(s.strategy_label)}</td>
            <td class="cell-mono">${s.effective_energy_j !== null ? s.effective_energy_j.toFixed(2) : "—"}</td>
            <td class="cell-mono">${esc(eDeltaTxt)}</td>
            <td class="cell-mono">${s.mean_power_w !== null ? s.mean_power_w.toFixed(2) : "—"}</td>
            <td class="cell-mono">${s.duration_s !== null ? s.duration_s.toFixed(2) : "—"}</td>
            <td class="cell-mono">${s.decode_tokens_per_s !== null ? s.decode_tokens_per_s.toFixed(1) : "—"}</td>
            <td class="cell-mono">${s.nvml_vram_used_peak_mb !== null ? Math.round(s.nvml_vram_used_peak_mb) : "—"}</td>
            <td class="cell-mono">${s.mean_rougeL !== null ? s.mean_rougeL.toFixed(4) : "—"}</td>
            <td class="cell-mono">${s.mean_faithfulness_proxy !== null ? s.mean_faithfulness_proxy.toFixed(4) : "—"}</td>
            <td><span class="mg-pill ${pillClass}">${statusLbl}</span></td>
            <td>${esc(gateNotes)}</td>
          </tr>
        `;
      })
      .join("");

    const qf = data.quality_floor_config;
    root.innerHTML = `
      <div class="stack">
        <div class="grid-4">
          ${renderKpi("Active Runs", String(data.active_runs_count), { subtext: `Total stored (incl. legacy): ${data.total_runs_count}` })}
          ${renderKpi("Latest Run Status", String(latest.status || "UNKNOWN"), {
            delta: `Config: ${latest.config_name || "N/A"}`,
            tone: latest.status === "COMPLETED" ? "good" : "warn",
          })}
          ${renderKpi("Latest Run Tier", tierBadge(latest.run_tier), { subtext: "Protocol classification" })}
          ${renderKpi("Active Groups", String(data.active_groups_count), { subtext: "Multi-config experiment batches" })}
        </div>

        <div class="glass-card">
          <div class="control-bar">
            <div class="field-group">
              <label class="field-label" for="ov-group-select">Active Experiment Group</label>
              <select class="select-input" id="ov-group-select">${groupOpts}</select>
            </div>
            <div>
              <div class="field-label" style="margin-bottom:6px;">Pareto Quality Axis</div>
              <div class="segmented-control">
                <button class="seg-btn ${state.paretoYMode === "rougeL" ? "active" : ""}" data-ymode="rougeL">ROUGE-L F1</button>
                <button class="seg-btn ${state.paretoYMode === "composite" ? "active" : ""}" data-ymode="composite">Quality Composite</button>
              </div>
            </div>
          </div>
        </div>

        ${multi.verdict_text ? `
          <div class="verdict-card">
            <div class="verdict-meta">
              <span class="mg-pill mg-pill-blue">SWEET-SPOT VERDICT</span>
              <span class="mg-pill">${esc(tierBadge(data.selected_group_tier))}</span>
              <span class="mg-pill mono">${esc(state.groupId)}</span>
            </div>
            <div class="verdict-text">${esc(multi.verdict_text)}</div>
          </div>
        ` : ""}

        ${winnerStrip}

        <div class="glass-card">
          <div id="pareto-chart" class="chart-box-tall"></div>
        </div>

        <div class="section-header">
          <div>
            <div class="section-eyebrow">ENERGY · SPEED · VRAM · QUALITY GATES</div>
            <h2 class="section-title">Multi-Config Benchmark Matrix</h2>
          </div>
        </div>
        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>Config</th><th>Strategy</th><th>Net J/Sum</th><th>Energy Δ%</th>
                <th>Power (W)</th><th>Duration (s)</th><th>Speed (tok/s)</th>
                <th>NVML Peak (MiB)</th><th>ROUGE-L</th><th>Faithfulness</th>
                <th>Quality Gate</th><th>Gate Notes</th>
              </tr>
            </thead>
            <tbody>${matrixRows}</tbody>
          </table>
        </div>

        <div class="grid-2">
          <div class="glass-card">
            <div class="section-eyebrow">ENVIRONMENT SNAPSHOT</div>
            <h3 class="section-title" style="font-size:16px;">Hardware &amp; Power Telemetry</h3>
            <div class="kv-list">
              <div class="kv-row"><span class="kv-key">GPU Device</span><span class="kv-val">${esc(env.gpu_name || "unknown")}</span></div>
              <div class="kv-row"><span class="kv-key">Enforced Power Limit</span><span class="kv-val">${esc(env.enforced_power_limit_w ?? "N/A")} W</span></div>
              <div class="kv-row"><span class="kv-key">Driver / CUDA / PyTorch</span><span class="kv-val">${esc(env.driver_version || "N/A")} / ${esc(env.cuda_version || "N/A")} / ${esc(env.torch_version || "N/A")}</span></div>
              <div class="kv-row"><span class="kv-key">Windows Power Plan</span><span class="kv-val">${esc(env.power_mode || "N/A")}</span></div>
              <div class="kv-row"><span class="kv-key">Charger State</span><span class="kv-val">${esc(env.charger_state || "N/A")}</span></div>
            </div>
          </div>

          <div class="glass-card">
            <div class="section-eyebrow">SWEET-SPOT GATING</div>
            <h3 class="section-title" style="font-size:16px;">Quality Floor &amp; Dataset Guardrails</h3>
            <div class="kv-list">
              <div class="kv-row"><span class="kv-key">ROUGE-L Retention Floor</span><span class="kv-val">≥ ${(qf.rougeL_retention * 100).toFixed(0)}% of baseline (min ${qf.min_rougeL.toFixed(2)})</span></div>
              <div class="kv-row"><span class="kv-key">Min Faithfulness Proxy</span><span class="kv-val">≥ ${qf.min_faithfulness.toFixed(2)}</span></div>
              <div class="kv-row"><span class="kv-key">Max Repetition Rate</span><span class="kv-val">≤ ${(qf.max_repetition_rate * 100).toFixed(1)}%</span></div>
              <div class="kv-row"><span class="kv-key">Max Empty Output Rate</span><span class="kv-val">≤ ${(qf.max_empty_rate * 100).toFixed(1)}%</span></div>
              <div class="kv-row"><span class="kv-key">Dataset Source</span><span class="kv-val">${esc(latest.dataset_source || "N/A")} (n=${esc(latest.dataset_size ?? "N/A")})</span></div>
            </div>
          </div>
        </div>

        <div class="section-header">
          <div>
            <div class="section-eyebrow">5-CONFIG EXPERIMENTAL DESIGN</div>
            <h2 class="section-title">Optimization Hypotheses</h2>
          </div>
        </div>
        <div class="grid-3">
          <div class="glass-card">
            <div class="badge-row" style="margin-bottom:8px;">
              <span class="mg-pill mg-pill-blue">PyTorch</span><span class="mg-pill">SDPA</span><span class="mg-pill">bs=8</span>
            </div>
            <h3 class="section-title" style="font-size:15px;">Batching + SDPA (fp16_batched)</h3>
            <p class="section-desc">Amortizes weight-read memory traffic across batch_size=8 with length bucketing and sentence stopping, boosting GPU SM utilization.</p>
          </div>
          <div class="glass-card">
            <div class="badge-row" style="margin-bottom:8px;">
              <span class="mg-pill mg-pill-violet">llama.cpp</span><span class="mg-pill">Q4_K_M</span><span class="mg-pill">CUDA</span>
            </div>
            <h3 class="section-title" style="font-size:15px;">Native CUDA GGUF (gguf_q4km / 0.5B)</h3>
            <p class="section-desc">Replaces Python bitsandbytes overhead with compiled llama.cpp Q4_K_M CUDA kernels and Flash Attention, cutting both VRAM and latency.</p>
          </div>
          <div class="glass-card">
            <div class="badge-row" style="margin-bottom:8px;">
              <span class="mg-pill mg-pill-good">DistilBART</span><span class="mg-pill">306M</span><span class="mg-pill">FP16</span>
            </div>
            <h3 class="section-title" style="font-size:15px;">Task-Specialized Seq2Seq (distilbart_xsum)</h3>
            <p class="section-desc">Evaluates whether a 306M model fine-tuned specifically on XSum beats general 1.5B/0.5B instruction LLMs on energy-per-ROUGE-point.</p>
          </div>
        </div>
      </div>
    `;

    document.getElementById("ov-group-select")?.addEventListener("change", (e) => {
      state.groupId = e.target.value;
      renderActivePage();
    });
    document.querySelectorAll("[data-ymode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.paretoYMode = btn.dataset.ymode;
        drawParetoChart(multi);
        document.querySelectorAll("[data-ymode]").forEach((b) => b.classList.toggle("active", b.dataset.ymode === state.paretoYMode));
      });
    });

    drawParetoChart(multi);
  }

  function drawParetoChart(multi) {
    if (!window.Plotly || !multi?.config_summaries) return;
    const summaries = multi.config_summaries;
    const qf = multi.quality_floor || {};
    const useComposite = state.paretoYMode === "composite";
    const yKey = useComposite ? "quality_composite" : "mean_rougeL";
    const yLabel = useComposite ? "Quality Composite (0.5·ROUGE-L + 0.5·Faithfulness)" : "ROUGE-L F1";

    const traces = [];
    const paretoPts = (multi.pareto_frontier || [])
      .map((c) => summaries[c])
      .filter((s) => s && s.effective_energy_j != null && s[yKey] != null)
      .sort((a, b) => a.effective_energy_j - b.effective_energy_j);

    if (paretoPts.length >= 2) {
      traces.push({
        x: paretoPts.map((p) => p.effective_energy_j),
        y: paretoPts.map((p) => p[yKey]),
        mode: "lines",
        name: "Pareto Frontier",
        line: { color: "rgba(117, 184, 255, 0.55)", width: 2, dash: "dot" },
        hoverinfo: "skip",
      });
    }

    for (const cfgName of multi.configs_present || []) {
      const s = summaries[cfgName];
      const xVal = s?.effective_energy_j;
      const yVal = s?.[yKey];
      if (xVal == null || yVal == null) continue;
      const vramMb = Number(s.nvml_vram_used_peak_mb || 1500);
      let sz = Math.max(14, Math.min(38, 11 + (vramMb / 4000) * 22));
      let sym = "circle", col = "#A78BFA", lbl = cfgName;
      if (s.is_sweet_spot) {
        sym = "star"; col = "#75B8FF"; lbl = `${cfgName} ★ Sweet Spot`; sz += 6;
      } else if (!s.passes_quality_gate) {
        sym = "x"; col = "#6F809C"; lbl = `${cfgName} (Disqualified)`;
      } else if (s.is_pareto_optimal) {
        sym = "diamond"; col = "#8B9DFF"; lbl = `${cfgName} (Pareto)`;
      }
      const gateTxt = s.passes_quality_gate ? "PASS" : `FAIL: ${(s.quality_gate_failures || []).join("; ")}`;
      traces.push({
        x: [xVal],
        y: [yVal],
        mode: "markers+text",
        name: lbl,
        text: [cfgName],
        textposition: "top center",
        textfont: { size: 11, color: s.passes_quality_gate ? "#F4F7FF" : "#6F809C" },
        marker: {
          symbol: sym,
          size: sz,
          color: col,
          line: { color: s.is_sweet_spot ? "#F4F7FF" : "rgba(255,255,255,0.45)", width: 1.6 },
        },
        customdata: [[s.strategy_label, vramMb, s.decode_tokens_per_s || 0, gateTxt]],
        hovertemplate:
          `<b>%{text}</b> (%{customdata[0]})<br>` +
          `Net Energy/Summary: %{x:.2f} J<br>` +
          `${yLabel}: %{y:.4f}<br>` +
          `NVML Peak VRAM: %{customdata[1]:.0f} MiB<br>` +
          `Decode Speed: %{customdata[2]:.1f} tok/s<br>` +
          `Quality Gate: %{customdata[3]}<extra></extra>`,
      });
    }

    const layout = plotlyLayoutBase(
      "Energy vs. Quality Pareto Frontier (Marker Size = NVML Peak VRAM)",
      "Net GPU Energy per Summary (J) — Lower is Better",
      `${yLabel} — Higher is Better`,
      440
    );
    if (!useComposite && qf.rougeL_floor != null) {
      layout.shapes = [{
        type: "line",
        xref: "paper",
        x0: 0,
        x1: 1,
        yref: "y",
        y0: qf.rougeL_floor,
        y1: qf.rougeL_floor,
        line: { color: "rgba(167, 139, 250, 0.7)", width: 1.5, dash: "dash" },
      }];
      layout.annotations = [{
        xref: "paper",
        x: 0.99,
        yref: "y",
        y: qf.rougeL_floor,
        text: `ROUGE-L Quality Floor (${Number(qf.rougeL_floor).toFixed(4)})`,
        showarrow: false,
        yshift: -14,
        xanchor: "right",
        font: { color: "#C9B7FF", size: 11 },
      }];
    }
    Plotly.newPlot("pareto-chart", traces, layout, PLOTLY_CONFIG);
  }

  // --- VIEW 2: BEFORE VS AFTER ---
  async function renderBeforeAfter(root) {
    const q = new URLSearchParams({ source: state.source });
    if (state.groupId) q.set("group_id", state.groupId);
    if (state.candidate) q.set("candidate", state.candidate);
    const data = await apiGet(`/api/comparison?${q.toString()}`);
    updateShellChrome(data.db_name, data.is_synthetic, null);

    if (!data.groups || !data.groups.length) {
      root.innerHTML = renderEmptyState(data.db_name);
      return;
    }
    state.groupId = data.selected_group_id;

    if (!data.selected_candidate) {
      root.innerHTML = `<div class="alert-box">Experiment <code>${esc(state.groupId)}</code> only has <code>${esc(data.baseline_config)}</code> runs; add a candidate configuration to compare.</div>`;
      return;
    }
    state.candidate = data.selected_candidate;

    const comp = data.comparison;
    const m = comp.metrics;
    const candSum = data.cand_summary;
    const baseCfg = data.baseline_config;
    const candCfg = data.selected_candidate;

    const groupOpts = data.groups
      .map((g) => `<option value="${esc(g.experiment_group_id)}" ${g.experiment_group_id === state.groupId ? "selected" : ""}>${esc(g.experiment_group_id)} | ${esc(tierBadge(g.run_tier))} | n=${g.dataset_size}</option>`)
      .join("");
    const candOpts = data.candidates
      .map((c) => `<option value="${esc(c.config_name)}" ${c.config_name === candCfg ? "selected" : ""}>${esc(c.config_name)} — ${esc(c.strategy_label)}</option>`)
      .join("");

    const eNet = m.energy_per_summary_net_j;
    const tps = m.decode_tokens_per_s;
    const nvram = m.nvml_vram_used_peak_mb;
    const gatePass = Boolean(candSum.passes_quality_gate);

    const warnHtml = (data.warnings || []).length
      ? `<details class="glass-card" open>
          <summary style="cursor:pointer;font-weight:600;color:var(--amber);">Measurement Warnings &amp; Protocol Notes (${data.warnings.length})</summary>
          <div class="kv-list" style="margin-top:10px;">
            ${data.warnings.map((w) => `<div class="kv-row"><span class="kv-key">[${esc(w.severity)}] <code>${esc(w.code)}</code> (${esc(w.config_name)} rep ${esc(w.rep_index)})</span><span style="color:var(--text-secondary);text-align:right;">${esc(w.message)}</span></div>`).join("")}
          </div>
        </details>`
      : "";

    const statRows = Object.entries(m)
      .map(([key, item]) => {
        const digits = key.includes("rouge") || key.includes("faithfulness") || key.includes("token") ? 4 : 2;
        const pct = item.pct_change != null ? `${item.pct_change >= 0 ? "+" : ""}${item.pct_change.toFixed(2)}%` : "N/A";
        const pVal = item.p_welch != null ? item.p_welch.toFixed(4) : "N/A";
        return `
          <tr>
            <td class="cell-strong">${esc(item.metric)}</td>
            <td class="cell-mono">${esc(item.unit)}</td>
            <td><span class="mg-pill">${esc(item.base.provenance)}</span></td>
            <td class="cell-mono">${esc(fmtMeanSd(item.base, "", digits))}</td>
            <td class="cell-mono">${esc(fmtMeanSd(item.opt, "", digits))}</td>
            <td class="cell-mono">${esc(pct)}</td>
            <td class="cell-mono">${esc(pVal)}</td>
          </tr>
        `;
      })
      .join("");

    const pqRows = ["rouge1", "rouge2", "rougeL", "faithfulness_proxy"]
      .map((qm) => {
        const item = comp.paired_quality?.[qm] || {};
        const ci = item.paired_ci_low != null ? `[${item.paired_ci_low >= 0 ? "+" : ""}${item.paired_ci_low.toFixed(4)}, ${item.paired_ci_high >= 0 ? "+" : ""}${item.paired_ci_high.toFixed(4)}]` : "N/A";
        return `
          <tr>
            <td class="cell-strong cell-mono">${esc(qm)}</td>
            <td class="cell-mono">${esc(item.n_pairs ?? 0)}</td>
            <td class="cell-mono">${item.mean_base != null ? item.mean_base.toFixed(4) : "UNAVAILABLE"}</td>
            <td class="cell-mono">${item.mean_opt != null ? item.mean_opt.toFixed(4) : "UNAVAILABLE"}</td>
            <td class="cell-mono">${item.pp_diff != null ? `${item.pp_diff >= 0 ? "+" : ""}${item.pp_diff.toFixed(2)} pp` : "N/A"}</td>
            <td class="cell-mono">${esc(ci)}</td>
            <td class="cell-mono">${item.wilcoxon_p != null ? item.wilcoxon_p.toFixed(4) : "N/A"}</td>
            <td>${esc(item.note || "")}</td>
          </tr>
        `;
      })
      .join("");

    root.innerHTML = `
      <div class="stack">
        <div class="glass-card">
          <div class="control-bar">
            <div class="field-group">
              <label class="field-label" for="ba-group">Experiment Group</label>
              <select class="select-input" id="ba-group">${groupOpts}</select>
            </div>
            <div class="field-group">
              <label class="field-label" for="ba-cand">Candidate Config vs Baseline (${esc(baseCfg)})</label>
              <select class="select-input" id="ba-cand">${candOpts}</select>
            </div>
          </div>
        </div>

        <div class="verdict-card">
          <div class="verdict-meta">
            <span class="mg-pill mg-pill-blue">PAIRWISE VERDICT</span>
            <span class="mg-pill">${esc(tierBadge(data.run_tier))}</span>
            <span class="mg-pill mono">${esc(state.groupId)} · ${esc(candCfg)}</span>
          </div>
          <div class="verdict-text">${esc(comp.verdict_text)}</div>
        </div>

        <div class="grid-4">
          ${renderKpi("Quality Gate", gatePass ? "PASS" : "DISQUALIFIED", {
            delta: candSum.is_sweet_spot ? "SWEET SPOT" : null,
            tone: gatePass ? "good" : "warn",
            subtext: candSum.quality_gate_failures?.length ? candSum.quality_gate_failures.join("; ") : "All thresholds met",
          })}
          ${renderKpi("Net J / Summary", fmtMeanSd(eNet.opt, "J"), {
            delta: eNet.pct_change != null ? `${eNet.pct_change >= 0 ? "+" : ""}${eNet.pct_change.toFixed(2)}%` : null,
            tone: eNet.pct_change != null && eNet.pct_change < 0 ? "good" : "warn",
          })}
          ${renderKpi("Decode Speed", fmtMeanSd(tps.opt, "tok/s", 1), {
            delta: tps.pct_change != null ? `${tps.pct_change >= 0 ? "+" : ""}${tps.pct_change.toFixed(2)}%` : null,
            tone: tps.pct_change != null && tps.pct_change > 0 ? "good" : "warn",
          })}
          ${renderKpi("NVML Peak VRAM", fmtMeanSd(nvram.opt, "MiB", 0), {
            delta: nvram.pct_change != null ? `${nvram.pct_change >= 0 ? "+" : ""}${nvram.pct_change.toFixed(2)}%` : null,
            tone: nvram.pct_change != null && nvram.pct_change < 0 ? "good" : "neutral",
          })}
        </div>

        ${warnHtml}

        <div class="grid-2">
          <div class="glass-card"><div id="ba-c1" class="chart-box"></div></div>
          <div class="glass-card"><div id="ba-c2" class="chart-box"></div></div>
          <div class="glass-card"><div id="ba-c3" class="chart-box"></div></div>
          <div class="glass-card"><div id="ba-c4" class="chart-box"></div></div>
          <div class="glass-card"><div id="ba-c5" class="chart-box"></div></div>
          <div class="glass-card"><div id="ba-c6" class="chart-box"></div></div>
        </div>

        <div class="section-header">
          <div>
            <div class="section-eyebrow">100 MS NVML SAMPLING · SPIKES EXCLUDED</div>
            <h2 class="section-title">Power-Over-Time Telemetry Trace</h2>
          </div>
        </div>
        <div class="glass-card"><div id="ba-power" class="chart-box"></div></div>

        <div class="section-header">
          <div>
            <div class="section-eyebrow">REP-AGGREGATED METRICS</div>
            <h2 class="section-title">Full Statistical Comparison Table</h2>
          </div>
        </div>
        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>Metric</th><th>Unit</th><th>Provenance</th>
                <th>${esc(baseCfg)} (Mean ± SD)</th>
                <th>${esc(candCfg)} (Mean ± SD)</th>
                <th>% Change</th><th>Welch p</th>
              </tr>
            </thead>
            <tbody>${statRows}</tbody>
          </table>
        </div>

        <div class="section-header">
          <div>
            <div class="section-eyebrow">PAIRED BOOTSTRAP &amp; WILCOXON</div>
            <h2 class="section-title">Paired Quality Comparison (Matched Inputs)</h2>
          </div>
        </div>
        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>Metric</th><th>Pairs</th><th>${esc(baseCfg)} Mean</th>
                <th>${esc(candCfg)} Mean</th><th>Diff (pp)</th>
                <th>Paired 95% CI</th><th>Wilcoxon p</th><th>Note</th>
              </tr>
            </thead>
            <tbody>${pqRows}</tbody>
          </table>
        </div>
      </div>
    `;

    document.getElementById("ba-group")?.addEventListener("change", (e) => {
      state.groupId = e.target.value;
      state.candidate = null;
      renderActivePage();
    });
    document.getElementById("ba-cand")?.addEventListener("change", (e) => {
      state.candidate = e.target.value;
      renderActivePage();
    });

    if (window.Plotly) {
      drawBarWithError("ba-c1", m, ["gross_energy_primary_j", "net_energy_primary_j", "gross_energy_counter_j", "gross_energy_integrated_j"], "Total GPU Energy per Run (Mean ± SD)", "Joules (J)", baseCfg, candCfg);
      drawBarWithError("ba-c2", m, ["energy_per_summary_gross_j", "energy_per_summary_net_j"], "GPU Energy per Completed Summary (Mean ± SD)", "Joules / Summary (J)", baseCfg, candCfg);
      drawBarWithError("ba-c3", m, ["energy_per_token_gross_j", "energy_per_token_net_j"], "GPU Energy per Generated Token (Mean ± SD)", "Joules / Token (J)", baseCfg, candCfg);
      drawBarWithError("ba-c4", m, ["nvml_vram_used_peak_mb", "peak_vram_allocated_mb", "peak_vram_reserved_mb"], "Peak GPU Memory Footprint (Primary: NVML VRAM)", "VRAM (MiB)", baseCfg, candCfg);
      drawLatencyBox("ba-c5", data.latency_distributions, baseCfg, candCfg);
      drawBarWithError("ba-c6", m, ["mean_rouge1", "mean_rouge2", "mean_rougeL", "mean_faithfulness_proxy"], "Summary Quality (ROUGE F1 & Faithfulness)", "Score [0, 1]", baseCfg, candCfg);
      drawPowerTrace("ba-power", data.power_traces);
    }
  }

  function drawBarWithError(elId, metrics, keys, title, yaxisTitle, baseLabel, optLabel) {
    const labels = [], baseMeans = [], baseSds = [], optMeans = [], optSds = [];
    for (const k of keys) {
      const item = metrics[k];
      if (!item) continue;
      labels.push(item.metric);
      baseMeans.push(item.base.mean ?? 0);
      baseSds.push(item.base.sd ?? 0);
      optMeans.push(item.opt.mean ?? 0);
      optSds.push(item.opt.sd ?? 0);
    }
    const traces = [
      {
        name: baseLabel,
        type: "bar",
        x: labels,
        y: baseMeans,
        error_y: { type: "data", array: baseSds, visible: true, color: "rgba(244,247,255,0.55)", thickness: 1.4 },
        marker: { color: CHART_COLORS.base },
      },
      {
        name: optLabel,
        type: "bar",
        x: labels,
        y: optMeans,
        error_y: { type: "data", array: optSds, visible: true, color: "rgba(244,247,255,0.55)", thickness: 1.4 },
        marker: { color: CHART_COLORS.cand },
      },
    ];
    const layout = plotlyLayoutBase(title, "", yaxisTitle, 360);
    layout.barmode = "group";
    layout.bargap = 0.26;
    Plotly.newPlot(elId, traces, layout, PLOTLY_CONFIG);
  }

  function drawLatencyBox(elId, dists, baseCfg, candCfg) {
    const traces = [];
    for (const [cfg, col, fill] of [[baseCfg, CHART_COLORS.base, CHART_COLORS.baseFill], [candCfg, CHART_COLORS.cand, CHART_COLORS.candFill]]) {
      const vals = dists?.[cfg] || [];
      if (vals.length) {
        traces.push({
          y: vals,
          name: cfg,
          type: "box",
          boxmean: "sd",
          marker: { color: col },
          fillcolor: fill,
          line: { color: col, width: 1.5 },
        });
      }
    }
    Plotly.newPlot(elId, traces, plotlyLayoutBase("Per-Input End-to-End Latency Distribution", "", "Seconds (s)", 360), PLOTLY_CONFIG);
  }

  function drawPowerTrace(elId, tracesData) {
    const traces = (tracesData || []).map((tr) => ({
      x: tr.t,
      y: tr.w,
      mode: "lines",
      name: `${tr.config_name} rep ${tr.rep_index}`,
      line: { color: tr.is_candidate ? CHART_COLORS.cand : CHART_COLORS.base, width: 1.8 },
      fill: tr.rep_index === 1 ? "tozeroy" : "none",
      fillcolor: tr.is_candidate ? "rgba(167,139,250,0.08)" : "rgba(117,184,255,0.08)",
      opacity: tr.rep_index === 1 ? 0.9 : 0.55,
    }));
    Plotly.newPlot(elId, traces, plotlyLayoutBase("GPU Instantaneous Power During Timed Benchmark Window", "Elapsed Time (s)", "GPU Power (W)", 360), PLOTLY_CONFIG);
  }

  // --- VIEW 3: RUN EXPERIMENT ---
  async function renderRunExperiment(root) {
    const data = await apiGet("/api/experiment/config");
    updateShellChrome(state.source === "synthetic" ? "SYNTHETIC_fixture.db" : "zerotrace.db", state.source === "synthetic", data.active_lock);

    const allKeys = Object.keys(data.configs || {});
    if (!state.expSelectedConfigs) {
      state.expSelectedConfigs = new Set(allKeys);
    }
    if (!state.expForm) {
      state.expForm = { ...data.defaults };
    }

    const f = state.expForm;
    const nCfg = state.expSelectedConfigs.size;
    const totalRuns = f.reps * nCfg;
    const estMin = ((totalRuns * (f.warmup_seconds + f.idle_seconds + f.n * 1.1 + 12)) / 60).toFixed(1);
    const cfgArg = nCfg === allKeys.length ? "all" : ([...state.expSelectedConfigs].join(",") || "all");
    const cliPreview = `python run_benchmark.py --config ${cfgArg} --n ${f.n} --reps ${f.reps} --seed ${f.seed}`;

    const configTiles = allKeys
      .map((k) => {
        const c = data.configs[k];
        const sel = state.expSelectedConfigs.has(k);
        return `
          <button type="button" class="config-tile ${sel ? "selected" : ""}" data-cfg-tile="${esc(k)}">
            <div class="config-tile-head">
              <span class="config-name">${esc(k)}</span>
              <span class="mg-pill ${sel ? "mg-pill-blue" : ""}">${sel ? "SELECTED" : "OFF"}</span>
            </div>
            <div class="config-label">${esc(c.strategy_label)}</div>
            <div class="badge-row">
              <span class="mg-pill">${esc(c.backend)}</span>
              <span class="mg-pill">${esc(c.precision)}</span>
              <span class="mg-pill">bs=${esc(c.batch_size)}</span>
            </div>
          </button>
        `;
      })
      .join("");

    const lockBanner = data.active_lock
      ? `<div class="alert-box danger">Benchmark lock active: PID <code>${esc(data.active_lock.pid)}</code> started at <code>${esc(data.active_lock.started_at_utc)}</code>. Concurrent GPU runs are blocked.</div>`
      : "";

    root.innerHTML = `
      <div class="stack">
        <div class="glass-card">
          <div class="badge-row" style="margin-bottom:8px;">
            <span class="mg-pill mg-pill-blue">Fresh Subprocess</span>
            <span class="mg-pill">PID Lock</span>
            <span class="mg-pill">Counterbalanced Schedule</span>
          </div>
          <h3 class="section-title" style="font-size:15.5px;">Process Isolation Guarantee</h3>
          <p class="section-desc">Weights and native llama-server subprocesses are never loaded inside the web server. Each repetition runs in a clean isolated Python process protected by a PID lock.</p>
        </div>

        <div class="section-header">
          <div>
            <div class="section-eyebrow">DYNAMIC REGISTRY</div>
            <h2 class="section-title">Select Benchmark Configurations</h2>
          </div>
        </div>
        <div class="config-grid">${configTiles}</div>

        <div class="grid-2">
          <div class="glass-card stack">
            <div class="section-eyebrow">WORKLOAD PARAMETERS</div>
            <div class="grid-2">
              <div class="field-group">
                <label class="field-label" for="exp-n">Dataset Size (n)</label>
                <input class="number-input" id="exp-n" type="number" min="1" max="500" value="${f.n}" />
              </div>
              <div class="field-group">
                <label class="field-label" for="exp-reps">Repetitions / Config</label>
                <input class="number-input" id="exp-reps" type="number" min="1" max="20" value="${f.reps}" />
              </div>
              <div class="field-group">
                <label class="field-label" for="exp-seed">Schedule Seed</label>
                <input class="number-input" id="exp-seed" type="number" min="0" max="999999" value="${f.seed}" />
              </div>
              <div class="field-group">
                <label class="field-label" for="exp-max-in">Max Input Tokens</label>
                <input class="number-input" id="exp-max-in" type="number" min="64" max="4096" value="${f.max_input_tokens}" />
              </div>
            </div>
          </div>

          <div class="glass-card stack">
            <div class="section-eyebrow">NVML THERMAL &amp; TELEMETRY PROTOCOL</div>
            <div class="grid-2">
              <div class="field-group">
                <label class="field-label" for="exp-max-new">Max New Tokens</label>
                <input class="number-input" id="exp-max-new" type="number" min="16" max="1024" value="${f.max_new_tokens}" />
              </div>
              <div class="field-group">
                <label class="field-label" for="exp-warm-i">Warm-up Min Iters</label>
                <input class="number-input" id="exp-warm-i" type="number" min="0" max="50" value="${f.warmup_iters}" />
              </div>
              <div class="field-group">
                <label class="field-label" for="exp-warm-s">Warm-up Min Seconds</label>
                <input class="number-input" id="exp-warm-s" type="number" min="0" max="120" step="5" value="${f.warmup_seconds}" />
              </div>
              <div class="field-group">
                <label class="field-label" for="exp-idle">Idle Baseline (s) / Cooldown (°C)</label>
                <div style="display:flex;gap:8px;">
                  <input class="number-input" id="exp-idle" aria-label="Idle Baseline (s)" type="number" min="0" max="120" step="5" value="${f.idle_seconds}" />
                  <input class="number-input" id="exp-cool" aria-label="Cooldown Target (°C)" type="number" min="35" max="85" step="1" value="${f.cooldown_temp}" />
                </div>
              </div>
            </div>
          </div>
        </div>

        <div class="glass-card stack">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
            <div>
              <div class="badge-row" style="margin-bottom:6px;">
                <span class="mg-pill mg-pill-violet">ESTIMATED</span>
                <span class="mg-pill mono" id="exp-est-min">~${estMin} min</span>
                <span class="mg-pill mono" id="exp-est-runs">${totalRuns} Subprocesses</span>
              </div>
              <div class="section-desc">Keep laptop on AC power, Windows Best Performance mode, and close other GPU apps.</div>
            </div>
            <div style="display:flex;gap:10px;flex-wrap:wrap;">
              <button class="btn-primary" id="btn-launch-sel" ${data.active_lock || nCfg === 0 ? "disabled" : ""}>▷ Start Selected Configs</button>
              <button class="btn-secondary" id="btn-launch-all" ${data.active_lock ? "disabled" : ""}>⚡ Run Full 5-Config Suite</button>
            </div>
          </div>
          <div class="cli-preview">
            <span id="exp-cli-preview">${esc(cliPreview)}</span>
            <button class="btn-ghost" id="btn-copy-cli" style="padding:4px 10px;font-size:11.5px;">Copy</button>
          </div>
          ${lockBanner}
        </div>

        <div class="section-header">
          <div>
            <div class="section-eyebrow">PROCESS MONITOR</div>
            <h2 class="section-title">Live Status &amp; Telemetry Log</h2>
          </div>
          <button class="btn-ghost" id="btn-poll-now">↻ Poll Telemetry</button>
        </div>

        <div class="grid-2">
          <div class="glass-card">
            <div class="section-eyebrow" style="margin-bottom:8px;">STATUS SNAPSHOT (benchmark_status.json)</div>
            <pre class="terminal-log" id="exp-status-json">${data.status ? esc(JSON.stringify(data.status, null, 2)) : "No live status JSON recorded yet."}</pre>
          </div>
          <div class="glass-card">
            <div class="section-eyebrow" style="margin-bottom:8px;">RECENT LOG OUTPUT (benchmark_live.log)</div>
            <pre class="terminal-log" id="exp-live-log">${data.log_lines?.length ? esc(data.log_lines.join("\n")) : "No live log file recorded yet."}</pre>
          </div>
        </div>
      </div>
    `;

    function syncPreview() {
      const n = Number(document.getElementById("exp-n").value) || 30;
      const reps = Number(document.getElementById("exp-reps").value) || 2;
      const seed = Number(document.getElementById("exp-seed").value) || 42;
      const warmS = Number(document.getElementById("exp-warm-s").value) || 0;
      const idleS = Number(document.getElementById("exp-idle").value) || 0;
      state.expForm = {
        n,
        reps,
        seed,
        max_input_tokens: Number(document.getElementById("exp-max-in").value) || 640,
        max_new_tokens: Number(document.getElementById("exp-max-new").value) || 96,
        warmup_iters: Number(document.getElementById("exp-warm-i").value) || 10,
        warmup_seconds: warmS,
        idle_seconds: idleS,
        cooldown_temp: Number(document.getElementById("exp-cool").value) || 55,
      };
      const cnt = state.expSelectedConfigs.size;
      const runs = reps * cnt;
      const mins = ((runs * (warmS + idleS + n * 1.1 + 12)) / 60).toFixed(1);
      const arg = cnt === allKeys.length ? "all" : ([...state.expSelectedConfigs].join(",") || "all");
      document.getElementById("exp-est-min").textContent = `~${mins} min`;
      document.getElementById("exp-est-runs").textContent = `${runs} Subprocesses`;
      document.getElementById("exp-cli-preview").textContent = `python run_benchmark.py --config ${arg} --n ${n} --reps ${reps} --seed ${seed}`;
    }

    document.querySelectorAll("[data-cfg-tile]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const k = btn.dataset.cfgTile;
        if (state.expSelectedConfigs.has(k)) state.expSelectedConfigs.delete(k);
        else state.expSelectedConfigs.add(k);
        renderRunExperiment(root);
      });
    });

    ["exp-n", "exp-reps", "exp-seed", "exp-max-in", "exp-max-new", "exp-warm-i", "exp-warm-s", "exp-idle", "exp-cool"].forEach((id) => {
      document.getElementById(id)?.addEventListener("input", syncPreview);
    });

    document.getElementById("btn-copy-cli")?.addEventListener("click", () => {
      navigator.clipboard?.writeText(document.getElementById("exp-cli-preview").textContent);
      toast("Copied CLI command to clipboard");
    });

    async function launch(cfgs) {
      syncPreview();
      try {
        const res = await apiPost("/api/experiment/start", {
          configs: cfgs,
          ...state.expForm,
          source: state.source,
        });
        toast(`Launched benchmark subprocess (PID ${res.pid})`);
        startExperimentPolling();
        renderRunExperiment(root);
      } catch (err) {
        toast(`Launch failed: ${err.message}`);
      }
    }

    document.getElementById("btn-launch-sel")?.addEventListener("click", () => launch([...state.expSelectedConfigs]));
    document.getElementById("btn-launch-all")?.addEventListener("click", () => launch(allKeys));
    document.getElementById("btn-poll-now")?.addEventListener("click", () => pollExperimentStatus());

    if (data.active_lock) {
      startExperimentPolling();
    }
  }

  async function pollExperimentStatus() {
    if (state.page !== "run_experiment") {
      stopExperimentPolling();
      return;
    }
    try {
      const tel = await apiGet("/api/experiment/status");
      updateShellChrome(state.source === "synthetic" ? "SYNTHETIC_fixture.db" : "zerotrace.db", state.source === "synthetic", tel.active_lock);
      const stEl = document.getElementById("exp-status-json");
      const lgEl = document.getElementById("exp-live-log");
      if (stEl) stEl.textContent = tel.status ? JSON.stringify(tel.status, null, 2) : "No live status JSON recorded yet.";
      if (lgEl) {
        lgEl.textContent = tel.log_lines?.length ? tel.log_lines.join("\n") : "No live log file recorded yet.";
        lgEl.scrollTop = lgEl.scrollHeight;
      }
      if (!tel.active_lock) {
        stopExperimentPolling();
      }
    } catch {
      // ignore transient poll errors
    }
  }

  function startExperimentPolling() {
    stopExperimentPolling();
    state.pollTimer = setInterval(pollExperimentStatus, 3000);
  }

  function stopExperimentPolling() {
    if (state.pollTimer) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
  }

  // --- VIEW 4: OUTPUT INSPECTOR ---
  async function renderOutputInspector(root) {
    const q = new URLSearchParams({ source: state.source });
    if (state.groupId) q.set("group_id", state.groupId);
    if (state.candidate) q.set("candidate", state.candidate);
    const data = await apiGet(`/api/inspector?${q.toString()}`);
    updateShellChrome(data.db_name, data.is_synthetic, null);

    if (!data.groups || !data.groups.length) {
      root.innerHTML = renderEmptyState(data.db_name);
      return;
    }
    state.groupId = data.selected_group_id;

    if (data.insufficient_configs) {
      root.innerHTML = `<div class="alert-box">Output Inspector requires at least two completed configurations in group <code>${esc(state.groupId)}</code>.</div>`;
      return;
    }
    state.candidate = data.selected_candidate;

    const groupOpts = data.groups
      .map((g) => `<option value="${esc(g.experiment_group_id)}" ${g.experiment_group_id === state.groupId ? "selected" : ""}>${esc(g.experiment_group_id)}</option>`)
      .join("");
    const candOpts = data.candidates
      .map((c) => `<option value="${esc(c)}" ${c === state.candidate ? "selected" : ""}>${esc(c)}</option>`)
      .join("");

    root.innerHTML = `
      <div class="stack">
        <div class="glass-card">
          <div class="control-bar">
            <div class="field-group">
              <label class="field-label" for="ins-group">Experiment Group</label>
              <select class="select-input" id="ins-group">${groupOpts}</select>
            </div>
            <div class="field-group">
              <label class="field-label" for="ins-cand">Candidate Config</label>
              <select class="select-input" id="ins-cand">${candOpts}</select>
            </div>
            <div class="field-group">
              <label class="field-label" for="ins-filter">Filter Inputs</label>
              <select class="select-input" id="ins-filter">
                <option value="all" ${state.inspectorFilter === "all" ? "selected" : ""}>All Inputs</option>
                <option value="drop" ${state.inspectorFilter === "drop" ? "selected" : ""}>Largest quality drop (ROUGE-L)</option>
                <option value="len" ${state.inspectorFilter === "len" ? "selected" : ""}>Length mismatch (≥5 tok)</option>
                <option value="unsup" ${state.inspectorFilter === "unsup" ? "selected" : ""}>Possible unsupported entities</option>
                <option value="flag" ${state.inspectorFilter === "flag" ? "selected" : ""}>Repetition or truncation flagged</option>
              </select>
            </div>
            <div class="field-group">
              <label class="field-label" for="ins-search">Search Input ID / Text</label>
              <input class="text-input" id="ins-search" type="text" placeholder="Search…" value="${esc(state.inspectorSearch)}" />
            </div>
          </div>
          <div class="section-desc" style="margin-top:10px;">
            Comparing <code>${esc(data.baseline_config)}</code> (<code>${esc(data.base_run_id.slice(0, 8))}</code>) vs <code>${esc(data.selected_candidate)}</code> (<code>${esc(data.cand_run_id.slice(0, 8))}</code>) — Tier: ${esc(tierBadge(data.run_tier))}
          </div>
        </div>

        <div class="inspector-split">
          <div class="table-wrap" style="max-height:680px;overflow-y:auto;">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Input ID</th>
                  <th>${esc(data.baseline_config)} RL</th>
                  <th>${esc(data.selected_candidate)} RL</th>
                  <th>Delta</th>
                  <th>Tokens</th>
                  <th>Unsupported</th>
                </tr>
              </thead>
              <tbody id="ins-tbody"></tbody>
            </table>
          </div>
          <div id="ins-detail" class="stack"></div>
        </div>
      </div>
    `;

    function applyFilterAndRender() {
      let rows = [...(data.records || [])];
      if (state.inspectorFilter === "drop") {
        rows.sort((a, b) => a.rougeL_delta - b.rougeL_delta);
      } else if (state.inspectorFilter === "len") {
        const sub = rows.filter((r) => r.token_diff >= 5);
        rows = sub.length ? sub : rows.sort((a, b) => b.token_diff - a.token_diff);
      } else if (state.inspectorFilter === "unsup") {
        rows = rows.filter((r) => r.cand_unsupported && r.cand_unsupported.length > 0);
      } else if (state.inspectorFilter === "flag") {
        rows = rows.filter((r) => r.flagged_rep_or_trunc);
      }

      const qTxt = state.inspectorSearch.trim().toLowerCase();
      if (qTxt) {
        rows = rows.filter(
          (r) =>
            r.input_id.toLowerCase().includes(qTxt) ||
            (r.cand_summary || "").toLowerCase().includes(qTxt) ||
            (r.reference || "").toLowerCase().includes(qTxt)
        );
      }

      const tbody = document.getElementById("ins-tbody");
      const detail = document.getElementById("ins-detail");
      if (!rows.length) {
        tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;padding:24px;">No inputs matched the selected filter.</td></tr>`;
        detail.innerHTML = "";
        return;
      }

      if (!state.selectedInputId || !rows.some((r) => r.input_id === state.selectedInputId)) {
        state.selectedInputId = rows[0].input_id;
      }

      tbody.innerHTML = rows
        .map((r) => {
          const sel = r.input_id === state.selectedInputId;
          const d = r.rougeL_delta;
          const dCol = d < -0.02 ? "color:var(--rose);" : d > 0.02 ? "color:var(--emerald);" : "";
          return `
            <tr class="clickable ${sel ? "selected-row" : ""}" data-iid="${esc(r.input_id)}">
              <td class="cell-strong cell-mono">${esc(r.input_id)}</td>
              <td class="cell-mono">${r.base_rougeL.toFixed(4)}</td>
              <td class="cell-mono">${r.cand_rougeL.toFixed(4)}</td>
              <td class="cell-mono" style="${dCol}">${d >= 0 ? "+" : ""}${d.toFixed(4)}</td>
              <td class="cell-mono" style="white-space:nowrap;">${r.base_tokens}→${r.cand_tokens}</td>
              <td>${r.cand_unsupported?.length ? `<span class="mg-pill mg-pill-warn">${r.cand_unsupported.length}</span>` : "None"}</td>
            </tr>
          `;
        })
        .join("");

      const item = rows.find((r) => r.input_id === state.selectedInputId) || rows[0];
      detail.innerHTML = `
        <div class="glass-card stack">
          <div>
            <div class="badge-row" style="margin-bottom:6px;"><span class="mg-pill mg-pill-blue">XSum Source</span><span class="mg-pill mono">${esc(item.input_id)}</span></div>
            <div class="prose-box" style="max-height:180px;overflow-y:auto;">${esc(item.source_text)}</div>
          </div>
          <div>
            <div class="badge-row" style="margin-bottom:6px;"><span class="mg-pill">Gold Reference Summary</span></div>
            <div class="prose-box">${esc(item.reference)}</div>
          </div>
          <div class="grid-2">
            <div>
              <div class="badge-row" style="margin-bottom:6px;">
                <span class="mg-pill mg-pill-blue">${esc(data.baseline_config)}</span>
                <span class="mg-pill mono">${item.base_tokens} tok</span>
                <span class="mg-pill mono">RL ${item.base_rougeL.toFixed(4)}</span>
              </div>
              <div class="prose-box">${esc(item.base_summary)}</div>
            </div>
            <div>
              <div class="badge-row" style="margin-bottom:6px;">
                <span class="mg-pill mg-pill-violet">${esc(data.selected_candidate)}</span>
                <span class="mg-pill mono">${item.cand_tokens} tok</span>
                <span class="mg-pill mono">RL ${item.cand_rougeL.toFixed(4)}</span>
                ${item.cand_faithfulness != null ? `<span class="mg-pill mono">Support ${item.cand_faithfulness.toFixed(2)}</span>` : ""}
              </div>
              <div class="prose-box">${esc(item.cand_summary)}</div>
            </div>
          </div>
          ${item.cand_unsupported?.length ? `<div class="alert-box">Heuristic unsupported entities/numbers: <code>${esc(item.cand_unsupported.join(", "))}</code></div>` : ""}
        </div>
      `;

      tbody.querySelectorAll("tr[data-iid]").forEach((tr) => {
        tr.addEventListener("click", () => {
          state.selectedInputId = tr.dataset.iid;
          applyFilterAndRender();
        });
      });
    }

    document.getElementById("ins-group")?.addEventListener("change", (e) => {
      state.groupId = e.target.value;
      state.candidate = null;
      renderActivePage();
    });
    document.getElementById("ins-cand")?.addEventListener("change", (e) => {
      state.candidate = e.target.value;
      renderActivePage();
    });
    document.getElementById("ins-filter")?.addEventListener("change", (e) => {
      state.inspectorFilter = e.target.value;
      applyFilterAndRender();
    });
    document.getElementById("ins-search")?.addEventListener("input", (e) => {
      state.inspectorSearch = e.target.value;
      applyFilterAndRender();
    });

    applyFilterAndRender();
  }

  // --- VIEW 5: HISTORY & EXPORT ---
  async function renderHistory(root) {
    const q = new URLSearchParams({ source: state.source });
    if (state.historyConfig !== "All") q.set("config_name", state.historyConfig);
    if (state.historyTier !== "All") q.set("run_tier", state.historyTier);
    if (state.historyStatus !== "All") q.set("status", state.historyStatus);
    const data = await apiGet(`/api/history?${q.toString()}`);
    updateShellChrome(data.db_name, data.is_synthetic, null);

    if (!data.total_count) {
      root.innerHTML = renderEmptyState(data.db_name);
      return;
    }

    const okCnt = data.runs.filter((r) => r.status === "COMPLETED").length;
    const uniqCfgs = new Set(data.runs.map((r) => r.config_name)).size;

    const cfgOpts = ["All", ...data.present_configs].map((c) => `<option value="${esc(c)}" ${c === state.historyConfig ? "selected" : ""}>${esc(c)}</option>`).join("");
    const tierOpts = ["All", ...data.present_tiers].map((t) => `<option value="${esc(t)}" ${t === state.historyTier ? "selected" : ""}>${esc(t)}</option>`).join("");
    const statOpts = ["All", ...data.present_statuses].map((s) => `<option value="${esc(s)}" ${s === state.historyStatus ? "selected" : ""}>${esc(s)}</option>`).join("");

    const runRows = data.runs
      .map((r) => {
        const stPill = r.status === "COMPLETED" ? "mg-pill-good" : "mg-pill-warn";
        return `
          <tr>
            <td class="cell-mono">${esc((r.run_id || "").slice(0, 8))}</td>
            <td class="cell-mono">${esc(r.experiment_group_id || "—")}</td>
            <td class="cell-mono">${esc((r.created_at || "").slice(0, 19).replace("T", " "))}</td>
            <td><span class="mg-pill">${esc(r.run_tier || "—")}</span></td>
            <td><span class="mg-pill ${stPill}">${esc(r.status || "—")}</span></td>
            <td class="cell-strong cell-mono">${esc(r.config_name)}</td>
            <td class="cell-mono">${esc(r.rep_index)}</td>
            <td class="cell-mono">${esc(r.dataset_size)}</td>
            <td class="cell-mono">${r.duration_s != null ? Number(r.duration_s).toFixed(2) : "—"}</td>
            <td class="cell-mono">${r.energy_per_summary_net_j != null ? Number(r.energy_per_summary_net_j).toFixed(2) : "—"}</td>
            <td class="cell-mono">${r.decode_tokens_per_s != null ? Number(r.decode_tokens_per_s).toFixed(1) : "—"}</td>
            <td class="cell-mono">${r.nvml_vram_used_peak_mb != null ? Math.round(Number(r.nvml_vram_used_peak_mb)) : "—"}</td>
            <td class="cell-mono">${r.mean_rougeL != null ? Number(r.mean_rougeL).toFixed(4) : "—"}</td>
          </tr>
        `;
      })
      .join("");

    const exportBtns = data.export_tables
      .map((tbl) => `<a class="btn-secondary" href="/api/export/${encodeURIComponent(tbl)}?source=${encodeURIComponent(state.source)}" download="zerotrace_${esc(tbl)}.csv">↓ ${esc(tbl)}.csv</a>`)
      .join("");

    root.innerHTML = `
      <div class="stack">
        <div class="glass-card">
          <div class="control-bar">
            <div class="field-group">
              <label class="field-label" for="his-cfg">Config Filter</label>
              <select class="select-input" id="his-cfg">${cfgOpts}</select>
            </div>
            <div class="field-group">
              <label class="field-label" for="his-tier">Run Tier Filter</label>
              <select class="select-input" id="his-tier">${tierOpts}</select>
            </div>
            <div class="field-group">
              <label class="field-label" for="his-stat">Status Filter</label>
              <select class="select-input" id="his-stat">${statOpts}</select>
            </div>
          </div>
        </div>

        <div class="grid-3">
          ${renderKpi("Matching Runs", String(data.runs.length), { subtext: `Out of ${data.total_count} stored` })}
          ${renderKpi("Completed Runs", String(okCnt), { tone: okCnt ? "good" : "neutral" })}
          ${renderKpi("Distinct Configs", String(uniqCfgs), { subtext: "Registry + legacy runs" })}
        </div>

        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>Run ID</th><th>Group ID</th><th>Created (UTC)</th><th>Tier</th><th>Status</th>
                <th>Config</th><th>Rep</th><th>n</th><th>Duration (s)</th>
                <th>Net J/Sum</th><th>Speed (tok/s)</th><th>NVML Peak (MiB)</th><th>ROUGE-L</th>
              </tr>
            </thead>
            <tbody>${runRows}</tbody>
          </table>
        </div>

        <div class="glass-card stack">
          <div>
            <div class="section-eyebrow">RAW TELEMETRY CSV</div>
            <h3 class="section-title">Export Database Tables</h3>
          </div>
          <div class="badge-row">${exportBtns}</div>
        </div>
      </div>
    `;

    document.getElementById("his-cfg")?.addEventListener("change", (e) => { state.historyConfig = e.target.value; renderActivePage(); });
    document.getElementById("his-tier")?.addEventListener("change", (e) => { state.historyTier = e.target.value; renderActivePage(); });
    document.getElementById("his-stat")?.addEventListener("change", (e) => { state.historyStatus = e.target.value; renderActivePage(); });
  }

  // --- Router & Boot ---
  async function renderActivePage() {
    stopExperimentPolling();
    const root = document.getElementById("view-root");
    const meta = PAGE_META[state.page] || PAGE_META.overview;
    document.getElementById("page-title").textContent = meta.title;
    document.getElementById("page-eyebrow").textContent = meta.eyebrow;

    root.innerHTML = `<div class="loading-state"><div class="spinner"></div><span>Loading ${esc(meta.title)}…</span></div>`;

    try {
      if (state.page === "overview") await renderOverview(root);
      else if (state.page === "before_after") await renderBeforeAfter(root);
      else if (state.page === "run_experiment") await renderRunExperiment(root);
      else if (state.page === "output_inspector") await renderOutputInspector(root);
      else if (state.page === "history") await renderHistory(root);
    } catch (err) {
      root.innerHTML = `<div class="alert-box danger"><strong>Failed to load view:</strong> ${esc(err.message)}</div>`;
    }
  }

  function switchPage(page) {
    state.page = page;
    document.querySelectorAll(".nav-item").forEach((el) => {
      el.classList.toggle("active", el.dataset.page === page);
    });
    document.getElementById("sidebar")?.classList.remove("open");
    renderActivePage();
  }

  function init() {
    document.querySelectorAll(".nav-item").forEach((el) => {
      el.addEventListener("click", () => switchPage(el.dataset.page));
    });
    document.querySelectorAll(".source-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.source = btn.dataset.source;
        state.groupId = null;
        state.candidate = null;
        document.querySelectorAll(".source-btn").forEach((b) => b.classList.toggle("active", b.dataset.source === state.source));
        renderActivePage();
      });
    });
    document.getElementById("btn-refresh")?.addEventListener("click", () => renderActivePage());
    document.getElementById("mobile-menu-btn")?.addEventListener("click", () => {
      document.getElementById("sidebar")?.classList.toggle("open");
    });

    renderActivePage();
  }

  document.addEventListener("DOMContentLoaded", init);
})();

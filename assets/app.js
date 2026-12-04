(() => {
  const Charts = window.CustomerIQCharts;
  const DF = window.CustomerDataFrame;
  const SEGMENT_COLORS = Charts.SEGMENT_COLORS;

  const state = {
    data: null,
    page: "dashboard",
    theme: localStorage.getItem("ciq_theme") || "light",
    scatterMode: "pca",
    selectedModel: "Logistic Regression",
    dataStudio: {
      sourceMode: "raw_demo", // "raw_demo" | "clean_full" | "uploaded"
      uploadedName: null,
      rawDf: null,
      cleanResult: null,
      activeTab: "audit", // "audit" | "preview" | "describe" | "pandas_code"
      previewMode: "clean", // "clean" | "raw"
      options: {
        coerceNumeric: true,
        removeDuplicates: true,
        deduplicateById: true,
        standardizeChurn: true,
        snakeCaseColumns: false,
        missingStrategy: "smart",
      },
      uploadError: null,
    },
    explorer: {
      search: "",
      segment: "All",
      churn: "All",
      risk: "All",
      pageNum: 1,
      pageSize: 20,
      selectedId: null,
    },
    sim: {
      contract: "Month-to-month",
      tenure: 8,
      monthly: 84.5,
      internet: "Fiber optic",
      payment: "Electronic check",
      sec: "No",
      tech: "No",
      paperless: "Yes",
      senior: 0,
    },
  };

  const fmtInt = (n) => Number(n).toLocaleString("en-US");
  const fmtMoney = (n, decimals = 0) =>
    "$" +
    Number(n).toLocaleString("en-US", {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals,
    });
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  function riskPill(risk) {
    const cls =
      risk === "High"
        ? "ciq-pill-high"
        : risk === "Medium"
          ? "ciq-pill-medium"
          : "ciq-pill-low";
    return `<span class="ciq-pill ${cls}">${esc(risk)}</span>`;
  }

  function applyTheme() {
    document.documentElement.setAttribute("data-theme", state.theme);
    const btn = document.getElementById("themeToggle");
    if (btn) {
      btn.textContent = state.theme === "dark" ? "Light Mode" : "Dark Mode";
    }
  }

  function renderHeader(title, subtitle) {
    const m = state.data.meta;
    const banner = m.isSynthetic
      ? `<div class="ciq-banner-demo"><strong>Synthetic Demonstration Data:</strong> ${esc(m.description)} (${fmtInt(m.rowCount)} rows × ${m.colCount} columns)</div>`
      : `<div class="ciq-banner-info"><strong>Active Dataset:</strong> ${esc(m.name)} (${fmtInt(m.rowCount)} rows × ${m.colCount} columns)</div>`;

    return `
      <div class="ciq-page-header">
        <h1>${esc(title)}</h1>
        <p>${esc(subtitle)}</p>
      </div>
      ${banner}
    `;
  }

  function kpiCard(label, value, sub, color) {
    return `
      <div class="ciq-kpi-card" style="border-top-color: ${color}">
        <div class="ciq-kpi-label">${esc(label)}</div>
        <div class="ciq-kpi-value">${esc(value)}</div>
        <div class="ciq-kpi-sub">${esc(sub)}</div>
      </div>
    `;
  }

  /* ---------------- PAGE 1: DASHBOARD ---------------- */
  function renderDashboard(main) {
    const { kpis, segmentSummary, tenureCohorts, revHist } = state.data;
    main.innerHTML = `
      ${renderHeader(
        "CustomerIQ Executive Dashboard",
        "Unified customer segmentation, churn risk monitoring, and modular Plotly revenue intelligence."
      )}
      <div class="kpi-grid-6">
        ${kpiCard("Total Customers", fmtInt(kpis.totalCustomers), `MRR: ${fmtMoney(kpis.monthlyRevenue)}`, "#2563EB")}
        ${kpiCard("Churned Customers", fmtInt(kpis.totalChurned), "Observed target = Yes", "#EF4444")}
        ${kpiCard("Churn Rate", `${kpis.churnRatePct.toFixed(1)}%`, "Dynamic dataset rate", "#F59E0B")}
        ${kpiCard("Active Customers", fmtInt(kpis.activeCustomers), "Currently retained base", "#10B981")}
        ${kpiCard("High-Risk Customers", fmtInt(kpis.highRiskCount), "ML predicted (>=65%)", "#DC2626")}
        ${kpiCard("Active Segments", fmtInt(kpis.numSegments), "K-Means clusters", "#6366F1")}
      </div>

      <div class="grid-2">
        ${Charts.renderChartCard({
          id: "chartSegDonut",
          title: "Segment Composition",
          subtitle: "K-Means behavioral customer distribution",
          badge: "Plotly Donut",
          minHeight: 360,
        })}
        ${Charts.renderChartCard({
          id: "chartTenureTrend",
          title: "Tenure Cohort Attrition",
          subtitle: "Customer volume vs observed churn rate (%)",
          badge: "Dual-Axis Component",
          minHeight: 360,
        })}
      </div>

      ${Charts.renderChartCard({
        id: "chartRevHist",
        title: "Monthly Revenue Distribution",
        subtitle: "Retained vs churned MonthlyCharges density overlay",
        badge: "Overlay Histogram",
        minHeight: 350,
      })}
    `;

    Charts.mountPlot("chartSegDonut", Charts.SegmentDonutChart(segmentSummary, state.theme));
    Charts.mountPlot("chartTenureTrend", Charts.TenureChurnTrendChart(tenureCohorts, state.theme));
    Charts.mountPlot("chartRevHist", Charts.RevenueOverlayHistogram(revHist, state.theme));
  }

  /* ---------------- PAGE 2: PANDAS & CLEAN DATA STUDIO ---------------- */
  function ensureDataStudioState() {
    const ds = state.dataStudio;
    if (!ds.rawDf) {
      ds.rawDf =
        ds.sourceMode === "clean_full"
          ? DF.buildStandardizedFromSiteData(state.data)
          : DF.buildRawTelcoAnomalyDemo(state.data, 320);
    }
    if (!ds.cleanResult) {
      ds.cleanResult = DF.standardizeDataset(ds.rawDf, ds.options);
    }
  }

  function recomputeDataStudio() {
    const ds = state.dataStudio;
    ds.cleanResult = DF.standardizeDataset(ds.rawDf, ds.options);
  }

  function renderDataStudio(main) {
    ensureDataStudioState();
    const ds = state.dataStudio;
    const res = ds.cleanResult;
    const before = res.beforeProfile;
    const after = res.afterProfile;
    const log = res.log;

    const sourceLabel =
      ds.sourceMode === "uploaded"
        ? `Uploaded CSV: ${ds.uploadedName}`
        : ds.sourceMode === "clean_full"
          ? "Standardized Telco DataFrame (7,043 rows)"
          : "Raw Telco Sample with Injected Anomalies (324 rows)";

    main.innerHTML = `
      ${renderHeader(
        "Pandas DataFrame & Standardized Clean Datasets",
        "Standardize raw customer data using import pandas as pd DataFrame workflows: type coercion, deduplication, and schema validation."
      )}

      <div class="kpi-grid-6">
        ${kpiCard("Raw Rows", fmtInt(before.rowCount), `${before.colCount} columns`, "#64748B")}
        ${kpiCard("Clean Rows", fmtInt(after.rowCount), `${log.duplicatesRemoved} duplicates removed`, "#2563EB")}
        ${kpiCard("Missing Before", fmtInt(before.totalMissing), "Includes blank strings", before.totalMissing > 0 ? "#EF4444" : "#10B981")}
        ${kpiCard("Missing After", fmtInt(after.totalMissing), "Standardized clean NaN count", after.totalMissing === 0 ? "#10B981" : "#F59E0B")}
        ${kpiCard("Type Coercions", fmtInt(log.coercedColumns.length), log.coercedColumns.join(", ") || "All types valid", "#6366F1")}
        ${kpiCard("Schema Status", after.totalMissing === 0 && after.numericLikeCols.length === 0 ? "Clean" : "Needs Review", log.churnStandardized ? "Churn -> Yes/No" : "Standardized types", "#10B981")}
      </div>

      <div class="card">
        <div class="ciq-chart-card-head">
          <div>
            <h2 class="card-title" style="margin:0;">1. Select or Upload Raw Dataset</h2>
            <div class="ciq-chart-subtitle">Active Source: <strong>${esc(sourceLabel)}</strong></div>
          </div>
          <div class="ciq-chart-actions">
            <button id="dsUseRawDemo" class="btn ${ds.sourceMode === "raw_demo" ? "btn-primary" : ""}" type="button">Load Raw Messy Sample</button>
            <button id="dsUseCleanFull" class="btn ${ds.sourceMode === "clean_full" ? "btn-primary" : ""}" type="button">Load Clean 7,043 Dataset</button>
          </div>
        </div>

        <div class="ciq-upload-box">
          <div style="flex:1; min-width:220px;">
            <strong style="font-size:0.88rem;">Upload Custom CSV into DataFrame Engine</strong>
            <div style="font-size:0.78rem; color:var(--text-muted);">Runs client-side <code>pd.read_csv()</code> parsing, dtype inference, and standardization without leaving your browser.</div>
          </div>
          <input id="dsCsvInput" type="file" accept=".csv,text/csv" />
        </div>
        ${ds.uploadError ? `<div class="ciq-banner-demo" style="margin-bottom:0.85rem;"><strong>Upload Error:</strong> ${esc(ds.uploadError)}</div>` : ""}

        <h3 class="ciq-chart-title" style="margin-top:0.5rem;">2. Configure <code>pandas</code> Standardization Pipeline</h3>
        <div class="ciq-checkbox-grid">
          <label class="ciq-checkbox-row">
            <input id="optCoerce" type="checkbox" ${ds.options.coerceNumeric ? "checked" : ""} />
            <span>Coerce numeric-like text columns (<code>pd.to_numeric(..., errors="coerce")</code>)</span>
          </label>
          <label class="ciq-checkbox-row">
            <input id="optDedupRows" type="checkbox" ${ds.options.removeDuplicates ? "checked" : ""} />
            <span>Remove exact duplicate rows (<code>df.drop_duplicates()</code>)</span>
          </label>
          <label class="ciq-checkbox-row">
            <input id="optDedupId" type="checkbox" ${ds.options.deduplicateById ? "checked" : ""} />
            <span>Deduplicate by customer ID (<code>subset=["customerID"]</code>)</span>
          </label>
          <label class="ciq-checkbox-row">
            <input id="optStdChurn" type="checkbox" ${ds.options.standardizeChurn ? "checked" : ""} />
            <span>Standardize <code>Churn</code> target labels to canonical <code>Yes / No</code></span>
          </label>
          <label class="ciq-checkbox-row">
            <input id="optSnakeCase" type="checkbox" ${ds.options.snakeCaseColumns ? "checked" : ""} />
            <span>Normalize column headers to <code>snake_case</code></span>
          </label>
          <div class="field" style="margin:0;">
            <label for="optMissingStrategy">Missing Value Strategy</label>
            <select id="optMissingStrategy">
              <option value="smart" ${ds.options.missingStrategy === "smart" ? "selected" : ""}>Smart Imputation (tenure=0 -&gt; TotalCharges=0, Median/Mode)</option>
              <option value="median_mode" ${ds.options.missingStrategy === "median_mode" ? "selected" : ""}>Median (Numeric) &amp; Mode (Categorical)</option>
              <option value="drop_rows" ${ds.options.missingStrategy === "drop_rows" ? "selected" : ""}>Drop Rows with Missing Values (df.dropna)</option>
              <option value="zero_unknown" ${ds.options.missingStrategy === "zero_unknown" ? "selected" : ""}>Fill Numeric with 0 &amp; Text with 'Unknown'</option>
            </select>
          </div>
        </div>

        <div style="display:flex; flex-wrap:wrap; gap:0.65rem; margin-top:0.85rem;">
          <button id="dsRunBtn" class="btn btn-primary" type="button">Run Standardization Pipeline</button>
          <button id="dsDownloadCsvBtn" class="btn" type="button">Download Standardized Clean CSV</button>
        </div>
      </div>

      <div class="grid-2">
        ${Charts.renderChartCard({
          id: "chartDqDelta",
          title: "Standardization Impact",
          subtitle: "Anomalies detected in Raw DataFrame vs Standardized Clean output",
          badge: "Before / After",
          minHeight: 360,
        })}
        ${Charts.renderChartCard({
          id: "chartDqHealth",
          title: "Standardized Schema Health",
          subtitle: "Non-null completeness (%) and inferred DataFrame dtype per column",
          badge: "df.info()",
          minHeight: 360,
        })}
      </div>

      <div class="card">
        <div class="ciq-tabs" role="tablist">
          <button class="ciq-tab-btn ${ds.activeTab === "audit" ? "active" : ""}" data-dstab="audit" type="button">Schema &amp; Dtype Audit (df.info)</button>
          <button class="ciq-tab-btn ${ds.activeTab === "preview" ? "active" : ""}" data-dstab="preview" type="button">DataFrame Preview (df.head)</button>
          <button class="ciq-tab-btn ${ds.activeTab === "describe" ? "active" : ""}" data-dstab="describe" type="button">Numeric Summary (df.describe)</button>
          <button class="ciq-tab-btn ${ds.activeTab === "pandas_code" ? "active" : ""}" data-dstab="pandas_code" type="button">import pandas as pd Script</button>
        </div>
        <div id="dsTabContent"></div>
      </div>
    `;

    Charts.mountPlot("chartDqDelta", Charts.CleaningImpactChart(before, after, state.theme));
    Charts.mountPlot("chartDqHealth", Charts.DataQualityHealthChart(after.infoTable, state.theme));

    document.getElementById("dsUseRawDemo").addEventListener("click", () => {
      ds.sourceMode = "raw_demo";
      ds.uploadError = null;
      ds.rawDf = DF.buildRawTelcoAnomalyDemo(state.data, 320);
      recomputeDataStudio();
      renderDataStudio(main);
    });

    document.getElementById("dsUseCleanFull").addEventListener("click", () => {
      ds.sourceMode = "clean_full";
      ds.uploadError = null;
      ds.rawDf = DF.buildStandardizedFromSiteData(state.data);
      recomputeDataStudio();
      renderDataStudio(main);
    });

    document.getElementById("dsCsvInput").addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        try {
          const parsed = DF.parseCSVText(String(reader.result || ""));
          ds.sourceMode = "uploaded";
          ds.uploadedName = file.name;
          ds.uploadError = null;
          ds.rawDf = parsed;
          recomputeDataStudio();
        } catch (err) {
          ds.uploadError = err.message;
        }
        renderDataStudio(main);
      };
      reader.readAsText(file);
    });

    const syncOptionsFromUi = () => {
      ds.options.coerceNumeric = document.getElementById("optCoerce").checked;
      ds.options.removeDuplicates = document.getElementById("optDedupRows").checked;
      ds.options.deduplicateById = document.getElementById("optDedupId").checked;
      ds.options.standardizeChurn = document.getElementById("optStdChurn").checked;
      ds.options.snakeCaseColumns = document.getElementById("optSnakeCase").checked;
      ds.options.missingStrategy = document.getElementById("optMissingStrategy").value;
    };

    document.getElementById("dsRunBtn").addEventListener("click", () => {
      syncOptionsFromUi();
      recomputeDataStudio();
      renderDataStudio(main);
    });

    document.getElementById("dsDownloadCsvBtn").addEventListener("click", () => {
      const csv = res.df.toCSV();
      const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "customeriq_standardized_clean.csv";
      a.click();
      URL.revokeObjectURL(url);
    });

    document.querySelectorAll("[data-dstab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        ds.activeTab = btn.dataset.dstab;
        renderDataStudioTab();
        document.querySelectorAll("[data-dstab]").forEach((b) => {
          b.classList.toggle("active", b.dataset.dstab === ds.activeTab);
        });
      });
    });

    renderDataStudioTab();
  }

  function renderDataStudioTab() {
    const container = document.getElementById("dsTabContent");
    if (!container) return;
    const ds = state.dataStudio;
    const res = ds.cleanResult;
    const before = res.beforeProfile;
    const after = res.afterProfile;

    if (ds.activeTab === "audit") {
      const beforeMap = new Map(
        before.infoTable.map((r) => [String(r.column).trim().toLowerCase().replace(/[_\s-]+/g, ""), r])
      );
      container.innerHTML = `
        <div class="table-wrap">
          <table class="ciq-table">
            <thead>
              <tr>
                <th>Column (Standardized)</th>
                <th>Raw Dtype</th>
                <th>Clean Dtype</th>
                <th>Non-Null</th>
                <th>Missing</th>
                <th>Unique</th>
                <th>Sample Value</th>
              </tr>
            </thead>
            <tbody>
              ${after.infoTable
                .map((row) => {
                  const normKey = String(row.column).trim().toLowerCase().replace(/[_\s-]+/g, "");
                  const rawRow = beforeMap.get(normKey) || {};
                  const coerced = rawRow.dtype && rawRow.dtype !== row.dtype;
                  return `
                  <tr>
                    <td><strong>${esc(row.column)}</strong></td>
                    <td><code>${esc(rawRow.dtype || row.dtype)}</code></td>
                    <td><code>${esc(row.dtype)}</code> ${coerced ? '<span class="ciq-pill ciq-pill-low">Coerced</span>' : ""}</td>
                    <td>${fmtInt(row.nonNullCount)}</td>
                    <td>${row.missingCount} (${row.missingPct}%)</td>
                    <td>${fmtInt(row.uniqueCount)}</td>
                    <td>${esc(row.sample)}</td>
                  </tr>`;
                })
                .join("")}
            </tbody>
          </table>
        </div>
      `;
      return;
    }

    if (ds.activeTab === "preview") {
      const targetDf = ds.previewMode === "raw" ? ds.rawDf : res.df;
      const headDf = targetDf.head(15);
      const cols = headDf.columns.slice(0, 12);
      container.innerHTML = `
        <div class="controls-row" style="justify-content:space-between; align-items:center;">
          <span style="font-size:0.84rem; color:var(--text-muted);">
            Showing <code>df.head(15)</code> (${cols.length} of ${headDf.columns.length} columns · ${fmtInt(targetDf.rows.length)} total rows)
          </span>
          <div style="display:flex; gap:0.5rem;">
            <button id="pvCleanBtn" class="btn ${ds.previewMode === "clean" ? "btn-primary" : ""}" type="button">Standardized Clean DataFrame</button>
            <button id="pvRawBtn" class="btn ${ds.previewMode === "raw" ? "btn-primary" : ""}" type="button">Raw Input DataFrame</button>
          </div>
        </div>
        <div class="table-wrap">
          <table class="ciq-table">
            <thead>
              <tr>${cols.map((c) => `<th>${esc(c)}</th>`).join("")}</tr>
            </thead>
            <tbody>
              ${headDf.rows
                .map(
                  (r) => `
                <tr>${cols
                  .map((c) => {
                    const v = r[c];
                    const missing = DF.isMissingValue(v);
                    return `<td>${missing ? '<span class="ciq-pill ciq-pill-high">NaN</span>' : esc(v)}</td>`;
                  })
                  .join("")}</tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      `;
      document.getElementById("pvCleanBtn").addEventListener("click", () => {
        ds.previewMode = "clean";
        renderDataStudioTab();
      });
      document.getElementById("pvRawBtn").addEventListener("click", () => {
        ds.previewMode = "raw";
        renderDataStudioTab();
      });
      return;
    }

    if (ds.activeTab === "describe") {
      const desc = after.describeTable;
      container.innerHTML =
        desc.length === 0
          ? `<p style="color:var(--text-muted);">No numeric columns available for <code>df.describe()</code>.</p>`
          : `
        <div class="table-wrap">
          <table class="ciq-table">
            <thead>
              <tr>
                <th>Feature</th>
                <th>count</th>
                <th>mean</th>
                <th>std</th>
                <th>min</th>
                <th>25%</th>
                <th>50%</th>
                <th>75%</th>
                <th>max</th>
              </tr>
            </thead>
            <tbody>
              ${desc
                .map(
                  (d) => `
                <tr>
                  <td><strong>${esc(d.column)}</strong></td>
                  <td>${fmtInt(d.count)}</td>
                  <td>${d.mean}</td>
                  <td>${d.std}</td>
                  <td>${d.min}</td>
                  <td>${d.p25}</td>
                  <td>${d.p50}</td>
                  <td>${d.p75}</td>
                  <td>${d.max}</td>
                </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      `;
      return;
    }

    const pyCode = DF.generatePandasCode(ds.options);
    container.innerHTML = `
      <div class="ciq-code-header">
        <span style="font-size:0.85rem; color:var(--text-muted);">Reproducible Python script matching your exact pipeline configuration:</span>
        <button id="copyPandasBtn" class="btn btn-primary" type="button">Copy Python Script</button>
      </div>
      <pre class="code-block"><code>${esc(pyCode)}</code></pre>
      <div style="margin-top:0.85rem;">
        <strong style="font-size:0.86rem;">Execution Trace (${res.log.steps.length} steps applied):</strong>
        <ul class="ciq-step-list">
          ${res.log.steps.map((s) => `<li>${esc(s)}</li>`).join("")}
        </ul>
      </div>
    `;

    document.getElementById("copyPandasBtn").addEventListener("click", async () => {
      const btn = document.getElementById("copyPandasBtn");
      try {
        await navigator.clipboard.writeText(pyCode);
        btn.textContent = "Copied!";
        setTimeout(() => {
          btn.textContent = "Copy Python Script";
        }, 1600);
      } catch (_err) {
        btn.textContent = "Select & Copy Above";
      }
    });
  }

  /* ---------------- PAGE 3: SEGMENTATION ---------------- */
  function renderSegmentation(main) {
    const { segmentSummary } = state.data;
    main.innerHTML = `
      ${renderHeader(
        "Customer Segmentation Studio",
        "Standardized K-Means behavioral clusters (k = 4) with dynamic business naming and modular Plotly components."
      )}
      <div class="kpi-grid-4">
        ${segmentSummary
          .map((s) =>
            kpiCard(
              s.segment,
              fmtInt(s.customers),
              `Churn: ${s.churnRate.toFixed(1)}% · Avg Tenure: ${s.avgTenure}m`,
              SEGMENT_COLORS[s.segment] || "#2563EB"
            )
          )
          .join("")}
      </div>

      <div class="grid-2">
        ${Charts.renderChartCard({
          id: "chartSegScatter",
          title: "Interactive Cluster Projection",
          subtitle: "WebGL scatter component across PCA or raw behavioral axes",
          minHeight: 430,
          controlsHtml: `
            <select id="scatterAxisSelect" style="padding:0.35rem 0.6rem; border-radius:8px; border:1px solid var(--border-subtle); background:var(--bg-surface-alt); color:var(--text-main); font-size:0.82rem;">
              <option value="pca" ${state.scatterMode === "pca" ? "selected" : ""}>PCA-1 vs PCA-2 (Standardized)</option>
              <option value="tenure_mc" ${state.scatterMode === "tenure_mc" ? "selected" : ""}>Tenure vs Monthly Charges</option>
              <option value="mc_tc" ${state.scatterMode === "mc_tc" ? "selected" : ""}>Monthly Charges vs Total Charges</option>
            </select>
          `,
        })}
        ${Charts.renderChartCard({
          id: "chartSegSizes",
          title: "Cluster Size & Churn Breakdown",
          subtitle: "Customer volume and attrition concentration per segment",
          badge: "Bar Component",
          minHeight: 430,
        })}
      </div>

      <div class="card">
        <h2 class="card-title">Segment Profiles &amp; Revenue Breakdown</h2>
        <div class="table-wrap">
          <table class="ciq-table">
            <thead>
              <tr>
                <th>Segment</th>
                <th>Customers</th>
                <th>Churn Rate</th>
                <th>Avg Predicted Risk</th>
                <th>Avg Tenure</th>
                <th>Avg Monthly ($)</th>
                <th>Monthly Revenue</th>
                <th>Revenue Share</th>
              </tr>
            </thead>
            <tbody>
              ${segmentSummary
                .map(
                  (s) => `
                <tr>
                  <td><strong style="color:${SEGMENT_COLORS[s.segment] || "inherit"}">${esc(s.segment)}</strong></td>
                  <td>${fmtInt(s.customers)}</td>
                  <td>${s.churnRate.toFixed(1)}%</td>
                  <td>${s.avgRiskPct.toFixed(1)}%</td>
                  <td>${s.avgTenure.toFixed(1)} mo</td>
                  <td>${fmtMoney(s.avgMonthly, 2)}</td>
                  <td>${fmtMoney(s.monthlyRevenue, 2)}</td>
                  <td>${s.revenueShare.toFixed(1)}%</td>
                </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      </div>
    `;

    document.getElementById("scatterAxisSelect").addEventListener("change", (e) => {
      state.scatterMode = e.target.value;
      drawScatter();
    });
    drawScatter();
    Charts.mountPlot("chartSegSizes", Charts.SegmentSizeBarChart(segmentSummary, state.theme));
  }

  function drawScatter() {
    Charts.mountPlot(
      "chartSegScatter",
      Charts.ClusterScatterChart(state.data.scatterSample, state.scatterMode, state.theme)
    );
  }

  /* ---------------- PAGE 4: PREDICTION & SIMULATOR ---------------- */
  function scoreSimulator(sim) {
    let logit = -0.45;
    if (sim.contract === "Month-to-month") logit += 1.25;
    else if (sim.contract === "Two year") logit -= 1.35;

    if (sim.internet === "Fiber optic") logit += 0.72;
    else if (sim.internet === "No") logit -= 0.65;

    if (sim.payment === "Electronic check") logit += 0.45;
    if (sim.sec === "Yes") logit -= 0.42;
    if (sim.tech === "Yes") logit -= 0.4;
    if (sim.paperless === "Yes") logit += 0.25;
    if (Number(sim.senior) === 1) logit += 0.28;

    logit += 0.014 * (Number(sim.monthly) - 65.0);
    logit -= 0.042 * Number(sim.tenure);

    const prob = 1 / (1 + Math.exp(-logit));
    const risk = prob >= 0.65 ? "High" : prob >= 0.35 ? "Medium" : "Low";
    return { prob, risk };
  }

  function renderPrediction(main) {
    const evals = state.data.modelEvaluations;
    const best = evals.find((m) => m.isBest) || evals[0];
    const chosen = evals.find((m) => m.modelName === state.selectedModel) || best;

    main.innerHTML = `
      ${renderHeader(
        "Churn Prediction & Model Intelligence",
        "Stratified model comparison, ROC curves, feature churn lift drivers, and interactive simulator."
      )}

      <div class="kpi-grid-3">
        ${evals
          .map((m) =>
            kpiCard(
              `${m.modelName}${m.isBest ? " ★ Best" : ""}`,
              `AUC ${(m.rocAuc * 100).toFixed(1)}%`,
              `Acc ${(m.accuracy * 100).toFixed(1)}% · Recall ${(m.recall * 100).toFixed(1)}% · F1 ${(m.f1 * 100).toFixed(1)}%`,
              m.isBest ? "#10B981" : "#2563EB"
            )
          )
          .join("")}
      </div>

      <div class="grid-2">
        ${Charts.renderChartCard({
          id: "chartModelCmp",
          title: "Classifier Metrics Benchmark",
          subtitle: "Accuracy, Precision, Recall, F1-Score, and ROC-AUC",
          badge: "Grouped Bar",
          minHeight: 350,
        })}
        ${Charts.renderChartCard({
          id: "chartRocCurves",
          title: "ROC Discrimination Curves",
          subtitle: "Empirical scorer curve & calibrated classifier tradeoffs",
          badge: "ROC-AUC",
          minHeight: 350,
        })}
      </div>

      <div class="grid-2">
        ${Charts.renderChartCard({
          id: "chartConfMatrix",
          title: "Confusion Matrix",
          subtitle: "True/False classification counts on stratified test set",
          minHeight: 340,
          controlsHtml: `
            <select id="modelMatrixSelect" style="padding:0.35rem 0.6rem; border-radius:8px; border:1px solid var(--border-subtle); background:var(--bg-surface-alt); color:var(--text-main); font-size:0.82rem;">
              ${evals
                .map(
                  (m) =>
                    `<option value="${esc(m.modelName)}" ${m.modelName === chosen.modelName ? "selected" : ""}>${esc(m.modelName)}</option>`
                )
                .join("")}
            </select>
          `,
        })}
        ${Charts.renderChartCard({
          id: "chartFeatureDrivers",
          title: "Top Churn Risk Drivers",
          subtitle: "Observed churn rate delta (pp) computed from standardized records",
          badge: "DataFrame Lift",
          minHeight: 340,
        })}
      </div>

      <div class="card">
        <h2 class="card-title">Single-Customer Churn Risk Simulator</h2>
        <div class="sim-grid">
          <div class="sim-form-grid">
            <div class="field">
              <label for="simContract">Contract</label>
              <select id="simContract">
                <option ${state.sim.contract === "Month-to-month" ? "selected" : ""}>Month-to-month</option>
                <option ${state.sim.contract === "One year" ? "selected" : ""}>One year</option>
                <option ${state.sim.contract === "Two year" ? "selected" : ""}>Two year</option>
              </select>
            </div>
            <div class="field">
              <label for="simTenure">Tenure (months): <span id="simTenureVal">${state.sim.tenure}</span></label>
              <input id="simTenure" type="range" min="0" max="72" value="${state.sim.tenure}" />
            </div>
            <div class="field">
              <label for="simMonthly">Monthly Charges ($): <span id="simMonthlyVal">${state.sim.monthly}</span></label>
              <input id="simMonthly" type="range" min="18" max="120" step="0.5" value="${state.sim.monthly}" />
            </div>
            <div class="field">
              <label for="simInternet">Internet Service</label>
              <select id="simInternet">
                <option ${state.sim.internet === "Fiber optic" ? "selected" : ""}>Fiber optic</option>
                <option ${state.sim.internet === "DSL" ? "selected" : ""}>DSL</option>
                <option ${state.sim.internet === "No" ? "selected" : ""}>No</option>
              </select>
            </div>
            <div class="field">
              <label for="simPayment">Payment Method</label>
              <select id="simPayment">
                <option ${state.sim.payment === "Electronic check" ? "selected" : ""}>Electronic check</option>
                <option ${state.sim.payment === "Mailed check" ? "selected" : ""}>Mailed check</option>
                <option ${state.sim.payment === "Bank transfer (automatic)" ? "selected" : ""}>Bank transfer (automatic)</option>
                <option ${state.sim.payment === "Credit card (automatic)" ? "selected" : ""}>Credit card (automatic)</option>
              </select>
            </div>
            <div class="field">
              <label for="simSec">Online Security</label>
              <select id="simSec">
                <option ${state.sim.sec === "No" ? "selected" : ""}>No</option>
                <option ${state.sim.sec === "Yes" ? "selected" : ""}>Yes</option>
              </select>
            </div>
            <div class="field">
              <label for="simTech">Tech Support</label>
              <select id="simTech">
                <option ${state.sim.tech === "No" ? "selected" : ""}>No</option>
                <option ${state.sim.tech === "Yes" ? "selected" : ""}>Yes</option>
              </select>
            </div>
            <div class="field">
              <label for="simPaperless">Paperless Billing</label>
              <select id="simPaperless">
                <option ${state.sim.paperless === "Yes" ? "selected" : ""}>Yes</option>
                <option ${state.sim.paperless === "No" ? "selected" : ""}>No</option>
              </select>
            </div>
            <div class="field">
              <label for="simSenior">Senior Citizen</label>
              <select id="simSenior">
                <option value="0" ${state.sim.senior === 0 ? "selected" : ""}>No (0)</option>
                <option value="1" ${state.sim.senior === 1 ? "selected" : ""}>Yes (1)</option>
              </select>
            </div>
          </div>

          <div id="simResultBox" class="sim-result-box"></div>
        </div>
      </div>
    `;

    Charts.mountPlot("chartModelCmp", Charts.ModelComparisonBarChart(evals, state.theme));
    Charts.mountPlot(
      "chartRocCurves",
      Charts.RocCurveComparisonChart(state.data.customers, evals, state.theme)
    );
    Charts.mountPlot(
      "chartFeatureDrivers",
      Charts.FeatureDriversBarChart(state.data.customers, state.theme)
    );

    document.getElementById("modelMatrixSelect").addEventListener("change", (e) => {
      state.selectedModel = e.target.value;
      drawConfMatrix();
    });
    drawConfMatrix();

    const bindSim = (id, key, transform = (v) => v) => {
      document.getElementById(id).addEventListener("input", (e) => {
        state.sim[key] = transform(e.target.value);
        if (id === "simTenure") {
          document.getElementById("simTenureVal").textContent = state.sim.tenure;
        }
        if (id === "simMonthly") {
          document.getElementById("simMonthlyVal").textContent = state.sim.monthly;
        }
        updateSimulator();
      });
    };
    bindSim("simContract", "contract");
    bindSim("simTenure", "tenure", Number);
    bindSim("simMonthly", "monthly", Number);
    bindSim("simInternet", "internet");
    bindSim("simPayment", "payment");
    bindSim("simSec", "sec");
    bindSim("simTech", "tech");
    bindSim("simPaperless", "paperless");
    bindSim("simSenior", "senior", Number);
    updateSimulator();
  }

  function drawConfMatrix() {
    const evals = state.data.modelEvaluations;
    const m = evals.find((x) => x.modelName === state.selectedModel) || evals[0];
    Charts.mountPlot("chartConfMatrix", Charts.ConfusionMatrixHeatmap(m, state.theme));
  }

  function updateSimulator() {
    const { prob, risk } = scoreSimulator(state.sim);
    const pct = (prob * 100).toFixed(1);
    const color =
      risk === "High" ? "#EF4444" : risk === "Medium" ? "#F59E0B" : "#10B981";

    const drivers = [];
    if (state.sim.contract === "Month-to-month") drivers.push("Month-to-month contract (+risk)");
    if (state.sim.contract === "Two year") drivers.push("Two-year contract (-risk)");
    if (state.sim.internet === "Fiber optic") drivers.push("Fiber optic service (+risk)");
    if (state.sim.tenure <= 12) drivers.push("Early tenure <= 12m (+risk)");
    else if (state.sim.tenure >= 48) drivers.push("Long tenure >= 48m (-risk)");
    if (state.sim.sec === "Yes" || state.sim.tech === "Yes")
      drivers.push("Security/Tech add-ons (-risk)");
    if (state.sim.payment === "Electronic check")
      drivers.push("Electronic check billing (+risk)");

    document.getElementById("simResultBox").innerHTML = `
      <div class="ciq-kpi-label">Simulated Churn Probability</div>
      <div class="sim-prob" style="color:${color}">${pct}%</div>
      <div style="margin-bottom:0.75rem;">${riskPill(risk + " Risk")}</div>
      <div style="font-size:0.8rem; color:var(--text-muted); text-align:left; margin-top:0.75rem;">
        <strong>Key Active Drivers:</strong>
        <ul style="margin:0.4rem 0 0 1.1rem; padding:0;">
          ${drivers.map((d) => `<li>${esc(d)}</li>`).join("")}
        </ul>
      </div>
    `;
  }

  /* ---------------- PAGE 5: BUSINESS INSIGHTS ---------------- */
  function renderInsights(main) {
    const {
      kpis,
      segmentSummary,
      contractSummary,
      chargeTierSummary,
      highValueAtRiskTop,
    } = state.data;

    const topChurnSeg = [...segmentSummary].sort((a, b) => b.churnRate - a.churnRate)[0];
    const topCon = contractSummary[0];
    const lowCon = contractSummary[contractSummary.length - 1];
    const topTier = [...chargeTierSummary].sort((a, b) => b.churnRate - a.churnRate)[0];

    const recs = [
      {
        priority: "High",
        category: "Segment Retention Focus",
        finding: `'${topChurnSeg.segment}' shows the highest observed churn rate at ${topChurnSeg.churnRate.toFixed(1)}% (${fmtInt(topChurnSeg.customers)} customers, ${fmtMoney(topChurnSeg.monthlyRevenue)}/mo revenue).`,
        rec: "Prioritize targeted retention outreach (proactive check-ins or loyalty incentives) for active members in this segment, especially accounts flagged as High Risk.",
      },
      {
        priority: "High",
        category: "Contract Migration Opportunity",
        finding: `'${topCon.contract}' contracts are associated with a ${topCon.churnRate.toFixed(1)}% churn rate compared with ${lowCon.churnRate.toFixed(1)}% for '${lowCon.contract}' contracts (observational association, not proven causation).`,
        rec: "Test structured incentives—such as discounted annual/two-year upgrade offers or bundled security/support add-ons—to evaluate retention lift among month-to-month subscribers.",
      },
      {
        priority: "High",
        category: "High-Value Revenue Protection",
        finding: `Identified ${fmtInt(kpis.highValueAtRiskCount)} active high-value customers classified as Medium or High churn risk, representing ${fmtMoney(kpis.highValueAtRiskMrr, 2)}/month in recurring revenue exposure.`,
        rec: "Route these accounts to dedicated customer success workflows with personalized billing reviews and priority technical support.",
      },
      {
        priority: "Medium",
        category: "Pricing & Value Alignment",
        finding: `Customers in the '${topTier.tier}' tier (avg ${fmtMoney(topTier.avgMonthly, 2)}/mo) exhibit the highest observed churn rate (${topTier.churnRate.toFixed(1)}%).`,
        rec: "Audit perceived value for upper-tier plans (such as Fiber Optic bundles lacking Tech Support or Online Security) and test value-added perks.",
      },
      {
        priority: "Medium",
        category: "Onboarding & Service Adoption",
        finding: `${fmtInt(kpis.lowEngagementCount)} active customers with tenure <= 18 months subscribe to 1 or fewer add-on services, indicating shallow product adoption.`,
        rec: "Run guided onboarding and trial campaigns for Online Security, Backup, or Tech Support during the first 90–180 days.",
      },
    ];

    main.innerHTML = `
      ${renderHeader(
        "Business Insights & Retention Strategy",
        "Revenue-at-risk exposure, contract & pricing associations, and transparent rule-based playbooks."
      )}
      <div class="kpi-grid-3">
        ${kpiCard("Total Monthly Revenue", fmtMoney(kpis.monthlyRevenue), `Avg ${fmtMoney(kpis.avgMonthlyCharge, 2)} / customer`, "#2563EB")}
        ${kpiCard("High-Value At-Risk MRR", fmtMoney(kpis.highValueAtRiskMrr, 2), `${fmtInt(kpis.highValueAtRiskCount)} active Medium/High risk accounts`, "#EF4444")}
        ${kpiCard("Shallow Adoption Cohort", fmtInt(kpis.lowEngagementCount), "Tenure <= 18m & <= 1 add-on", "#F59E0B")}
      </div>

      ${Charts.renderChartCard({
        id: "chartSegRevChurn",
        title: "Segment Revenue Exposure vs Churn Risk",
        subtitle: "Monthly revenue contribution ($) overlaid with observed attrition rate (%)",
        badge: "Dual-Axis Component",
        minHeight: 370,
      })}

      <div class="grid-2">
        ${Charts.renderChartCard({
          id: "chartContractBar",
          title: "Contract Churn Breakdown",
          subtitle: "Observed attrition across contract commitments",
          badge: "Bar Component",
          minHeight: 340,
        })}
        ${Charts.renderChartCard({
          id: "chartTierBar",
          title: "Monthly Charge Quartiles",
          subtitle: "Churn rate sensitivity across pricing tiers",
          badge: "Quartile Bar",
          minHeight: 340,
        })}
      </div>

      <div class="card">
        <h2 class="card-title">Actionable Retention Recommendations</h2>
        ${recs
          .map(
            (r) => `
          <div class="ciq-insight-card">
            <div class="ciq-insight-head">
              ${riskPill(r.priority)}
              <span>${esc(r.category)}</span>
            </div>
            <p><strong>Finding:</strong> ${esc(r.finding)}</p>
            <p><strong>Recommended Action:</strong> ${esc(r.rec)}</p>
          </div>`
          )
          .join("")}
      </div>

      <div class="card">
        <h2 class="card-title">Top High-Value Active Accounts at Risk (Top 50)</h2>
        <div class="table-wrap">
          <table class="ciq-table">
            <thead>
              <tr>
                <th>Customer ID</th>
                <th>Segment</th>
                <th>Contract</th>
                <th>Tenure</th>
                <th>Monthly ($)</th>
                <th>Total ($)</th>
                <th>Churn Prob</th>
                <th>Risk</th>
              </tr>
            </thead>
            <tbody>
              ${highValueAtRiskTop
                .map(
                  (r) => `
                <tr>
                  <td><strong>${esc(r.id)}</strong></td>
                  <td>${esc(r.segment)}</td>
                  <td>${esc(r.contract)}</td>
                  <td>${r.tenure}m</td>
                  <td>${fmtMoney(r.monthly, 2)}</td>
                  <td>${fmtMoney(r.total, 2)}</td>
                  <td>${(r.prob * 100).toFixed(1)}%</td>
                  <td>${riskPill(r.risk)}</td>
                </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      </div>
    `;

    Charts.mountPlot("chartSegRevChurn", Charts.SegmentRevenueChurnChart(segmentSummary, state.theme));
    Charts.mountPlot("chartContractBar", Charts.ContractChurnBarChart(contractSummary, state.theme));
    Charts.mountPlot("chartTierBar", Charts.ChargeTierBarChart(chargeTierSummary, state.theme));
  }

  /* ---------------- PAGE 6: CUSTOMER EXPLORER ---------------- */
  function getFilteredCustomers() {
    const { search, segment, churn, risk } = state.explorer;
    const q = search.trim().toLowerCase();
    return state.data.customers.filter((row) => {
      if (q && !row[0].toLowerCase().includes(q)) return false;
      if (segment !== "All" && row[10] !== segment) return false;
      if (churn !== "All" && row[9] !== churn) return false;
      if (risk !== "All" && row[12] !== risk) return false;
      return true;
    });
  }

  function renderExplorer(main) {
    const segOpts = ["All", ...Object.keys(SEGMENT_COLORS)];
    main.innerHTML = `
      ${renderHeader(
        "Customer Explorer",
        "Search, filter, export, and inspect individual customer profiles across all 7,043 standardized records."
      )}
      <div class="card">
        <div class="controls-row">
          <div class="field">
            <label for="expSearch">Search Customer ID</label>
            <input id="expSearch" type="text" placeholder="e.g. 1803-URLLW" value="${esc(state.explorer.search)}" />
          </div>
          <div class="field">
            <label for="expSeg">Segment</label>
            <select id="expSeg">
              ${segOpts.map((s) => `<option ${state.explorer.segment === s ? "selected" : ""}>${esc(s)}</option>`).join("")}
            </select>
          </div>
          <div class="field">
            <label for="expChurn">Churn Status</label>
            <select id="expChurn">
              <option ${state.explorer.churn === "All" ? "selected" : ""}>All</option>
              <option ${state.explorer.churn === "Yes" ? "selected" : ""}>Yes</option>
              <option ${state.explorer.churn === "No" ? "selected" : ""}>No</option>
            </select>
          </div>
          <div class="field">
            <label for="expRisk">Risk Category</label>
            <select id="expRisk">
              <option ${state.explorer.risk === "All" ? "selected" : ""}>All</option>
              <option ${state.explorer.risk === "High" ? "selected" : ""}>High</option>
              <option ${state.explorer.risk === "Medium" ? "selected" : ""}>Medium</option>
              <option ${state.explorer.risk === "Low" ? "selected" : ""}>Low</option>
            </select>
          </div>
          <div>
            <button id="expExportBtn" class="btn btn-primary" type="button">Export Filtered CSV</button>
          </div>
        </div>

        <div id="expTableContainer"></div>
      </div>

      <div id="expProfileContainer"></div>
    `;

    const bindFilter = (id, key) => {
      const el = document.getElementById(id);
      const evt = el.tagName === "INPUT" ? "input" : "change";
      el.addEventListener(evt, (e) => {
        state.explorer[key] = e.target.value;
        state.explorer.pageNum = 1;
        updateExplorerTable();
      });
    };
    bindFilter("expSearch", "search");
    bindFilter("expSeg", "segment");
    bindFilter("expChurn", "churn");
    bindFilter("expRisk", "risk");

    document.getElementById("expExportBtn").addEventListener("click", () => {
      const rows = getFilteredCustomers();
      const header = state.data.customerCols.join(",");
      const lines = rows.map((r) =>
        r.map((v) => `"${String(v).replace(/"/g, '""')}"`).join(",")
      );
      const blob = new Blob([[header, ...lines].join("\n")], {
        type: "text/csv;charset=utf-8;",
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "customeriq_filtered_customers.csv";
      a.click();
      URL.revokeObjectURL(url);
    });

    updateExplorerTable();
  }

  function updateExplorerTable() {
    const filtered = getFilteredCustomers();
    const total = filtered.length;
    const totalPages = Math.max(1, Math.ceil(total / state.explorer.pageSize));
    if (state.explorer.pageNum > totalPages) state.explorer.pageNum = totalPages;

    const start = (state.explorer.pageNum - 1) * state.explorer.pageSize;
    const slice = filtered.slice(start, start + state.explorer.pageSize);

    const container = document.getElementById("expTableContainer");
    container.innerHTML = `
      <div class="table-wrap">
        <table class="ciq-table">
          <thead>
            <tr>
              <th>Customer ID</th>
              <th>Segment</th>
              <th>Contract</th>
              <th>Tenure</th>
              <th>Monthly ($)</th>
              <th>Churn</th>
              <th>ML Risk (%)</th>
              <th>Risk Level</th>
            </tr>
          </thead>
          <tbody>
            ${
              slice.length === 0
                ? `<tr><td colspan="8" style="text-align:center; padding:1.5rem;">No matching customers found.</td></tr>`
                : slice
                    .map(
                      (r) => `
                  <tr class="clickable" data-cid="${esc(r[0])}">
                    <td><strong>${esc(r[0])}</strong></td>
                    <td>${esc(r[10])}</td>
                    <td>${esc(r[5])}</td>
                    <td>${r[3]}m</td>
                    <td>${fmtMoney(r[7], 2)}</td>
                    <td>${esc(r[9])}</td>
                    <td>${(r[11] * 100).toFixed(1)}%</td>
                    <td>${riskPill(r[12])}</td>
                  </tr>`
                    )
                    .join("")
            }
          </tbody>
        </table>
      </div>
      <div class="pagination">
        <span>Showing ${total === 0 ? 0 : start + 1}–${Math.min(start + slice.length, total)} of ${fmtInt(total)} customers (click any row to inspect)</span>
        <div style="display:flex; gap:0.5rem;">
          <button id="pgPrev" class="btn" type="button" ${state.explorer.pageNum <= 1 ? "disabled" : ""}>Previous</button>
          <span style="align-self:center;">Page ${state.explorer.pageNum} / ${totalPages}</span>
          <button id="pgNext" class="btn" type="button" ${state.explorer.pageNum >= totalPages ? "disabled" : ""}>Next</button>
        </div>
      </div>
    `;

    container.querySelectorAll("tr.clickable").forEach((tr) => {
      tr.addEventListener("click", () => {
        state.explorer.selectedId = tr.dataset.cid;
        renderCustomerProfile();
      });
    });

    document.getElementById("pgPrev").addEventListener("click", () => {
      if (state.explorer.pageNum > 1) {
        state.explorer.pageNum--;
        updateExplorerTable();
      }
    });
    document.getElementById("pgNext").addEventListener("click", () => {
      if (state.explorer.pageNum < totalPages) {
        state.explorer.pageNum++;
        updateExplorerTable();
      }
    });

    if (!state.explorer.selectedId && slice.length > 0) {
      state.explorer.selectedId = slice[0][0];
    }
    renderCustomerProfile();
  }

  function renderCustomerProfile() {
    const target = document.getElementById("expProfileContainer");
    const row = state.data.customers.find((r) => r[0] === state.explorer.selectedId);
    if (!row) {
      target.innerHTML = "";
      return;
    }
    target.innerHTML = `
      <div class="card">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
          <h2 class="card-title" style="margin:0;">Customer Profile: ${esc(row[0])}</h2>
          <div>${riskPill(row[12] + " Risk (" + (row[11] * 100).toFixed(1) + "%)")}</div>
        </div>
        <div class="profile-grid">
          <div class="profile-item"><span>Segment</span><strong>${esc(row[10])}</strong></div>
          <div class="profile-item"><span>Contract</span><strong>${esc(row[5])}</strong></div>
          <div class="profile-item"><span>Tenure</span><strong>${row[3]} months</strong></div>
          <div class="profile-item"><span>Observed Churn</span><strong>${esc(row[9])}</strong></div>
          <div class="profile-item"><span>Monthly Charges</span><strong>${fmtMoney(row[7], 2)}</strong></div>
          <div class="profile-item"><span>Total Charges</span><strong>${fmtMoney(row[8], 2)}</strong></div>
          <div class="profile-item"><span>Internet Service</span><strong>${esc(row[4])}</strong></div>
          <div class="profile-item"><span>Payment Method</span><strong>${esc(row[6])}</strong></div>
          <div class="profile-item"><span>Online Security</span><strong>${esc(row[13])}</strong></div>
          <div class="profile-item"><span>Tech Support</span><strong>${esc(row[14])}</strong></div>
          <div class="profile-item"><span>Paperless Billing</span><strong>${esc(row[15])}</strong></div>
          <div class="profile-item"><span>Demographics</span><strong>${esc(row[1])}${row[2] === 1 ? " · Senior" : ""}</strong></div>
        </div>
      </div>
    `;
  }

  /* ---------------- PAGE 7: DATA & ARCHITECTURE ---------------- */
  function renderAbout(main) {
    const m = state.data.meta;
    main.innerHTML = `
      ${renderHeader(
        "Data & Architecture",
        "Modular Plotly chart components, Pandas DataFrame standardization workflows, and Streamlit + SQLite backend."
      )}
      <div class="kpi-grid-3">
        ${kpiCard("Dataset Records", fmtInt(m.rowCount), `${m.colCount} standardized schema columns`, "#2563EB")}
        ${kpiCard("Plotly Chart Components", "14", "Modular theme-aware components in charts.js", "#10B981")}
        ${kpiCard("Last Pipeline Run", esc(m.updatedAt), "Persisted in customeriq.db", "#6366F1")}
      </div>

      <div class="grid-2">
        <div class="card">
          <h2 class="card-title">Modular Plotly Chart Architecture</h2>
          <p style="font-size:0.88rem; color:var(--text-muted); margin-top:0;">
            Every visualization on this dashboard is rendered through reusable components in <code>assets/charts.js</code>
            (mirroring <code>utils/visualizations.py</code> in the Streamlit backend):
          </p>
          <ul class="ciq-step-list">
            <li><code>SegmentDonutChart</code>, <code>TenureChurnTrendChart</code>, <code>RevenueOverlayHistogram</code></li>
            <li><code>ClusterScatterChart</code> (WebGL PCA/feature projection) &amp; <code>SegmentSizeBarChart</code></li>
            <li><code>ModelComparisonBarChart</code>, <code>RocCurveComparisonChart</code>, <code>ConfusionMatrixHeatmap</code>, <code>FeatureDriversBarChart</code></li>
            <li><code>SegmentRevenueChurnChart</code>, <code>ContractChurnBarChart</code>, <code>ChargeTierBarChart</code></li>
            <li><code>DataQualityHealthChart</code> &amp; <code>CleaningImpactChart</code></li>
          </ul>
        </div>

        <div class="card">
          <h2 class="card-title">Pandas DataFrame Standardization</h2>
          <p style="font-size:0.88rem; color:var(--text-muted); margin-top:0;">
            CustomerIQ enforces a standardized clean dataset contract across both browser and Python (<code>utils/preprocessing.py</code>):
          </p>
          <ul class="ciq-step-list">
            <li>Header trimming &amp; optional <code>snake_case</code> normalization</li>
            <li>Whitespace &amp; sentinel (<code>" "</code>, <code>N/A</code>, <code>null</code>) conversion to <code>NaN</code></li>
            <li>Numeric type coercion via <code>pd.to_numeric(..., errors="coerce")</code></li>
            <li>Row &amp; <code>customerID</code> deduplication via <code>drop_duplicates()</code></li>
            <li>Target standardization (<code>Churn</code> -&gt; <code>Yes / No</code>) &amp; domain-aware imputation</li>
          </ul>
        </div>
      </div>

      <div class="card">
        <h2 class="card-title">Run Full Python + Streamlit + Pandas Stack Locally</h2>
        <pre class="code-block">git clone https://github.com/MrHarshalBane/CustomerIQ.git
cd CustomerIQ
pip install -r requirements.txt
pytest -v
streamlit run app.py</pre>
      </div>
    `;
  }

  function renderCurrentPage() {
    const main = document.getElementById("appMain");
    if (!state.data) return;
    if (state.page === "dashboard") renderDashboard(main);
    else if (state.page === "datastudio") renderDataStudio(main);
    else if (state.page === "segmentation") renderSegmentation(main);
    else if (state.page === "prediction") renderPrediction(main);
    else if (state.page === "insights") renderInsights(main);
    else if (state.page === "explorer") renderExplorer(main);
    else renderAbout(main);
  }

  async function init() {
    applyTheme();

    document.getElementById("themeToggle").addEventListener("click", () => {
      state.theme = state.theme === "light" ? "dark" : "light";
      localStorage.setItem("ciq_theme", state.theme);
      applyTheme();
      renderCurrentPage();
    });

    const sidebar = document.getElementById("sidebar");
    document.getElementById("mobileMenuBtn").addEventListener("click", () => {
      sidebar.classList.toggle("open");
    });

    document.querySelectorAll(".nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document
          .querySelectorAll(".nav-btn")
          .forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.page = btn.dataset.page;
        sidebar.classList.remove("open");
        renderCurrentPage();
      });
    });

    try {
      const resp = await fetch("./assets/site-data.json");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      state.data = await resp.json();
      renderCurrentPage();
    } catch (err) {
      document.getElementById("appMain").innerHTML = `
        <div class="card">
          <h2 class="card-title">Unable to load dashboard data</h2>
          <p style="color:var(--text-muted);">Error fetching <code>./assets/site-data.json</code>: ${esc(err.message)}</p>
        </div>
      `;
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();

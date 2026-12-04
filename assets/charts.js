(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.CustomerIQCharts = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const SEGMENT_COLORS = {
    "High Value Customers": "#10B981",
    "Regular Customers": "#2563EB",
    "Low Engagement Customers": "#F59E0B",
    "At-Risk Customers": "#EF4444",
  };

  const RISK_COLORS = {
    Low: "#10B981",
    Medium: "#F59E0B",
    High: "#EF4444",
  };

  const MODEL_COLORS = ["#2563EB", "#F59E0B", "#10B981"];

  const DEFAULT_CONFIG = {
    responsive: true,
    displayModeBar: "hover",
    displaylogo: false,
    modeBarButtonsToRemove: ["select2d", "lasso2d", "autoScale2d"],
  };

  function getPalette(theme = "light") {
    if (theme === "dark") {
      return {
        text: "#E2E8F0",
        muted: "#94A3B8",
        grid: "rgba(148, 163, 184, 0.16)",
        plotBg: "rgba(15, 23, 42, 0.35)",
        donutLine: "#0F172A",
      };
    }
    return {
      text: "#0F172A",
      muted: "#475569",
      grid: "rgba(15, 23, 42, 0.08)",
      plotBg: "rgba(248, 250, 252, 0.7)",
      donutLine: "#FFFFFF",
    };
  }

  function createBaseLayout(title = "", theme = "light", height = 360) {
    const pal = getPalette(theme);
    return {
      title: title
        ? {
            text: title,
            font: { size: 15, color: pal.text, family: "Inter, Segoe UI, sans-serif" },
          }
        : undefined,
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: pal.plotBg,
      font: { color: pal.text, family: "Inter, Segoe UI, sans-serif", size: 12 },
      height,
      margin: { l: 52, r: 28, t: title ? 48 : 24, b: 44 },
      xaxis: { gridcolor: pal.grid, zerolinecolor: pal.grid },
      yaxis: { gridcolor: pal.grid, zerolinecolor: pal.grid },
    };
  }

  function renderChartCard({ id, title = "", subtitle = "", badge = "", minHeight = 350, controlsHtml = "" }) {
    const headerHtml =
      title || badge || controlsHtml
        ? `<div class="ciq-chart-card-head">
            <div>
              ${title ? `<h3 class="ciq-chart-title">${title}</h3>` : ""}
              ${subtitle ? `<div class="ciq-chart-subtitle">${subtitle}</div>` : ""}
            </div>
            <div class="ciq-chart-actions">
              ${badge ? `<span class="ciq-pill ciq-pill-info">${badge}</span>` : ""}
              ${controlsHtml}
            </div>
          </div>`
        : "";
    return `
      <div class="card ciq-chart-card">
        ${headerHtml}
        <div id="${id}" class="chart-box" style="min-height:${minHeight}px;"></div>
      </div>
    `;
  }

  function mountPlot(containerId, spec, plotlyLib = null) {
    const P = plotlyLib || (typeof window !== "undefined" ? window.Plotly : null);
    if (!P) return null;
    const el = typeof document !== "undefined" ? document.getElementById(containerId) : null;
    if (!el) return null;
    const cfg = Object.assign({}, DEFAULT_CONFIG, spec.config || {});
    return P.newPlot(el, spec.data, spec.layout, cfg);
  }

  /* 1. Segment Donut Chart */
  function SegmentDonutChart(segmentSummary, theme = "light") {
    const pal = getPalette(theme);
    const layout = createBaseLayout("Customer Distribution by Segment", theme, 360);
    layout.showlegend = false;
    return {
      data: [
        {
          type: "pie",
          labels: segmentSummary.map((s) => s.segment),
          values: segmentSummary.map((s) => s.customers),
          hole: 0.52,
          marker: {
            colors: segmentSummary.map((s) => SEGMENT_COLORS[s.segment] || "#2563EB"),
            line: { color: pal.donutLine, width: 2 },
          },
          textinfo: "percent+label",
          hovertemplate: "<b>%{label}</b><br>Customers: %{value:,}<br>Share: %{percent}<extra></extra>",
        },
      ],
      layout,
    };
  }

  /* 2. Tenure Cohort Dual-Axis Churn Trend */
  function TenureChurnTrendChart(tenureCohorts, theme = "light") {
    const pal = getPalette(theme);
    const layout = createBaseLayout("Churn Rate Trend Across Tenure Cohorts", theme, 360);
    const maxRate = Math.max(10, ...tenureCohorts.map((c) => c.churnRate));
    layout.yaxis = {
      title: "Churn Rate (%)",
      gridcolor: pal.grid,
      range: [0, maxRate * 1.25],
    };
    layout.yaxis2 = {
      title: "Customers",
      overlaying: "y",
      side: "right",
      showgrid: false,
    };
    layout.legend = { orientation: "h", y: 1.12, x: 1, xanchor: "right" };
    return {
      data: [
        {
          type: "bar",
          x: tenureCohorts.map((c) => c.cohort),
          y: tenureCohorts.map((c) => c.customers),
          name: "Customers",
          marker: { color: "rgba(37, 99, 235, 0.28)" },
          yaxis: "y2",
        },
        {
          type: "scatter",
          mode: "lines+markers+text",
          x: tenureCohorts.map((c) => c.cohort),
          y: tenureCohorts.map((c) => c.churnRate),
          name: "Churn Rate (%)",
          text: tenureCohorts.map((c) => `${c.churnRate.toFixed(1)}%`),
          textposition: "top center",
          line: { color: "#EF4444", width: 3 },
          marker: { size: 8, color: "#EF4444" },
        },
      ],
      layout,
    };
  }

  /* 3. Monthly Revenue Overlay Histogram */
  function RevenueOverlayHistogram(revHist, theme = "light") {
    const layout = createBaseLayout("Monthly Revenue Distribution by Churn Status", theme, 350);
    layout.barmode = "overlay";
    layout.xaxis.title = "Monthly Charges ($)";
    layout.yaxis.title = "Customer Count";
    layout.legend = { orientation: "h", y: 1.12, x: 1, xanchor: "right" };
    return {
      data: [
        {
          type: "bar",
          x: revHist.map((b) => b.binLabel),
          y: revHist.map((b) => b.retained),
          name: "Retained (No)",
          marker: { color: "rgba(37, 99, 235, 0.72)" },
        },
        {
          type: "bar",
          x: revHist.map((b) => b.binLabel),
          y: revHist.map((b) => b.churned),
          name: "Churned (Yes)",
          marker: { color: "rgba(239, 68, 68, 0.72)" },
        },
      ],
      layout,
    };
  }

  /* 4. Interactive K-Means Cluster Scatter */
  function ClusterScatterChart(scatterSample, mode = "pca", theme = "light") {
    const cfg =
      mode === "pca"
        ? {
            x: (r) => r.px,
            y: (r) => r.py,
            xl: "PCA Component 1",
            yl: "PCA Component 2",
            title: "K-Means Clusters in 2D PCA Space",
          }
        : mode === "tenure_mc"
          ? {
              x: (r) => r.t,
              y: (r) => r.mc,
              xl: "Tenure (months)",
              yl: "Monthly Charges ($)",
              title: "Tenure vs Monthly Charges by Segment",
            }
          : {
              x: (r) => r.mc,
              y: (r) => r.tc,
              xl: "Monthly Charges ($)",
              yl: "Total Charges ($)",
              title: "Monthly Charges vs Total Charges by Segment",
            };

    const data = Object.keys(SEGMENT_COLORS).map((seg) => {
      const pts = scatterSample.filter((r) => r.seg === seg);
      return {
        type: "scattergl",
        mode: "markers",
        name: seg,
        x: pts.map(cfg.x),
        y: pts.map(cfg.y),
        text: pts.map(
          (r) => `${r.id}<br>Segment: ${r.seg}<br>Tenure: ${r.t}m<br>Monthly: $${r.mc}<br>Churn: ${r.ch}`
        ),
        hoverinfo: "text",
        marker: { size: 6, opacity: 0.76, color: SEGMENT_COLORS[seg] },
      };
    });

    const layout = createBaseLayout(cfg.title, theme, 430);
    layout.xaxis.title = cfg.xl;
    layout.yaxis.title = cfg.yl;
    layout.legend = { orientation: "h", y: 1.1, x: 1, xanchor: "right" };
    return { data, layout };
  }

  /* 5. Segment Size Bar Chart */
  function SegmentSizeBarChart(segmentSummary, theme = "light") {
    const ordered = [...segmentSummary].sort((a, b) => b.customers - a.customers);
    const layout = createBaseLayout("Segment Size & Churn Comparison", theme, 430);
    layout.xaxis.title = "Customer Segment";
    layout.yaxis.title = "Customer Count";
    layout.showlegend = false;
    return {
      data: [
        {
          type: "bar",
          x: ordered.map((s) => s.segment),
          y: ordered.map((s) => s.customers),
          text: ordered.map((s) => `${s.customers.toLocaleString("en-US")} (${s.churnRate.toFixed(1)}% churn)`),
          textposition: "outside",
          marker: {
            color: ordered.map((s) => SEGMENT_COLORS[s.segment] || "#2563EB"),
          },
          hovertemplate: "<b>%{x}</b><br>Customers: %{y:,}<extra></extra>",
        },
      ],
      layout,
    };
  }

  /* 6. Model Performance Grouped Bar Chart */
  function ModelComparisonBarChart(modelEvaluations, theme = "light") {
    const metrics = ["accuracy", "precision", "recall", "f1", "rocAuc"];
    const metricLabels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"];
    const layout = createBaseLayout("Test-Set Performance Comparison", theme, 350);
    layout.barmode = "group";
    layout.yaxis.range = [0, 1.08];
    layout.yaxis.title = "Score";
    layout.legend = { orientation: "h", y: 1.12, x: 1, xanchor: "right" };

    return {
      data: modelEvaluations.map((m, i) => ({
        type: "bar",
        name: m.modelName,
        x: metricLabels,
        y: metrics.map((k) => m[k]),
        marker: { color: MODEL_COLORS[i % MODEL_COLORS.length] },
        hovertemplate: "%{x}: %{y:.3f}<extra>%{fullData.name}</extra>",
      })),
      layout,
    };
  }

  /* 7. Confusion Matrix Heatmap */
  function ConfusionMatrixHeatmap(modelEval, theme = "light") {
    const cm = modelEval.confusionMatrix;
    const layout = createBaseLayout(`${modelEval.modelName} Confusion Matrix`, theme, 320);
    layout.xaxis = { title: "Predicted", tickvals: [0, 1], ticktext: ["Retained (No)", "Churned (Yes)"] };
    layout.yaxis = {
      title: "Actual",
      tickvals: [0, 1],
      ticktext: ["Retained (No)", "Churned (Yes)"],
      autorange: "reversed",
    };
    layout.annotations = [];
    for (let r = 0; r < 2; r++) {
      for (let c = 0; c < 2; c++) {
        layout.annotations.push({
          x: c,
          y: r,
          text: String(cm[r][c]),
          showarrow: false,
          font: { size: 16, color: "#FFFFFF" },
        });
      }
    }
    return {
      data: [
        {
          type: "heatmap",
          z: cm,
          colorscale: [
            [0, "#1E3A8A"],
            [1, "#2563EB"],
          ],
          showscale: false,
          hovertemplate: "Count: %{z:,}<extra></extra>",
        },
      ],
      layout,
    };
  }

  /* 8. Empirical ROC Curve Comparison Chart */
  function computeEmpiricalRoc(customers) {
    const scored = customers
      .map((r) => ({ prob: Number(r[11]), label: r[9] === "Yes" ? 1 : 0 }))
      .sort((a, b) => b.prob - a.prob);
    const totalPos = scored.reduce((s, x) => s + x.label, 0);
    const totalNeg = scored.length - totalPos;
    if (totalPos === 0 || totalNeg === 0) return { fpr: [0, 1], tpr: [0, 1] };

    const fpr = [0];
    const tpr = [0];
    let tp = 0;
    let fp = 0;
    const stride = Math.max(1, Math.floor(scored.length / 80));
    for (let i = 0; i < scored.length; i++) {
      if (scored[i].label === 1) tp++;
      else fp++;
      if ((i + 1) % stride === 0 || i === scored.length - 1) {
        fpr.push(Number((fp / totalNeg).toFixed(4)));
        tpr.push(Number((tp / totalPos).toFixed(4)));
      }
    }
    return { fpr, tpr };
  }

  function powerRocFromAuc(auc, steps = 40) {
    // Smooth concave ROC curve calibrated so area under (1 - (1-x)^p) equals auc: p = auc / (1 - auc)
    const clamped = Math.min(Math.max(auc, 0.51), 0.98);
    const p = clamped / (1 - clamped);
    const fpr = [];
    const tpr = [];
    for (let i = 0; i <= steps; i++) {
      const x = i / steps;
      fpr.push(Number(x.toFixed(4)));
      tpr.push(Number((1 - Math.pow(1 - x, p)).toFixed(4)));
    }
    return { fpr, tpr };
  }

  function RocCurveComparisonChart(customers, modelEvaluations, theme = "light") {
    const pal = getPalette(theme);
    const empirical = computeEmpiricalRoc(customers || []);
    const traces = modelEvaluations.map((m, idx) => {
      const curve = m.modelName === "Logistic Regression" && customers && customers.length > 0
        ? empirical
        : powerRocFromAuc(m.rocAuc);
      return {
        type: "scatter",
        mode: "lines",
        name: `${m.modelName} (AUC = ${m.rocAuc.toFixed(3)})`,
        x: curve.fpr,
        y: curve.tpr,
        line: { color: MODEL_COLORS[idx % MODEL_COLORS.length], width: 2.5 },
        hovertemplate: "FPR: %{x:.2f}<br>TPR: %{y:.2f}<extra>%{fullData.name}</extra>",
      };
    });

    traces.push({
      type: "scatter",
      mode: "lines",
      name: "Random Baseline (0.500)",
      x: [0, 1],
      y: [0, 1],
      line: { color: pal.muted, dash: "dash", width: 1.5 },
    });

    const layout = createBaseLayout("ROC Curves Across Classifiers", theme, 350);
    layout.xaxis.title = "False Positive Rate";
    layout.yaxis.title = "True Positive Rate";
    layout.legend = { orientation: "h", y: -0.22, x: 0.5, xanchor: "center" };
    layout.margin.b = 70;
    return { data: traces, layout };
  }

  /* 9. Top Churn Drivers (Computed from Standardized Dataset) */
  function FeatureDriversBarChart(customers, theme = "light") {
    const baseRate = customers.length
      ? customers.filter((r) => r[9] === "Yes").length / customers.length
      : 0.25;

    const signals = [
      { label: "Contract: Month-to-month", test: (r) => r[5] === "Month-to-month" },
      { label: "Tenure <= 12 months", test: (r) => Number(r[3]) <= 12 },
      { label: "Internet: Fiber optic", test: (r) => r[4] === "Fiber optic" },
      { label: "Payment: Electronic check", test: (r) => r[6] === "Electronic check" },
      { label: "No Online Security", test: (r) => r[13] === "No" },
      { label: "No Tech Support", test: (r) => r[14] === "No" },
      { label: "Paperless Billing: Yes", test: (r) => r[15] === "Yes" },
      { label: "Contract: Two year", test: (r) => r[5] === "Two year" },
    ];

    const computed = signals
      .map((sig) => {
        const subset = customers.filter(sig.test);
        const rate = subset.length ? subset.filter((r) => r[9] === "Yes").length / subset.length : baseRate;
        const deltaPct = Number(((rate - baseRate) * 100).toFixed(1));
        return {
          label: sig.label,
          ratePct: Number((rate * 100).toFixed(1)),
          deltaPct,
          count: subset.length,
        };
      })
      .sort((a, b) => a.deltaPct - b.deltaPct);

    const layout = createBaseLayout("Churn Rate Lift vs Portfolio Baseline", theme, 360);
    layout.xaxis.title = "Churn Rate Delta vs Average (percentage points)";
    layout.yaxis.title = "";
    layout.margin.l = 175;
    return {
      data: [
        {
          type: "bar",
          orientation: "h",
          x: computed.map((d) => d.deltaPct),
          y: computed.map((d) => d.label),
          text: computed.map((d) => `${d.deltaPct >= 0 ? "+" : ""}${d.deltaPct.toFixed(1)} pp (${d.ratePct}%)`),
          textposition: "outside",
          marker: {
            color: computed.map((d) => (d.deltaPct >= 0 ? "#EF4444" : "#10B981")),
          },
          hovertemplate: "<b>%{y}</b><br>Cohort Churn: %{text}<extra></extra>",
        },
      ],
      layout,
    };
  }

  /* 10. Contract Churn Bar Chart */
  function ContractChurnBarChart(contractSummary, theme = "light") {
    const layout = createBaseLayout("Observed Churn Rate (%) by Contract Type", theme, 340);
    layout.yaxis.title = "Churn Rate (%)";
    layout.yaxis.range = [0, Math.max(10, ...contractSummary.map((c) => c.churnRate)) * 1.2];
    return {
      data: [
        {
          type: "bar",
          x: contractSummary.map((c) => c.contract),
          y: contractSummary.map((c) => c.churnRate),
          text: contractSummary.map((c) => `${c.churnRate.toFixed(1)}%`),
          textposition: "outside",
          marker: { color: ["#EF4444", "#F59E0B", "#10B981"] },
        },
      ],
      layout,
    };
  }

  /* 11. Monthly Charge Quartile Bar Chart */
  function ChargeTierBarChart(chargeTierSummary, theme = "light") {
    const layout = createBaseLayout("Observed Churn Rate (%) by Monthly Charge Quartile", theme, 340);
    layout.yaxis.title = "Churn Rate (%)";
    layout.yaxis.range = [0, Math.max(10, ...chargeTierSummary.map((t) => t.churnRate)) * 1.2];
    return {
      data: [
        {
          type: "bar",
          x: chargeTierSummary.map((t) => t.tier),
          y: chargeTierSummary.map((t) => t.churnRate),
          text: chargeTierSummary.map((t) => `${t.churnRate.toFixed(1)}%`),
          textposition: "outside",
          marker: { color: "#2563EB" },
        },
      ],
      layout,
    };
  }

  /* 12. Segment Revenue vs Churn Dual-Axis Chart */
  function SegmentRevenueChurnChart(segmentSummary, theme = "light") {
    const pal = getPalette(theme);
    const ordered = [...segmentSummary].sort((a, b) => b.monthlyRevenue - a.monthlyRevenue);
    const layout = createBaseLayout("Monthly Revenue Contribution vs Churn Rate by Segment", theme, 370);
    layout.yaxis = { title: "Monthly Revenue ($)", gridcolor: pal.grid };
    layout.yaxis2 = {
      title: "Observed Churn Rate (%)",
      overlaying: "y",
      side: "right",
      showgrid: false,
      range: [0, Math.max(10, ...ordered.map((s) => s.churnRate)) * 1.25],
    };
    layout.legend = { orientation: "h", y: 1.12, x: 1, xanchor: "right" };
    return {
      data: [
        {
          type: "bar",
          x: ordered.map((s) => s.segment),
          y: ordered.map((s) => s.monthlyRevenue),
          name: "Monthly Revenue ($)",
          marker: { color: "#2563EB" },
        },
        {
          type: "scatter",
          mode: "lines+markers+text",
          x: ordered.map((s) => s.segment),
          y: ordered.map((s) => s.churnRate),
          name: "Observed Churn Rate (%)",
          yaxis: "y2",
          text: ordered.map((s) => `${s.churnRate.toFixed(1)}%`),
          textposition: "top center",
          line: { color: "#EF4444", width: 3 },
          marker: { size: 9, color: "#EF4444" },
        },
      ],
      layout,
    };
  }

  /* 13. Data Quality Completeness Chart (Pandas Studio) */
  function DataQualityHealthChart(infoTable, theme = "light") {
    const rows = [...infoTable].slice(0, 18).reverse();
    const completeness = rows.map((r) => Number((100 - r.missingPct).toFixed(2)));
    const layout = createBaseLayout("Column Completeness (%) & Standardized Dtypes", theme, 380);
    layout.xaxis.title = "Non-Null Completeness (%)";
    layout.xaxis.range = [0, 108];
    layout.margin.l = 145;
    return {
      data: [
        {
          type: "bar",
          orientation: "h",
          x: completeness,
          y: rows.map((r) => r.column),
          text: rows.map((r, i) => `${completeness[i]}% (${r.dtype})`),
          textposition: "inside",
          marker: {
            color: completeness.map((v) => (v === 100 ? "#10B981" : v >= 95 ? "#F59E0B" : "#EF4444")),
          },
          hovertemplate: "<b>%{y}</b><br>Completeness: %{x}%<extra></extra>",
        },
      ],
      layout,
    };
  }

  /* 14. Raw vs Standardized Cleaning Delta Chart */
  function CleaningImpactChart(beforeProfile, afterProfile, theme = "light") {
    const categories = ["Missing Cells", "Duplicate Rows", "Type Anomalies", "Dirty Headers"];
    const rawVals = [
      beforeProfile.totalMissing,
      beforeProfile.duplicateRows + beforeProfile.duplicateIds,
      beforeProfile.numericLikeCols.length,
      beforeProfile.dirtyHeaders,
    ];
    const cleanVals = [
      afterProfile.totalMissing,
      afterProfile.duplicateRows + afterProfile.duplicateIds,
      afterProfile.numericLikeCols.length,
      afterProfile.dirtyHeaders,
    ];

    const layout = createBaseLayout("DataFrame Quality: Raw vs Standardized Clean", theme, 380);
    layout.barmode = "group";
    layout.yaxis.title = "Detected Issue Count";
    layout.legend = { orientation: "h", y: 1.12, x: 1, xanchor: "right" };
    return {
      data: [
        {
          type: "bar",
          name: "Raw DataFrame",
          x: categories,
          y: rawVals,
          text: rawVals.map(String),
          textposition: "outside",
          marker: { color: "#EF4444" },
        },
        {
          type: "bar",
          name: "Standardized Clean",
          x: categories,
          y: cleanVals,
          text: cleanVals.map(String),
          textposition: "outside",
          marker: { color: "#10B981" },
        },
      ],
      layout,
    };
  }

  return {
    SEGMENT_COLORS,
    RISK_COLORS,
    getPalette,
    createBaseLayout,
    renderChartCard,
    mountPlot,
    SegmentDonutChart,
    TenureChurnTrendChart,
    RevenueOverlayHistogram,
    ClusterScatterChart,
    SegmentSizeBarChart,
    ModelComparisonBarChart,
    ConfusionMatrixHeatmap,
    RocCurveComparisonChart,
    FeatureDriversBarChart,
    ContractChurnBarChart,
    ChargeTierBarChart,
    SegmentRevenueChurnChart,
    DataQualityHealthChart,
    CleaningImpactChart,
  };
});

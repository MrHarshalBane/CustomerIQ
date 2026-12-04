(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.CustomerDataFrame = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const ID_CANDIDATES = ["customerid", "customer_id", "cust_id", "id", "client_id", "user_id"];
  const CHURN_CANDIDATES = ["churn", "is_churn", "churned", "exited", "attrition"];

  const CHURN_MAP = {
    yes: "Yes",
    y: "Yes",
    true: "Yes",
    "1": "Yes",
    "1.0": "Yes",
    churn: "Yes",
    churned: "Yes",
    no: "No",
    n: "No",
    false: "No",
    "0": "No",
    "0.0": "No",
    retained: "No",
    active: "No",
  };

  function isMissingValue(val) {
    if (val === null || val === undefined) return true;
    if (typeof val === "number") return Number.isNaN(val);
    const s = String(val).trim().toLowerCase();
    return s === "" || s === "nan" || s === "none" || s === "null" || s === "na" || s === "n/a";
  }

  function parseNumericStrict(val) {
    if (isMissingValue(val)) return NaN;
    if (typeof val === "number") return Number.isFinite(val) ? val : NaN;
    const s = String(val).trim();
    if (!/^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(s)) return NaN;
    const n = Number(s);
    return Number.isFinite(n) ? n : NaN;
  }

  function medianOf(nums) {
    const valid = nums.filter((v) => typeof v === "number" && Number.isFinite(v)).sort((a, b) => a - b);
    if (valid.length === 0) return 0;
    const mid = Math.floor(valid.length / 2);
    return valid.length % 2 === 0 ? (valid[mid - 1] + valid[mid]) / 2 : valid[mid];
  }

  function modeOf(values) {
    const counts = new Map();
    let bestVal = "Unknown";
    let bestCount = 0;
    for (const v of values) {
      if (isMissingValue(v)) continue;
      const key = String(v);
      const next = (counts.get(key) || 0) + 1;
      counts.set(key, next);
      if (next > bestCount) {
        bestCount = next;
        bestVal = v;
      }
    }
    return bestVal;
  }

  function quantileSorted(sorted, q) {
    if (sorted.length === 0) return null;
    if (sorted.length === 1) return sorted[0];
    const pos = (sorted.length - 1) * q;
    const base = Math.floor(pos);
    const rest = pos - base;
    if (sorted[base + 1] !== undefined) {
      return sorted[base] + rest * (sorted[base + 1] - sorted[base]);
    }
    return sorted[base];
  }

  class DataFrame {
    constructor(rows = [], columns = null) {
      if (Array.isArray(columns) && columns.length > 0) {
        this.columns = columns.map((c) => String(c));
      } else if (rows.length > 0) {
        this.columns = Object.keys(rows[0]);
      } else {
        this.columns = [];
      }
      this.rows = rows.map((r) => {
        const copy = {};
        for (const col of this.columns) {
          copy[col] = r[col] !== undefined ? r[col] : null;
        }
        return copy;
      });
    }

    get shape() {
      return [this.rows.length, this.columns.length];
    }

    clone() {
      return new DataFrame(this.rows, this.columns);
    }

    head(n = 10) {
      return new DataFrame(this.rows.slice(0, n), this.columns);
    }

    inferDtype(col) {
      let hasNonMissing = false;
      let allNumeric = true;
      let allInt = true;

      for (const row of this.rows) {
        const v = row[col];
        if (isMissingValue(v)) continue;
        hasNonMissing = true;
        if (typeof v !== "number" || !Number.isFinite(v)) {
          allNumeric = false;
          allInt = false;
          break;
        }
        if (!Number.isInteger(v)) {
          allInt = false;
        }
      }

      if (!hasNonMissing) return "object";
      if (allInt) return "int64";
      if (allNumeric) return "float64";
      return "object";
    }

    get dtypes() {
      const out = {};
      for (const col of this.columns) {
        out[col] = this.inferDtype(col);
      }
      return out;
    }

    info() {
      const n = this.rows.length;
      return this.columns.map((col) => {
        let missing = 0;
        const uniq = new Set();
        let sample = "";
        for (const row of this.rows) {
          const val = row[col];
          if (isMissingValue(val)) {
            missing++;
          } else {
            const s = String(val);
            uniq.add(s);
            if (!sample) sample = s;
          }
        }
        const dtype = this.inferDtype(col);
        return {
          column: col,
          dtype,
          nonNullCount: n - missing,
          missingCount: missing,
          missingPct: n > 0 ? Number(((missing / n) * 100).toFixed(2)) : 0,
          uniqueCount: uniq.size,
          sample,
        };
      });
    }

    describe() {
      const dtypes = this.dtypes;
      const numericCols = this.columns.filter((c) => dtypes[c] === "int64" || dtypes[c] === "float64");
      return numericCols.map((col) => {
        const vals = this.rows
          .map((r) => r[col])
          .filter((v) => typeof v === "number" && Number.isFinite(v))
          .sort((a, b) => a - b);
        const count = vals.length;
        if (count === 0) {
          return { column: col, count: 0, mean: null, std: null, min: null, p25: null, p50: null, p75: null, max: null };
        }
        const sum = vals.reduce((acc, x) => acc + x, 0);
        const mean = sum / count;
        const variance = count > 1 ? vals.reduce((acc, x) => acc + (x - mean) ** 2, 0) / (count - 1) : 0;
        return {
          column: col,
          count,
          mean: Number(mean.toFixed(2)),
          std: Number(Math.sqrt(variance).toFixed(2)),
          min: Number(vals[0].toFixed(2)),
          p25: Number(quantileSorted(vals, 0.25).toFixed(2)),
          p50: Number(quantileSorted(vals, 0.5).toFixed(2)),
          p75: Number(quantileSorted(vals, 0.75).toFixed(2)),
          max: Number(vals[count - 1].toFixed(2)),
        };
      });
    }

    duplicated(subset = null) {
      const cols = subset && subset.length ? subset : this.columns;
      const seen = new Set();
      return this.rows.map((row) => {
        const key = cols.map((c) => (isMissingValue(row[c]) ? "__NA__" : String(row[c]))).join("\u0001");
        if (seen.has(key)) return true;
        seen.add(key);
        return false;
      });
    }

    dropDuplicates(subset = null) {
      const flags = this.duplicated(subset);
      const kept = this.rows.filter((_, idx) => !flags[idx]);
      return new DataFrame(kept, this.columns);
    }

    toCSV() {
      const escapeCell = (v) => {
        if (v === null || v === undefined || (typeof v === "number" && Number.isNaN(v))) return "";
        const s = String(v);
        return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
      };
      const header = this.columns.map(escapeCell).join(",");
      const body = this.rows.map((r) => this.columns.map((c) => escapeCell(r[c])).join(","));
      return [header, ...body].join("\n");
    }
  }

  function parseCSVText(text) {
    if (!text || !text.trim()) {
      throw new Error("Uploaded CSV file is empty.");
    }
    const cleanText = text.replace(/^\uFEFF/, "");
    const records = [];
    let row = [];
    let field = "";
    let inQuotes = false;

    for (let i = 0; i < cleanText.length; i++) {
      const ch = cleanText[i];
      if (inQuotes) {
        if (ch === '"') {
          if (cleanText[i + 1] === '"') {
            field += '"';
            i++;
          } else {
            inQuotes = false;
          }
        } else {
          field += ch;
        }
      } else if (ch === '"') {
        inQuotes = true;
      } else if (ch === ",") {
        row.push(field);
        field = "";
      } else if (ch === "\r") {
        if (cleanText[i + 1] === "\n") i++;
        row.push(field);
        records.push(row);
        row = [];
        field = "";
      } else if (ch === "\n") {
        row.push(field);
        records.push(row);
        row = [];
        field = "";
      } else {
        field += ch;
      }
    }
    if (field.length > 0 || row.length > 0) {
      row.push(field);
      records.push(row);
    }

    const nonEmpty = records.filter((r) => r.some((cell) => String(cell).trim() !== ""));
    if (nonEmpty.length < 3) {
      throw new Error("CSV must include a header row and at least 2 data rows.");
    }

    const rawHeaders = nonEmpty[0];
    if (rawHeaders.length < 2) {
      throw new Error("CSV must contain at least 2 columns.");
    }

    // Preserve raw headers initially so standardization step visibly trims whitespace if present
    const headers = rawHeaders.map((h, idx) => (String(h) === "" ? `col_${idx + 1}` : String(h)));
    const rows = nonEmpty.slice(1).map((vals) => {
      const obj = {};
      for (let c = 0; c < headers.length; c++) {
        const rawVal = vals[c] !== undefined ? vals[c] : "";
        // Auto-parse clean integers/floats only if entire column looks purely numeric; keep raw strings if mixed!
        obj[headers[c]] = rawVal;
      }
      return obj;
    });

    // Infer purely numeric columns (mimicking pd.read_csv behavior where clean numeric cols become int64/float64,
    // while columns with whitespace like TotalCharges=" " stay object!)
    for (const col of headers) {
      let hasValue = false;
      let allCleanNumeric = true;
      for (const r of rows) {
        const v = r[col];
        if (v === "" || v === null || v === undefined) continue;
        hasValue = true;
        if (Number.isNaN(parseNumericStrict(v))) {
          allCleanNumeric = false;
          break;
        }
      }
      if (hasValue && allCleanNumeric) {
        for (const r of rows) {
          r[col] = r[col] === "" ? null : Number(String(r[col]).trim());
        }
      }
    }

    return new DataFrame(rows, headers);
  }

  function detectColumn(df, candidates) {
    const lowerMap = new Map();
    for (const col of df.columns) {
      lowerMap.set(String(col).trim().toLowerCase(), col);
    }
    for (const cand of candidates) {
      if (lowerMap.has(cand)) return lowerMap.get(cand);
    }
    return null;
  }

  function detectNumericLikeObjectColumns(df) {
    const idCol = detectColumn(df, ID_CANDIDATES);
    const dtypes = df.dtypes;
    const suspects = [];
    for (const col of df.columns) {
      if (col === idCol) continue;
      if (dtypes[col] !== "object") continue;
      let nonBlank = 0;
      let validNum = 0;
      for (const r of df.rows) {
        const v = r[col];
        if (isMissingValue(v)) continue;
        nonBlank++;
        if (!Number.isNaN(parseNumericStrict(v))) validNum++;
      }
      if (nonBlank > 0 && validNum / nonBlank >= 0.8) {
        suspects.push(col);
      }
    }
    return suspects;
  }

  function inspectDataFrame(df) {
    const infoRows = df.info();
    const totalMissing = infoRows.reduce((s, r) => s + r.missingCount, 0);
    const duplicateRows = df.duplicated().filter(Boolean).length;
    const idCol = detectColumn(df, ID_CANDIDATES);
    const duplicateIds = idCol ? df.duplicated([idCol]).filter(Boolean).length : 0;
    const churnCol = detectColumn(df, CHURN_CANDIDATES);
    const numericLikeCols = detectNumericLikeObjectColumns(df);
    const dirtyHeaders = df.columns.filter((c) => c !== c.trim()).length;

    return {
      rowCount: df.rows.length,
      colCount: df.columns.length,
      totalMissing,
      duplicateRows,
      duplicateIds,
      numericLikeCols,
      dirtyHeaders,
      idCol,
      churnCol,
      infoTable: infoRows,
      describeTable: df.describe(),
    };
  }

  function standardizeDataset(rawDf, options = {}) {
    const opts = {
      coerceNumeric: options.coerceNumeric !== false,
      missingStrategy: options.missingStrategy || "smart",
      removeDuplicates: options.removeDuplicates !== false,
      deduplicateById: options.deduplicateById !== false,
      standardizeChurn: options.standardizeChurn !== false,
      snakeCaseColumns: Boolean(options.snakeCaseColumns),
    };

    const steps = [];
    const beforeProfile = inspectDataFrame(rawDf);

    // 1. Trim column header whitespace
    const headerMap = {};
    const trimmedCols = rawDf.columns.map((c) => {
      let next = String(c).trim();
      if (opts.snakeCaseColumns) {
        next = next
          .replace(/([a-z0-9])([A-Z])/g, "$1_$2")
          .replace(/[\s\-]+/g, "_")
          .toLowerCase();
      }
      headerMap[c] = next;
      return next;
    });

    let rows = rawDf.rows.map((r) => {
      const out = {};
      for (const oldCol of rawDf.columns) {
        out[headerMap[oldCol]] = r[oldCol];
      }
      return out;
    });
    let df = new DataFrame(rows, trimmedCols);
    steps.push("df.columns = df.columns.str.strip()" + (opts.snakeCaseColumns ? " (normalized to snake_case)" : ""));

    // 2. Ensure customerID
    let idCol = detectColumn(df, ID_CANDIDATES);
    if (!idCol) {
      idCol = opts.snakeCaseColumns ? "customer_id" : "customerID";
      df.columns = [idCol, ...df.columns];
      df.rows = df.rows.map((r, i) => ({
        [idCol]: `CUST-${String(i + 1).padStart(5, "0")}`,
        ...r,
      }));
      steps.push(`Generated standardized '${idCol}' identifier column`);
    } else {
      for (const r of df.rows) {
        if (!isMissingValue(r[idCol])) r[idCol] = String(r[idCol]).trim();
      }
    }

    // 3. Normalize blank/whitespace strings to NaN/null
    let blanksNormalized = 0;
    for (const r of df.rows) {
      for (const col of df.columns) {
        if (typeof r[col] === "string" && isMissingValue(r[col])) {
          r[col] = null;
          blanksNormalized++;
        } else if (typeof r[col] === "string") {
          r[col] = r[col].trim();
        }
      }
    }
    steps.push(`Normalized ${blanksNormalized} blank/sentinel string cells to NaN`);

    // 4. Coerce numeric-like object columns via pd.to_numeric(..., errors='coerce')
    const coercedCols = [];
    if (opts.coerceNumeric) {
      const suspects = detectNumericLikeObjectColumns(df);
      for (const col of df.columns) {
        if (col.toLowerCase().replace(/_/g, "") === "totalcharges" && !suspects.includes(col)) {
          suspects.push(col);
        }
      }
      for (const col of suspects) {
        if (!df.columns.includes(col)) continue;
        coercedCols.push(col);
        for (const r of df.rows) {
          const parsed = parseNumericStrict(r[col]);
          r[col] = Number.isNaN(parsed) ? null : parsed;
        }
      }
      if (coercedCols.length > 0) {
        steps.push(`Coerced [${coercedCols.join(", ")}] to float64 via pd.to_numeric(..., errors='coerce')`);
      }
    }

    // 5. Deduplicate rows and customerID
    const beforeDup = df.rows.length;
    if (opts.removeDuplicates) {
      df = df.dropDuplicates();
    }
    if (opts.deduplicateById && idCol) {
      df = df.dropDuplicates([idCol]);
    }
    const duplicatesRemoved = beforeDup - df.rows.length;
    if (duplicatesRemoved > 0) {
      steps.push(`Removed ${duplicatesRemoved} duplicate record(s) via drop_duplicates()`);
    }

    // 6. Standardize Churn target labels
    let churnStandardized = false;
    const churnCol = detectColumn(df, CHURN_CANDIDATES);
    if (opts.standardizeChurn && churnCol) {
      const keptRows = [];
      for (const r of df.rows) {
        const key = isMissingValue(r[churnCol]) ? "" : String(r[churnCol]).trim().toLowerCase();
        if (CHURN_MAP[key]) {
          r[churnCol] = CHURN_MAP[key];
          keptRows.push(r);
        }
      }
      if (keptRows.length > 0) {
        df = new DataFrame(keptRows, df.columns);
        churnStandardized = true;
        steps.push(`Standardized '${churnCol}' target column to canonical ['Yes', 'No'] labels`);
      }
    }

    // 7. Missing value strategy
    const missingBeforeImpute = df.info().reduce((s, r) => s + r.missingCount, 0);
    if (opts.missingStrategy === "drop_rows") {
      const cleanRows = df.rows.filter((r) => df.columns.every((c) => !isMissingValue(r[c])));
      df = new DataFrame(cleanRows, df.columns);
      steps.push("Dropped rows containing missing values via df.dropna()");
    } else {
      if (opts.missingStrategy === "smart") {
        const tcCol = df.columns.find((c) => c.toLowerCase().replace(/_/g, "") === "totalcharges");
        const tenCol = df.columns.find((c) => c.toLowerCase() === "tenure");
        if (tcCol && tenCol) {
          let zeroFixes = 0;
          for (const r of df.rows) {
            if (isMissingValue(r[tcCol]) && Number(r[tenCol]) === 0) {
              r[tcCol] = 0.0;
              zeroFixes++;
            }
          }
          if (zeroFixes > 0) {
            steps.push(`Domain rule: set ${tcCol} = 0.0 for ${zeroFixes} new customer(s) with tenure == 0`);
          }
        }
      }

      const dtypes = df.dtypes;
      for (const col of df.columns) {
        const hasMissing = df.rows.some((r) => isMissingValue(r[col]));
        if (!hasMissing) continue;

        if (opts.missingStrategy === "zero_unknown") {
          const fill = dtypes[col] === "int64" || dtypes[col] === "float64" ? 0.0 : "Unknown";
          for (const r of df.rows) {
            if (isMissingValue(r[col])) r[col] = fill;
          }
        } else {
          if (dtypes[col] === "int64" || dtypes[col] === "float64") {
            const med = Number(medianOf(df.rows.map((r) => r[col])).toFixed(2));
            for (const r of df.rows) {
              if (isMissingValue(r[col])) r[col] = med;
            }
            steps.push(`Imputed remaining NaNs in '${col}' with median (${med})`);
          } else {
            const mode = modeOf(df.rows.map((r) => r[col]));
            for (const r of df.rows) {
              if (isMissingValue(r[col])) r[col] = mode;
            }
            steps.push(`Imputed remaining NaNs in '${col}' with mode ('${mode}')`);
          }
        }
      }
    }

    const afterProfile = inspectDataFrame(df);

    return {
      df,
      beforeProfile,
      afterProfile,
      log: {
        initialRows: rawDf.rows.length,
        finalRows: df.rows.length,
        coercedColumns: coercedCols,
        duplicatesRemoved,
        missingBefore: missingBeforeImpute,
        missingAfter: afterProfile.totalMissing,
        churnStandardized,
        idColumn: idCol,
        steps,
      },
    };
  }

  function buildStandardizedFromSiteData(siteData) {
    const colHeaderMap = {
      id: "customerID",
      gender: "gender",
      senior: "SeniorCitizen",
      tenure: "tenure",
      internet: "InternetService",
      contract: "Contract",
      payment: "PaymentMethod",
      monthly: "MonthlyCharges",
      total: "TotalCharges",
      churn: "Churn",
      segment: "Segment",
      prob: "ChurnProbability",
      risk: "RiskCategory",
      sec: "OnlineSecurity",
      tech: "TechSupport",
      paperless: "PaperlessBilling",
    };

    const rawCols = siteData.customerCols || [];
    const stdCols = rawCols.map((c) => colHeaderMap[c] || c);
    const rows = (siteData.customers || []).map((arr) => {
      const obj = {};
      for (let i = 0; i < stdCols.length; i++) {
        obj[stdCols[i]] = arr[i];
      }
      return obj;
    });
    return new DataFrame(rows, stdCols);
  }

  function buildRawTelcoAnomalyDemo(siteData, sampleSize = 320) {
    const clean = buildStandardizedFromSiteData(siteData);
    // Keep core input schema (exclude post-ML Segment/ChurnProbability/RiskCategory so it mirrors raw ingestion)
    const inputCols = [
      "customerID",
      "gender",
      "SeniorCitizen",
      "tenure",
      "InternetService",
      "Contract",
      "PaymentMethod",
      "MonthlyCharges",
      "TotalCharges",
      "Churn",
      "OnlineSecurity",
      "TechSupport",
      "PaperlessBilling",
    ].filter((c) => clean.columns.includes(c));

    // Rename TotalCharges with trailing space to demonstrate header standardization
    const dirtyCols = inputCols.map((c) => (c === "TotalCharges" ? " TotalCharges " : c));
    const slice = clean.rows.slice(0, Math.min(sampleSize, clean.rows.length));

    const dirtyRows = slice.map((r, idx) => {
      const out = {};
      for (const c of inputCols) {
        const targetKey = c === "TotalCharges" ? " TotalCharges " : c;
        let val = r[c];

        // Inject realistic raw dataset imperfections deterministically
        if (c === "TotalCharges") {
          if (idx % 37 === 0) {
            val = " "; // Classic IBM Telco whitespace anomaly
            out["tenure"] = 0;
          } else if (idx % 41 === 0) {
            val = "N/A";
          } else {
            val = String(val); // Object string representation
          }
        } else if (c === "Churn") {
          if (idx % 19 === 0) val = val === "Yes" ? "1" : "0";
          else if (idx % 23 === 0) val = val === "Yes" ? "yes" : "Retained";
          else if (idx % 31 === 0) val = val === "Yes" ? "Churned" : "no";
        } else if (c === "InternetService" && idx % 53 === 0) {
          val = "";
        } else if (c === "customerID" && idx % 67 === 0) {
          val = " " + val + " ";
        }

        if (out[targetKey] === undefined) {
          out[targetKey] = val;
        }
      }
      return out;
    });

    // Inject 4 duplicate rows
    if (dirtyRows.length >= 10) {
      dirtyRows.splice(15, 0, { ...dirtyRows[2] });
      dirtyRows.splice(60, 0, { ...dirtyRows[10] });
      dirtyRows.splice(120, 0, { ...dirtyRows[25] });
      dirtyRows.splice(200, 0, { ...dirtyRows[40] });
    }

    return new DataFrame(dirtyRows, dirtyCols);
  }

  function generatePandasCode(options = {}) {
    const missingStrategy = options.missingStrategy || "smart";
    const coerceNumeric = options.coerceNumeric !== false;
    const removeDuplicates = options.removeDuplicates !== false;
    const deduplicateById = options.deduplicateById !== false;
    const standardizeChurn = options.standardizeChurn !== false;
    const snakeCase = Boolean(options.snakeCaseColumns);

    const lines = [
      "import numpy as np",
      "import pandas as pd",
      "",
      "# 1. Load raw dataset into a standardized Pandas DataFrame",
      'df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")',
      "df.columns = [str(c).strip() for c in df.columns]",
    ];

    if (snakeCase) {
      lines.push(
        "df.columns = [c.lower().replace(' ', '_').replace('-', '_') for c in df.columns]"
      );
    }

    lines.push(
      "",
      "# 2. Normalize blank / sentinel strings to NaN",
      'for col in df.select_dtypes(include=["object", "string"]).columns:',
      '    df[col] = df[col].astype(str).str.strip().replace(r"^\\s*$", np.nan, regex=True)',
      ""
    );

    if (coerceNumeric) {
      lines.push(
        "# 3. Coerce numeric-like text columns (e.g. TotalCharges) to float64",
        'for col in ["tenure", "MonthlyCharges", "TotalCharges"]:',
        "    if col in df.columns:",
        '        df[col] = pd.to_numeric(df[col], errors="coerce")',
        ""
      );
    }

    if (removeDuplicates || deduplicateById) {
      lines.push("# 4. Deduplicate exact rows and customer identifiers");
      if (removeDuplicates) lines.push("df = df.drop_duplicates().reset_index(drop=True)");
      if (deduplicateById) lines.push('df = df.drop_duplicates(subset=["customerID"], keep="first").reset_index(drop=True)');
      lines.push("");
    }

    if (standardizeChurn) {
      lines.push(
        "# 5. Standardize Churn target labels to canonical Yes / No",
        'churn_map = {"yes": "Yes", "1": "Yes", "true": "Yes", "churned": "Yes",',
        '             "no": "No", "0": "No", "false": "No", "retained": "No"}',
        'if "Churn" in df.columns:',
        '    df["Churn"] = df["Churn"].astype(str).str.strip().str.lower().map(churn_map)',
        '    df = df.dropna(subset=["Churn"]).reset_index(drop=True)',
        ""
      );
    }

    lines.push("# 6. Handle missing values cleanly");
    if (missingStrategy === "drop_rows") {
      lines.push("df = df.dropna().reset_index(drop=True)");
    } else if (missingStrategy === "zero_unknown") {
      lines.push(
        "for col in df.columns:",
        "    fill_val = 0.0 if pd.api.types.is_numeric_dtype(df[col]) else 'Unknown'",
        "    df[col] = df[col].fillna(fill_val)"
      );
    } else {
      if (missingStrategy === "smart") {
        lines.push(
          "# Domain-aware rule: zero-tenure accounts have $0 TotalCharges",
          'if {"TotalCharges", "tenure"}.issubset(df.columns):',
          '    df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0.0',
          ""
        );
      }
      lines.push(
        "for col in df.columns:",
        "    if df[col].isna().any():",
        "        if pd.api.types.is_numeric_dtype(df[col]):",
        "            df[col] = df[col].fillna(df[col].median())",
        "        else:",
        '            df[col] = df[col].fillna(df[col].mode().iloc[0] if not df[col].mode().empty else "Unknown")'
      );
    }

    lines.push(
      "",
      "# 7. Export standardized clean dataset",
      'df.to_csv("customeriq_standardized_clean.csv", index=False)',
      'print(f"Standardized DataFrame ready: {df.shape[0]} rows x {df.shape[1]} cols")'
    );

    return lines.join("\n");
  }

  return {
    DataFrame,
    parseCSVText,
    inspectDataFrame,
    standardizeDataset,
    buildStandardizedFromSiteData,
    buildRawTelcoAnomalyDemo,
    generatePandasCode,
    detectNumericLikeObjectColumns,
    isMissingValue,
  };
});

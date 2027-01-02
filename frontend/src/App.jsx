import { useState } from "react";

const API_BASE = "http://127.0.0.1:8000";
const USD_TO_INR = 93.62;

const INDIA_REGIONS = [
  "south_india",
  "north_india",
  "west_india",
  "east_india",
  "northeast_india",
  "central_india",
];

const INITIAL_FORM = {
  age: 34,
  bmi: 29.4,
  dependents: 0,
  sex: "female",
  smoker: "no",
  scope: "worldwide",
  region: "global_average",
};

function formatMoney(amountUsd, currency) {
  if (typeof amountUsd !== "number" || Number.isNaN(amountUsd)) return "-";
  if (currency === "INR") {
    return `₹${(amountUsd * USD_TO_INR).toLocaleString("en-IN", {
      maximumFractionDigits: 2,
    })}`;
  }
  return `$${amountUsd.toLocaleString("en-US", {
    maximumFractionDigits: 2,
  })}`;
}

export default function App() {
  const [form, setForm] = useState(INITIAL_FORM);
  const [currency, setCurrency] = useState("INR");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  function handleScopeChange(e) {
    const scope = e.target.value;
    setForm((prev) => ({
      ...prev,
      scope,
      region: scope === "worldwide" ? "global_average" : "south_india",
    }));
  }

  function handleChange(e) {
    const { name, value } = e.target;
    setForm((prev) => ({ ...prev, [name]: value }));
  }

  async function handleSubmit(e) {
    e.preventDefault();
    setLoading(true);
    setError("");

    const payload = {
      age: Number(form.age),
      bmi: Number(form.bmi),
      children: Number(form.dependents),
      sex: form.sex,
      smoker: form.smoker,
      scope: form.scope,
      region: form.region,
    };

    try {
      const [predRes, optRes] = await Promise.all([
        fetch(`${API_BASE}/predict`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        }),
        fetch(`${API_BASE}/optimize`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        }),
      ]);

      if (!predRes.ok || !optRes.ok) {
        const failed = predRes.ok ? optRes : predRes;
        const bodyText = await failed.text();
        throw new Error(`API ${failed.status}: ${bodyText}`);
      }

      const [prediction, optimization] = await Promise.all([
        predRes.json(),
        optRes.json(),
      ]);
      setResult({ prediction, optimization });
    } catch (err) {
      setError(
        err?.message || "API request failed. Confirm FastAPI is running on :8000."
      );
    } finally {
      setLoading(false);
    }
  }

  const regions = form.scope === "worldwide" ? ["global_average"] : INDIA_REGIONS;

  return (
    <main style={{ maxWidth: 680, margin: "2rem auto", fontFamily: "sans-serif" }}>
      <h1>Healthcare Cost Simulator</h1>

      <form onSubmit={handleSubmit} style={{ display: "grid", gap: "0.75rem" }}>
        <label>
          Age
          <input
            type="number"
            name="age"
            value={form.age}
            onChange={handleChange}
            min={18}
            max={100}
            required
          />
        </label>

        <label>
          BMI
          <input
            type="number"
            step="0.1"
            name="bmi"
            value={form.bmi}
            onChange={handleChange}
            min={10}
            max={70}
            required
          />
        </label>

        <label>
          Dependents
          <input
            type="number"
            name="dependents"
            value={form.dependents}
            onChange={handleChange}
            min={0}
            max={10}
            required
          />
        </label>

        <label>
          Sex
          <select name="sex" value={form.sex} onChange={handleChange}>
            <option value="female">female</option>
            <option value="male">male</option>
          </select>
        </label>

        <label>
          Smoker
          <select name="smoker" value={form.smoker} onChange={handleChange}>
            <option value="no">no</option>
            <option value="yes">yes</option>
          </select>
        </label>

        <label>
          Coverage Scope
          <select name="scope" value={form.scope} onChange={handleScopeChange}>
            <option value="india">india</option>
            <option value="worldwide">worldwide</option>
          </select>
        </label>

        <label>
          Region
          <select name="region" value={form.region} onChange={handleChange}>
            {regions.map((r) => (
              <option key={r} value={r}>
                {r}
              </option>
            ))}
          </select>
        </label>

        {form.scope === "worldwide" && (
          <p className="note">
            Worldwide is a simulated blended estimate, not real multi-country claims data.
          </p>
        )}

        <button type="submit" disabled={loading}>
          {loading ? "Calculating..." : "Predict & Optimize"}
        </button>
      </form>

      {error && (
        <p style={{ color: "crimson", marginTop: "1rem", whiteSpace: "pre-wrap" }}>
          {error}
        </p>
      )}

      {result && (
        <section style={{ marginTop: "1.5rem", padding: "1rem", border: "1px solid #ccc" }}>
          <h2>Results ({result.prediction.model_used})</h2>
          <p>
            Predicted Charges:{" "}
            <strong>{formatMoney(result.prediction.predicted_charges, currency)}</strong>
          </p>
          <p>
            Baseline Charges:{" "}
            <strong>{formatMoney(result.optimization.baseline_charges, currency)}</strong>
          </p>
          <p>
            Optimized Charges:{" "}
            <strong>{formatMoney(result.optimization.optimized_charges, currency)}</strong>
          </p>
          <p>
            Estimated Annual Savings:{" "}
            <strong>
              {formatMoney(result.optimization.estimated_annual_savings, currency)}
            </strong>
          </p>
        </section>
      )}

      <div style={{ marginTop: "1rem" }}>
        <select value={currency} onChange={(e) => setCurrency(e.target.value)}>
          <option value="INR">INR (₹)</option>
          <option value="USD">USD ($)</option>
        </select>
      </div>
    </main>
  );
}
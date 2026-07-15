import type { PredictionResponse } from "../types";

const RISK_COLORS = { low: "var(--green)", medium: "var(--amber)", high: "var(--red)" };

export default function PredictionResult({ result }: { result: PredictionResponse }) {
  const pct = Math.round(result.fraud_probability * 1000) / 10;

  return (
    <div className="card result-card">
      <span className={`verdict ${result.is_fraud ? "fraud" : "legit"}`}>
        {result.is_fraud ? "⚠️ Likely fraud" : "✓ Looks legitimate"}
      </span>
      <div style={{ flex: 1 }}>
        <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "0.4rem" }}>
          <span className="muted">Fraud probability</span>
          <strong>{pct}%</strong>
        </div>
        <div className="prob-bar-track">
          <div
            className="prob-bar-fill"
            style={{
              width: `${Math.max(pct, 1.5)}%`,
              background: RISK_COLORS[result.risk_level],
            }}
          />
        </div>
        <div style={{ marginTop: "0.5rem" }} className="muted">
          Risk level:{" "}
          <strong className={`risk-${result.risk_level}`}>{result.risk_level}</strong>
          {" · "}model: {result.model_name}
        </div>
      </div>
    </div>
  );
}

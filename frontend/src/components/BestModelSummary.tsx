import type { MetricsResponse } from "../types";

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div style={{ flex: 1, minWidth: 120 }}>
      <div style={{ fontSize: "1.5rem", fontWeight: 600 }}>{value}</div>
      <div className="muted">{label}</div>
    </div>
  );
}

export default function BestModelSummary({ metrics }: { metrics: MetricsResponse }) {
  const b = metrics.best_model;
  return (
    <div className="card full-width">
      <h2>
        Deployed model: {b.name.replace(/_/g, " ")} <span className="muted">(SMOTE)</span>
      </h2>
      <div style={{ display: "flex", gap: "1.5rem", flexWrap: "wrap", marginTop: "0.5rem" }}>
        <Stat label="ROC-AUC" value={b.roc_auc.toFixed(3)} />
        <Stat label="Precision" value={b.precision.toFixed(3)} />
        <Stat label="Recall" value={b.recall.toFixed(3)} />
        <Stat label="F1 (tuned)" value={b.f1.toFixed(3)} />
        <Stat label="Threshold" value={b.tuned_threshold.toFixed(3)} />
      </div>
      <p className="muted" style={{ marginTop: "1rem" }}>
        Tuning the decision threshold from the default 0.5 to {b.tuned_threshold.toFixed(3)} raised
        F1 from {b["f1_at_0.5"].toFixed(3)} to {b.f1.toFixed(3)} — trading a little precision for
        meaningfully higher recall, which matters when the base fraud rate is only{" "}
        {(metrics.dataset.fraud_rate * 100).toFixed(2)}%.
      </p>
    </div>
  );
}

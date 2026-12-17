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
  // Same model evaluated at the default 0.5 cutoff, for a before/after comparison.
  // Confusion matrices are [[tn, fp], [fn, tp]].
  const atDefault = metrics.results.find((r) => r.strategy === b.strategy && r.model === b.name);
  const [[, fpTuned], [fnTuned, tpTuned]] = b.confusion_matrix;
  const totalFraud = tpTuned + fnTuned;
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
        Tuning the decision threshold on a held-out validation set moved it from the default 0.5 to{" "}
        {b.tuned_threshold.toFixed(3)} and raised F1 from {b["f1_at_0.5"].toFixed(3)} to{" "}
        {b.f1.toFixed(3)}.
        {atDefault && (
          <>
            {" "}
            On the test set, false alarms went from {atDefault.confusion_matrix[0][1]} to {fpTuned},
            and frauds caught went from {atDefault.confusion_matrix[1][1]} to {tpTuned} of{" "}
            {totalFraud}.
          </>
        )}{" "}
        With a base fraud rate of only {(metrics.dataset.fraud_rate * 100).toFixed(2)}%, the cutoff
        decides how many real frauds are caught versus how many good customers get flagged.
      </p>
    </div>
  );
}

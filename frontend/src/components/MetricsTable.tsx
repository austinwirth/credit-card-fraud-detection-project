import type { MetricsResponse } from "../types";

const STRATEGY_LABELS: Record<string, string> = {
  none: "No resampling",
  undersampling: "Under-sampling",
  smote: "SMOTE",
};

export default function MetricsTable({ metrics }: { metrics: MetricsResponse }) {
  const best = metrics.best_model;

  return (
    <div className="card full-width">
      <h2>Model comparison (evaluated on untouched test set)</h2>
      <div style={{ overflowX: "auto" }}>
        <table className="metrics">
          <thead>
            <tr>
              <th>Strategy</th>
              <th>Model</th>
              <th>Precision</th>
              <th>Recall</th>
              <th>F1</th>
              <th>ROC-AUC</th>
            </tr>
          </thead>
          <tbody>
            {metrics.results.map((r) => {
              const isBest = r.model === best.name && r.strategy === best.strategy;
              return (
                <tr key={`${r.strategy}-${r.model}`} className={isBest ? "best-row" : ""}>
                  <td>{STRATEGY_LABELS[r.strategy] ?? r.strategy}</td>
                  <td>
                    {r.model.replace(/_/g, " ")}
                    {isBest && " ⭐"}
                  </td>
                  <td>{r.precision.toFixed(3)}</td>
                  <td>{r.recall.toFixed(3)}</td>
                  <td>{r.f1.toFixed(3)}</td>
                  <td>{r.roc_auc.toFixed(3)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="muted" style={{ marginTop: "0.75rem" }}>
        ⭐ = deployed model. Accuracy is omitted deliberately — at a{" "}
        {(metrics.dataset.fraud_rate * 100).toFixed(2)}% fraud rate, always predicting
        "legitimate" already scores {(100 - metrics.dataset.fraud_rate * 100).toFixed(2)}% accuracy.
      </p>
    </div>
  );
}

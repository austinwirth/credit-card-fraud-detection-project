import { useEffect, useState } from "react";
import { getMetrics } from "../api/client";
import BestModelSummary from "../components/BestModelSummary";
import ClassBalanceChart from "../components/ClassBalanceChart";
import ConfusionMatrix from "../components/ConfusionMatrix";
import MetricsTable from "../components/MetricsTable";
import type { MetricsResponse } from "../types";

export default function DashboardPage() {
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getMetrics()
      .then(setMetrics)
      .catch((e) => setError(e instanceof Error ? e.message : "Failed to load metrics"));
  }, []);

  if (error) return <p className="error">{error}</p>;
  if (!metrics) return <p className="muted">Loading model metrics…</p>;

  return (
    <div className="dashboard-grid">
      <BestModelSummary metrics={metrics} />
      <MetricsTable metrics={metrics} />
      <ClassBalanceChart metrics={metrics} />
      <ConfusionMatrix
        matrix={metrics.best_model.confusion_matrix}
        modelName={metrics.best_model.name}
      />
    </div>
  );
}

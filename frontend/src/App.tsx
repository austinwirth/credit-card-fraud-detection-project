import { useState } from "react";
import PredictPage from "./pages/PredictPage";
import DashboardPage from "./pages/DashboardPage";

type Tab = "predict" | "dashboard";

export default function App() {
  const [tab, setTab] = useState<Tab>("predict");

  return (
    <>
      <header className="app-header">
        <h1>💳 Credit Card Fraud Detection</h1>
        <nav className="tabs">
          <button
            className={`tab ${tab === "predict" ? "active" : ""}`}
            onClick={() => setTab("predict")}
          >
            Predict
          </button>
          <button
            className={`tab ${tab === "dashboard" ? "active" : ""}`}
            onClick={() => setTab("dashboard")}
          >
            Model Dashboard
          </button>
        </nav>
      </header>
      <main className="page">
        {tab === "predict" ? <PredictPage /> : <DashboardPage />}
      </main>
    </>
  );
}

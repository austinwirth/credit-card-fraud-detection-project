export const MERCHANT_CATEGORIES = [
  "grocery", "gas", "restaurant", "online_retail", "electronics",
  "travel", "entertainment", "utilities", "atm_withdrawal", "other",
] as const;

export const CHANNELS = ["in_store", "online", "atm"] as const;

export type MerchantCategory = (typeof MERCHANT_CATEGORIES)[number];
export type Channel = (typeof CHANNELS)[number];

export interface TransactionInput {
  amount: number;
  merchant_category: MerchantCategory;
  channel: Channel;
  card_present: boolean;
  is_new_merchant: boolean;
  distance_from_home_km: number;
  hour_of_day: number;
  day_of_week: number;
  time_since_last_transaction_sec: number;
  transaction_velocity_1h: number;
  transaction_velocity_24h: number;
}

export interface PredictionResponse {
  is_fraud: boolean;
  fraud_probability: number;
  risk_level: "low" | "medium" | "high";
  model_name: string;
}

export interface ModelResult {
  model: string;
  strategy: string;
  threshold: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number;
  confusion_matrix: number[][]; // [[tn, fp], [fn, tp]]
}

export interface BestModel {
  name: string;
  strategy: string;
  roc_auc: number;
  "f1_at_0.5": number;
  tuned_threshold: number;
  precision: number;
  recall: number;
  f1: number;
  confusion_matrix: number[][];
}

export interface MetricsResponse {
  generated_at: string;
  dataset: {
    n_rows: number;
    n_fraud: number;
    fraud_rate: number;
    train_size: number;
    test_size: number;
  };
  class_balance: {
    raw: { legit: number; fraud: number };
    train_before_resampling: { legit: number; fraud: number };
    train_after_smote: { legit: number; fraud: number };
  };
  best_model: BestModel;
  results: ModelResult[];
}

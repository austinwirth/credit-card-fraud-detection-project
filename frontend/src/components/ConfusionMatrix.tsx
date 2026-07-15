interface Props {
  matrix: number[][]; // [[tn, fp], [fn, tp]]
  modelName: string;
}

export default function ConfusionMatrix({ matrix, modelName }: Props) {
  const [[tn, fp], [fn, tp]] = matrix;

  const cell = (count: number, label: string, good: boolean) => (
    <div
      className="cm-cell"
      style={{
        background: good
          ? `rgba(52, 201, 142, 0.22)`
          : `rgba(239, 95, 107, ${Math.min(0.15 + count * 0.02, 0.5)})`,
      }}
    >
      <div className="cm-count">{count.toLocaleString()}</div>
      <div className="cm-label">{label}</div>
    </div>
  );

  return (
    <div className="card">
      <h2>Confusion matrix — {modelName.replace(/_/g, " ")}</h2>
      <div className="cm-grid">
        <div className="cm-axis" />
        <div className="cm-axis">Predicted legit</div>
        <div className="cm-axis">Predicted fraud</div>
        <div className="cm-axis">Actual legit</div>
        {cell(tn, "True negatives", true)}
        {cell(fp, "False positives", false)}
        <div className="cm-axis">Actual fraud</div>
        {cell(fn, "False negatives (missed fraud)", false)}
        {cell(tp, "True positives (caught)", true)}
      </div>
    </div>
  );
}

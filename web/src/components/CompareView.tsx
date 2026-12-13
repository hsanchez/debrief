import { useEffect, useState } from "react";
import { api } from "../api";
import type { ComparePayload } from "../types";
import { TaskId } from "./TaskId";
import { TurnBlock } from "./TurnBlock";
import { TurnSparkline } from "./TurnSparkline";

export function CompareView({
  dataset,
  leftId,
  rightId,
  onBack,
}: {
  dataset: string;
  leftId: string;
  rightId: string;
  onBack: () => void;
}) {
  const [data, setData] = useState<ComparePayload | null>(null);
  const [runningDiv, setRunningDiv] = useState(false);
  const [semanticError, setSemanticError] = useState<string | null>(null);

  const load = async () => {
    const res = await api.compareTraces(dataset, leftId, rightId);
    setData(res);
  };

  useEffect(() => {
    void load();
  }, [dataset, leftId, rightId]);

  const handleRunSemantic = async () => {
    setRunningDiv(true);
    setSemanticError(null);
    try {
      await api.runSemanticDivergence(dataset, leftId, rightId);
      await load();
    } catch (error) {
      setSemanticError(error instanceof Error ? error.message : String(error));
    } finally {
      setRunningDiv(false);
    }
  };

  if (!data) return <p className="muted">Loading comparison…</p>;

  const divTurn = data.structural_div_turn;
  const semanticTurn = data.semantic_divergence && Number.isInteger(data.semantic_div_turn)
    && data.semantic_div_turn > 0 ? data.semantic_div_turn : null;

  return (
    <div>
      <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap", marginBottom: 14 }}>
        <button className="btn btn-sm btn-ghost" onClick={onBack}>
          &larr; Back
        </button>
        <h2 className="serif" style={{ margin: 0, fontSize: 20 }}>
          Compare {data.left.trace_id} vs. {data.right.trace_id}
        </h2>
        <div style={{ flex: 1 }} />
        <button className="btn btn-sm btn-primary" disabled={runningDiv} onClick={handleRunSemantic}>
          {runningDiv ? "Analyzing divergence…" : "Run semantic comparison"}
        </button>
      </div>

      {semanticError && (
        <div className="callout" role="alert" style={{ marginBottom: 16 }}>{semanticError}</div>
      )}
      <div className="callout info" style={{ marginBottom: 16 }}>
        <div className="mono" style={{ fontSize: 11, fontWeight: 600, color: "var(--teal)", marginBottom: 4 }}>
          {semanticTurn !== null
            ? `SEMANTIC DIVERGENCE · TURN ${semanticTurn}`
            : `STRUCTURAL DIVERGENCE · TURN ${divTurn}`}
        </div>
        {data.semantic_divergence ||
          `Structural alignment shows Turns 1–${Math.max(1, divTurn - 1)} match and the two traces diverge at Turn ${divTurn}. Run a semantic comparison for a one-sentence explanation.`}
      </div>

      <div className="compare-grid">
        {[data.left, data.right].map((tr, idx) => (
          <div key={tr.trace_id}>
            <div className="filter-box" style={{ marginBottom: 12 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span className="mono" style={{ fontWeight: 600, color: "var(--ink-em)" }}>
                  {idx === 0 ? "LEFT" : "RIGHT"} · {tr.trace_id} · {tr.model}
                </span>
                <span className={`chip chip-static ${tr.outcome === "pass" ? "chip-pass" : "active"}`}>
                  {(tr.outcome || "unknown").toUpperCase()}
                </span>
              </div>
              <div className="mono muted" style={{ fontSize: 11.5, marginTop: 4, minWidth: 0 }}>
                <TaskId taskId={tr.task_id} variant="text" />
                {" · "}
                {(tr.duration_ms / 1000).toFixed(1)} s · {tr.turn_count} turns ·{" "}
                <strong style={{ color: "var(--teal)" }}>diverges at T{divTurn}</strong>
              </div>
              <TurnSparkline segments={tr.span_timeline} divergenceTurn={divTurn} />
            </div>

            {tr.turns.map((turn) => {
              const role =
                turn.turn < divTurn
                  ? "shared"
                  : turn.turn === divTurn
                    ? "divergence-start"
                    : "diverged";
              return <TurnBlock key={turn.turn} turn={turn} compareRole={role} />;
            })}
          </div>
        ))}
      </div>
    </div>
  );
}

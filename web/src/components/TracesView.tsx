import type { TraceListResponse } from "../types";
import { TaskId } from "./TaskId";
import { TurnSparkline } from "./TurnSparkline";

const REVIEW_LABELS: Record<string, string> = {
  accepted: "accepted",
  ai_draft: "AI draft",
  stale: "stale",
  uncoded: "uncoded",
  no_issue: "no issue",
  review_unavailable: "handoff review inconclusive",
};

export function TracesView({
  dataset,
  data,
  loadFailed,
  onRetry,
  outcome,
  setOutcome,
  axialCode,
  setAxialCode,
  reviewStatus,
  setReviewStatus,
  model,
  setModel,
  search,
  setSearch,
  selectedRows,
  onToggleRow,
  onClearSelection,
  onBulkAccept,
  onBulkDismiss,
  onOpenTrace,
  onStartCompare,
}: {
  dataset: string;
  data: TraceListResponse | null;
  loadFailed: boolean;
  onRetry: () => void;
  outcome: string;
  setOutcome: (v: string) => void;
  axialCode: string;
  setAxialCode: (v: string) => void;
  reviewStatus: string;
  setReviewStatus: (v: string) => void;
  model: string;
  setModel: (v: string) => void;
  search: string;
  setSearch: (v: string) => void;
  selectedRows: string[];
  onToggleRow: (id: string, checked: boolean) => void;
  onClearSelection: () => void;
  onBulkAccept: (traceIds: string[]) => void;
  onBulkDismiss: (traceIds: string[]) => void;
  onOpenTrace: (id: string, focusTurn?: number) => void;
  onStartCompare: (left: string, right: string) => void;
}) {
  const loadError = loadFailed ? (
    <div className="callout" role="alert" style={{ marginBottom: 12 }}>
      Could not load traces.{" "}
      <button className="btn btn-sm" onClick={onRetry}>Retry</button>
    </div>
  ) : null;

  if (!data) return loadError ?? <p className="muted">Loading traces…</p>;

  const qs = new URLSearchParams();
  if (outcome !== "all") qs.set("outcome", outcome);
  if (axialCode !== "all") qs.set("axial_code", axialCode);
  if (reviewStatus !== "all") qs.set("review_status", reviewStatus);
  if (model !== "all") qs.set("model", model);
  if (search.trim()) qs.set("q", search.trim());
  const suffixQs = qs.toString() ? `?${qs.toString()}` : "";

  const rCounts = Object.fromEntries((data.filters.review_status || []).map((x) => [x.value, x.count]));

  return (
    <div>
      {loadError}
      {/* Clear review progress strip */}
      <div
        className="mono muted"
        style={{
          display: "flex",
          gap: 14,
          flexWrap: "wrap",
          fontSize: 12,
          marginBottom: 12,
          padding: "7px 12px",
          background: "var(--subtle)",
          border: "1px solid var(--border)",
          borderRadius: 5,
        }}
      >
        <strong style={{ color: "var(--ink-em)" }}>{data.total_dataset_traces} traces</strong>
        <span style={{ color: "var(--pass)" }}>{rCounts.accepted ?? 0} accepted</span>
        <span style={{ color: "var(--plum)" }}>{rCounts.ai_draft ?? 0} AI draft</span>
        <span style={{ color: "var(--warn)" }}>{rCounts.stale ?? 0} stale (older pass)</span>
        <span>{rCounts.uncoded ?? 0} uncoded</span>
        <span className="soft">{rCounts.no_issue ?? 0} no issue</span>
        {!!rCounts.review_unavailable && (
          <span style={{ color: "var(--warn)" }}>{rCounts.review_unavailable} handoff reviews inconclusive</span>
        )}
      </div>

      <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap", marginBottom: 14 }}>
        <input
          type="text"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder="Search traces…"
          style={{ width: 240 }}
        />
        <span className="muted mono" style={{ fontSize: 12 }}>
          showing {data.total_count}
        </span>
        {selectedRows.length > 0 && (
          <>
            <button
              className="btn btn-sm btn-primary"
              onClick={() => onBulkAccept(selectedRows)}
            >
              Accept ({selectedRows.length})
            </button>
            <button
              className="btn btn-sm"
              style={{ color: "var(--crimson)" }}
              onClick={() => onBulkDismiss(selectedRows)}
            >
              Reject ({selectedRows.length})
            </button>
            {selectedRows.length === 2 && (
              <button
                className="btn btn-sm"
                onClick={() => onStartCompare(selectedRows[0], selectedRows[1])}
              >
                Compare (2)
              </button>
            )}
            <button className="btn btn-sm btn-ghost" onClick={onClearSelection}>
              Clear
            </button>
          </>
        )}
        <div style={{ flex: 1 }} />
        <a className="btn btn-sm btn-ghost mono" href={`/d/${dataset}/traces.json${suffixQs}`} target="_blank" rel="noreferrer">
          .json
        </a>
        <a className="btn btn-sm btn-ghost mono" href={`/d/${dataset}/traces.csv${suffixQs}`} target="_blank" rel="noreferrer">
          .csv
        </a>
        <a className="btn btn-sm btn-ghost mono" href={`/d/${dataset}/traces.parquet${suffixQs}`} target="_blank" rel="noreferrer">
          .parquet
        </a>
      </div>

      {/* Filters: Outcome · Axial Codes · Coding Status · Model */}
      <div className="filter-grid">
        <div className="filter-box">
          <div className="filter-label">Outcome</div>
          <div className="chip-row">
            <button className={`chip ${outcome === "all" ? "active" : ""}`} onClick={() => setOutcome("all")}>
              all ({data.total_dataset_traces})
            </button>
            {data.filters.outcome.map((item) => (
              <button
                key={item.value}
                className={`chip ${outcome === item.value ? "active" : ""}`}
                onClick={() => setOutcome(outcome === item.value ? "all" : item.value)}
              >
                {item.value} ({item.count})
              </button>
            ))}
          </div>
        </div>

        <div className="filter-box">
          <div className="filter-label">Axial Codes</div>
          <div className="chip-row">
            <button className={`chip ${axialCode === "all" ? "active" : ""}`} onClick={() => setAxialCode("all")}>
              all
            </button>
            {data.filters.axial_codes.map((ac) => (
              <button
                key={ac.slug}
                className={`chip ${axialCode === ac.slug ? "active" : ""}`}
                onClick={() => setAxialCode(axialCode === ac.slug ? "all" : ac.slug)}
              >
                {ac.name} ({ac.count})
              </button>
            ))}
            <button
              className={`chip ${axialCode === "none" ? "active" : ""}`}
              onClick={() => setAxialCode(axialCode === "none" ? "all" : "none")}
            >
              untagged ({data.filters.axial_none_count})
            </button>
          </div>
        </div>

        <div className="filter-box">
          <div className="filter-label">Coding Status</div>
          <div className="chip-row">
            <button
              className={`chip ${reviewStatus === "all" ? "active" : ""}`}
              onClick={() => setReviewStatus("all")}
            >
              all
            </button>
            {(data.filters.review_status || []).map((st) => (
              <button
                key={st.value}
                className={`chip ${reviewStatus === st.value ? "active" : ""}`}
                onClick={() => setReviewStatus(reviewStatus === st.value ? "all" : st.value)}
              >
                {REVIEW_LABELS[st.value] || st.value} ({st.count})
              </button>
            ))}
          </div>
        </div>

        <div className="filter-box">
          <div className="filter-label">Model</div>
          <div className="chip-row">
            <button className={`chip ${model === "all" ? "active" : ""}`} onClick={() => setModel("all")}>
              all
            </button>
            {data.filters.model.map((m) => (
              <button
                key={m.value}
                className={`chip ${model === m.value ? "active" : ""}`}
                onClick={() => setModel(model === m.value ? "all" : m.value)}
              >
                {m.value} ({m.count})
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="table-wrap">
        <table className="data">
          <colgroup>
            <col style={{ width: 34 }} />
            <col />
            <col style={{ width: 175 }} />
            <col style={{ width: 92 }} />
            <col style={{ width: 190 }} />
            <col style={{ width: 92 }} />
          </colgroup>
          <thead>
            <tr>
              <th></th>
              <th>Trace &amp; Turns (red = non-zero exit · purple = code anchor)</th>
              <th>Open Code &amp; Status</th>
              <th>Reviews</th>
              <th>Axial Codes</th>
              <th style={{ textAlign: "right" }}></th>
            </tr>
          </thead>
        <tbody>
          {data.rows.length === 0 && (
            <tr>
              <td colSpan={6} className="muted" style={{ textAlign: "center", padding: 24 }}>
                No traces match the active filters.
              </td>
            </tr>
          )}
          {data.rows.map((row) => {
            const checked = selectedRows.includes(row.trace_id);
            const dotColor =
              row.outcome === "fail" ? "#c41230" : row.outcome === "pass" ? "#137a45" : "#8a8787";
            return (
              <tr key={row.trace_id} className={checked ? "is-selected" : undefined}>
                <td>
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={(e) => onToggleRow(row.trace_id, e.target.checked)}
                  />
                </td>
                <td>
                  <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                    <span className="status-dot" style={{ background: dotColor }} />
                    <button
                      className="btn-ghost mono"
                      style={{ padding: 0, fontWeight: 600, color: "var(--ink-em)", border: 0, cursor: "pointer" }}
                      onClick={() => onOpenTrace(row.trace_id)}
                    >
                      {row.trace_id}
                    </button>
                    {row.task_id && (
                      <span style={{ flex: "1 1 100%", minWidth: 0 }}>
                        <TaskId taskId={row.task_id} variant="text" />
                      </span>
                    )}
                    <span className="mono soft">· {row.model}</span>
                    {row.note_count > 0 && (
                      <span className="mono soft" style={{ fontSize: 11.5 }}>
                        · {row.note_count} note{row.note_count > 1 ? "s" : ""}
                      </span>
                    )}
                  </div>
                  {row.summary && (
                    <div
                      className="muted"
                      style={{
                        marginTop: 3,
                        fontSize: 12.5,
                        whiteSpace: "nowrap",
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                      }}
                      title={row.summary}
                    >
                      {row.summary}
                    </div>
                  )}
                  <TurnSparkline
                    segments={row.span_timeline}
                    onSelectTurn={(t) => onOpenTrace(row.trace_id, t)}
                  />
                </td>
                <td>
                  {row.review_status === "uncoded" ? (
                    <span className="chip chip-warn chip-static">uncoded</span>
                  ) : row.review_status === "review_unavailable" ? (
                    <span className="chip chip-warn chip-static" title={row.open_code_explanation}>
                      handoff review inconclusive
                    </span>
                  ) : row.review_status === "no_issue" ? (
                    <span className="muted mono" style={{ fontSize: 12 }}>
                      no issue
                    </span>
                  ) : row.review_status === "accepted" ? (
                    <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                      <span className="mono" style={{ fontSize: 12, fontWeight: 500, color: "var(--pass)" }}>
                        ✓ {row.open_code || "human noted"}
                      </span>
                      <span className="soft mono" style={{ fontSize: 10.5 }}>
                        accepted
                      </span>
                    </div>
                  ) : row.review_status === "stale" ? (
                    <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                      <span className="mono" style={{ fontSize: 12, fontWeight: 500 }}>
                        {row.open_code}
                      </span>
                      <span className="chip chip-warn chip-static" style={{ width: "fit-content", fontSize: 10.5 }}>
                        AI draft · stale
                      </span>
                    </div>
                  ) : (
                    <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                      <span className="mono" style={{ fontSize: 12, fontWeight: 500 }}>
                        {row.open_code}
                      </span>
                      <span className="chip chip-plum chip-static" style={{ width: "fit-content", fontSize: 10.5 }}>
                        AI draft
                      </span>
                    </div>
                  )}
                </td>
                <td className="mono muted" style={{ fontSize: 11.5, whiteSpace: "nowrap" }}>
                  <div>{row.human_views} human</div>
                  <div>{row.ai_review_count} AI pass{row.ai_review_count === 1 ? "" : "es"}</div>
                </td>
                <td>
                  <div className="chip-row">
                    {row.axial_codes.length > 0 ? (
                      row.axial_codes.map((ac) => (
                        <button
                          key={ac.slug}
                          className="chip"
                          onClick={() => setAxialCode(ac.slug)}
                        >
                          {ac.name}
                        </button>
                      ))
                    ) : (
                      <span className="soft">—</span>
                    )}
                  </div>
                </td>
                <td style={{ textAlign: "right", whiteSpace: "nowrap" }}>
                  <button
                    className="btn btn-sm btn-ghost"
                    style={{ whiteSpace: "nowrap" }}
                    onClick={() => onOpenTrace(row.trace_id)}
                  >
                    Open &rarr;
                  </button>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      </div>
    </div>
  );
}

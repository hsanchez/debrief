import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { AnnotationItem, TraceDetail } from "../types";
import { TaskId } from "./TaskId";
import { TurnBlock } from "./TurnBlock";
import { TurnSparkline } from "./TurnSparkline";

const LOAD_TIMEOUT_MS = 20_000;

export function TraceReaderView({
  dataset,
  traceId,
  initialFocusTurn,
  codeCursor,
  onCodeStep,
  onBack,
  onOpenTrace,
  onStartCompare,
  reloadKey = 0,
}: {
  dataset: string;
  traceId: string;
  initialFocusTurn?: number | null;
  codeCursor?: { label: string; index: number; total: number } | null;
  onCodeStep?: (delta: number) => void;
  reloadKey?: number;
  onBack: () => void;
  onOpenTrace: (id: string, focusTurn?: number) => void;
  onStartCompare: (left: string, right: string) => void;
}) {
  const [detail, setDetail] = useState<TraceDetail | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [allNotes, setAllNotes] = useState<AnnotationItem[]>([]);
  const [composingTurn, setComposingTurn] = useState<number | null>(null);
  const [noteText, setNoteText] = useState("");
  const [focusTurn, setFocusTurn] = useState<number | null>(initialFocusTurn ?? null);
  const [showAllNotes, setShowAllNotes] = useState(false);
  const [promptSql, setPromptSql] = useState<string>("");
  const [saving, setSaving] = useState(false);

  const load = async () => {
    setLoadError(null);
    // A request the browser cannot send stays pending with no error, so fail it and offer Retry.
    const signal = AbortSignal.timeout(LOAD_TIMEOUT_MS);
    try {
      const [d, anns] = await Promise.all([
        api.getTrace(dataset, traceId, signal),
        api.listAnnotations(dataset, signal),
      ]);
      setDetail(d);
      setAllNotes(anns.annotations);
    } catch (err) {
      if (err instanceof DOMException && err.name === "TimeoutError") {
        setLoadError(`no response after ${LOAD_TIMEOUT_MS / 1000} s`);
      } else {
        setLoadError(err instanceof Error ? err.message : String(err));
      }
    }
  };

  useEffect(() => {
    setFocusTurn(initialFocusTurn ?? null);
    setComposingTurn(null);
    setNoteText("");
    window.scrollTo({ top: 0 });
    void api.recordTraceView(dataset, traceId).catch(() => {
      // non-fatal
    });
    void load();
  }, [dataset, traceId, initialFocusTurn]);

  const skipReload = useRef(true);
  useEffect(() => {
    if (skipReload.current) {
      skipReload.current = false;
      return;
    }
    void load();
  }, [reloadKey]);

  useEffect(() => {
    // Wait until the requested trace is on screen. Scrolling earlier finds the
    // same turn number on the trace that is still showing and jumps to its note.
    if (focusTurn == null || !detail || detail.trace_id !== traceId) return;
    document.getElementById(`turn-${focusTurn}`)?.scrollIntoView({ behavior: "smooth", block: "center" });
  }, [detail, focusTurn, traceId]);

  useEffect(() => {
    if (!showAllNotes) return;
    let cancelled = false;
    void api
      .promptPreview(dataset)
      .then((pv) => {
        if (!cancelled) setPromptSql(pv.compiled_sql);
      })
      .catch(() => {
        // non-fatal
      });
    return () => {
      cancelled = true;
    };
  }, [dataset, showAllNotes, allNotes.length]);

  const handleSaveNote = async (turnNumber: number) => {
    if (!noteText.trim()) return;
    setSaving(true);
    try {
      await api.addAnnotation(dataset, traceId, noteText.trim(), turnNumber);
      setNoteText("");
      setComposingTurn(null);
      await load();
    } finally {
      setSaving(false);
    }
  };

  const handleDeleteNote = async (annId: string) => {
    await api.deleteAnnotation(dataset, annId);
    await load();
  };

  const handleReviewCode = async (status: "accepted" | "dismissed") => {
    await api.reviewOpenCodes(dataset, { trace_ids: [traceId], status });
    await load();
  };

  if (loadError) {
    return (
      <div className="callout">
        Failed to load trace {traceId}: {loadError}{" "}
        <button className="btn btn-sm" onClick={() => void load()}>
          Retry
        </button>
      </div>
    );
  }
  if (!detail) return <p className="muted">Loading trace {traceId}…</p>;

  const partner = detail.compare_candidates[0];
  const unanchoredNotes = detail.annotations.filter((a) => !a.turn_number);

  return (
    <div>
      {/* Clean trace header */}
      <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap", marginBottom: 12 }}>
        <button className="btn btn-sm btn-ghost" onClick={onBack}>
          &larr; All traces
        </button>
        {codeCursor && onCodeStep && (
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <button
              type="button"
              className="btn btn-sm"
              disabled={codeCursor.index <= 0}
              onClick={() => onCodeStep(-1)}
              title="Previous trace with this code"
            >
              &larr;
            </button>
            <span className="mono" style={{ fontSize: 12 }}>
              {codeCursor.label} · {codeCursor.index + 1} of {codeCursor.total}
            </span>
            <button
              type="button"
              className="btn btn-sm"
              disabled={codeCursor.index >= codeCursor.total - 1}
              onClick={() => onCodeStep(1)}
              title="Next trace with this code"
            >
              &rarr;
            </button>
          </span>
        )}
        <span className="mono" style={{ fontWeight: 600, color: "var(--ink-em)" }}>
          {detail.trace_id}
        </span>
        <span className="mono muted">
          {detail.model} · {detail.outcome || "unknown"} · {detail.turn_count} turns ·{" "}
          {(detail.duration_ms / 1000).toFixed(1)} s · {detail.human_views} human · {detail.ai_review_count} AI
        </span>
        {detail.review_status === "uncoded" ? (
          <span className="chip chip-warn chip-static">uncoded</span>
        ) : detail.review_status === "review_unavailable" ? (
          <span className="chip chip-warn chip-static" title={detail.open_code_explanation}>
            handoff review inconclusive
          </span>
        ) : detail.review_status === "no_issue" ? (
          <span className="chip chip-pass chip-static">no issue</span>
        ) : detail.review_status === "accepted" ? (
          <span className="chip chip-pass chip-static mono">✓ {detail.open_code || "accepted"}</span>
        ) : detail.review_status === "stale" ? (
          <span className="chip chip-warn chip-static mono">{detail.open_code} · stale</span>
        ) : (
          <span className="chip chip-plum chip-static mono">{detail.open_code} · AI draft</span>
        )}
        <div style={{ flex: 1 }} />
        <button className="btn btn-sm btn-ghost" onClick={() => setShowAllNotes((v) => !v)}>
          Dataset notes ({allNotes.length})
        </button>
        {partner && (
          <button
            className="btn btn-sm"
            onClick={() => onStartCompare(detail.trace_id, partner.trace_id)}
          >
            Compare w/ {partner.trace_id} ({partner.outcome})
          </button>
        )}
      </div>
      {detail.task_id && (
        <div style={{ margin: "-4px 0 12px", minWidth: 0 }}>
          <TaskId taskId={detail.task_id} />
        </div>
      )}

      {/* Interactive turn sparkline */}
      <div style={{ display: "flex", alignItems: "center", gap: 16, flexWrap: "wrap", marginBottom: 14 }}>
        <TurnSparkline
          segments={detail.span_timeline}
          highlightedTurn={focusTurn}
          onSelectTurn={(t) => {
            setFocusTurn(t === focusTurn ? null : t);
            document.getElementById(`turn-${t}`)?.scrollIntoView({ behavior: "smooth", block: "center" });
          }}
        />
        <div style={{ marginLeft: "auto", display: "flex", gap: 14, fontSize: 11.5 }} className="muted">
          <span>Hover any turn to add a note on the left</span>
          <span>
            <span className="status-dot" style={{ background: "#c41230" }} />
            non-zero exit
          </span>
          <span>
            <span className="status-dot" style={{ background: "#8a3d7c" }} />
            {detail.open_code || "open code anchor"}
          </span>
        </div>
      </div>

      {/* Structured trace attributes (grader score, metadata, tokens, cost) */}
      {(detail.reward !== undefined && detail.reward !== null) ||
      Object.keys(detail.metadata || {}).length > 0 ? (
        <details style={{ marginBottom: 14 }}>
          <summary>
            Trace attributes
            {detail.reward !== undefined && detail.reward !== null
              ? ` · grader score: ${detail.reward.toFixed(2)}`
              : ""}
          </summary>
          <div
            className="mono"
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fill, minmax(220px, 1fr))",
              gap: "6px 16px",
              marginTop: 8,
              fontSize: 11.5,
            }}
          >
            {detail.reward !== undefined && detail.reward !== null && (
              <div>
                <span className="soft">grader_score: </span>
                <span>{detail.reward.toFixed(3)}</span>
              </div>
            )}
            <div>
              <span className="soft">tokens: </span>
              <span>
                {detail.tokens_in.toLocaleString()} in / {detail.tokens_out.toLocaleString()} out
              </span>
            </div>
            {detail.cost_usd > 0 && (
              <div>
                <span className="soft">cost_usd: </span>
                <span>${detail.cost_usd.toFixed(4)}</span>
              </div>
            )}
            {Object.entries(detail.metadata || {})
              .filter(([, v]) => v !== "" && v !== null && v !== undefined)
              .map(([k, v]) => (
                <div key={k} style={{ overflowWrap: "anywhere" }}>
                  <span className="soft">{k}: </span>
                  <span>{typeof v === "object" ? JSON.stringify(v) : String(v)}</span>
                </div>
              ))}
          </div>
        </details>
      ) : null}

      {showAllNotes && (
        <div className="filter-box" style={{ marginBottom: 16 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
            <span className="filter-label" style={{ margin: 0 }}>
              All notes in {dataset} ({allNotes.length})
            </span>
            <button className="btn btn-sm btn-ghost" onClick={() => setShowAllNotes(false)}>
              Hide
            </button>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            {allNotes.map((n) => (
              <div
                key={n.annotation_id}
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "baseline",
                  gap: 10,
                  padding: "4px 0",
                  borderBottom: "1px solid var(--border-subtle)",
                }}
              >
                <div style={{ fontSize: 12.5 }}>
                  <button
                    className="btn-ghost mono"
                    style={{ padding: 0, border: 0, cursor: "pointer", fontSize: 11.5, color: "var(--accent)", marginRight: 8 }}
                    onClick={() => {
                      setShowAllNotes(false);
                      onOpenTrace(n.trace_id, n.turn_number || undefined);
                    }}
                  >
                    {n.trace_id}
                    {n.turn_number ? ` · T${n.turn_number}` : ""}
                  </button>
                  {n.note_text}
                </div>
                <button className="btn btn-sm btn-ghost" onClick={() => handleDeleteNote(n.annotation_id)}>
                  Delete
                </button>
              </div>
            ))}
          </div>
          {promptSql && <details style={{ marginTop: 10 }}>
            <summary>Inspect compiled AI-SQL query</summary>
            <pre className="code-block" style={{ marginTop: 8, fontSize: 11 }}>
              {promptSql.replace(/\{0\}[ \t]*\n+[ \t]*/g, "{0} ")}
            </pre>
          </details>}
        </div>
      )}

      {unanchoredNotes.length > 0 && (
        <div style={{ marginBottom: 12, display: "flex", flexDirection: "column", gap: 6 }}>
          {unanchoredNotes.map((ann) => (
            <div key={ann.annotation_id} className="nb-note-card" style={{ display: "flex", justifyContent: "space-between", gap: 10 }}>
              <span>{ann.note_text}</span>
              <button className="nb-note-del" style={{ opacity: 1 }} onClick={() => handleDeleteNote(ann.annotation_id)}>
                Delete
              </button>
            </div>
          ))}
        </div>
      )}

      {/* Jupyter-notebook-style sequential turns with LEFT-margin notes & Accept/Dismiss on AI open codes */}
      <div>
        {detail.turns.map((turn) => {
          const turnNotes = detail.annotations.filter((a) => a.turn_number === turn.turn);
          const isComposing = composingTurn === turn.turn;

          return (
            <div className="nb-row" key={turn.turn}>
              <div className="nb-gutter">
                {turn.is_evidence && turn.evidence_label && (
                  <div className="nb-note-card ai-code">
                    <div className="mono" style={{ fontSize: 11, fontWeight: 600, color: "var(--plum)" }}>
                      {turn.evidence_label}
                    </div>
                    {turn.evidence_explanation && (
                      <div style={{ fontSize: 11.5, color: "var(--ink)", marginTop: 2 }}>
                        {turn.evidence_explanation}
                      </div>
                    )}
                    <div style={{ display: "flex", gap: 6, marginTop: 7, alignItems: "center" }}>
                      {detail.review_status === "accepted" ? (
                        <span className="mono" style={{ fontSize: 11, color: "var(--pass)", fontWeight: 600 }}>
                          ✓ Accepted
                        </span>
                      ) : (
                        <>
                          <button
                            className="btn btn-sm"
                            style={{ height: 22, padding: "0 7px", fontSize: 11 }}
                            onClick={() => void handleReviewCode("accepted")}
                          >
                            Accept
                          </button>
                          <button
                            className="btn btn-sm btn-ghost"
                            style={{ height: 22, padding: "0 6px", fontSize: 11 }}
                            onClick={() => void handleReviewCode("dismissed")}
                          >
                            Dismiss
                          </button>
                        </>
                      )}
                    </div>
                  </div>
                )}

                {turnNotes.map((ann) => (
                  <div key={ann.annotation_id} className="nb-note-card">
                    <div>{ann.note_text}</div>
                    <div style={{ display: "flex", justifyContent: "space-between", marginTop: 4 }}>
                      <span className="mono soft" style={{ fontSize: 10.5 }}>
                        note · T{turn.turn}
                      </span>
                      <button
                        className="nb-note-del"
                        onClick={() => handleDeleteNote(ann.annotation_id)}
                      >
                        Delete
                      </button>
                    </div>
                  </div>
                ))}

                {isComposing ? (
                  <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                    <textarea
                      autoFocus
                      rows={3}
                      value={noteText}
                      onChange={(e) => setNoteText(e.target.value)}
                      onKeyDown={(e) => {
                        if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                          void handleSaveNote(turn.turn);
                        } else if (e.key === "Escape") {
                          setComposingTurn(null);
                          setNoteText("");
                        }
                      }}
                      placeholder={`Note on Turn ${turn.turn}…`}
                      style={{ width: "100%", fontSize: 12 }}
                    />
                    <div style={{ display: "flex", gap: 6, justifyContent: "flex-end" }}>
                      <button
                        className="btn btn-sm btn-ghost"
                        onClick={() => {
                          setComposingTurn(null);
                          setNoteText("");
                        }}
                      >
                        Cancel
                      </button>
                      <button
                        className="btn btn-sm btn-primary"
                        disabled={saving || !noteText.trim()}
                        onClick={() => void handleSaveNote(turn.turn)}
                      >
                        {saving ? "Saving…" : "Save"}
                      </button>
                    </div>
                  </div>
                ) : (
                  <button
                    className="nb-add-btn"
                    onClick={() => {
                      setComposingTurn(turn.turn);
                      setNoteText("");
                    }}
                  >
                    + Note
                  </button>
                )}
              </div>

              <div
                className={[
                  "nb-cell",
                  turn.is_evidence ? "is-evidence" : "",
                  focusTurn === turn.turn ? "is-highlighted" : "",
                ]
                  .filter(Boolean)
                  .join(" ")}
              >
                <TurnBlock turn={turn} highlighted={false} showInlineEvidenceTag={false} />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

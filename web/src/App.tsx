import { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import { AxialCodesView } from "./components/AxialCodesView";
import { CompareView } from "./components/CompareView";
import { DashboardView, type DraftChart, type SqlProgressEvent } from "./components/DashboardView";
import { TraceReaderView } from "./components/TraceReaderView";
import { TracesView } from "./components/TracesView";
import { UploadModal } from "./components/UploadModal";
import type { OpenCodeHit, OpenCodeSummary } from "./types";

type Tab = "traces" | "axial-codes" | "dashboard";

/** The open-coding gate puts {0} first. Keep the question on that same line so the SQL block stays readable. */
function tidyPromptSql(sql: string): string {
  return sql.replace(/\{0\}[ \t]*\n+[ \t]*/g, "{0} ");
}

function codeHits(oc: OpenCodeSummary): OpenCodeHit[] {
  if (oc.hits && oc.hits.length > 0) return oc.hits;
  if (oc.trace_ids && oc.trace_ids.length > 0) {
    return oc.trace_ids.map((trace_id) => ({
      trace_id,
      turn: trace_id === oc.sample_trace_id ? oc.sample_turn : null,
    }));
  }
  return [{ trace_id: oc.sample_trace_id, turn: oc.sample_turn }];
}

function useDatasetRequest<T>(
  dataset: string,
  resource: string,
  refresh: number,
  load: (signal: AbortSignal) => Promise<T>,
) {
  const [retryCount, setRetryCount] = useState(0);
  const [result, setResult] = useState<{
    dataset: string;
    data: T | null;
    status: "loading" | "ready" | "failed";
  } | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    const reportStatus = (status: "loading" | "failed") => {
      setResult((previous) => ({
        dataset,
        data: previous?.dataset === dataset ? previous.data : null,
        status,
      }));
    };
    reportStatus("loading");
    void load(controller.signal).then(
      (data) => {
        if (!controller.signal.aborted) setResult({ dataset, data, status: "ready" });
      },
      (error: unknown) => {
        if (controller.signal.aborted) return;
        console.error("Autopsy dataset request failed", { dataset, resource, error });
        reportStatus("failed");
      },
    );
    return () => controller.abort();
  }, [dataset, resource, refresh, retryCount, load]);

  return {
    result: result?.dataset === dataset ? result : null,
    retry: () => setRetryCount((count) => count + 1),
  };
}

export default function App() {
  const [datasets, setDatasets] = useState<Array<{ slug: string; trace_count: number }>>([]);
  const [dataset, setDataset] = useState<string>("tau2bench");
  const [tab, setTab] = useState<Tab>("traces");
  const [openTraceId, setOpenTraceId] = useState<string | null>(null);
  const [focusTurn, setFocusTurn] = useState<number | null>(null);
  const [codeWalk, setCodeWalk] = useState<{ code: string; index: number; hits: OpenCodeHit[] } | null>(null);
  const [comparePair, setComparePair] = useState<[string, string] | null>(null);

  // Filters
  const [outcome, setOutcome] = useState("all");
  const [axialCode, setAxialCode] = useState("all");
  const [reviewStatus, setReviewStatus] = useState("all");
  const [model, setModel] = useState("all");
  const [search, setSearch] = useState("");
  const [selectedRows, setSelectedRows] = useState<string[]>([]);

  // Data
  const [liveDrawerOpen, setLiveDrawerOpen] = useState(false);
  const [uploadOpen, setUploadOpen] = useState(false);
  const [liveStatus, setLiveStatus] = useState<string>("idle");
  const [codingBusy, setCodingBusy] = useState(false);
  const [refreshTick, setRefreshTick] = useState(0);
  const [reviewTick, setReviewTick] = useState(0);
  const [activeRun, setActiveRun] = useState<{
    run_id: string;
    run_type: string;
    status: "running" | "succeeded" | "cancelled" | "failed";
    completed_rows: number;
    total_rows: number;
    phase?: string;
    sql_text?: string;
    error?: string;
    metrics?: {
      wall_s?: number;
      fresh_tokens?: number;
      cached_tokens?: number;
      usd_per_query?: number;
      backend?: string;
      model?: string;
    };
  } | null>(null);
  const [showRunSql, setShowRunSql] = useState(false);
  const [stoppingRun, setStoppingRun] = useState(false);
  const [health, setHealth] = useState<Awaited<ReturnType<typeof api.getHealth>> | null>(null);
  const [draftCharts, setDraftCharts] = useState<DraftChart[]>([]);
  const [sqlProgress, setSqlProgress] = useState<SqlProgressEvent | null>(null);

  const loadDatasets = async () => {
    const res = await api.listDatasets();
    setDatasets(res.datasets);
    setDataset((current) =>
      res.datasets.length > 0 && !res.datasets.some((d) => d.slug === current)
        ? res.datasets[0].slug
        : current,
    );
  };

  const loadTraces = useCallback(
    (signal: AbortSignal) => api.listTraces(
      dataset, { outcome, model, axial_code: axialCode, review_status: reviewStatus, q: search }, signal,
    ),
    [dataset, outcome, model, axialCode, reviewStatus, search],
  );
  const loadOpenCodes = useCallback((signal: AbortSignal) => api.listOpenCodes(dataset, signal), [dataset]);
  const { result: traceRequest, retry: retryTraces } = useDatasetRequest(dataset, "traces", refreshTick, loadTraces);
  const { result: openCodeRequest, retry: retryOpenCodes } = useDatasetRequest(
    dataset, "open codes", refreshTick, loadOpenCodes,
  );
  const traceData = traceRequest?.data ?? null;
  const openCodes = openCodeRequest?.data?.open_codes ?? [];
  const refreshResults = useCallback(() => setRefreshTick((tick) => tick + 1), []);

  useEffect(() => {
    void loadDatasets();
    void api.getHealth().then(setHealth).catch(() => {});
  }, []);

  // Live SSE stream subscription + restore any in-flight SQL query on page load
  useEffect(() => {
    void api
      .getActiveRun(dataset)
      .then((res) => {
        if (res.active_run) {
          setActiveRun({
            ...res.active_run,
            status: "running",
          });
          setCodingBusy(true);
        }
      })
      .catch(() => {});

    const es = new EventSource(`/api/v1/datasets/${dataset}/events`);
    es.addEventListener("run_started", (ev) => {
      try {
        const d = JSON.parse((ev as MessageEvent).data) as {
          run_id?: string;
          run_type?: string;
          total_rows?: number;
          sql_text?: string;
        };
        setCodingBusy(true);
        setStoppingRun(false);
        setActiveRun({
          run_id: d.run_id ?? "",
          run_type: d.run_type ?? "open_code",
          status: "running",
          completed_rows: 0,
          total_rows: d.total_rows ?? 0,
          sql_text: d.sql_text,
        });
        setLiveStatus(`coding 0 / ${d.total_rows ?? "?"} traces…`);
      } catch {
        setLiveStatus("coding…");
      }
    });
    const onProgress = (ev: Event) => {
      try {
        const d = JSON.parse((ev as MessageEvent).data) as {
          run_id?: string;
          run_type?: string;
          completed_rows?: number;
          total_rows?: number;
          phase?: string;
          metrics?: {
            wall_s?: number;
            fresh_tokens?: number;
            cached_tokens?: number;
            usd_per_query?: number;
            backend?: string;
            model?: string;
          };
        };
        setCodingBusy(true);
        setActiveRun((prev) => ({
          run_id: d.run_id ?? prev?.run_id ?? "",
          run_type: d.run_type ?? prev?.run_type ?? "open_code",
          status: "running",
          completed_rows: d.completed_rows ?? prev?.completed_rows ?? 0,
          total_rows: d.total_rows ?? prev?.total_rows ?? 0,
          phase: d.phase ?? prev?.phase,
          sql_text: prev?.sql_text,
          metrics: d.metrics ?? prev?.metrics,
        }));
        setLiveStatus(`streaming ${d.completed_rows ?? 0} / ${d.total_rows ?? "?"} traces…`);
      } catch {
        setLiveStatus("streaming codes…");
      }
      if (ev.type === "code_batch") refreshResults();
    };
    es.addEventListener("code_batch", onProgress);
    es.addEventListener("run_progress", onProgress);
    es.addEventListener("run_completed", (ev) => {
      try {
        const d = JSON.parse((ev as MessageEvent).data) as {
          run_id?: string;
          run_type?: string;
          completed_rows?: number;
          total_rows?: number;
          metrics?: {
            wall_s?: number;
            fresh_tokens?: number;
            cached_tokens?: number;
            usd_per_query?: number;
            backend?: string;
            model?: string;
          };
        };
        setActiveRun((prev) => ({
          run_id: d.run_id ?? prev?.run_id ?? "",
          run_type: d.run_type ?? prev?.run_type ?? "open_code",
          status: "succeeded",
          completed_rows: d.completed_rows ?? prev?.completed_rows ?? 0,
          total_rows: d.total_rows ?? prev?.total_rows ?? d.completed_rows ?? 0,
          sql_text: prev?.sql_text,
          metrics: d.metrics ?? prev?.metrics,
        }));
        setLiveStatus(`coded ${d.completed_rows ?? 0} traces · up to date`);
      } catch {
        setLiveStatus("up to date");
      }
      setCodingBusy(false);
      setStoppingRun(false);
      refreshResults();
    });
    es.addEventListener("run_cancelled", (ev) => {
      try {
        const d = JSON.parse((ev as MessageEvent).data) as {
          run_id?: string;
          run_type?: string;
          completed_rows?: number;
          total_rows?: number;
        };
        setActiveRun((prev) => ({
          run_id: d.run_id ?? prev?.run_id ?? "",
          run_type: d.run_type ?? prev?.run_type ?? "open_code",
          status: "cancelled",
          completed_rows: d.completed_rows ?? prev?.completed_rows ?? 0,
          total_rows: d.total_rows ?? prev?.total_rows ?? 0,
          sql_text: prev?.sql_text,
          metrics: prev?.metrics,
        }));
        setLiveStatus(`stopped at ${d.completed_rows ?? 0} / ${d.total_rows ?? "?"} traces`);
      } catch {
        setLiveStatus("stopped");
      }
      setCodingBusy(false);
      setStoppingRun(false);
      refreshResults();
    });
    es.addEventListener("run_failed", (ev) => {
      try {
        const d = JSON.parse((ev as MessageEvent).data) as { error?: string; run_id?: string; run_type?: string };
        setActiveRun((prev) => ({
          run_id: d.run_id ?? prev?.run_id ?? "",
          run_type: d.run_type ?? prev?.run_type ?? "open_code",
          status: "failed",
          completed_rows: prev?.completed_rows ?? 0,
          total_rows: prev?.total_rows ?? 0,
          sql_text: prev?.sql_text,
          error: d.error ?? "SQL query failed",
        }));
        setLiveStatus(`failed: ${d.error ?? "unknown error"}`);
      } catch {
        setLiveStatus("failed");
      }
      setCodingBusy(false);
      setStoppingRun(false);
      refreshResults();
    });
    es.addEventListener("axial_applied", () => refreshResults());
    es.addEventListener("codes_reviewed", () => {
      refreshResults();
      setReviewTick((t) => t + 1);
    });
    es.addEventListener("traces_imported", () => refreshResults());
    es.addEventListener("chart_pinned", () => refreshResults());
    es.addEventListener("chart_unpinned", () => refreshResults());
    es.addEventListener("sql_progress", (ev) => {
      try {
        const d = JSON.parse((ev as MessageEvent).data) as SqlProgressEvent;
        setSqlProgress(d);
      } catch {
        // ignore malformed sql_progress event
      }
    });
    es.addEventListener("ui_focus", (ev) => {
      try {
        const focus = JSON.parse((ev as MessageEvent).data) as {
          tab?: Tab | "agent";
          trace_id?: string;
          turn?: number;
          compare?: string[];
          axial_code?: string;
          preview_chart?: {
            title: string;
            description?: string;
            sql?: string;
            mosaic_spec: Record<string, unknown>;
          };
        };
        if (focus.preview_chart) {
          const ch = focus.preview_chart;
          setDraftCharts((prev) => {
            const spec = JSON.stringify(ch.mosaic_spec);
            if (prev.some((p) => p.title === ch.title && JSON.stringify(p.mosaic_spec) === spec)) return prev;
            return [{ id: `draft_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`, ...ch }, ...prev];
          });
        }
        if (focus.compare && focus.compare.length === 2) {
          setComparePair([focus.compare[0], focus.compare[1]]);
          setOpenTraceId(null);
        } else if (focus.trace_id) {
          setOpenTraceId(focus.trace_id);
          setFocusTurn(focus.turn ?? null);
          setComparePair(null);
        } else if (focus.axial_code) {
          setAxialCode(focus.axial_code);
          setTab("traces");
          setOpenTraceId(null);
          setComparePair(null);
        } else if (focus.tab) {
          setTab(focus.tab === "agent" ? "dashboard" : focus.tab);
          setOpenTraceId(null);
          setComparePair(null);
        }
      } catch {
        // ignore malformed focus event
      }
    });
    return () => es.close();
  }, [dataset, refreshResults]);

  // Poll fallback while an open-coding run is active so progress never stalls on tab switches/reconnects
  useEffect(() => {
    if (activeRun?.status !== "running") return;
    const poll = window.setInterval(() => {
      void api
        .getActiveRun(dataset)
        .then((res) => {
          if (res.active_run) {
            setActiveRun((prev) => ({
              ...res.active_run!,
              status: "running",
              sql_text: res.active_run!.sql_text ?? prev?.sql_text,
            }));
          } else {
            setCodingBusy(false);
            refreshResults();
          }
        })
        .catch(() => {});
    }, 2000);
    return () => window.clearInterval(poll);
  }, [dataset, activeRun?.status, refreshResults]);

  const handleLoadWildClaw = async () => {
    setLiveStatus("downloading WildClawBench from Hugging Face…");
    await api.importWildClaw(dataset);
    await loadDatasets();
    setLiveStatus("loaded WildClawBench");
    refreshResults();
  };

  const handleStartCoding = async () => {
    setCodingBusy(true);
    setStoppingRun(false);
    setLiveStatus("Starting open coding…");
    setLiveDrawerOpen(true);
    try {
      await api.startOpenCoding(dataset, "open_code_uncoded");
    } catch (err) {
      setLiveStatus(`error: ${err instanceof Error ? err.message : String(err)}`);
      setCodingBusy(false);
    }
  };

  const handleStopRun = async () => {
    setStoppingRun(true);
    setLiveStatus("Cancelling analysis…");
    try {
      await api.cancelRun(dataset);
      setActiveRun((prev) => (prev && prev.status === "running" ? { ...prev, status: "cancelled" } : prev));
      setCodingBusy(false);
    } catch (err) {
      setLiveStatus(`cancel error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setStoppingRun(false);
    }
  };

  const handleBulkAccept = async (traceIds: string[]) => {
    await api.reviewOpenCodes(dataset, { trace_ids: traceIds, status: "accepted" });
    setSelectedRows([]);
    refreshResults();
  };

  const handleBulkDismiss = async (traceIds: string[]) => {
    await api.reviewOpenCodes(dataset, { trace_ids: traceIds, status: "dismissed" });
    setSelectedRows([]);
    refreshResults();
  };

  const handleAcceptOpenCodeGroup = async (rawCode: string) => {
    await api.reviewOpenCodes(dataset, { raw_code: rawCode, status: "accepted" });
    refreshResults();
  };

  const handleDismissOpenCodeGroup = async (rawCode: string) => {
    await api.reviewOpenCodes(dataset, { raw_code: rawCode, status: "dismissed" });
    refreshResults();
  };

  const handleClearOpenCodes = async (onlyAiDrafts: boolean) => {
    const label = onlyAiDrafts
      ? `Reject all unaccepted AI-generated open codes in "${dataset}"? (Accepted codes and human notes are kept.)`
      : `Clear ALL open codes in "${dataset}"? (Your human notes are kept.)`;
    if (!window.confirm(label)) return;
    const res = await api.clearOpenCodes(dataset, onlyAiDrafts);
    setLiveStatus(
      onlyAiDrafts
        ? `rejected ${res.cleared} AI draft codes`
        : `cleared ${res.cleared} open codes`,
    );
    refreshResults();
  };

  const totalTraces = traceData?.total_dataset_traces
    ?? datasets.find((entry) => entry.slug === dataset)?.trace_count;

  const activeUrl = comparePair
    ? `/d/${dataset}/compare/${comparePair[0]}/${comparePair[1]}`
    : openTraceId
      ? `/d/${dataset}/traces/${openTraceId}`
      : tab === "axial-codes"
        ? `/d/${dataset}/axial-codes`
        : tab === "dashboard"
          ? `/d/${dataset}/dashboard`
          : `/d/${dataset}/traces`;

  return (
    <div className="app-shell">
      <header className="app-header">
        <span className="brand-mark">autopsy</span>
        <span className="soft">/</span>
        <select
          className="dataset-select"
          value={dataset}
          onChange={(e) => {
            setDataset(e.target.value);
            setOpenTraceId(null);
            setComparePair(null);
            setCodeWalk(null);
            setSelectedRows([]);
          }}
        >
          {datasets.length === 0 && <option value="tau2bench">tau2bench</option>}
          {datasets.map((d) => (
            <option key={d.slug} value={d.slug}>
              {d.slug} ({d.trace_count})
            </option>
          ))}
        </select>
        <button className="btn btn-ghost btn-sm" onClick={() => setUploadOpen(true)}>
          Upload traces
        </button>
        {totalTraces === 0 && (
          <button className="btn btn-sm btn-primary" onClick={() => void handleLoadWildClaw()}>
            Load WildClawBench (60 traces)
          </button>
        )}
        <div style={{ flex: 1 }} />
        {health && (
          health.inference_ready ? (
            <span title={"Trace inference provider: " + health.inference_provider}>
              {health.inference_model}
            </span>
          ) : (
            <span
              className="muted"
              title="Set AUTOPSY_INFERENCE_PROVIDER and AUTOPSY_INFERENCE_MODEL. For an OpenAI-compatible server, also set AUTOPSY_INFERENCE_BASE_URL. Restart Autopsy after updating the settings."
            >
              Model provider needed for AI analysis
            </span>
          )
        )}
        {codingBusy ? (
          <button
            className="btn btn-sm"
            disabled={stoppingRun}
            onClick={() => void handleStopRun()}
            style={{
              background: "#c41230",
              color: "#fff",
              borderColor: "#c41230",
            }}
          >
            {stoppingRun ? "Stopping…" : "Stop analysis"}
          </button>
        ) : (
          <button className="btn btn-sm btn-primary" onClick={() => void handleStartCoding()}>
            Run open coding
          </button>
        )}
        <button
          className={`btn btn-sm ${liveDrawerOpen ? "btn-primary" : "btn-ghost"}`}
          onClick={() => setLiveDrawerOpen(!liveDrawerOpen)}
        >
          Open codes{openCodeRequest?.data && ` (${openCodes.length})`}
        </button>
      </header>

      <nav className="tab-bar">
        <button
          className={`tab-btn ${tab === "traces" && !openTraceId && !comparePair ? "active" : ""}`}
          onClick={() => { setTab("traces"); setOpenTraceId(null); setComparePair(null); }}
        >
          Traces ({totalTraces ?? 0})
        </button>
        <button
          className={`tab-btn ${tab === "axial-codes" && !openTraceId && !comparePair ? "active" : ""}`}
          onClick={() => { setTab("axial-codes"); setOpenTraceId(null); setComparePair(null); }}
        >
          Axial Codes ({traceData?.filters.axial_codes.length ?? 0})
        </button>
        <button
          className={`tab-btn ${tab === "dashboard" && !openTraceId && !comparePair ? "active" : ""}`}
          onClick={() => { setTab("dashboard"); setOpenTraceId(null); setComparePair(null); }}
        >
          Dashboard &amp; Agent{draftCharts.length > 0 ? ` (${draftCharts.length})` : ""}
        </button>
        <span className="url-pill">{activeUrl}</span>
      </nav>

      {activeRun && (
        <div
          style={{
            marginBottom: 12,
            padding: "9px 14px",
            borderRadius: 6,
            border: "1px solid var(--border)",
            background:
              activeRun.status === "failed"
                ? "#fef2f2"
                : activeRun.status === "cancelled"
                  ? "#fffbeb"
                  : "var(--surface-muted)",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
            <strong className="mono" style={{ fontSize: 12, color: "var(--ink-em)" }}>
              {activeRun.status === "running"
                ? `${activeRun.run_type.replaceAll("_", " ")} running`
                : activeRun.status === "succeeded"
                  ? `${activeRun.run_type.replaceAll("_", " ")} finished`
                  : activeRun.status === "cancelled"
                    ? `${activeRun.run_type.replaceAll("_", " ")} stopped`
                    : `${activeRun.run_type.replaceAll("_", " ")} failed`}
            </strong>
            <span className="mono muted" style={{ fontSize: 12 }}>
              {activeRun.completed_rows} / {activeRun.total_rows} traces (
              {activeRun.total_rows > 0
                ? Math.min(100, Math.round((activeRun.completed_rows / activeRun.total_rows) * 100))
                : 0}
              %)
              {activeRun.status === "running" && activeRun.phase ? ` · ${activeRun.phase}` : ""}
            </span>
            {activeRun.metrics?.wall_s !== undefined && (
              <span className="mono muted" style={{ fontSize: 11.5 }}>
                {activeRun.metrics.wall_s.toFixed(1)}s
              </span>
            )}
            {activeRun.metrics?.fresh_tokens !== undefined && (
              <span className="mono muted" style={{ fontSize: 11.5 }}>
                {activeRun.metrics.fresh_tokens.toLocaleString()} fresh tok
                {activeRun.metrics.cached_tokens
                  ? ` · ${activeRun.metrics.cached_tokens.toLocaleString()} KV cached`
                  : ""}
              </span>
            )}
            {activeRun.metrics?.usd_per_query !== undefined && (
              <span className="mono muted" style={{ fontSize: 11.5 }}>
                ${activeRun.metrics.usd_per_query.toFixed(4)}
              </span>
            )}
            {activeRun.error && (
              <span className="mono" style={{ fontSize: 11.5, color: "#b91c1c" }}>
                {activeRun.error}
              </span>
            )}
            <div style={{ flex: 1 }} />
            {activeRun.sql_text && (
              <button
                className="btn btn-sm btn-ghost"
                onClick={() => setShowRunSql((s) => !s)}
                style={{ fontSize: 11 }}
              >
                {showRunSql ? "Hide SQL" : "Inspect SQL"}
              </button>
            )}
            {activeRun.status === "running" ? (
              <button
                className="btn btn-sm"
                disabled={stoppingRun}
                onClick={() => void handleStopRun()}
                style={{
                  background: "#c41230",
                  color: "#fff",
                  borderColor: "#c41230",
                  fontSize: 11.5,
                }}
              >
                {stoppingRun ? "Stopping…" : "Stop"}
              </button>
            ) : (
              <button
                className="btn btn-sm btn-ghost"
                onClick={() => {
                  setActiveRun(null);
                  setShowRunSql(false);
                }}
                style={{ fontSize: 11 }}
              >
                Dismiss
              </button>
            )}
          </div>
          <div
            style={{
              marginTop: 7,
              height: 5,
              width: "100%",
              background: "rgba(0,0,0,0.08)",
              borderRadius: 99,
              overflow: "hidden",
            }}
          >
            <div
              className={
                activeRun.status === "running" && activeRun.completed_rows === 0 ? "run-bar-wait" : undefined
              }
              style={{
                height: "100%",
                width:
                  activeRun.status === "running" && activeRun.completed_rows === 0
                    ? undefined
                    : `${
                        activeRun.total_rows > 0
                          ? Math.min(100, Math.round((activeRun.completed_rows / activeRun.total_rows) * 100))
                          : activeRun.status === "succeeded"
                            ? 100
                            : 15
                      }%`,
                background:
                  activeRun.status === "failed"
                    ? "#b91c1c"
                    : activeRun.status === "cancelled"
                      ? "#d97706"
                      : activeRun.status === "succeeded"
                        ? "#137a45"
                        : "#c41230",
                transition: "width 180ms ease",
              }}
            />
          </div>
          {showRunSql && activeRun.sql_text && (
            <pre
              className="mono"
              style={{
                marginTop: 8,
                marginBottom: 0,
                padding: 8,
                fontSize: 11,
                background: "var(--surface)",
                border: "1px solid var(--border)",
                borderRadius: 4,
                overflowX: "auto",
                whiteSpace: "pre-wrap",
              }}
            >
              {tidyPromptSql(activeRun.sql_text)}
            </pre>
          )}
        </div>
      )}

      <div className={liveDrawerOpen && tab !== "dashboard" ? "two-col-main" : ""}>
        <div style={{ minWidth: 0 }}>
          {comparePair ? (
            <CompareView
              key={JSON.stringify([dataset, ...comparePair])}
              dataset={dataset}
              leftId={comparePair[0]}
              rightId={comparePair[1]}
              onBack={() => setComparePair(null)}
            />
          ) : openTraceId ? (
            <TraceReaderView
              dataset={dataset}
              traceId={openTraceId}
              reloadKey={reviewTick}
              initialFocusTurn={focusTurn}
              codeCursor={
                codeWalk && codeWalk.hits.length > 1
                  ? { label: codeWalk.code, index: codeWalk.index, total: codeWalk.hits.length }
                  : null
              }
              onCodeStep={(delta) => {
                if (!codeWalk) return;
                const index = Math.min(codeWalk.hits.length - 1, Math.max(0, codeWalk.index + delta));
                const hit = codeWalk.hits[index];
                setCodeWalk({ ...codeWalk, index });
                setOpenTraceId(hit.trace_id);
                setFocusTurn(hit.turn ?? null);
              }}
              onBack={() => { setOpenTraceId(null); setCodeWalk(null); refreshResults(); }}
              onOpenTrace={(id, t) => { setOpenTraceId(id); setFocusTurn(t ?? null); setCodeWalk(null); }}
              onStartCompare={(l, r) => { setComparePair([l, r]); setOpenTraceId(null); }}
            />
          ) : tab === "traces" ? (
            <TracesView
              dataset={dataset}
              data={traceData}
              loadFailed={traceRequest?.status === "failed"}
              onRetry={retryTraces}
              outcome={outcome}
              setOutcome={setOutcome}
              axialCode={axialCode}
              setAxialCode={setAxialCode}
              reviewStatus={reviewStatus}
              setReviewStatus={setReviewStatus}
              model={model}
              setModel={setModel}
              search={search}
              setSearch={setSearch}
              selectedRows={selectedRows}
              onToggleRow={(id, checked) =>
                setSelectedRows((prev) =>
                  checked ? [...prev.filter((x) => x !== id), id] : prev.filter((x) => x !== id),
                )
              }
              onClearSelection={() => setSelectedRows([])}
              onBulkAccept={(ids) => void handleBulkAccept(ids)}
              onBulkDismiss={(ids) => void handleBulkDismiss(ids)}
              onOpenTrace={(id, t) => { setOpenTraceId(id); setFocusTurn(t ?? null); setCodeWalk(null); }}
              onStartCompare={(l, r) => setComparePair([l, r])}
            />
          ) : tab === "axial-codes" ? (
            <AxialCodesView
              key={dataset}
              dataset={dataset}
              totalTraces={totalTraces}
              onJumpToAxialFilter={(slug) => {
                setAxialCode(slug);
                setTab("traces");
              }}
            />
          ) : (
            <DashboardView
              dataset={dataset}
              currentUrl={activeUrl}
              draftCharts={draftCharts}
              onDismissDraft={(id) => setDraftCharts((prev) => prev.filter((c) => c.id !== id))}
              onPreviewChart={(chart) =>
                setDraftCharts((prev) => {
                  const spec = JSON.stringify(chart.mosaic_spec);
                  if (prev.some((p) => p.title === chart.title && JSON.stringify(p.mosaic_spec) === spec)) return prev;
                  return [{ id: `draft_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`, ...chart }, ...prev];
                })
              }
              sqlProgress={sqlProgress}
              onDismissSqlProgress={() => setSqlProgress(null)}
            />
          )}
        </div>

        {liveDrawerOpen && tab !== "dashboard" && (
          <aside className="side-pane">
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 8 }}>
              <h3 className="serif" style={{ margin: 0, fontSize: 16 }}>
                Live Open Codes
              </h3>
              <button className="btn btn-sm btn-ghost" onClick={() => setLiveDrawerOpen(false)}>
                Close
              </button>
            </div>
            <div className="mono muted" style={{ fontSize: 11.5, marginBottom: 10 }}>
              status: {liveStatus}
            </div>
            {openCodes.length > 0 && (
              <div style={{ display: "flex", gap: 6, marginBottom: 12 }}>
                <button
                  className="btn btn-sm"
                  style={{ flex: 1, justifyContent: "center", fontSize: 11 }}
                  title="Dismiss all unaccepted AI-generated open codes (keeps accepted codes and notes)"
                  onClick={() => void handleClearOpenCodes(true)}
                >
                  Reject AI drafts
                </button>
                <button
                  className="btn btn-sm btn-ghost"
                  style={{ fontSize: 11, color: "var(--crimson)" }}
                  title="Clear all open codes (keeps human notes)"
                  onClick={() => void handleClearOpenCodes(false)}
                >
                  Clear all
                </button>
              </div>
            )}
            {openCodeRequest?.status === "failed" && (
              <div className="callout" role="alert" style={{ marginBottom: 10 }}>
                Could not load open codes.{" "}
                <button className="btn btn-sm" onClick={retryOpenCodes}>Retry</button>
              </div>
            )}
            {(!openCodeRequest || openCodeRequest.status === "loading") && !openCodeRequest?.data && (
              <p className="muted" style={{ fontSize: 12.5 }}>Loading open codes…</p>
            )}
            {openCodeRequest?.status === "ready" && openCodes.length === 0 && (
              <p className="muted" style={{ fontSize: 12.5 }}>
                No open codes yet. Click "Run Open Coding" to analyze traces.
              </p>
            )}
            {openCodes.length > 0 && (
              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                {openCodes.map((oc) => (
                    <div
                      key={oc.raw_code}
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        gap: 6,
                        padding: "7px 9px",
                        border: `1px solid ${codeWalk?.code === oc.raw_code ? "var(--crimson)" : "var(--border)"}`,
                        borderRadius: 5,
                        background: "var(--surface)",
                        minWidth: 0,
                      }}
                    >
                    <button
                      className="btn-ghost mono"
                      style={{
                        flex: 1,
                        minWidth: 0,
                        padding: 0,
                        border: 0,
                        fontSize: 12,
                        lineHeight: 1.35,
                        textAlign: "left",
                        cursor: "pointer",
                        color: "var(--ink-em)",
                        overflowWrap: "anywhere",
                        wordBreak: "break-word",
                      }}
                      onClick={() => {
                        const hits = codeHits(oc);
                        const hit = hits[0];
                        setCodeWalk({ code: oc.raw_code, index: 0, hits });
                        setOpenTraceId(hit.trace_id);
                        setFocusTurn(hit.turn ?? null);
                        setComparePair(null);
                        setTab("traces");
                      }}
                    >
                      {oc.raw_code}{" "}
                      <span className="muted" style={{ whiteSpace: "nowrap" }}>
                        ({oc.count})
                      </span>
                    </button>
                    {(oc.accepted_count ?? 0) >= oc.count && oc.count > 0 ? (
                      <span
                        className="mono"
                        style={{ flexShrink: 0, fontSize: 11, color: "var(--pass)", fontWeight: 600 }}
                      >
                        Accepted
                      </span>
                    ) : (
                      <button
                        type="button"
                        className="btn btn-sm"
                        style={{
                          flexShrink: 0,
                          whiteSpace: "nowrap",
                          height: 24,
                          padding: "0 7px",
                          fontSize: 11,
                        }}
                        onClick={() => void handleAcceptOpenCodeGroup(oc.raw_code)}
                      >
                        Accept
                        {(oc.accepted_count ?? 0) > 0 ? ` ${oc.count - (oc.accepted_count ?? 0)}` : ""}
                      </button>
                    )}
                    <button
                      className="btn btn-sm btn-ghost"
                      title={`Reject "${oc.raw_code}" across all ${oc.count} traces`}
                      style={{
                        flexShrink: 0,
                        height: 24,
                        padding: "0 5px",
                        fontSize: 12,
                        color: "var(--ink-soft)",
                      }}
                      onClick={() => void handleDismissOpenCodeGroup(oc.raw_code)}
                    >
                      &times;
                    </button>
                  </div>
                ))}
              </div>
            )}
            <button
              className="btn btn-primary btn-sm"
              style={{ marginTop: 14, width: "100%", justifyContent: "center" }}
              onClick={() => {
                setOpenTraceId(null);
                setComparePair(null);
                setTab("axial-codes");
              }}
            >
              Go to Axial Codes &rarr;
            </button>
          </aside>
        )}
      </div>

      {uploadOpen && (
        <UploadModal
          currentDataset={dataset}
          onClose={() => setUploadOpen(false)}
          onImported={(slug) => {
            setDataset(slug);
            setOpenTraceId(null);
            setComparePair(null);
            setCodeWalk(null);
            setSelectedRows([]);
            setTab("traces");
            void loadDatasets();
            refreshResults();
          }}
        />
      )}
    </div>
  );
}

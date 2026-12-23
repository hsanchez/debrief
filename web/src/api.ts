import type {
  AnnotationItem,
  AxialCodeItem,
  ChartSpec,
  ComparePayload,
  OpenCodeSummary,
  PinnedChart,
  TraceDetail,
  TraceListResponse,
} from "./types";

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`${res.status}: ${txt}`);
  }
  return res.json() as Promise<T>;
}

const DATASET_EVENTS = [
  "run_started",
  "run_progress",
  "code_batch",
  "run_completed",
  "run_cancelled",
  "run_failed",
  "axial_applied",
  "codes_reviewed",
  "traces_imported",
  "annotation_added",
  "annotation_updated",
  "annotation_deleted",
  "chart_pinned",
  "chart_unpinned",
  "sql_progress",
  "ui_focus",
] as const;

type DatasetEventType = (typeof DATASET_EVENTS)[number];

type DatasetEvents = {
  addEventListener: (type: DatasetEventType, listener: (event: Event) => void) => void;
  close: () => void;
};

// Browsers allow six HTTP/1.1 connections per host and each EventSource holds one until closed.
// One tab per dataset holds the stream and relays its events to the other tabs on that dataset,
// so a tab adds a connection only for a dataset no other tab has open.
export function subscribeDatasetEvents(dataset: string): DatasetEvents {
  const target = new EventTarget();
  const dispatch = (type: string, data: string) => target.dispatchEvent(new MessageEvent(type, { data }));
  const closed = new AbortController();
  let source: EventSource | null = null;
  const openStream = (relay: (type: string, data: string) => void) => {
    const stream = new EventSource(`/api/v1/datasets/${dataset}/events`);
    for (const type of DATASET_EVENTS) {
      stream.addEventListener(type, (event) => relay(type, (event as MessageEvent<string>).data));
    }
    source = stream;
  };
  const addEventListener = (type: DatasetEventType, listener: (event: Event) => void) =>
    target.addEventListener(type, listener);
  const closeStream = () => {
    closed.abort();
    source?.close();
  };

  // Web Locks need a secure context, which excludes plain HTTP on a non-loopback host.
  if (!("locks" in navigator) || typeof BroadcastChannel === "undefined") {
    openStream(dispatch);
    return { addEventListener, close: closeStream };
  }

  const name = `debrief-events:${dataset}`;
  const channel = new BroadcastChannel(name);
  channel.onmessage = (event: MessageEvent<{ type: string; data: string }>) => dispatch(event.data.type, event.data.data);
  navigator.locks
    .request(name, { signal: closed.signal }, () => {
      // Aborting after the grant does not reject the request, so close() may already have run.
      if (closed.signal.aborted) return;
      openStream((type, data) => {
        channel.postMessage({ type, data });
        dispatch(type, data);
      });
      return new Promise<void>((release) => closed.signal.addEventListener("abort", () => release()));
    })
    .catch((error: unknown) => {
      if (closed.signal.aborted) return;
      console.warn(`Could not share the ${dataset} event stream across tabs; opening one for this tab.`, error);
      openStream(dispatch);
    });
  return {
    addEventListener,
    close: () => {
      closeStream();
      channel.close();
    },
  };
}

export const api = {
  getHealth: () =>
    req<{
      status: string;
      storage_uri: string;
      backend: "sqlite" | "datafusion";
      inference_ready: boolean;
      inference_provider: string | null;
      inference_model: string;
    }>("/api/health"),

  listDatasets: () => req<{ datasets: Array<{ slug: string; trace_count: number; note_count: number; axial_code_count: number }> }>("/d.json"),

  seedDemo: (dataset: string) =>
    req<{ dataset: string; imported_traces: number }>(`/api/v1/datasets/${dataset}/seed-demo`, { method: "POST" }),

  importWildClaw: (dataset: string, runs?: string[], maxTasksPerRun = 20) =>
    req<{ dataset: string; imported_traces: number; imported_spans: number; runs: string[] }>(
      `/api/v1/datasets/${dataset}/import-wildclaw`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          runs: runs ?? ["openclaw-qwen3.8-27b", "openclaw-claude-fable-5", "openclaw-gpt-5.6-sol"],
          max_tasks_per_run: maxTasksPerRun,
        }),
      },
    ),

  importFiles: async (dataset: string, files: File[], scrubSecrets = true) => {
    const fd = new FormData();
    for (const f of files) {
      fd.append("files", f);
    }
    return req<{
      files_processed: number;
      formats: string[];
      imported_traces: number;
      skipped_duplicates: number;
      imported_spans: number;
    }>(`/api/v1/datasets/${dataset}/import?scrub_secrets=${scrubSecrets}`, { method: "POST", body: fd });
  },

  listTraces: (
    dataset: string,
    params: {
      outcome?: string;
      model?: string;
      axial_code?: string;
      open_code_state?: string;
      review_status?: string;
      q?: string;
    },
    signal?: AbortSignal,
  ) => {
    const sp = new URLSearchParams();
    if (params.outcome && params.outcome !== "all") sp.set("outcome", params.outcome);
    if (params.model && params.model !== "all") sp.set("model", params.model);
    if (params.axial_code && params.axial_code !== "all") sp.set("axial_code", params.axial_code);
    if (params.open_code_state && params.open_code_state !== "all") sp.set("open_code_state", params.open_code_state);
    if (params.review_status && params.review_status !== "all") sp.set("review_status", params.review_status);
    if (params.q?.trim()) sp.set("q", params.q.trim());
    const qs = sp.toString();
    return req<TraceListResponse>(`/d/${dataset}/traces.json${qs ? `?${qs}` : ""}`, { signal });
  },

  recordTraceView: (dataset: string, traceId: string) =>
    req<{ trace_id: string; human_views: number }>(`/api/v1/datasets/${dataset}/traces/${traceId}/view`, {
      method: "POST",
    }),

  reviewOpenCodes: (
    dataset: string,
    body: { trace_ids?: string[]; raw_code?: string; status: "accepted" | "dismissed" | "ai_draft" },
  ) =>
    req<{ updated: number; status: string }>(`/api/v1/datasets/${dataset}/codes/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ trace_ids: body.trace_ids ?? [], raw_code: body.raw_code ?? null, status: body.status }),
    }),

  getTrace: (dataset: string, traceId: string, signal?: AbortSignal) =>
    req<TraceDetail>(`/d/${dataset}/traces/${traceId}.json`, { signal }),

  compareTraces: (dataset: string, leftId: string, rightId: string) =>
    req<ComparePayload>(`/d/${dataset}/compare/${leftId}/${rightId}.json`),

  runSemanticDivergence: (dataset: string, leftId?: string, rightId?: string) => {
    const sp = new URLSearchParams();
    if (leftId) sp.set("left_id", leftId);
    if (rightId) sp.set("right_id", rightId);
    return req<{ comparisons: Array<{ divergence_summary: string }> }>(
      `/api/v1/datasets/${dataset}/compare/divergence?${sp.toString()}`,
      { method: "POST" },
    );
  },

  listAnnotations: (dataset: string, signal?: AbortSignal) =>
    req<{ annotations: AnnotationItem[] }>(`/d/${dataset}/annotations.json`, { signal }),

  addAnnotation: (dataset: string, traceId: string, noteText: string, turnNumber = 0) =>
    req<AnnotationItem>(`/api/v1/datasets/${dataset}/annotations`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ trace_id: traceId, note_text: noteText, turn_number: turnNumber }),
    }),

  deleteAnnotation: (dataset: string, annotationId: string) =>
    req<{ deleted: boolean }>(`/api/v1/datasets/${dataset}/annotations/${annotationId}`, { method: "DELETE" }),

  promptPreview: (dataset: string) =>
    req<{ instruction_text: string; compiled_sql: string; explain: { estimated_wall_s: number; estimated_usd: number; model: string } }>(
      `/api/v1/datasets/${dataset}/prompt-preview`,
    ),

  startOpenCoding: (dataset: string, runType: "open_code_uncoded" | "open_code_refresh" = "open_code_uncoded") =>
    req<{ run_id: string }>(`/api/v1/datasets/${dataset}/runs`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ run_type: runType }),
    }),

  getActiveRun: (dataset: string) =>
    req<{
      active_run: {
        run_id: string;
        run_type: string;
        status: string;
        completed_rows: number;
        total_rows: number;
        phase?: string;
        sql_text?: string;
        metrics?: {
          wall_s?: number;
          fresh_tokens?: number;
          cached_tokens?: number;
          usd_per_query?: number;
          backend?: string;
          model?: string;
        };
      } | null;
    }>(`/api/v1/datasets/${dataset}/runs/active`),

  cancelRun: (dataset: string) =>
    req<{ cancelled_query_id: string | null }>(`/api/v1/datasets/${dataset}/runs/cancel`, {
      method: "POST",
    }),

  listOpenCodes: (dataset: string, signal?: AbortSignal) =>
    req<{ open_codes: OpenCodeSummary[] }>(`/d/${dataset}/open-codes.json`, { signal }),

  clearOpenCodes: (dataset: string, onlyAiDrafts = false) =>
    req<{ cleared: number; only_ai_drafts: boolean }>(
      `/api/v1/datasets/${dataset}/open-codes?only_ai_drafts=${onlyAiDrafts}`,
      { method: "DELETE" },
    ),

  listAxialCodes: (dataset: string) =>
    req<{ axial_codes: AxialCodeItem[] }>(`/d/${dataset}/axial-codes.json`),

  proposeAxialCodes: (dataset: string) =>
    req<{ axial_codes: AxialCodeItem[] }>(`/api/v1/datasets/${dataset}/axial-codes/propose`, { method: "POST" }),

  updateAxialCode: (dataset: string, id: string, patch: { name?: string; definition?: string; status?: string }) =>
    req<AxialCodeItem>(`/api/v1/datasets/${dataset}/axial-codes/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    }),

  mergeAxialCodes: (dataset: string, sourceIds: string[]) =>
    req<AxialCodeItem>(`/api/v1/datasets/${dataset}/axial-codes/merge`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source_ids: sourceIds }),
    }),

  applyAxialCodes: (dataset: string) =>
    req<{ links_written: number }>(`/api/v1/datasets/${dataset}/axial-codes/apply`, { method: "POST" }),

  deleteAxialCode: (dataset: string, id: string) =>
    req<{ deleted: boolean; axial_code_id: string }>(`/api/v1/datasets/${dataset}/axial-codes/${id}`, {
      method: "DELETE",
    }),

  clearAxialCodes: (dataset: string) =>
    req<{ deleted_axial_codes: number; deleted_links: number }>(`/api/v1/datasets/${dataset}/axial-codes`, {
      method: "DELETE",
    }),

  getCharts: (dataset: string) =>
    req<{ dataset: string; charts: Record<string, ChartSpec> }>(`/d/${dataset}/charts.json`),

  listPinnedCharts: (dataset: string) =>
    req<{ dataset: string; pinned_charts: PinnedChart[] }>(`/d/${dataset}/dashboard.json`),

  pinChart: (
    dataset: string,
    body: { title: string; description?: string; sql?: string; mosaic_spec: Record<string, unknown>; slug?: string },
  ) =>
    req<PinnedChart>(`/api/v1/datasets/${dataset}/charts/pin`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),

  unpinChart: (dataset: string, slug: string) =>
    req<{ deleted: boolean }>(`/api/v1/datasets/${dataset}/charts/${slug}`, { method: "DELETE" }),

  agentStatus: () => req<{ claude_cli_available: boolean; claude_path: string | null; mcp_available: boolean }>("/api/v1/agent/status"),
};

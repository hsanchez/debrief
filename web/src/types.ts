export interface TimelineSegment {
  turn: number;
  kind: "normal" | "tool" | "error" | "evidence";
  width: number;
  label: string;
}

export interface TraceAxialLink {
  axial_code_id: string;
  slug: string;
  name: string;
  confidence?: number;
  evidence_turn?: number;
  evidence_quote?: string;
}

type OpenCodeState = "coded" | "uncoded" | "no_issue" | "review_unavailable";
type TraceReviewStatus = Exclude<OpenCodeState, "coded"> | "accepted" | "ai_draft" | "stale";

export interface TraceListRow {
  trace_id: string;
  external_id: string;
  task_id: string;
  model: string;
  outcome: string;
  reward?: number | null;
  duration_ms: number;
  turn_count: number;
  tool_error_count: number;
  summary: string;
  metadata?: Record<string, unknown>;
  span_timeline: TimelineSegment[];
  open_code_state: OpenCodeState;
  open_code: string | null;
  open_code_pass: "latest" | "older" | null;
  open_code_explanation: string;
  review_status: TraceReviewStatus;
  human_views: number;
  ai_review_count: number;
  evidence_turn: number | null;
  axial_codes: TraceAxialLink[];
  note_count: number;
}

export interface TraceListResponse {
  dataset: string;
  total_dataset_traces: number;
  total_count: number;
  filters: {
    outcome: Array<{ value: string; count: number }>;
    model: Array<{ value: string; count: number }>;
    open_code_state: Array<{ value: string; count: number }>;
    review_status: Array<{ value: string; count: number }>;
    axial_codes: Array<{ axial_code_id: string; slug: string; name: string; count: number }>;
    axial_none_count: number;
  };
  rows: TraceListRow[];
}

export interface SpanItem {
  span_id: string;
  turn_number: number;
  seq: number;
  kind: string;
  name: string;
  content: string;
  args_json: string;
  exit_code: number;
  is_error: boolean;
}

export interface TurnItem {
  turn: number;
  role: string;
  kind: "normal" | "tool" | "error" | "evidence";
  is_evidence: boolean;
  evidence_label?: string;
  evidence_explanation?: string;
  has_error: boolean;
  spans: SpanItem[];
}

export interface AnnotationItem {
  annotation_id: string;
  trace_id: string;
  turn_number: number;
  note_text: string;
  suggested_code: string;
  created_at: string;
}

export interface TraceDetail {
  trace_id: string;
  task_id: string;
  model: string;
  outcome: string;
  reward?: number | null;
  duration_ms: number;
  tokens_in: number;
  tokens_out: number;
  cost_usd: number;
  turn_count: number;
  tool_error_count: number;
  summary: string;
  metadata?: Record<string, unknown>;
  span_timeline: TimelineSegment[];
  open_code_state: OpenCodeState;
  open_code: string | null;
  open_code_pass: "latest" | "older" | null;
  open_code_explanation: string;
  review_status: TraceReviewStatus;
  human_views: number;
  ai_review_count: number;
  evidence_turn: number | null;
  axial_codes: TraceAxialLink[];
  annotations: AnnotationItem[];
  turns: TurnItem[];
  compare_candidates: Array<{ trace_id: string; model: string; outcome: string; duration_ms: number }>;
}

export interface ComparePayload {
  dataset: string;
  left: TraceDetail;
  right: TraceDetail;
  structural_div_turn: number;
  semantic_divergence: string | null;
  semantic_div_turn: number;
}

export interface AxialCodeItem {
  axial_code_id: string;
  slug: string;
  name: string;
  definition: string;
  open_codes: string[];
  status: "active" | "candidate" | "merged" | "archived";
  proposed_by: string;
  trace_count: number;
  trace_ids: string[];
}

export interface OpenCodeHit {
  trace_id: string;
  turn: number | null;
}

export interface OpenCodeSummary {
  raw_code: string;
  count: number;
  accepted_count?: number;
  sample_trace_id: string;
  sample_turn: number | null;
  sample_explanation: string;
  trace_ids?: string[];
  hits?: OpenCodeHit[];
}

export interface ChartSpec {
  id: string;
  title: string;
  type: "horizontal_bar" | "grouped_bar" | "line";
  x_label: string;
  y_label: string;
  value_suffix?: string;
  sql: string;
  categories: string[];
  series: Array<{ name: string; data: number[]; tone?: string }>;
  annotations: Array<{ value: number; label: string; tone?: string }>;
  mosaic_spec?: Record<string, unknown>;
}

export interface PinnedChart {
  slug: string;
  title: string;
  description: string;
  sql: string;
  mosaic_spec: Record<string, unknown>;
  created_at: string;
}
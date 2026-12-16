import { useEffect, useRef, useState } from "react";
import type { Coordinator } from "@uwdata/mosaic-core";
import type { Spec } from "@uwdata/mosaic-spec";

/** Normalize bar chart specs so numeric-looking categorical labels use explicit band scales (suppressing Observable Plot's ⚠️ warning), stack consistently, and include a color legend when fill maps to a data field. */
function normalizeSpec(raw: Record<string, unknown>): Record<string, unknown> {
  if (!Array.isArray(raw.plot)) return raw;
  const entries = raw.plot as Array<Record<string, unknown>>;
  let hasBarY = false;
  let hasBarX = false;
  let hasLegend = false;
  let hasColorField = false;

  const nextEntries = entries.map((entry) => {
    if (typeof entry.legend === "string") {
      hasLegend = true;
      return entry;
    }
    if (entry.mark === "barY") hasBarY = true;
    if (entry.mark === "barX") hasBarX = true;

    const fill = typeof entry.fill === "string" ? entry.fill : null;
    const isColorField = Boolean(
      fill &&
        (Array.isArray(entry.data)
          ? entry.data.length > 0 &&
            typeof entry.data[0] === "object" &&
            entry.data[0] !== null &&
            fill in (entry.data[0] as Record<string, unknown>)
          : !fill.startsWith("#") && !fill.startsWith("rgb") && !fill.startsWith("var(")),
    );
    if (isColorField) hasColorField = true;

    if (isColorField && fill && Array.isArray(entry.data)) {
      const sorted = [...(entry.data as Array<Record<string, unknown>>)].sort((a, b) =>
        String(a?.[fill] ?? "").localeCompare(String(b?.[fill] ?? "")),
      );
      return { ...entry, data: sorted };
    }
    return entry;
  });

  const next: Record<string, unknown> = {
    ...raw,
    plot: hasColorField && !hasLegend ? [...nextEntries, { legend: "color" }] : nextEntries,
  };
  if (hasBarY && next.xScale === undefined) next.xScale = "band";
  if (hasBarX && next.yScale === undefined) next.yScale = "band";
  return next;
}

/** Renders a live interactive cross-filtered Mosaic specification backed by our LanceDB/DuckDB Arrow IPC endpoint. */
export function MosaicChart({
  dataset,
  spec,
  onFilterChange,
}: {
  dataset: string;
  spec: Record<string, unknown>;
  onFilterChange?: (activeSummary: string | null) => void;
}) {
  const hostRef = useRef<HTMLDivElement>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [resetKey, setResetKey] = useState(0);
  const [filterText, setFilterText] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    let coordinator: Coordinator | undefined;
    const el = hostRef.current;
    if (!el) return;

    setLoading(true);
    setError(null);
    setFilterText(null);
    onFilterChange?.(null);
    el.innerHTML = "";

    const run = async () => {
      try {
        const { Coordinator, RestConnector, astToDOM, parseSpec, createAPIContext } = await import("./mosaicRuntime");
        if (cancelled) return;

        coordinator = new Coordinator(
          new RestConnector({
            uri: `/api/v1/datasets/${dataset}/mosaic`,
            method: "POST",
          }),
          { preagg: { enabled: false } },
        );
        const api = createAPIContext({ coordinator });
        const ast = parseSpec(normalizeSpec(spec) as unknown as Spec);
        const { element, params } = await astToDOM(ast, { api });
        if (cancelled) {
          coordinator.clear();
          return;
        }
        el.innerHTML = "";
        el.appendChild(element);

        for (const param of params.values()) {
          if (param && typeof (param as { addEventListener?: unknown }).addEventListener === "function") {
            (param as { addEventListener: (e: string, cb: () => void) => void }).addEventListener(
              "value",
              () => {
                const clauses = (param as { clauses?: Array<{ predicate?: unknown; value?: unknown }> }).clauses ?? [];
                const active = clauses
                  .map((c) => {
                    if (c.predicate) return String(c.predicate);
                    if (c.value !== undefined && c.value !== null) return String(c.value);
                    return "";
                  })
                  .filter(Boolean);
                const summary = active.length > 0 ? active.join(" AND ") : null;
                setFilterText(summary);
                onFilterChange?.(summary);
              },
            );
          }
        }
        setLoading(false);
      } catch (err) {
        coordinator?.clear();
        if (!cancelled) {
          setError(err instanceof Error ? err.message : String(err));
          setLoading(false);
        }
      }
    };

    void run();
    return () => {
      cancelled = true;
      coordinator?.clear();
    };
  }, [dataset, JSON.stringify(spec), resetKey]);

  return (
    <div>
      {filterText && (
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 10,
            marginBottom: 10,
            padding: "5px 10px",
            background: "var(--crimson-soft)",
            border: "1px solid var(--crimson-tint)",
            borderRadius: 4,
            fontSize: 12,
          }}
        >
          <span className="mono" style={{ color: "var(--crimson)" }}>
            Cross-filter: {filterText}
          </span>
          <button
            className="btn btn-sm btn-ghost"
            style={{ marginLeft: "auto", height: 22 }}
            onClick={() => setResetKey((k) => k + 1)}
          >
            Reset filter
          </button>
        </div>
      )}
      {loading && (
        <div className="mono muted" style={{ fontSize: 11.5, padding: "8px 0" }}>
          Loading chart…
        </div>
      )}
      {error && (
        <div className="callout" style={{ fontSize: 12 }}>
          Chart error: {error}
        </div>
      )}
      <div ref={hostRef} style={{ overflowX: "auto" }} />
    </div>
  );
}

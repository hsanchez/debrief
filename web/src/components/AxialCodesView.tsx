import { useEffect, useState } from "react";
import { api } from "../api";
import type { AxialCodeItem, ChartSpec } from "../types";
import { MosaicChart } from "./MosaicChart";
import { SimpleChart } from "./SimpleChart";

export function AxialCodesView({
  dataset,
  totalTraces,
  onJumpToAxialFilter,
}: {
  dataset: string;
  totalTraces: number | undefined;
  onJumpToAxialFilter: (slug: string) => void;
}) {
  const [items, setItems] = useState<AxialCodeItem[]>([]);
  const [charts, setCharts] = useState<Record<string, ChartSpec>>({});
  const [selected, setSelected] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [banner, setBanner] = useState<string | null>(null);

  const load = async () => {
    const [ax, ch] = await Promise.all([api.listAxialCodes(dataset), api.getCharts(dataset)]);
    setItems(ax.axial_codes);
    setCharts(ch.charts);
  };

  useEffect(() => {
    void load();
  }, [dataset]);

  const handlePropose = async () => {
    setBusy(true);
    try {
      await api.proposeAxialCodes(dataset);
      setBanner("Grouped your open codes into candidate axial codes below. Accept or merge them, then tag all traces.");
      await load();
    } finally {
      setBusy(false);
    }
  };

  const handleAccept = async (id: string) => {
    await api.updateAxialCode(dataset, id, { status: "active" });
    await load();
  };

  const handleMerge = async () => {
    if (selected.length < 2) return;
    setBusy(true);
    try {
      await api.mergeAxialCodes(dataset, selected);
      setSelected([]);
      setBanner("Merged selected axial codes and remapped tagged traces.");
      await load();
    } finally {
      setBusy(false);
    }
  };

  const handleTagAll = async () => {
    setBusy(true);
    try {
      const res = await api.applyAxialCodes(dataset);
      setBanner(
        `Tagged all ${totalTraces} traces using the active axial code definitions (${res.links_written} trace tags written).`,
      );
      await load();
    } finally {
      setBusy(false);
    }
  };

  const handleDeleteOne = async (id: string, name: string) => {
    setBusy(true);
    try {
      await api.deleteAxialCode(dataset, id);
      setSelected((prev) => prev.filter((x) => x !== id));
      setBanner(`Deleted axial code "${name}".`);
      await load();
    } finally {
      setBusy(false);
    }
  };

  const handleClearAll = async () => {
    if (items.length === 0) return;
    if (!window.confirm(`Clear all ${items.length} axial codes and their trace tags in "${dataset}"?`)) return;
    setBusy(true);
    try {
      const res = await api.clearAxialCodes(dataset);
      setSelected([]);
      setBanner(`Cleared ${res.deleted_axial_codes} axial codes and ${res.deleted_links} trace tags.`);
      await load();
    } finally {
      setBusy(false);
    }
  };

  const traceCountLoading = totalTraces === undefined;
  const traceActionBlocker = traceCountLoading ? "Trace count is loading" : "Upload traces first";
  const hasTraces = (totalTraces ?? 0) > 0;
  const emptyStateMessage = traceCountLoading
    ? "Loading traces…"
    : "No traces yet. Upload traces to group axial codes and view breakdowns.";
  const breakdown = charts["model-breakdown"]?.mosaic_spec;
  const axialCounts = charts["axial-counts"];
  const activeCount = items.filter((i) => i.status === "active").length;
  const tagActionBlocker = !hasTraces ? traceActionBlocker : (
    activeCount === 0 ? "Group and accept at least one axial code before tagging traces" : null
  );
  const uniqueTaggedTraces = new Set(items.filter((i) => i.status === "active").flatMap((i) => i.trace_ids)).size;

  return (
    <div>
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 10,
          flexWrap: "wrap",
          marginBottom: 14,
        }}
      >
        <span className="mono muted" style={{ fontSize: 12.5 }}>
          <strong style={{ color: "var(--ink-em)" }}>{activeCount} active axial codes</strong> ·{" "}
          {uniqueTaggedTraces} / {totalTraces ?? "—"} traces tagged
        </span>
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <button
            className={items.length === 0 ? "btn btn-sm btn-primary" : "btn btn-sm"}
            disabled={busy || !hasTraces}
            title={hasTraces ? "Reads your current open codes and suggests higher-level axial failure groups" : traceActionBlocker}
            onClick={handlePropose}
          >
            Group open codes
          </button>
          <button className="btn btn-sm" disabled={busy || selected.length < 2} onClick={handleMerge}>
            Merge ({selected.length})
          </button>
          <button
            className={activeCount > 0 ? "btn btn-sm btn-primary" : "btn btn-sm"}
            disabled={busy || tagActionBlocker !== null}
            title={tagActionBlocker ?? "Analyzes every trace using the active axial code definitions below"}
            onClick={handleTagAll}
          >
            {traceCountLoading ? "Tag traces" : `Tag all ${totalTraces} traces`}
          </button>
          {items.length > 0 && (
            <button
              className="btn btn-sm btn-ghost"
              disabled={busy}
              style={{ color: "var(--crimson)" }}
              title="Delete all axial codes and trace tags for this dataset"
              onClick={() => void handleClearAll()}
            >
              Clear all
            </button>
          )}
        </div>
      </div>

      {banner && (
        <div className="callout success" style={{ marginBottom: 14 }}>
          {banner}
        </div>
      )}

      <table className="data" style={{ marginBottom: 24 }}>
        <thead>
          <tr>
            <th style={{ width: 32 }}></th>
            <th>Axial Code</th>
            <th>Definition</th>
            <th>Open Codes Grouped</th>
            <th>Status</th>
            <th style={{ textAlign: "right" }}>Traces</th>
          </tr>
        </thead>
        <tbody>
          {items.length === 0 && (
            <tr>
              <td colSpan={6} className="muted" style={{ padding: "18px 14px", fontSize: 13 }}>
                {hasTraces ? (
                  <>
                    No axial codes yet. Click <strong>Group open codes</strong> to cluster your open codes into
                    candidate failure themes, accept or merge them, then tag all traces.
                  </>
                ) : emptyStateMessage}
              </td>
            </tr>
          )}
          {items.map((item) => (
            <tr key={item.axial_code_id}>
              <td>
                <input
                  type="checkbox"
                  checked={selected.includes(item.axial_code_id)}
                  onChange={(e) =>
                    setSelected((prev) =>
                      e.target.checked
                        ? [...prev, item.axial_code_id]
                        : prev.filter((x) => x !== item.axial_code_id),
                    )
                  }
                />
              </td>
              <td>
                <div style={{ fontWeight: 600, color: "var(--ink-em)" }}>{item.name}</div>
              </td>
              <td style={{ fontSize: 13 }}>{item.definition}</td>
              <td className="mono muted" style={{ fontSize: 12 }}>
                {item.open_codes.join(", ") || "—"}
              </td>
              <td>
                {item.status === "candidate" ? (
                  <button
                    className="btn btn-sm btn-primary"
                    onClick={() => handleAccept(item.axial_code_id)}
                  >
                    Accept
                  </button>
                ) : (
                  <span className="chip active chip-static">active</span>
                )}
              </td>
              <td style={{ textAlign: "right", whiteSpace: "nowrap" }}>
                <button
                  className="btn btn-sm btn-ghost mono"
                  onClick={() => onJumpToAxialFilter(item.slug)}
                >
                  {item.trace_count} &rarr;
                </button>
                <button
                  className="btn btn-sm btn-ghost"
                  disabled={busy}
                  title={`Delete "${item.name}"`}
                  style={{ marginLeft: 4, color: "var(--ink-soft)" }}
                  onClick={() => void handleDeleteOne(item.axial_code_id, item.name)}
                >
                  &times;
                </button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>

      {hasTraces && breakdown && (
        <div className="filter-box">
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              flexWrap: "wrap",
              gap: 10,
              marginBottom: 10,
            }}
          >
            <div>
              <h3 className="serif" style={{ margin: 0, fontSize: 16 }}>
                Breakdown by Axial Code, Model &amp; Turn Count
              </h3>
              <div className="muted" style={{ fontSize: 12 }}>
                Click any bar or drag across turn counts to cross-filter all three charts.
              </div>
            </div>
            <div style={{ display: "flex", gap: 14, fontSize: 12 }} className="mono">
              <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                <span style={{ width: 10, height: 10, borderRadius: 2, background: "#c41230", display: "inline-block" }} />
                fail
              </span>
              <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                <span style={{ width: 10, height: 10, borderRadius: 2, background: "#137a45", display: "inline-block" }} />
                pass
              </span>
            </div>
          </div>
          <MosaicChart dataset={dataset} spec={breakdown} />
        </div>
      )}
      {hasTraces && !breakdown && axialCounts && (
        <div className="compare-grid">
          <div className="filter-box">
            <h3 className="serif" style={{ margin: "0 0 10px", fontSize: 16 }}>
              {axialCounts.title}
            </h3>
            <SimpleChart chart={axialCounts} />
          </div>
        </div>
      )}
    </div>
  );
}

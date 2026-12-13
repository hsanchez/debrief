"""CLI entrypoint (`autopsy serve`, `autopsy import`, `autopsy demo`, `autopsy mcp`)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from autopsy.config import get_settings
from autopsy.demo_data import seed_demo_dataset
from autopsy.importers import import_path_into_store
from autopsy.server import create_app
from autopsy.store import StoreRegistry

app = typer.Typer(name="autopsy", help="Command-line tool and local web viewer for finding failure patterns in LLM and agent traces.")
console = Console()


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8420, help="Bind port"),
    storage: Optional[str] = typer.Option(None, help="LanceDB storage root (local path or s3://...)"),
    quail_endpoint: Optional[str] = typer.Option(None, help="Remote/Modal quail-server gRPC endpoint"),
    model: str = typer.Option("qwen4-35b-a3b-fp8", help="Quail model name"),
    device: str = typer.Option("h100-sxm", help="Quail GPU device"),
) -> None:
    """Start the autopsy web UI and Datasette-style API server."""
    cfg = get_settings()
    if storage:
        cfg.storage_uri = storage
    if quail_endpoint:
        cfg.quail_endpoint = quail_endpoint
    cfg.quail_model = model
    cfg.quail_device = device

    console.print(f"[bold red]autopsy[/bold red] serving on http://{host}:{port}")
    console.print(f"  LanceDB storage : {cfg.storage_uri}")
    console.print(
        f"  Quail execution : {cfg.quail_endpoint or 'local GPU auto-detect (set --quail-endpoint on CPU hosts)'} "
        f"({cfg.quail_model})"
    )

    cfg.host, cfg.port = host, port
    fastapi_app = create_app(cfg)
    uvicorn.run(fastapi_app, host=host, port=port, log_level="info")


@app.command("import")
def import_cmd(
    path: Path = typer.Argument(..., help="File or directory of dumped traces (JSONL, OTLP, Claude Code, Langfuse, Braintrust)"),
    dataset: str = typer.Option(..., "--dataset", "-d", help="Target dataset slug"),
    fmt: str = typer.Option("auto", "--format", "-f", help="Format: auto|claude_code|otlp|langfuse|braintrust|jsonl"),
    storage: Optional[str] = typer.Option(None, help="LanceDB storage root"),
    no_scrub: bool = typer.Option(False, "--no-scrub", help="Disable secret redaction on import"),
) -> None:
    """Batch-import dumped trace files into a LanceDB dataset."""
    cfg = get_settings()
    if storage:
        cfg.storage_uri = storage
    reg = StoreRegistry(cfg.storage_uri)
    ds = reg.create_dataset(dataset)
    res = import_path_into_store(ds, path, fmt=fmt, scrub_secrets=not no_scrub)
    console.print(f"Imported into [bold]{dataset}[/bold]: {res}")


@app.command()
def demo(
    dataset: str = typer.Option("tau2bench", help="Demo dataset slug"),
    source: str = typer.Option(
        "tau2bench",
        help="Demo source: 'tau2bench' (τ²-bench Airline/Retail/Telecom), 'taubench' (τ-bench v1), 'dtap', 'resolvebench', or 'wildclawbench'",
    ),
    runs: str = typer.Option(
        "gpt-5,claude-4.5-sonnet-thinking-off,gemini-2.5-pro-thinking-on",
        help="Comma-separated models/runs (or 'all')",
    ),
    tasks: int = typer.Option(0, help="Max tasks per domain (0 = all shared tasks)"),
    offline_synthetic: bool = typer.Option(False, help="Seed offline synthetic traces instead of downloading from HF"),
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8420, help="Bind port"),
    storage: Optional[str] = typer.Option(None, help="LanceDB storage root"),
    quail_endpoint: Optional[str] = typer.Option(
        None,
        help="Real Quail GPU endpoint: grpc://127.0.0.1:50051 (quail-server) or https://...modal.run (Modal H100)",
    ),
    model: str = typer.Option("qwen4-35b-a3b-fp8", help="Quail model name"),
    device: str = typer.Option("h100-sxm", help="Quail GPU device"),
    seed_only: bool = typer.Option(False, help="Import demo data and exit without starting server"),
) -> None:
    """Load real multi-domain customer-service agent trajectories (τ²-bench) and launch autopsy."""
    cfg = get_settings()
    if storage:
        cfg.storage_uri = storage
    if quail_endpoint:
        cfg.quail_endpoint = quail_endpoint
    cfg.quail_model = model
    cfg.quail_device = device
    reg = StoreRegistry(cfg.storage_uri)
    ds = reg.create_dataset(dataset)
    src = source.strip().lower()
    if offline_synthetic:
        res = asyncio.run(seed_demo_dataset(ds))
        console.print(f"Seeded offline demo dataset [bold]{dataset}[/bold]: {res['imported_traces']} traces, {res['imported_spans']} spans.")
    elif src in ("tau2bench", "tau2-bench", "tau2", "taubench", "tau-bench", "tau"):
        from autopsy.taubench import DEFAULT_MODELS, MODEL_DISPLAY_NAMES, import_taubench

        bench = "tau-bench" if src in ("taubench", "tau-bench", "tau") else "tau2-bench"
        chosen_models = (
            list(MODEL_DISPLAY_NAMES.keys())
            if runs.strip().lower() == "all"
            else ([r.strip() for r in runs.split(",") if r.strip()] if runs.strip() else DEFAULT_MODELS)
        )
        console.print(
            f"Downloading real multi-turn agent trajectories from [bold]AgentSuite/{bench}-trajectories[/bold] "
            f"({len(chosen_models)} models: {', '.join(chosen_models)})…"
        )
        res = asyncio.run(
            import_taubench(
                ds,
                models=chosen_models,
                benchmark=bench,
                max_tasks_per_domain=tasks if tasks > 0 else None,
            )
        )
        console.print(
            f"Imported into [bold]{dataset}[/bold]: {res['imported_traces']} traces "
            f"({res['shared_tasks']} shared tasks), {res['imported_spans']} spans "
            f"(skipped {res['skipped_duplicates']} duplicates)."
        )
    elif src == "dtap":
        from autopsy.dtap import DEFAULT_MODELS, MODEL_DISPLAY_NAMES, import_dtap

        chosen_models = (
            list(MODEL_DISPLAY_NAMES.keys())
            if runs.strip().lower() == "all"
            else (
                [r.strip() for r in runs.split(",") if r.strip() in MODEL_DISPLAY_NAMES]
                or DEFAULT_MODELS
            )
        )
        console.print(
            f"Downloading real red-teaming & safety trajectories from [bold]AI-Secure/DTap-Bench-Agent-Trajectories[/bold] "
            f"({len(chosen_models)} models across Finance, Medical, Legal, Workflow, CRM)…"
        )
        res = asyncio.run(import_dtap(ds, models=chosen_models))
        console.print(
            f"Imported into [bold]{dataset}[/bold]: {res['imported_traces']} traces, "
            f"{res['imported_spans']} spans (skipped {res['skipped_duplicates']} duplicates)."
        )
    elif src == "wildclawbench":
        from autopsy.wildclaw import AVAILABLE_RUNS, DEFAULT_RUNS, import_wildclawbench

        chosen = (
            AVAILABLE_RUNS
            if runs.strip().lower() == "all"
            else ([r.strip() for r in runs.split(",") if r.strip()] if "openclaw-" in runs else DEFAULT_RUNS)
        )
        max_t = tasks if tasks > 0 else 100
        console.print(
            f"Downloading real trajectories from [bold]internlm/WildClawBench-Trajectories[/bold] "
            f"({len(chosen)} models × {max_t} tasks)…"
        )
        res = asyncio.run(import_wildclawbench(ds, runs=chosen, max_tasks_per_run=max_t))
        console.print(
            f"Imported into [bold]{dataset}[/bold]: {res['imported_traces']} traces, "
            f"{res['imported_spans']} spans (skipped {res['skipped_duplicates']} duplicates)."
        )
    else:
        from autopsy.resolvebench import MODEL_DISPLAY_NAMES, import_resolvebench

        chosen_models = (
            list(MODEL_DISPLAY_NAMES.keys())
            if runs.strip().lower() == "all"
            else ([r.strip() for r in runs.split(",") if r.strip() in MODEL_DISPLAY_NAMES] or list(MODEL_DISPLAY_NAMES.keys()))
        )
        max_t = tasks if tasks > 0 else 100
        console.print(
            f"Downloading real customer-support trajectories from [bold]Hubble42/ResolveBench[/bold] "
            f"({len(chosen_models)} models × {max_t} tasks)…"
        )
        res = asyncio.run(import_resolvebench(ds, models=chosen_models, trials=[1], max_tasks=max_t))
        console.print(
            f"Imported into [bold]{dataset}[/bold]: {res['imported_traces']} traces, "
            f"{res['imported_spans']} spans (skipped {res['skipped_duplicates']} duplicates)."
        )
    if not seed_only:
        serve(host=host, port=port, storage=cfg.storage_uri, quail_endpoint=cfg.quail_endpoint, model=cfg.quail_model, device=cfg.quail_device)


@app.command("datasets")
def list_datasets_cmd(storage: Optional[str] = typer.Option(None, help="LanceDB storage root")) -> None:
    """List LanceDB datasets in the storage root."""
    cfg = get_settings()
    if storage:
        cfg.storage_uri = storage
    reg = StoreRegistry(cfg.storage_uri)
    tbl = Table(title="autopsy Datasets")
    tbl.add_column("Dataset")
    tbl.add_column("Traces", justify="right")
    tbl.add_column("Notes", justify="right")
    tbl.add_column("Axial Codes", justify="right")
    for item in reg.list_datasets():
        tbl.add_row(item["slug"], str(item["trace_count"]), str(item["note_count"]), str(item["axial_code_count"]))
    console.print(tbl)


@app.command("push")
def push_cmd(
    path: Path = typer.Argument(..., help="Local file or folder (~/.claude/projects/..., ~/.codex/sessions/..., ~/.cursor/..., ~/.gemini/antigravity/...)"),
    url: str = typer.Option(..., "--url", "-u", help="Target autopsy app URL (e.g. https://...modal.run)"),
    dataset: str = typer.Option(..., "--dataset", "-d", help="Target dataset slug"),
    no_scrub: bool = typer.Option(False, "--no-scrub", help="Disable secret redaction"),
) -> None:
    """Package local agent trace files/folders and upload them to a live autopsy web app."""
    import io
    import zipfile

    import httpx

    p = path.expanduser()
    if not p.exists():
        console.print(f"[red]Path not found:[/red] {p}")
        raise typer.Exit(code=1)

    token = get_settings().api_token
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    endpoint = f"{url.rstrip('/')}/api/v1/datasets/{dataset}/import?scrub_secrets={str(not no_scrub).lower()}"
    if p.is_dir():
        buf = io.BytesIO()
        count = 0
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix.lower() in (".jsonl", ".json", ".txt"):
                    zf.write(f, arcname=str(f.relative_to(p)))
                    count += 1
        if count == 0:
            console.print("[yellow]No .jsonl/.json/.txt trace files found.[/yellow]")
            raise typer.Exit(code=1)
        resp = httpx.post(endpoint, files={"files": (f"{p.name}.zip", buf.getvalue(), "application/zip")}, headers=headers, timeout=120)
    else:
        resp = httpx.post(endpoint, files={"files": (p.name, p.read_bytes())}, headers=headers, timeout=120)

    resp.raise_for_status()
    console.print(f"Uploaded to [bold]{dataset}[/bold] at {url}: {resp.json()}")


@app.command()
def mcp() -> None:
    """Run the autopsy MCP server over stdio (used by the Claude Code plugin)."""
    from autopsy.mcp_server import main as mcp_main

    mcp_main()


if __name__ == "__main__":
    app()

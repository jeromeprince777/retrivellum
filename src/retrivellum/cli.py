"""Full Typer CLI interface and offline demonstration for Retrivellum."""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path
from typing import Literal

import typer
from rich.console import Console
from rich.table import Table

from retrivellum.adapters.offline import run_offline_pipeline
from retrivellum.comparison import ComparisonOptions, ComparisonReport, compare_runs
from retrivellum.config import ConfigLoadError, load_run_config_yaml
from retrivellum.datasets import DatasetLoadError, load_dataset_jsonl, validate_dataset
from retrivellum.policies import (
    EXIT_INVALID_CONFIG,
    EXIT_OPERATIONAL_FAILURE,
    GateEvaluationResult,
    PolicyLoadError,
    RegressionPolicy,
    evaluate_quality_gate,
    load_policy_yaml,
)
from retrivellum.reporters import (
    render_comparison_terminal,
    render_json_report,
    render_markdown_report,
    render_query_explanation_terminal,
    write_html_report,
    write_json_report,
    write_markdown_report,
)
from retrivellum.schemas.dataset import EvaluationCase
from retrivellum.schemas.trace import RunTrace
from retrivellum.security.guards import SecurityGuardError
from retrivellum.storage import HistoryStore
from retrivellum.traces import TraceLoadError, load_run_trace, save_run_trace
from retrivellum.version import __version__

app = typer.Typer(
    name="retrivellum",
    help="Every retrieval change. Explained. RAG regression testing and evidence-alignment CLI.",
    no_args_is_help=True,
)
dataset_app = typer.Typer(help="Validate and inspect evaluation datasets.", no_args_is_help=True)
app.add_typer(dataset_app, name="dataset")

_DEFAULT_POLICY_YAML = """version: 1

comparison:
  require_matching_dataset: true
  require_matching_corpus: true
  minimum_case_coverage: 0.95

metrics:
  recall_at_5:
    direction: higher
    max_absolute_drop: 0.03

  mrr:
    direction: higher
    max_absolute_drop: 0.05

  evidence_coverage:
    direction: higher
    max_absolute_drop: 0.02

  p95_latency_ms:
    direction: lower
    max_relative_increase: 0.20

critical_cases:
  tags:
    - critical
  fail_on_evidence_loss: true

gate:
  fail_on_inconclusive: true
"""


def _bundled_synthetic_paths() -> tuple[Path, Path]:
    data_root = resources.files("retrivellum.data").joinpath("synthetic")
    return Path(str(data_root.joinpath("dataset.jsonl"))), Path(
        str(data_root.joinpath("corpus.jsonl"))
    )


def _load_cases_optional(dataset_path: Path | None) -> list[EvaluationCase] | None:
    if dataset_path is None:
        return None
    try:
        return load_dataset_jsonl(dataset_path)
    except (FileNotFoundError, SecurityGuardError, DatasetLoadError) as exc:
        typer.echo(f"Dataset error: {exc}", err=True)
        raise typer.Exit(code=EXIT_INVALID_CONFIG) from exc


def _load_comparison_or_compute(
    *,
    comparison: Path | None,
    baseline: Path | None,
    candidate: Path | None,
    dataset: Path | None,
    allow_corpus_change: bool = False,
) -> ComparisonReport:
    if comparison is not None:
        try:
            raw = json.loads(comparison.read_text(encoding="utf-8"))
            payload = raw["comparison"] if isinstance(raw, dict) and "comparison" in raw else raw
            return ComparisonReport.model_validate(payload)
        except Exception as exc:
            typer.echo(f"Invalid comparison file '{comparison}': {exc}", err=True)
            raise typer.Exit(code=EXIT_INVALID_CONFIG) from exc

    if baseline is None or candidate is None:
        typer.echo(
            "Provide either --comparison <file.json> or both baseline and candidate trace files.",
            err=True,
        )
        raise typer.Exit(code=EXIT_INVALID_CONFIG)

    try:
        base_trace = load_run_trace(baseline)
        cand_trace = load_run_trace(candidate)
    except (FileNotFoundError, SecurityGuardError, TraceLoadError) as exc:
        typer.echo(f"Trace load error: {exc}", err=True)
        raise typer.Exit(code=EXIT_INVALID_CONFIG) from exc

    cases = _load_cases_optional(dataset)
    opts = ComparisonOptions(
        allow_corpus_change=allow_corpus_change,
        require_matching_corpus=not allow_corpus_change,
    )
    return compare_runs(base_trace, cand_trace, cases, options=opts)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"retrivellum {__version__}")
        raise typer.Exit(code=0)


@app.callback()
def root_options(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show the Retrivellum version and exit.",
    ),
) -> None:
    """Retrivellum CLI root command."""


@app.command("init")
def init_cmd(
    directory: Path = typer.Option(Path("."), "--dir", help="Target directory for policy config."),
    force: bool = typer.Option(False, "--force", help="Overwrite existing retrivellum.yaml."),
) -> None:
    """Initialize a starter retrivellum.yaml policy configuration."""
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "retrivellum.yaml"
    if target.exists() and not force:
        typer.echo(f"Config already exists at {target}. Use --force to overwrite.", err=True)
        raise typer.Exit(code=EXIT_INVALID_CONFIG)
    target.write_text(_DEFAULT_POLICY_YAML, encoding="utf-8")
    typer.echo(f"Initialized Retrivellum policy config at {target}")


@dataset_app.command("validate")
def dataset_validate_cmd(
    dataset_path: Path = typer.Argument(..., help="Path to evaluation dataset JSONL file."),
    corpus: Path | None = typer.Option(
        None, "--corpus", "-c", help="Optional corpus JSONL file for offset verification."
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON validation result."),
) -> None:
    """Validate a JSONL evaluation dataset against schema and optional corpus offsets."""
    result = validate_dataset(dataset_path, corpus_path=corpus)
    if json_output:
        typer.echo(result.model_dump_json(indent=2))
    else:
        console = Console()
        status = "[green]VALID[/green]" if result.valid else "[red]INVALID[/red]"
        console.print(
            f"Dataset {status}: {len(result.cases)} valid case(s), "
            f"{len(result.errors)} error(s), {len(result.warnings)} warning(s)."
        )
        for issue in result.issues:
            loc = f"line {issue.line_number}" if issue.line_number else "file"
            qid = f" ({issue.query_id})" if issue.query_id else ""
            console.print(
                f"  [{issue.severity.upper()}] {loc}{qid} [{issue.code}]: {issue.message}"
            )
    if not result.valid:
        raise typer.Exit(code=EXIT_INVALID_CONFIG)


@app.command("run")
def run_cmd(
    config: Path = typer.Option(..., "--config", "-c", help="Path to pipeline run YAML config."),
    output: Path | None = typer.Option(None, "--output", "-o", help="Output RunTrace JSON path."),
    json_output: bool = typer.Option(False, "--json", help="Print RunTrace JSON to stdout."),
) -> None:
    """Execute a configured offline/reference RAG pipeline run and write trace JSON."""
    try:
        cfg = load_run_config_yaml(config)
    except ConfigLoadError as exc:
        typer.echo(f"Invalid configuration: {exc}", err=True)
        raise typer.Exit(code=EXIT_INVALID_CONFIG) from exc

    try:
        trace = run_offline_pipeline(cfg)
    except (FileNotFoundError, SecurityGuardError, DatasetLoadError, ValueError) as exc:
        typer.echo(f"Pipeline execution error: {exc}", err=True)
        raise typer.Exit(code=EXIT_OPERATIONAL_FAILURE) from exc

    dest = output or cfg.output_path
    if dest is not None:
        save_run_trace(trace, dest)
        if not json_output:
            typer.echo(f"Saved run '{trace.run_id}' ({len(trace.queries)} queries) to {dest}")
    if json_output:
        typer.echo(trace.model_dump_json(indent=2))


@app.command("import")
def import_cmd(
    traces_path: Path = typer.Argument(..., help="Path to JSON or JSONL trace file."),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Normalized RunTrace JSON path."
    ),
    run_id: str | None = typer.Option(None, "--run-id", help="Override run_id on imported trace."),
    json_output: bool = typer.Option(False, "--json", help="Print normalized RunTrace JSON."),
) -> None:
    """Import and validate external JSON/JSONL traces into canonical RunTrace format."""
    try:
        trace: RunTrace = load_run_trace(traces_path, run_id=run_id)
    except (FileNotFoundError, SecurityGuardError, TraceLoadError) as exc:
        typer.echo(f"Trace import error: {exc}", err=True)
        raise typer.Exit(code=EXIT_INVALID_CONFIG) from exc

    if output is not None:
        save_run_trace(trace, output)
    if json_output:
        typer.echo(trace.model_dump_json(indent=2))
    else:
        typer.echo(
            f"Imported trace '{trace.run_id}' with {len(trace.queries)} queries "
            f"(missing provenance fields: {len(trace.missing_fields)})."
        )


@app.command("compare")
def compare_cmd(
    baseline: Path = typer.Argument(..., help="Baseline RunTrace JSON/JSONL path."),
    candidate: Path = typer.Argument(..., help="Candidate RunTrace JSON/JSONL path."),
    dataset: Path | None = typer.Option(
        None, "--dataset", "-d", help="Evaluation dataset JSONL path."
    ),
    output: Path | None = typer.Option(None, "--output", "-o", help="Write ComparisonReport JSON."),
    allow_corpus_change: bool = typer.Option(
        False, "--allow-corpus-change", help="Allow comparing runs across modified corpus versions."
    ),
    save_history: bool = typer.Option(
        False, "--save-history", help="Persist comparison summary to local SQLite history."
    ),
    db_path: Path = typer.Option(
        Path(".retrivellum/history.db"), "--db", help="Path to SQLite history DB."
    ),
    json_output: bool = typer.Option(False, "--json", help="Print machine-readable JSON output."),
) -> None:
    """Compare baseline and candidate runs across metrics, evidence alignment, and diagnostics."""
    report = _load_comparison_or_compute(
        comparison=None,
        baseline=baseline,
        candidate=candidate,
        dataset=dataset,
        allow_corpus_change=allow_corpus_change,
    )
    if save_history:
        HistoryStore(db_path).record_comparison(report)
    if output is not None:
        write_json_report(output, report)
    if json_output:
        typer.echo(render_json_report(report))
    else:
        render_comparison_terminal(report)


@app.command("explain")
def explain_cmd(
    query: str = typer.Option(..., "--query", "-q", help="Query ID to explain."),
    comparison: Path | None = typer.Option(
        None, "--comparison", help="Precomputed comparison JSON."
    ),
    baseline: Path | None = typer.Option(None, "--baseline", "-b", help="Baseline trace path."),
    candidate: Path | None = typer.Option(None, "--candidate", "-c", help="Candidate trace path."),
    dataset: Path | None = typer.Option(None, "--dataset", "-d", help="Dataset JSONL path."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON explanation."),
) -> None:
    """Explain evidence alignment, ranking shifts, and stage diagnostics for a single query."""
    report = _load_comparison_or_compute(
        comparison=comparison,
        baseline=baseline,
        candidate=candidate,
        dataset=dataset,
    )
    match = next((q for q in report.per_query if q.query_id == query), None)
    if match is None:
        typer.echo(f"Query '{query}' not found in comparison.", err=True)
        raise typer.Exit(code=EXIT_INVALID_CONFIG)
    if json_output:
        typer.echo(match.model_dump_json(indent=2))
    else:
        render_query_explanation_terminal(match)


@app.command("report")
def report_cmd(
    format_name: Literal["html", "markdown", "json", "terminal"] = typer.Option(
        "html", "--format", "-f", help="Report format: html, markdown, json, or terminal."
    ),
    comparison: Path | None = typer.Option(
        None, "--comparison", help="Precomputed comparison JSON."
    ),
    baseline: Path | None = typer.Option(None, "--baseline", "-b", help="Baseline trace path."),
    candidate: Path | None = typer.Option(None, "--candidate", "-c", help="Candidate trace path."),
    dataset: Path | None = typer.Option(None, "--dataset", "-d", help="Dataset JSONL path."),
    policy: Path | None = typer.Option(None, "--policy", "-p", help="Optional policy YAML."),
    output: Path | None = typer.Option(None, "--output", "-o", help="Output file path."),
    no_redact: bool = typer.Option(False, "--no-redact", help="Disable secret/PII redaction."),
) -> None:
    """Generate standalone HTML, Markdown, JSON, or terminal reports."""
    report = _load_comparison_or_compute(
        comparison=comparison,
        baseline=baseline,
        candidate=candidate,
        dataset=dataset,
    )
    gate_res: GateEvaluationResult | None = None
    if policy is not None:
        try:
            loaded_policy = load_policy_yaml(policy)
        except PolicyLoadError as exc:
            typer.echo(f"Invalid policy: {exc}", err=True)
            raise typer.Exit(code=EXIT_INVALID_CONFIG) from exc
        gate_res = evaluate_quality_gate(report, loaded_policy)

    redact = not no_redact
    if format_name == "terminal":
        render_comparison_terminal(report, gate_res, redact=redact)
        return
    if format_name == "json":
        if output is not None:
            write_json_report(output, report, gate_res)
            typer.echo(f"Wrote JSON report to {output}")
        else:
            typer.echo(render_json_report(report, gate_res))
        return
    if format_name == "markdown":
        if output is not None:
            write_markdown_report(output, report, gate_res, redact=redact)
            typer.echo(f"Wrote Markdown report to {output}")
        else:
            typer.echo(render_markdown_report(report, gate_res, redact=redact))
        return

    dest = output or Path("retrivellum-report.html")
    write_html_report(dest, report, gate_res, redact=redact)
    typer.echo(f"Wrote standalone HTML report to {dest}")


@app.command("gate")
def gate_cmd(
    policy: Path = typer.Option(
        Path("retrivellum.yaml"), "--policy", "-p", help="Path to regression policy YAML."
    ),
    comparison: Path | None = typer.Option(
        None, "--comparison", help="Precomputed comparison JSON."
    ),
    baseline: Path | None = typer.Option(None, "--baseline", "-b", help="Baseline trace path."),
    candidate: Path | None = typer.Option(None, "--candidate", "-c", help="Candidate trace path."),
    dataset: Path | None = typer.Option(None, "--dataset", "-d", help="Dataset JSONL path."),
    report_html: Path | None = typer.Option(
        None, "--report-html", help="Optional path to save standalone HTML report."
    ),
    report_md: Path | None = typer.Option(
        None, "--report-md", help="Optional path to save Markdown summary."
    ),
    save_history: bool = typer.Option(
        False, "--save-history", help="Persist gate verdict to local SQLite history."
    ),
    db_path: Path = typer.Option(
        Path(".retrivellum/history.db"), "--db", help="Path to SQLite history DB."
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON gate verdict."),
) -> None:
    """Evaluate baseline vs. candidate against a YAML quality gate and return CI exit code."""
    try:
        loaded_policy = load_policy_yaml(policy)
    except PolicyLoadError as exc:
        typer.echo(f"Invalid policy configuration: {exc}", err=True)
        raise typer.Exit(code=EXIT_INVALID_CONFIG) from exc

    report = _load_comparison_or_compute(
        comparison=comparison,
        baseline=baseline,
        candidate=candidate,
        dataset=dataset,
        allow_corpus_change=loaded_policy.comparison.allow_corpus_change,
    )
    gate_res = evaluate_quality_gate(report, loaded_policy)
    if save_history:
        HistoryStore(db_path).record_comparison(report, gate_res)

    if report_html is not None:
        write_html_report(report_html, report, gate_res)
    if report_md is not None:
        write_markdown_report(report_md, report, gate_res)

    if json_output:
        typer.echo(render_json_report(report, gate_res))
    else:
        render_comparison_terminal(report, gate_res)

    raise typer.Exit(code=gate_res.exit_code)


@app.command("history")
def history_cmd(
    db_path: Path = typer.Option(
        Path(".retrivellum/history.db"), "--db", help="Path to SQLite evaluation history DB."
    ),
    verdict: str | None = typer.Option(None, "--verdict", help="Filter by verdict (PASS/FAIL)."),
    limit: int = typer.Option(20, "--limit", help="Maximum recent records to display."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON history rows."),
) -> None:
    """Inspect recorded runs and regression verdicts from the local SQLite history store."""
    if not db_path.exists():
        if json_output:
            typer.echo("[]")
        else:
            typer.echo(f"No history database found at {db_path}.")
        return

    try:
        rows_list = HistoryStore(db_path).list_comparisons(limit=limit, verdict=verdict)
    except Exception as exc:
        typer.echo(f"Failed to read history database '{db_path}': {exc}", err=True)
        raise typer.Exit(code=EXIT_OPERATIONAL_FAILURE) from exc

    if json_output:
        typer.echo(json.dumps(rows_list, indent=2))
        return

    if not rows_list:
        typer.echo("No recorded comparisons found in history.")
        return

    table = Table(title="Retrivellum Evaluation History")
    table.add_column("ID")
    table.add_column("Timestamp")
    table.add_column("Baseline")
    table.add_column("Candidate")
    table.add_column("Verdict")
    table.add_column("Coverage")
    for row in rows_list:
        table.add_row(
            str(row.get("id", "")),
            str(row.get("created_at", "")),
            str(row.get("baseline_run_id", "")),
            str(row.get("candidate_run_id", "")),
            str(row.get("verdict", "")),
            str(row.get("case_coverage", "")),
        )
    Console().print(table)


@app.command("demo")
def demo_cmd(
    output_dir: Path = typer.Option(
        Path("."), "--output-dir", "-o", help="Directory where demo artifacts will be written."
    ),
    json_output: bool = typer.Option(False, "--json", help="Print JSON summary to stdout."),
) -> None:
    """Run an end-to-end offline RAG regression demonstration with zero API keys."""
    from retrivellum.config import PipelineRunConfig

    ds_path, corpus_path = _bundled_synthetic_paths()
    output_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = PipelineRunConfig(
        run_id="demo-baseline-hybrid",
        dataset_path=ds_path,
        corpus_path=corpus_path,
        retrieval_strategy="hybrid",
        chunk_size=260,
        chunk_overlap=60,
        top_k=5,
        use_reranker=True,
        rerank_top_k=4,
        max_context_chunks=4,
        prompt_template_version="v1",
    )
    cand_cfg = PipelineRunConfig(
        run_id="demo-candidate-regressed",
        dataset_path=ds_path,
        corpus_path=corpus_path,
        retrieval_strategy="vector",
        chunk_size=120,
        chunk_overlap=15,
        top_k=3,
        use_reranker=True,
        rerank_top_k=2,
        max_context_chunks=2,
        prompt_template_version="v2",
        simulate_reranker_drop_doc="refund-policy",
        simulate_context_truncation=True,
        simulate_latency_multiplier=1.35,
    )

    cases = load_dataset_jsonl(ds_path)
    base_trace = run_offline_pipeline(base_cfg, cases=cases)
    cand_trace = run_offline_pipeline(cand_cfg, cases=cases)

    save_run_trace(base_trace, output_dir / "baseline.json")
    save_run_trace(cand_trace, output_dir / "candidate.json")

    report = compare_runs(base_trace, cand_trace, cases)
    policy = RegressionPolicy.model_validate(
        {
            "version": 1,
            "metrics": {
                "recall_at_5": {"direction": "higher", "max_absolute_drop": 0.03},
                "mrr": {"direction": "higher", "max_absolute_drop": 0.05},
                "evidence_coverage": {"direction": "higher", "max_absolute_drop": 0.02},
                "p95_latency_ms": {"direction": "lower", "max_relative_increase": 0.20},
            },
            "critical_cases": {"tags": ["critical"], "fail_on_evidence_loss": True},
        }
    )
    gate_res = evaluate_quality_gate(report, policy)

    html_path = write_html_report(output_dir / "retrivellum-demo-report.html", report, gate_res)
    write_json_report(output_dir / "comparison.json", report, gate_res)

    if json_output:
        typer.echo(render_json_report(report, gate_res))
    else:
        render_comparison_terminal(report, gate_res)
        typer.echo(f"\nDemo artifacts written to {output_dir.resolve()}:")
        typer.echo(f"  - Standalone HTML report: {html_path}")
        typer.echo(f"  - Baseline / Candidate / Comparison JSON: {output_dir}")


def main() -> None:
    """Console script entry point."""
    app()


if __name__ == "__main__":
    main()

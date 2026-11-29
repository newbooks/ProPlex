"""Typer command line interface for ProPlex."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import textwrap
from dataclasses import asdict
from pathlib import Path
from stat import S_ISDIR, S_ISREG
from typing import Annotated

import typer
from click import Context, UsageError
from typer.core import TyperCommand

from proplex.rooting import RootResult, _trace_fasta_records, trace_root
from proplex.scoring import ProPlexError, SequenceResult, score_fasta, score_sequence

LOG_FORMAT = "[%(levelname)s]: %(message)s"
LOGGER = logging.getLogger(__name__)


class RootCommand(TyperCommand):
    """Format root option parsing errors like other root diagnostics."""

    def parse_args(self, ctx: Context, args: list[str]) -> list[str]:
        try:
            return super().parse_args(ctx, args)
        except UsageError as exc:
            typer.echo(f"[ERROR]: {exc.format_message()}", err=True)
            raise typer.Exit(code=exc.exit_code) from exc


app = typer.Typer(
    name="proplex",
    help="Protein sequence tools using protein language models.",
    invoke_without_command=True,
    add_completion=False,
    context_settings={"help_option_names": ["--help", "-h"]},
)
query_app = typer.Typer(
    name="query",
    help="Score sequence predictability and residue probabilities.",
    invoke_without_command=True,
    add_completion=False,
    context_settings={"help_option_names": ["--help", "-h"]},
)
def _default_output_path(fasta: Path | None) -> Path:
    if fasta is not None:
        return fasta.with_name(f"{fasta.stem}.proplex.json")
    return Path("proplex-results.json")


def _write_results(path: Path, results: list[SequenceResult]) -> None:
    _write_json(path, [asdict(result) for result in results])


def _write_root_results(path: Path, results: list[RootResult]) -> None:
    payload_results = []
    for result in results:
        payload = asdict(result)
        payload.update(
            initial_pseudo_perplexity=result.initial_result.pseudo_perplexity,
            initial_psn=result.initial_result.psn,
            final_pseudo_perplexity=result.final_result.pseudo_perplexity,
            final_psn=result.final_result.psn,
        )
        trajectory = []
        for step in payload["trajectory"]:
            step_payload = {
                key: value
                for key, value in step.items()
                if value is not None
                and (result.search_mode == "fast" or key != "local_log_probability_gain")
            }
            trajectory.append(step_payload)
        payload["trajectory"] = trajectory
        payload_results.append(payload)
    _write_json(path, payload_results)


def _write_json(path: Path, results: list[dict[str, object]]) -> None:
    payload = {
        "schema_version": 1,
        "results": results,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary_path.replace(path)
    except (OSError, TypeError, ValueError) as exc:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise ProPlexError(f"could not write result JSON to {path}: {exc}") from exc


def render_residue_dots(result: SequenceResult) -> str:
    """Render native and top-candidate amino-acid probabilities per position."""
    lines = [
        f">{result.sequence_id or 'sequence'}",
        "Position  AA Probability  Percent    Candidate   Probability",
    ]
    for score in result.residue_scores:
        dot_count = min(10, int(score.probability * 10))
        dots = "." * dot_count or " "
        lines.append(
            f"{score.position:8d}  {score.residue}   {dots:<10}  "
            f"{score.probability * 100:6.2f}%     {score.top_candidate:<9} "
            f"{score.top_candidate_probability * 100:6.2f}%"
        )
    return "\n".join(lines)


@app.callback()
def main(ctx: typer.Context) -> None:
    """Protein sequence tools."""
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())
        raise typer.Exit(code=0)


@query_app.callback()
def query(
    ctx: typer.Context,
    seq: Annotated[str | None, typer.Option("--seq", help="Protein sequence string.")] = None,
    fasta: Annotated[Path | None, typer.Option("--fasta", help="FASTA input file.")] = None,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="JSON result path; defaults beside the FASTA or to ./proplex-results.json.",
        ),
    ] = None,
) -> None:
    """Score a sequence supplied with --seq or records supplied with --fasta."""
    if ctx.invoked_subcommand is None and seq is None and fasta is None:
        typer.echo(ctx.get_help())
        raise typer.Exit(code=0)
    if seq is not None and fasta is not None:
        typer.echo("Options --seq and --fasta are mutually exclusive.", err=True)
        raise typer.Exit(code=2)
    if seq is None and fasta is None:
        typer.echo("Option --seq or --fasta is required.", err=True)
        raise typer.Exit(code=2)

    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, force=True)
    result_path = output or _default_output_path(fasta)
    try:
        LOGGER.info("Starting ProPlex scoring")
        results = [score_sequence(seq)] if seq is not None else score_fasta(fasta)  # type: ignore[arg-type]
        _write_results(result_path, results)
    except ProPlexError as exc:
        LOGGER.error("%s", exc)
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        LOGGER.error("Scoring failed: %s", exc)
        raise typer.Exit(code=1) from exc

    typer.echo("sequence_id\tlength\tmean_log_probability\tpseudo_perplexity\tpsn")
    for result in results:
        sequence_id = result.sequence_id or "sequence"
        typer.echo(
            f"{sequence_id}\t{result.length}\t{result.mean_log_probability:.8g}\t"
            f"{result.pseudo_perplexity:.8g}\t{result.psn:.8g}"
        )
        typer.echo(render_residue_dots(result))
    LOGGER.info("Wrote %s result(s) to %s", len(results), result_path)


def _root_default_output_path(fasta: Path | None) -> Path:
    if fasta is not None:
        return fasta.with_name(f"{fasta.stem}.root.json")
    return Path("proplex-root.json")


def _wrap_sequence(sequence: str) -> str:
    return "\n".join(textwrap.wrap(sequence, width=62))


def _render_root_result(result: RootResult) -> str:
    label = result.sequence_id or "sequence"
    stop_labels = {
        "no_improving_top_candidate_swap": "no improving top-candidate swap",
        "no_higher_local_probability_candidate": "no higher local-probability candidate",
        "trailing_mean_not_improving": "trailing PPPL mean stopped improving",
        "sequence_cycle_detected": "sequence cycle detected",
    }
    stop_label = stop_labels.get(result.termination_reason, result.termination_reason)
    stop_pppl = result.trajectory[-1].pseudo_perplexity_after
    lines = [
        f"[{label}] Initial sequence (PPPL {result.initial_result.pseudo_perplexity:.6g}):",
        _wrap_sequence(result.initial_sequence),
    ]
    for step in result.trajectory[1:]:
        assert step.position is not None
        assert step.residue_before is not None and step.residue_after is not None
        lines.append(
            f"  {step.residue_before}{step.position}{step.residue_after}: "
            f"PPPL {step.pseudo_perplexity_after:.6g}; "
            f"gain {step.pseudo_perplexity_gain:.6g} "
            f"({step.pseudo_perplexity_before:.6g} -> "
            f"{step.pseudo_perplexity_after:.6g})"
        )
    lines.extend(
        [
            (
                f"[{label}] Stopped ({stop_label}); terminal PPPL {stop_pppl:.6g}; "
                f"final root PPPL {result.final_result.pseudo_perplexity:.6g}."
            ),
            f"[{label}] Final sequence (PPPL {result.final_result.pseudo_perplexity:.6g}):",
            _wrap_sequence(result.final_sequence),
        ]
    )
    return "\n".join(lines)


@app.command(
    cls=RootCommand,
    help="Trace a sequence to a low-pseudo-perplexity PLM root.",
)
def root(
    seq: Annotated[str | None, typer.Option("--seq", help="One protein sequence string.")] = None,
    fasta: Annotated[Path | None, typer.Option("--fasta", help="One or more FASTA records.")] = None,
    fast: Annotated[
        bool,
        typer.Option(
            "--fast",
            help="Choose each swap by its local residue-probability ratio instead of trial-scoring every site.",
        ),
    ] = False,
    n_trail: Annotated[
        str,
        typer.Option(
            "--n-trail",
            metavar="INTEGER",
            help="PPPL values per comparison window in fast mode (default: 10).",
        ),
    ] = "10",
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="JSON result path; defaults beside the FASTA or to ./proplex-root.json.",
        ),
    ] = None,
) -> None:
    """Trace one sequence or each record in a FASTA file to its PLM root."""
    if seq is not None and fasta is not None:
        typer.echo("[ERROR]: Options --seq and --fasta are mutually exclusive.", err=True)
        raise typer.Exit(code=2)
    if seq is None and fasta is None:
        typer.echo("[ERROR]: Option --seq or --fasta is required.", err=True)
        raise typer.Exit(code=2)
    try:
        trail_size = int(n_trail)
        if trail_size < 1:
            raise ValueError
    except ValueError as exc:
        typer.echo("[ERROR]: --n-trail must be a positive integer.", err=True)
        raise typer.Exit(code=2) from exc

    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, force=True)
    try:
        if fasta is not None and fasta.is_dir():
            raise ProPlexError(f"FASTA input is a directory: {fasta}")
        result_path = output or _root_default_output_path(fasta)
        if result_path.is_dir():
            raise ProPlexError(f"output path is a directory: {result_path}")
        for parent in reversed(result_path.absolute().parents):
            try:
                mode = parent.stat().st_mode
            except FileNotFoundError:
                if parent.is_symlink():
                    raise ProPlexError(f"output parent is a broken symlink: {parent}") from None
                continue
            if not S_ISDIR(mode):
                raise ProPlexError(f"output parent is not a directory: {parent}")
        if fasta is not None:
            same_path = result_path.resolve() == fasta.resolve()
            if not same_path:
                try:
                    same_path = result_path.samefile(fasta)
                except FileNotFoundError:
                    pass
            if same_path:
                raise ProPlexError(f"output path must differ from the input FASTA: {fasta}")
        try:
            output_mode = result_path.lstat().st_mode
        except FileNotFoundError:
            pass
        else:
            if not S_ISREG(output_mode):
                raise ProPlexError(f"output path is not a regular file: {result_path}")
        results = (
            [trace_root(seq, fast=fast, n_trail=trail_size)]
            if seq is not None
            else _trace_fasta_records(fasta, fast=fast, n_trail=trail_size)  # type: ignore[arg-type]
        )
        _write_root_results(result_path, results)
    except ProPlexError as exc:
        LOGGER.error("%s", exc)
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        LOGGER.error("Root tracing failed: %s", exc)
        raise typer.Exit(code=1) from exc

    for result in results:
        typer.echo(_render_root_result(result))
    typer.echo("Root summary")
    for result in results:
        label = result.sequence_id or "sequence"
        typer.echo(
            f"{label}:\n{_wrap_sequence(result.final_sequence)}\n"
            f"pseudo_perplexity: {result.final_result.pseudo_perplexity:.6g}"
        )
app.add_typer(query_app, name="query")

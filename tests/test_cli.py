import errno
import json
import os
import stat
from contextlib import contextmanager

import pytest
from typer.testing import CliRunner

from proplex.cli import (
    _render_root_result,
    _write_results,
    _write_root_results,
    app,
    render_residue_dots,
)
from proplex.rooting import RootResult, RootStep
from proplex.scoring import ProPlexError, ResidueScore, SequenceResult, _TokenizerBundle

runner = CliRunner()


@contextmanager
def _require_filesystem_capability(feature: str):
    try:
        yield
    except NotImplementedError as exc:
        pytest.skip(f"{feature} unavailable: {exc}")
    except OSError as exc:
        if exc.errno in {
            errno.EACCES, errno.EPERM, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP
        } or getattr(exc, "winerror", None) in {50, 1314}:
            pytest.skip(f"{feature} unavailable: {exc}")
        raise


def _result(sequence_id: str | None = None) -> SequenceResult:
    return SequenceResult(
        sequence="AC",
        sequence_id=sequence_id,
        model_name="fake",
        length=2,
        mean_log_probability=-1.0,
        pseudo_perplexity=2.718,
        psn=0.368,
        residue_scores=(
            ResidueScore(1, "A", -0.5, 0.607, "A", 0.607),
            ResidueScore(2, "C", -1.5, 0.223, "C", 0.223),
        ),
    )


def test_root_help_and_bare_command_show_query_command() -> None:
    for arguments in (["--help"], ["-h"], []):
        result = runner.invoke(app, arguments)
        assert result.exit_code == 0
        assert "query" in result.stdout
        assert "--seq" not in result.stdout


def test_query_help_and_bare_query_show_query_options() -> None:
    for arguments in (["query", "--help"], ["query", "-h"], ["query"]):
        result = runner.invoke(app, arguments)
        assert result.exit_code == 0
        assert "--seq" in result.stdout
        assert "--fasta" in result.stdout
        assert "--output" in result.stdout
        assert "--verbose" not in result.stdout


def test_root_help_shows_single_sequence_and_fasta_options() -> None:
    result = runner.invoke(app, ["root", "--help"])
    assert result.exit_code == 0
    assert "--seq" in result.stdout
    assert "--fasta" in result.stdout
    assert "--output" in result.stdout
    assert "--fast" in result.stdout
    assert "--n-trail" in result.stdout


@pytest.mark.parametrize("custom_output", [False, True])
def test_root_fasta_writes_json_and_final_multirecord_summary(
    monkeypatch, tmp_path, custom_output
) -> None:
    def root_result(record_id: str, sequence: str, pppl: float) -> RootResult:
        scored = SequenceResult(
            sequence=sequence,
            sequence_id=record_id,
            model_name="fake",
            length=len(sequence),
            mean_log_probability=-1.0,
            pseudo_perplexity=pppl,
            psn=1 / pppl,
            residue_scores=(ResidueScore(1, sequence[0], -1.0, 0.2, sequence[0], 0.2),),
        )
        return RootResult(
            sequence_id=record_id,
            model_name="fake",
            initial_sequence=sequence,
            initial_result=scored,
            final_sequence=sequence,
            final_result=scored,
            accepted_mutation_count=0,
            termination_reason="no_improving_top_candidate_swap",
            trajectory=(RootStep(0, pppl, pppl, 0.0),),
        )

    fasta = tmp_path / "proteins.fasta"
    fasta.write_text(">first\nAC\n>second\nDE\n", encoding="utf-8")
    monkeypatch.setattr(
        "proplex.cli._trace_fasta_records",
        lambda path, **_kwargs: [
            root_result("first", "AC", 2.0),
            root_result("second", "DE", 1.5),
        ],
    )

    output = tmp_path / "proteins.root.json"
    options = []
    if custom_output:
        output = tmp_path / "new" / "nested" / "roots.json"
        options = ["--output", str(output)]
    result = runner.invoke(app, ["root", "--fasta", str(fasta), *options])

    assert result.exit_code == 0
    summary = result.stdout.split("Root summary", maxsplit=1)[1]
    assert summary.index("first:\nAC\npseudo_perplexity: 2") < summary.index(
        "second:\nDE\npseudo_perplexity: 1.5"
    )
    assert (
        "Stopped (no improving top-candidate swap); terminal PPPL 2; final root PPPL 2."
        in result.stdout
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert [entry["sequence_id"] for entry in payload["results"]] == ["first", "second"]
    assert payload["results"][0]["final_sequence"] == "AC"
    assert payload["results"][1]["final_result"]["pseudo_perplexity"] == 1.5
    for entry in payload["results"]:
        for phase in ("initial", "final"):
            for metric in ("pseudo_perplexity", "psn"):
                assert entry[f"{phase}_{metric}"] == entry[f"{phase}_result"][metric]
    initial_step = payload["results"][0]["trajectory"][0]
    assert initial_step == {
        "step": 0,
        "pseudo_perplexity_before": 2.0,
        "pseudo_perplexity_after": 2.0,
        "pseudo_perplexity_gain": 0.0,
    }


@pytest.mark.parametrize(
    "options", [[], ["--fast"], ["--output", "result.json"], ["--n-trail", "10"]]
)
def test_root_options_without_sequence_are_usage_errors(options) -> None:
    result = runner.invoke(app, ["root", *options])
    assert result.exit_code == 2
    assert "[ERROR]: Option --seq or --fasta is required." in result.stderr


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "invalid"])
def test_root_invalid_n_trail_uses_usage_error_format(value) -> None:
    result = runner.invoke(app, ["root", "--seq", "AC", "--n-trail", value])

    assert result.exit_code == 2
    assert result.stderr == "[ERROR]: --n-trail must be a positive integer.\n"


@pytest.mark.parametrize(
    ("options", "detail"),
    [
        (["--seq"], "--seq"),
        (["--seq", "AC", "--n-trail"], "--n-trail"),
        (["--unknown"], "--unknown"),
        (["--seq", "AC", "extra"], "extra"),
    ],
)
def test_root_option_parser_uses_usage_error_format(options, detail) -> None:
    result = runner.invoke(app, ["root", *options])

    assert result.exit_code == 2
    assert result.stderr.startswith("[ERROR]: ")
    assert detail in result.stderr
    assert len(result.stderr.splitlines()) == 1


def test_query_option_parser_keeps_default_diagnostics() -> None:
    result = runner.invoke(app, ["query", "--seq"])

    assert result.exit_code == 2
    assert "--seq" in result.stderr
    assert "[ERROR]:" not in result.stderr


def test_root_reports_model_loading_failure(monkeypatch, tmp_path) -> None:
    tokenizer = _TokenizerBundle(object(), frozenset("AC"), {"A": 4, "C": 5})
    monkeypatch.setattr("proplex.rooting._load_tokenizer", lambda _: tokenizer)

    def fail_loading(*_args, **_kwargs):
        raise ProPlexError("simulated model loading failure")

    monkeypatch.setattr("proplex.rooting._load_model", fail_loading)
    output = tmp_path / "result.json"
    result = runner.invoke(app, ["root", "--seq", "AC", "--output", str(output)])

    assert result.exit_code == 1
    assert result.stderr == "[ERROR]: simulated model loading failure\n"
    assert not output.exists()


def test_root_reports_json_publishing_failure(monkeypatch, tmp_path) -> None:
    score = _result()
    pppl = score.pseudo_perplexity
    traced = RootResult(
        sequence_id=None,
        model_name=score.model_name,
        initial_sequence=score.sequence,
        initial_result=score,
        final_sequence=score.sequence,
        final_result=score,
        accepted_mutation_count=0,
        termination_reason="no_improving_top_candidate_swap",
        trajectory=(RootStep(0, pppl, pppl, 0.0),),
    )
    monkeypatch.setattr("proplex.cli.trace_root", lambda *_args, **_kwargs: traced)

    def fail_replacement(*_args):
        raise OSError("simulated JSON replacement failure")

    monkeypatch.setattr("pathlib.Path.replace", fail_replacement)
    output = tmp_path / "result.json"
    output.write_text("previous result", encoding="utf-8")
    result = runner.invoke(app, ["root", "--seq", "AC", "--output", str(output)])

    assert result.exit_code == 1
    assert result.stderr == (
        f"[ERROR]: could not write result JSON to {output}: simulated JSON replacement failure\n"
    )
    assert output.read_text(encoding="utf-8") == "previous result"
    assert list(tmp_path.iterdir()) == [output]


def test_root_rejects_directory_output_before_tracing(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        "proplex.cli.trace_root",
        lambda *_args, **_kwargs: pytest.fail("tracing started before output validation"),
    )

    result = runner.invoke(app, ["root", "--seq", "AC", "--output", str(tmp_path)])

    assert result.exit_code == 1
    assert "[ERROR]: output path is a directory" in result.stderr


@pytest.mark.parametrize("kind", ["fifo", "symlink"])
def test_root_rejects_non_regular_output_before_tracing(monkeypatch, tmp_path, kind) -> None:
    output = tmp_path / "result.json"
    if kind == "fifo":
        mkfifo = getattr(os, "mkfifo", None)
        if mkfifo is None:
            pytest.skip("FIFO creation is unavailable on this platform")
        with _require_filesystem_capability("FIFO creation"):
            mkfifo(output)
    else:
        target = tmp_path / "target"
        target.touch()
        with _require_filesystem_capability("symlink creation"):
            output.symlink_to(target)
    original_type = stat.S_IFMT(output.lstat().st_mode)
    monkeypatch.setattr(
        "proplex.cli.trace_root",
        lambda *_args, **_kwargs: pytest.fail("tracing started before output validation"),
    )

    result = runner.invoke(app, ["root", "--seq", "AC", "--output", str(output)])

    assert result.exit_code == 1
    assert result.stderr == f"[ERROR]: output path is not a regular file: {output}\n"
    assert stat.S_IFMT(output.lstat().st_mode) == original_type


def test_root_rejects_file_ancestor_before_tracing(monkeypatch, tmp_path) -> None:
    blocker = tmp_path / "file"
    blocker.touch()
    output = blocker / "nested" / "roots.json"
    monkeypatch.setattr(
        "proplex.cli.trace_root",
        lambda *_args, **_kwargs: pytest.fail("tracing started before output validation"),
    )

    result = runner.invoke(app, ["root", "--seq", "AC", "--output", str(output)])

    assert result.exit_code == 1
    assert result.stderr == f"[ERROR]: output parent is not a directory: {blocker}\n"


@pytest.mark.parametrize("alias", ["direct", "symlink", "hardlink", "default"])
def test_root_rejects_output_alias_of_input_fasta(monkeypatch, tmp_path, alias) -> None:
    fasta = tmp_path / "input.fasta"
    original = ">protein\nAC\n"
    fasta.write_text(original, encoding="utf-8")
    output = tmp_path / "input.root.json"
    if alias == "direct":
        output = fasta
    elif alias == "hardlink":
        with _require_filesystem_capability("hard link creation"):
            output.hardlink_to(fasta)
    else:
        with _require_filesystem_capability("symlink creation"):
            output.symlink_to(fasta)
    monkeypatch.setattr(
        "proplex.cli._trace_fasta_records",
        lambda *_args, **_kwargs: pytest.fail("scoring started before path validation"),
    )
    options = [] if alias == "default" else ["--output", str(output)]

    result = runner.invoke(app, ["root", "--fasta", str(fasta), *options])

    assert result.exit_code == 1
    assert "[ERROR]: output path must differ from the input FASTA" in result.stderr
    assert fasta.read_text(encoding="utf-8") == original


@pytest.mark.parametrize("path", [".", "/"])
def test_root_reports_directory_fasta_as_an_operational_error(path) -> None:
    result = runner.invoke(app, ["root", "--fasta", path])

    assert result.exit_code == 1
    assert "[ERROR]: FASTA input is a directory" in result.stderr
    assert isinstance(result.exception, SystemExit)


def test_root_seq_and_fasta_are_mutually_exclusive() -> None:
    result = runner.invoke(app, ["root", "--seq", "AC", "--fasta", "input.fa"])
    assert result.exit_code == 2
    assert "[ERROR]: Options --seq and --fasta are mutually exclusive." in result.stderr


@pytest.mark.parametrize(
    ("reason", "description"),
    [
        ("trailing_mean_not_improving", "trailing PPPL mean stopped improving"),
        ("sequence_cycle_detected", "sequence cycle detected"),
    ],
)
def test_root_screen_reports_actual_fast_termination_reason(reason, description) -> None:
    score = _result("protein")
    result = RootResult(
        sequence_id="protein",
        model_name="fake",
        initial_sequence=score.sequence,
        initial_result=score,
        final_sequence=score.sequence,
        final_result=score,
        accepted_mutation_count=0,
        termination_reason=reason,
        trajectory=(RootStep(0, score.pseudo_perplexity, score.pseudo_perplexity, 0.0),),
        search_mode="fast",
        n_trail=10,
    )

    rendered = _render_root_result(result)
    assert f"Stopped ({description})" in rendered
    assert "no improving top-candidate swap remains" not in rendered


def test_exact_root_json_omits_fast_only_local_gain(tmp_path) -> None:
    score = _result("protein")
    root_result = RootResult(
        sequence_id="protein",
        model_name="fake",
        initial_sequence="AC",
        initial_result=score,
        final_sequence="DC",
        final_result=score,
        accepted_mutation_count=1,
        termination_reason="no_improving_top_candidate_swap",
        trajectory=(
            RootStep(0, 2.0, 2.0, 0.0),
            RootStep(
                1,
                2.0,
                1.8,
                0.2,
                position=1,
                residue_before="A",
                residue_after="D",
                probability_before=0.1,
                probability_after=0.4,
                local_log_probability_gain=1.386,
            ),
        ),
    )
    output = tmp_path / "root.json"

    _write_root_results(output, [root_result])

    payload = json.loads(output.read_text(encoding="utf-8"))
    mutation = payload["results"][0]["trajectory"][1]
    assert "local_log_probability_gain" not in mutation


def test_fast_stop_displays_terminal_pppl_and_keeps_best_root_score() -> None:
    initial = _result("protein")
    initial = SequenceResult(**{**initial.__dict__, "pseudo_perplexity": 10.0})
    best = SequenceResult(**{**initial.__dict__, "sequence": "AC", "pseudo_perplexity": 8.0})
    result = RootResult(
        sequence_id="protein",
        model_name="fake",
        initial_sequence="AC",
        initial_result=initial,
        final_sequence="AC",
        final_result=best,
        accepted_mutation_count=2,
        termination_reason="trailing_mean_not_improving",
        trajectory=(
            RootStep(0, 10.0, 10.0, 0.0),
            RootStep(1, 10.0, 8.0, 2.0, position=1, residue_before="A", residue_after="D"),
            RootStep(2, 8.0, 9.0, -1.0, position=2, residue_before="C", residue_after="E"),
        ),
        search_mode="fast",
        n_trail=1,
    )

    rendered = _render_root_result(result)
    assert (
        "Stopped (trailing PPPL mean stopped improving); terminal PPPL 9; "
        "final root PPPL 8."
    ) in rendered
    assert "Final sequence (PPPL 8)" in rendered


def test_seq_option_writes_complete_json_and_summary(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("proplex.cli.score_sequence", lambda sequence: _result())
    output = tmp_path / "custom-results.json"
    result = runner.invoke(app, ["query", "--seq", "AC", "--output", str(output)])
    assert result.exit_code == 0
    assert "sequence\t2" in result.stdout
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["results"][0]["residue_scores"][0]["probability"] == 0.607
    assert payload["results"][0]["residue_scores"][0]["top_candidate"] == "A"
    assert payload["results"][0]["residue_scores"][0]["top_candidate_probability"] == 0.607


def test_fasta_output_defaults_next_to_input(monkeypatch, tmp_path) -> None:
    fasta = tmp_path / "proteins.fasta"
    fasta.write_text(">p1\nAC\n", encoding="utf-8")
    monkeypatch.setattr("proplex.cli.score_fasta", lambda path: [_result("p1")])
    result = runner.invoke(app, ["query", "--fasta", str(fasta)])
    assert result.exit_code == 0
    assert (tmp_path / "proteins.proplex.json").is_file()


def test_seq_and_fasta_are_mutually_exclusive() -> None:
    result = runner.invoke(app, ["query", "--seq", "AC", "--fasta", "input.fa"])
    assert result.exit_code == 2
    assert "mutually exclusive" in result.stderr


def test_unexpected_model_setup_error_is_reported_without_traceback(monkeypatch, tmp_path) -> None:
    def fail_loading(sequence: str):
        raise RuntimeError("simulated model setup failure")

    monkeypatch.setattr("proplex.cli.score_sequence", fail_loading)
    result = runner.invoke(app, ["query", "--seq", "AC", "--output", str(tmp_path / "result.json")])
    assert result.exit_code == 1
    assert "simulated model setup failure" in result.stderr
    assert "Traceback" not in result.output


def test_json_temp_cleanup_failure_preserves_original_write_error(monkeypatch, tmp_path) -> None:
    def fail_serialization(*args, **kwargs):
        raise ValueError("simulated serialization failure")

    def fail_unlink(*args, **kwargs):
        raise OSError("simulated cleanup failure")

    monkeypatch.setattr("proplex.cli.json.dump", fail_serialization)
    monkeypatch.setattr("pathlib.Path.unlink", fail_unlink)
    with pytest.raises(ProPlexError, match="simulated serialization failure"):
        _write_results(tmp_path / "result.json", [_result()])


def test_residue_dot_display_uses_ten_levels_and_percentages() -> None:
    result = SequenceResult(
        sequence="ACDE",
        sequence_id="protein-1",
        model_name="fake",
        length=4,
        mean_log_probability=-1.0,
        pseudo_perplexity=2.718,
        psn=0.368,
        residue_scores=(
            ResidueScore(1, "A", -4.0, 0.1, "H", 0.25),
            ResidueScore(2, "C", -0.6, 0.55, "Q", 0.279),
            ResidueScore(3, "D", -0.01, 0.99, "F", 0.458),
            ResidueScore(4, "E", 0.0, 1.0, "E", 1.0),
        ),
    )
    rendered = render_residue_dots(result).splitlines()
    assert rendered[0] == ">protein-1"
    assert rendered[1] == "Position  AA Probability  Percent    Candidate   Probability"
    assert [line.split()[2] for line in rendered[2:]] == [".", ".....", ".........", ".........."]
    assert [line.split()[-2:] for line in rendered[2:]] == [
        ["H", "25.00%"],
        ["Q", "27.90%"],
        ["F", "45.80%"],
        ["E", "100.00%"],
    ]

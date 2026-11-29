from __future__ import annotations

import logging
import math
from dataclasses import replace

import pytest

from proplex import RootResult, RootStep, SequenceResult, trace_root
from proplex.rooting import _trace_normalized
from proplex.scoring import ResidueScore, _ModelBundle, _TokenizerBundle


def _sequence_result(
    sequence: str,
    pppl: float,
    candidates: dict[int, str] | None = None,
    candidate_probabilities: dict[int, float] | None = None,
) -> SequenceResult:
    candidates = candidates or {}
    candidate_probabilities = candidate_probabilities or {}
    scores = tuple(
        ResidueScore(
            position=position,
            residue=residue,
            log_probability=math.log(0.2),
            probability=0.2,
            top_candidate=candidates.get(position, residue),
            top_candidate_probability=candidate_probabilities.get(position, 0.4),
            top_candidate_log_probability=math.log(candidate_probabilities.get(position, 0.4)),
        )
        for position, residue in enumerate(sequence, start=1)
    )
    return SequenceResult(
        sequence=sequence,
        sequence_id=None,
        model_name="fake",
        length=len(sequence),
        mean_log_probability=-1.0,
        pseudo_perplexity=pppl,
        psn=1 / pppl,
        residue_scores=scores,
    )


def test_root_search_selects_largest_actual_pppl_drop_and_reuses_trial_score(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="proplex.rooting")
    profiles = {
        "AC": _sequence_result("AC", 10.0, {1: "D", 2: "E"}),
        "DC": _sequence_result("DC", 9.0),
        "AE": _sequence_result("AE", 7.0),
    }
    scored: list[str] = []

    def score(sequence, _bundle, _model_name, sequence_id, **_kwargs):
        scored.append(sequence)
        return replace(profiles[sequence], sequence_id=sequence_id)

    monkeypatch.setattr("proplex.rooting._score_normalized", score)
    result = _trace_normalized("AC", object(), "fake")

    assert scored == ["AC", "DC", "AE"]
    assert result.final_sequence == "AE"
    assert result.final_result.pseudo_perplexity == 7.0
    assert result.accepted_mutation_count == 1
    mutation = result.trajectory[1]
    assert (mutation.position, mutation.residue_before, mutation.residue_after) == (2, "C", "E")
    assert mutation.pseudo_perplexity_before == 10.0
    assert mutation.pseudo_perplexity_after == 7.0
    assert mutation.pseudo_perplexity_gain == 3.0
    assert "Root cycle 1: PPPL 7; gain 3" in caplog.text
    assert "Root cycle 2: PPPL 7; gain 0" in caplog.text
    assert len([line for line in caplog.text.splitlines() if "Root cycle" in line]) == 2


def test_root_search_stops_when_best_gain_is_within_tolerance(monkeypatch):
    profiles = {
        "AC": _sequence_result("AC", 1.0, {1: "D"}),
        "DC": _sequence_result("DC", 1.0 - 5e-13),
    }
    monkeypatch.setattr(
        "proplex.rooting._score_normalized",
        lambda sequence, *_args, **_kwargs: profiles[sequence],
    )
    result = _trace_normalized("AC", object(), "fake")
    assert result.final_sequence == "AC"
    assert result.accepted_mutation_count == 0
    assert result.trajectory == (
        RootStep(0, 1.0, 1.0, 0.0),
    )


def test_root_search_breaks_equal_gain_ties_by_position(monkeypatch):
    profiles = {
        "AC": _sequence_result("AC", 10.0, {1: "D", 2: "E"}),
        "DC": _sequence_result("DC", 9.0),
        "AE": _sequence_result("AE", 9.0),
    }
    monkeypatch.setattr(
        "proplex.rooting._score_normalized",
        lambda sequence, *_args, **_kwargs: profiles[sequence],
    )
    result = _trace_normalized("AC", object(), "fake")
    assert result.final_sequence == "DC"
    assert result.trajectory[1].position == 1


@pytest.mark.parametrize(("earlier_gain", "winner"), [(5e-12, "AE"), (12e-12, "DC")])
def test_exact_near_ties_only_include_eligible_swaps(monkeypatch, earlier_gain, winner):
    profiles = {
        "AC": _sequence_result("AC", 10.0, {1: "D", 2: "E"}),
        "DC": _sequence_result("DC", 10.0 - earlier_gain),
        "AE": _sequence_result("AE", 10.0 - 14e-12),
    }
    monkeypatch.setattr(
        "proplex.rooting._score_normalized", lambda sequence, *_args, **_kwargs: profiles[sequence]
    )
    assert _trace_normalized("AC", object(), "fake").final_sequence == winner


def test_fast_mode_skips_equal_log_probabilities(monkeypatch):
    initial = _sequence_result("C", 5.0, {1: "A"}, {1: 0.20000000298023224})
    residue = replace(initial.residue_scores[0], top_candidate_log_probability=math.log(0.2))
    profiles = {"C": replace(initial, residue_scores=(residue,))}
    monkeypatch.setattr(
        "proplex.rooting._score_normalized", lambda sequence, *_args, **_kwargs: profiles[sequence]
    )
    result = _trace_normalized("C", object(), "fake", fast=True)
    assert result.accepted_mutation_count == 0
    assert result.termination_reason == "no_higher_local_probability_candidate"


def test_fast_mode_scores_one_selected_mutant_per_cycle_and_returns_best_seen(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="proplex.rooting")
    candidates = {"A": {1: "B"}, "B": {1: "C"}, "C": {1: "D"}, "D": {1: "E"}}
    pppl = {"A": 10.0, "B": 9.0, "C": 8.0, "D": 8.0, "E": 9.0}
    profiles = {
        sequence: _sequence_result(sequence, pppl[sequence], candidates.get(sequence, {}))
        for sequence in pppl
    }
    scored: list[str] = []

    def score(sequence, *_args, **_kwargs):
        scored.append(sequence)
        return profiles[sequence]

    monkeypatch.setattr("proplex.rooting._score_normalized", score)
    result = _trace_normalized("A", object(), "fake", fast=True, n_trail=2)

    assert scored == ["A", "B", "C", "D", "E"]
    assert result.final_sequence == "C"
    assert result.final_result.pseudo_perplexity == 8.0
    assert result.search_mode == "fast"
    assert result.n_trail == 2
    assert result.termination_reason == "trailing_mean_not_improving"
    assert "Root cycle 4: PPPL 9; gain -1" in caplog.text


def test_fast_mode_continues_when_mean_drop_just_exceeds_tolerance(monkeypatch):
    profiles = {
        "A": _sequence_result("A", 1.1, {1: "C"}),
        "C": _sequence_result("C", 1.0999999999989, {1: "D"}),
        "D": _sequence_result("D", 1.0999999999989),
    }
    monkeypatch.setattr(
        "proplex.rooting._score_normalized", lambda sequence, *_args, **_kwargs: profiles[sequence]
    )

    result = _trace_normalized("A", object(), "fake", fast=True, n_trail=1)

    assert result.accepted_mutation_count == 2
    assert result.termination_reason == "trailing_mean_not_improving"


def test_fast_mode_compares_finite_means_when_window_sums_overflow(monkeypatch):
    profiles = {
        "A": _sequence_result("A", 1.2e308, {1: "C"}),
        "C": _sequence_result("C", 1.2e308, {1: "D"}),
        "D": _sequence_result("D", 1.2e308, {1: "E"}),
        "E": _sequence_result("E", 1.2e308),
    }
    monkeypatch.setattr(
        "proplex.rooting._score_normalized", lambda sequence, *_args, **_kwargs: profiles[sequence]
    )

    result = _trace_normalized("A", object(), "fake", fast=True, n_trail=2)

    assert result.termination_reason == "trailing_mean_not_improving"
    assert result.accepted_mutation_count == 3
    assert result.final_result.pseudo_perplexity == 1.2e308


def test_fast_mode_selects_the_largest_probability_ratio(monkeypatch):
    profiles = {
        "AC": _sequence_result(
            "AC",
            10.0,
            {1: "D", 2: "E"},
            {1: 0.4, 2: 0.8},
        ),
        "AE": _sequence_result("AE", 9.0),
    }
    scored: list[str] = []

    def score(sequence, *_args, **_kwargs):
        scored.append(sequence)
        return profiles[sequence]

    monkeypatch.setattr("proplex.rooting._score_normalized", score)
    result = _trace_normalized("AC", object(), "fake", fast=True, n_trail=10)
    assert scored == ["AC", "AE"]
    assert result.trajectory[1].position == 2
    assert result.trajectory[1].local_log_probability_gain == pytest.approx(
        math.log(0.8) - math.log(0.2)
    )


def test_fast_mode_stops_on_repeated_sequence(monkeypatch):
    profiles = {
        "A": _sequence_result("A", 10.0, {1: "B"}),
        "B": _sequence_result("B", 9.0, {1: "A"}),
    }
    scored: list[str] = []

    def score(sequence, *_args, **_kwargs):
        scored.append(sequence)
        return profiles[sequence]

    monkeypatch.setattr("proplex.rooting._score_normalized", score)
    result = _trace_normalized("A", object(), "fake", fast=True)
    assert scored == ["A", "B"]
    assert result.final_sequence == "B"
    assert result.termination_reason == "sequence_cycle_detected"


def test_fasta_trace_reuses_one_tokenizer_and_model(monkeypatch, tmp_path):
    from proplex.rooting import _trace_fasta_records

    fasta = tmp_path / "records.fa"
    fasta.write_text(">one\nAC\n>two\nCA\n", encoding="utf-8")
    bundle = _ModelBundle(
        tokenizer=object(),
        model=object(),
        device=object(),
        accepted_residues=frozenset("AC"),
        residue_token_ids={"A": 4, "C": 5},
    )
    calls = {"tokenizer": 0, "model": 0}

    def load_tokenizer(_model_name):
        calls["tokenizer"] += 1
        return _TokenizerBundle(
            bundle.tokenizer,
            bundle.accepted_residues,
            bundle.residue_token_ids,
        )

    def load_model(_model_name, _tokenizer_bundle, **_kwargs):
        calls["model"] += 1
        return bundle

    monkeypatch.setattr("proplex.rooting._load_tokenizer", load_tokenizer)
    monkeypatch.setattr("proplex.rooting._load_model", load_model)
    monkeypatch.setattr(
        "proplex.rooting._score_normalized",
        lambda sequence, _bundle, model_name, sequence_id, **_kwargs: _sequence_result(sequence, 2.0)
        if model_name == "fake" and sequence_id in {"one", "two"}
        else pytest.fail("unexpected scorer arguments"),
    )

    results = _trace_fasta_records(fasta, model_name="fake")
    assert [result.sequence_id for result in results] == ["one", "two"]
    assert calls == {"tokenizer": 1, "model": 1}


def test_public_trace_root_is_single_sequence_api(monkeypatch):
    tokenizer_bundle = _TokenizerBundle(object(), frozenset("AC"), {"A": 4, "C": 5})
    bundle = object()
    monkeypatch.setattr("proplex.rooting._load_tokenizer", lambda _name: tokenizer_bundle)
    monkeypatch.setattr(
        "proplex.rooting._load_model", lambda _name, _tokenizer, **_kwargs: bundle
    )
    monkeypatch.setattr(
        "proplex.rooting._trace_normalized",
        lambda sequence, _bundle, model_name, sequence_id=None, **_kwargs: RootResult(
            sequence_id,
            model_name,
            sequence,
            _sequence_result(sequence, 1.0),
            sequence,
            _sequence_result(sequence, 1.0),
            0,
            "no_improving_top_candidate_swap",
            (RootStep(0, 1.0, 1.0, 0.0),),
        ),
    )
    result = trace_root("ac")
    assert result.initial_sequence == "AC"
    assert result.sequence_id is None
    with pytest.raises(ValueError, match="must not be empty"):
        trace_root("  ")


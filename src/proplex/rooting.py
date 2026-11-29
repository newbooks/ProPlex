"""Greedy pseudo-perplexity root tracing for protein sequences."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

from proplex.scoring import (
    DEFAULT_MODEL,
    ProPlexError,
    SequenceResult,
    _load_model,
    _load_tokenizer,
    _ModelBundle,
    _normalize_sequence,
    _prepare_sequence,
    _score_normalized,
    parse_fasta,
)

LOGGER = logging.getLogger(__name__)


def _validate_n_trail(n_trail: int) -> None:
    if not isinstance(n_trail, int) or isinstance(n_trail, bool) or n_trail < 1:
        raise ProPlexError("n_trail must be a positive integer")


@dataclass(frozen=True)
class RootStep:
    """One state in the root search trajectory."""

    step: int
    pseudo_perplexity_before: float
    pseudo_perplexity_after: float
    pseudo_perplexity_gain: float
    position: int | None = None
    residue_before: str | None = None
    residue_after: str | None = None
    probability_before: float | None = None
    probability_after: float | None = None
    local_log_probability_gain: float | None = None


@dataclass(frozen=True)
class RootResult:
    """Initial/final scores and accepted mutations for one sequence."""

    sequence_id: str | None
    model_name: str
    initial_sequence: str
    initial_result: SequenceResult
    final_sequence: str
    final_result: SequenceResult
    accepted_mutation_count: int
    termination_reason: str
    trajectory: tuple[RootStep, ...]
    search_mode: str = "exact"
    n_trail: int | None = None


def _trace_exact_normalized(
    sequence: str,
    bundle: _ModelBundle,
    model_name: str,
    sequence_id: str | None = None,
) -> RootResult:
    """Run the search with a validated sequence and already loaded model."""
    current_sequence = sequence
    current_result = _score_normalized(
        current_sequence, bundle, model_name, sequence_id, log_progress=False
    )
    initial_sequence = current_sequence
    initial_result = current_result
    initial_pppl = current_result.pseudo_perplexity
    trajectory = [
        RootStep(
            step=0,
            pseudo_perplexity_before=initial_pppl,
            pseudo_perplexity_after=initial_pppl,
            pseudo_perplexity_gain=0.0,
        )
    ]
    step = 0
    cycle = 0

    while True:
        cycle += 1
        tolerance = 1e-12 * max(1.0, current_result.pseudo_perplexity)
        proposals = [
            (residue_score.position, residue_score.residue, residue_score.top_candidate,
             residue_score.probability, residue_score.top_candidate_probability)
            for residue_score in current_result.residue_scores
            if residue_score.top_candidate != residue_score.residue
        ]
        scored: list[tuple[float, int, str, str, float, float, SequenceResult]] = []
        for position, old_residue, new_residue, old_probability, new_probability in proposals:
            mutant = (
                current_sequence[: position - 1]
                + new_residue
                + current_sequence[position:]
            )
            mutant_result = _score_normalized(
                mutant, bundle, model_name, sequence_id, log_progress=False
            )
            decrease = current_result.pseudo_perplexity - mutant_result.pseudo_perplexity
            scored.append(
                (
                    decrease,
                    position,
                    old_residue,
                    new_residue,
                    old_probability,
                    new_probability,
                    mutant_result,
                )
            )

        if not scored:
            LOGGER.info(
                "Root cycle %s: PPPL %.6g; gain 0",
                cycle,
                current_result.pseudo_perplexity,
            )
            break
        best_decrease = max(candidate[0] for candidate in scored)
        if best_decrease <= tolerance:
            LOGGER.info(
                "Root cycle %s: PPPL %.6g; gain 0",
                cycle,
                current_result.pseudo_perplexity,
            )
            break

        tied = [candidate for candidate in scored if best_decrease - candidate[0] <= tolerance]
        selected = min(
            tied, key=lambda candidate: (candidate[1], candidate[3])
        )
        (
            _decrease,
            position,
            old_residue,
            new_residue,
            old_probability,
            new_probability,
            trial_result,
        ) = selected
        before = current_result.pseudo_perplexity
        current_sequence = (
            current_sequence[: position - 1]
            + new_residue
            + current_sequence[position:]
        )
        current_result = trial_result
        after = current_result.pseudo_perplexity
        actual_gain = before - after
        if actual_gain <= tolerance:
            raise ProPlexError("selected root mutation did not improve pseudo-perplexity")
        step += 1
        trajectory.append(
            RootStep(
                step=step,
                pseudo_perplexity_before=before,
                pseudo_perplexity_after=after,
                pseudo_perplexity_gain=actual_gain,
                position=position,
                residue_before=old_residue,
                residue_after=new_residue,
                probability_before=old_probability,
                probability_after=new_probability,
            )
        )
        LOGGER.info(
            "Root cycle %s: PPPL %.6g; gain %.6g",
            cycle,
            after,
            actual_gain,
        )

    return RootResult(
        sequence_id=sequence_id,
        model_name=model_name,
        initial_sequence=initial_sequence,
        initial_result=initial_result,
        final_sequence=current_sequence,
        final_result=current_result,
        accepted_mutation_count=step,
        termination_reason="no_improving_top_candidate_swap",
        trajectory=tuple(trajectory),
        search_mode="exact",
    )


def _trace_fast_normalized(
    sequence: str,
    bundle: _ModelBundle,
    model_name: str,
    sequence_id: str | None,
    n_trail: int,
) -> RootResult:
    """Trace using the largest local masked-probability ratio per scoring pass."""
    current_sequence = sequence
    current_result = _score_normalized(
        current_sequence, bundle, model_name, sequence_id, log_progress=False
    )
    initial_sequence = current_sequence
    initial_result = current_result
    initial_pppl = current_result.pseudo_perplexity
    trajectory = [RootStep(0, initial_pppl, initial_pppl, 0.0)]
    history = [initial_pppl]
    best_sequence = current_sequence
    best_result = current_result
    visited = {current_sequence}
    accepted_steps = 0
    cycle = 0
    termination_reason = "trailing_mean_not_improving"

    while True:
        cycle += 1
        proposals: list[tuple[float, int, str, str, float, float]] = []
        for residue_score in current_result.residue_scores:
            if residue_score.top_candidate == residue_score.residue:
                continue
            candidate_probability = residue_score.top_candidate_probability
            if candidate_probability <= 0.0:
                continue
            log_ratio = math.log(candidate_probability) - residue_score.log_probability
            if log_ratio <= 0.0:
                continue
            proposals.append(
                (
                    log_ratio,
                    residue_score.position,
                    residue_score.residue,
                    residue_score.top_candidate,
                    residue_score.probability,
                    candidate_probability,
                )
            )

        if not proposals:
            LOGGER.info(
                "Root cycle %s: PPPL %.6g; gain 0",
                cycle,
                current_result.pseudo_perplexity,
            )
            termination_reason = "no_higher_local_probability_candidate"
            break

        log_ratio, position, old_residue, new_residue, old_probability, new_probability = min(
            proposals,
            key=lambda item: (-item[0], item[1], item[3]),
        )
        mutant = current_sequence[: position - 1] + new_residue + current_sequence[position:]
        if mutant in visited:
            LOGGER.info(
                "Root cycle %s: PPPL %.6g; gain 0",
                cycle,
                current_result.pseudo_perplexity,
            )
            termination_reason = "sequence_cycle_detected"
            break

        trial_result = _score_normalized(
            mutant, bundle, model_name, sequence_id, log_progress=False
        )
        before = current_result.pseudo_perplexity
        after = trial_result.pseudo_perplexity
        actual_gain = before - after
        trajectory.append(
            RootStep(
                step=accepted_steps + 1,
                pseudo_perplexity_before=before,
                pseudo_perplexity_after=after,
                pseudo_perplexity_gain=actual_gain,
                position=position,
                residue_before=old_residue,
                residue_after=new_residue,
                probability_before=old_probability,
                probability_after=new_probability,
                local_log_probability_gain=log_ratio,
            )
        )
        accepted_steps += 1
        current_sequence = mutant
        current_result = trial_result
        visited.add(current_sequence)
        history.append(after)
        if after < best_result.pseudo_perplexity:
            best_sequence = current_sequence
            best_result = current_result
        LOGGER.info("Root cycle %s: PPPL %.6g; gain %.6g", cycle, after, actual_gain)

        if len(history) >= 2 * n_trail:
            previous_mean = math.fsum(history[-2 * n_trail : -n_trail]) / n_trail
            recent_mean = math.fsum(history[-n_trail:]) / n_trail
            tolerance = 1e-12 * max(1.0, previous_mean)
            if recent_mean >= previous_mean - tolerance:
                termination_reason = "trailing_mean_not_improving"
                break

    return RootResult(
        sequence_id=sequence_id,
        model_name=model_name,
        initial_sequence=initial_sequence,
        initial_result=initial_result,
        final_sequence=best_sequence,
        final_result=best_result,
        accepted_mutation_count=accepted_steps,
        termination_reason=termination_reason,
        trajectory=tuple(trajectory),
        search_mode="fast",
        n_trail=n_trail,
    )


def _trace_normalized(
    sequence: str,
    bundle: _ModelBundle,
    model_name: str,
    sequence_id: str | None = None,
    *,
    fast: bool = False,
    n_trail: int = 10,
) -> RootResult:
    """Run exact or fast greedy search on a validated sequence."""
    _validate_n_trail(n_trail)
    if fast:
        return _trace_fast_normalized(sequence, bundle, model_name, sequence_id, n_trail)
    return _trace_exact_normalized(sequence, bundle, model_name, sequence_id)


def trace_root(
    sequence: str,
    *,
    model_name: str = DEFAULT_MODEL,
    fast: bool = False,
    n_trail: int = 10,
) -> RootResult:
    """Trace one sequence to a greedy low-pseudo-perplexity endpoint."""
    _validate_n_trail(n_trail)
    normalized = _prepare_sequence(sequence, trim=True)
    tokenizer_bundle = _load_tokenizer(model_name)
    _normalize_sequence(normalized, tokenizer_bundle.accepted_residues)
    bundle = _load_model(model_name, tokenizer_bundle, log_status=False)
    return _trace_normalized(normalized, bundle, model_name, fast=fast, n_trail=n_trail)


def _trace_fasta_records(
    path: str | Path,
    *,
    model_name: str = DEFAULT_MODEL,
    fast: bool = False,
    n_trail: int = 10,
) -> list[RootResult]:
    """CLI helper: trace all FASTA records while sharing one model instance."""
    _validate_n_trail(n_trail)
    records = parse_fasta(path)
    prepared = [(record_id, _prepare_sequence(sequence, trim=False)) for record_id, sequence in records]
    tokenizer_bundle = _load_tokenizer(model_name)
    for _, sequence in prepared:
        _normalize_sequence(sequence, tokenizer_bundle.accepted_residues)
    bundle = _load_model(model_name, tokenizer_bundle, log_status=False)
    return [
        _trace_normalized(
            sequence, bundle, model_name, record_id, fast=fast, n_trail=n_trail
        )
        for record_id, sequence in prepared
    ]

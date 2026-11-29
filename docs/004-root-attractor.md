# 004: Greedy PLM attractor root search

Status: implemented.
Prerequisites: [003: Sequence loading, window planning, and ESM-2 residue scoring](003-sequence-inference.md).

## 1. Goal and meaning

Add `proplex root` to trace one protein sequence, or each record in a FASTA
file, toward a low-pseudo-perplexity endpoint under the selected PLM. A “root”
is an algorithmic attractor, not a biological ancestor or a claim about
folding, function, or fitness.

Support the same sequence validation, tokenizer alphabet, model default, and
window policy as `proplex query` (spec 003). The default exact mode compares
actual full-sequence PPPL for every proposed one-residue mutant. Optional fast
mode selects a mutation from one current residue profile and scores only that
mutant. Fast mode is a model-guided heuristic; it does not guarantee the
largest possible whole-sequence PPPL decrease.

## 2. Public Python API and result contract

1. Export `trace_root(sequence: str, *, model_name: str =
   "facebook/esm2_t30_150M_UR50D", fast: bool = False, n_trail: int = 10) ->
   RootResult` from `proplex`. It accepts and traces exactly one sequence; it
   does not accept a FASTA path or multiple sequences.
2. Export documented `RootResult` and `RootStep` types. `RootResult` contains
   `sequence_id`, `model_name`, `initial_sequence`, `initial_result`,
   `final_sequence`, `final_result`, `accepted_mutation_count`,
   `termination_reason`, `trajectory`, `search_mode`, and `n_trail`.
   `initial_result` and `final_result` are spec 003 `SequenceResult` values.
   `n_trail` is `null` in exact mode and the configured positive integer in
   fast mode.
3. A trajectory starts with step zero: initial PPPL before/after equal the
   initial value, gain zero, and no mutation fields. Each subsequent entry
   stores step, one-based position, residue before/after, their probabilities
   in the pre-mutation context, PPPL before/after, and signed
   `pseudo_perplexity_gain = before - after`. Fast-mode entries also store
   `local_log_probability_gain`; exact-mode entries omit it.
4. Keep tokenizer/model loading lazy and use spec 003's replaceable model
   loader for deterministic tests. Load one model bundle for a complete FASTA
   CLI invocation and reuse it for every record and mutation score.

## 3. Search algorithms

Both modes normalize and validate input with the selected tokenizer's residue
alphabet, then compute one initial full `SequenceResult`. A proposal at a
position replaces its current residue with that position's top amino-acid
candidate from the current result. Do not propose unchanged residues or
symbols outside the tokenizer's amino-acid residue alphabet.

### 3.1 Exact mode (default)

1. For every position with a different top candidate, make a one-residue
   mutant and compute exact full-sequence PPPL using spec 003.
2. Calculate each actual decrease as `current_pppl - mutant_pppl`. Accept the
   mutant with the largest decrease, only if it exceeds
   `1e-12 * max(1.0, current_pppl)`. Keep the full profile of the trial with
   the largest decrease and retain only the gain and proposal for other trials.
3. Among eligible trials within tolerance of the maximum decrease, choose
   by lower one-based position, then alphabetically earlier replacement.
   If the tie rule selects a trial whose profile was discarded, score it
   again to obtain the next cycle's profile.
4. Stop if no trial improves PPPL beyond tolerance. The stopping point is a
   local minimum under the proposal rule and tolerance.

Exact mode can require one complete residue-scoring sweep per eligible
position in each cycle.

### 3.2 Fast mode (`--fast`)

1. From the current result, rank each changed-residue proposal by
   `top_candidate_probability / observed_residue_probability`. Since both
   probabilities share the same full-vocabulary normalization, this ratio is
   equivalent to the local masked log-probability difference
   `top_candidate_log_probability - observed_log_probability`, using the original
   masked log probabilities. Rank by this log ratio for numerical stability.
   Skip ratios less than or equal to one.
2. Select exactly one proposal per cycle: the highest ratio. Break ties by
   lower one-based position, then alphabetically earlier replacement.
3. Score only the selected mutant with exact full-sequence PPPL. Reuse that
   score and residue profile for the next cycle. Do not score other candidate
   mutants in the same cycle. Thus, after the initial score, fast mode performs
   one masked-residue inference sweep per proposed swap.
4. The local ratio is a ranking heuristic, not the actual global PPPL change.
   A mutation can increase whole-sequence PPPL because other masked-position
   predictions change with its context. Fast mode may retain such a step;
   record its signed PPPL gain (negative means PPPL increased).
5. Keep the initial PPPL and each scored post-mutation PPPL in order. The
   `n_trail` setting defaults to 10 and must be a positive integer. Once at
   least `2 * n_trail` values exist, compare the mean of the newest
   `n_trail` values against the mean of the immediately preceding
   `n_trail` values. Stop when the newer mean is not lower than the preceding
   mean by more than `1e-12 * max(1.0, previous_mean)`.
6. Also stop when there is no changed-residue proposal with ratio greater than
   one, or the selected next sequence has already been visited. The cycle check
   prevents repeated mutation loops. In every fast-mode termination case,
   return the best (lowest-PPPL) sequence encountered, even if it is not the
   last sequence scored. Keep the complete trajectory in the result.

Fast mode is suitable as an efficient model-defined search heuristic when the
user wants local probability improvement to guide proposals. Its PPPL values
remain exact for each visited sequence, but its sequence selection does not
promise a monotonic PPPL path or a global PPPL minimum.

## 4. Cost, logs, and execution

1. Reuse one model/tokenizer for the full search and all FASTA records. Exact
   mode scores every candidate mutant. Fast mode scores one selected mutant
   per cycle and reuses that result as the next cycle's residue profile.
2. Keep mutation evaluation sequential and deterministic. Do not add parallel
   candidate evaluation or user-facing batch/iteration controls.
3. Emit exactly one PClass-style `[INFO]:` line per search cycle, containing
   cycle number, resulting PPPL, and actual signed gain, for example:

   ```text
   [INFO]: Root cycle 3: PPPL 8.10123; gain 0.243810
   ```

   For a terminating cycle with no mutation, log the unchanged PPPL and gain
   zero. Do not emit root startup, model-loading, candidate-count,
   residue-scoring, or separate completion log messages. Keep query logs
   unchanged. Display values with six significant digits; preserve full
   precision in API and JSON values.

## 5. CLI behavior

1. Add `proplex root` without changing `proplex query`.
2. Accept exactly one of `--seq SEQUENCE` and `--fasta PATH`. The CLI supports
   multiple FASTA records in input order; the importable `trace_root` API takes
   only one sequence.
3. `--fast` selects fast mode; exact mode remains the default. Add
   `--n-trail INTEGER` (positive, default 10) for the paired rolling means in
   fast mode; it has no effect in exact mode.
4. Accept `--output PATH` / `-o PATH`. By default, FASTA input writes
   `<input-stem>.root.json` beside the FASTA; direct sequence input writes
   `proplex-root.json` in the current directory.
5. For each input, show its ID (or `sequence`), initial sequence and PPPL,
   accepted mutations with actual resulting PPPL and signed gain, then the
   selected final sequence and PPPL. Wrap displayed sequences at 62 residues.
   After all records, print an input-ordered summary containing each ID, final
   root sequence, and final PPPL.
6. Errors print concise `[ERROR]:` output and exit nonzero without routine
   tracebacks. Root and query help must not load model assets.

## 6. JSON result

Always atomically write UTF-8, indented JSON with a final newline, using
top-level `schema_version: 1` and `results: [...]`. Each result includes:

- `sequence_id` (`null` for direct sequence input) and `model_name`;
- `search_mode` (`exact` or `fast`) and `n_trail` (`null` for exact mode);
- initial/final sequence strings, full `initial_result` and `final_result`,
  plus initial/final PPPL and PSN summary fields;
- `accepted_mutation_count` and a termination reason from
  `no_improving_top_candidate_swap`,
  `no_higher_local_probability_candidate`, `trailing_mean_not_improving`, or
  `sequence_cycle_detected`;
- `trajectory`, containing the initial state and every scored accepted
  mutation. Mutation entries include one-based position, residue before/after,
  their original-context probabilities, PPPL before/after, and signed
  `pseudo_perplexity_gain`. Fast-mode entries include
  `local_log_probability_gain`.

Summary fields must agree with `initial_result` and `final_result`. Omit
mutation-only fields for the initial trajectory state. Write through a
temporary file and atomic replacement with best-effort cleanup as in query.

## 7. Tests and acceptance criteria

Use fake models only; tests must not download weights or require network/GPU.
Cover:

1. Root/query help and query behavior; exact-one CLI input validation;
   multi-record FASTA order and shared model loading.
2. `trace_root` is exported, accepts one sequence, returns one `RootResult`,
   and shares the CLI search implementation.
3. Exact mode scores all eligible mutants, accepts the largest actual PPPL
   decrease, obeys tolerance, and breaks ties deterministically.
4. Fast mode selects the largest local probability ratio, scores only that
   mutant per cycle, records exact signed PPPL changes, compares paired
   `n_trail` means correctly, detects repeated sequences, and returns the
   lowest-PPPL state encountered.
5. Both modes reuse the model, emit one INFO result line per cycle, preserve
   full-precision JSON values, and report final root summaries and output
   paths correctly.
6. Model/input/write failures produce concise nonzero CLI failures. Run pytest
   and report results per `AGENTS.md`.

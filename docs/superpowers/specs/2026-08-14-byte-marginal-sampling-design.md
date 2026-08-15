# Design: Calibrated sampling from byte marginals (Proof 4)

**Date:** 2026-08-14
**Status:** Approved by user (this session)
**Scope:** Open-work item 1 of the Kronecker V2 / Problem 5 paper queue.

## Goal

Enable the paper claim: *"a head-free model can sample — temperature, top-k,
ranked alternatives — not just argmax, with calibration and diversity comparable
to a softmax head, at vocabulary-independent cost."*

Constraints carried over from CLAUDE.md (frozen):

- Sampling stays **strictly vocab-free**. Vocabulary membership is only ever
  *measured* (validity rate), never used to generate or filter samples.
  Trie-snapping remains a separate, clearly-labeled optional filter
  (open-work item 4, not this design).
- Pure numpy; each runnable stage completes in <3 min on a 4-core / 3 GB box.
- `kronecker_codec.py` is untouched (or only gains a thin wrapper); the smoke
  test and `experiments.py 1a` must still show the 100% full-scale round-trip
  after any change.
- Determinism: all rngs seeded; reruns produce identical results JSONs.

## Naming

To avoid collision with Model A / Model B (the LMs in `train_lm.py`):

- **Beam sampler** — the core method (beam-enumerated candidates).
- **Independent sampler** — the baseline (per-position independent draws).

## Components

### 1. `sampler.py` (new file, pure numpy)

Operates only on a byte-logit grid `(256, 32)` and length logits `(32,)`.
No dependence on LM internals, so it is testable in isolation.

- `beam_candidates(byte_logits, len_logits, k=64, beam=128)` →
  list of `(byte_string, joint_logprob)`, the top-k whole byte strings by
  joint log-probability (sum of per-position byte log-probs for positions
  `1..L` + length log-prob for `L`), found by beam search across positions.
  This is the head-free replacement for "the softmax head's top-k list."
  Cost O(beam · 256 · 32), independent of vocabulary size. Stable sort for
  deterministic tie-breaking.
- `sample_from_candidates(candidates, temperature, top_k=None, top_p=None, rng)` →
  standard sampling over the candidates' renormalized joint probabilities.
  `temperature → 0` must reduce exactly to the greedy/argmax decode.
- `independent_sample(byte_logits, len_logits, temperature, rng)` →
  baseline: sample `L` from the tempered length softmax, then each of the
  `L` bytes independently from its tempered per-position softmax.
- `run_tests()` (invoked as `python3 sampler.py`) — see Testing.

### 2. `train_lm.py` — new stage `C`

- Refactor `run_model_A` / `run_model_B` to also return trained weights.
  Seeded rng makes retraining deterministic, so no weight files are needed.
- Stage `C` retrains both models (~50 s total), then runs the evaluation
  suite on the val split and merges results into `results/lm_results.json`
  under the key `"sampling"`.

## Metrics (all written to `results/lm_results.json["sampling"]`)

1. **Held-out NLL, like-for-like.** Truncate both models to their top-64
   candidates (Model A: top-64 softmax entries; Model B: beam top-64),
   renormalize, and report mean NLL over *covered* tokens **plus coverage**
   (fraction of true next tokens inside each model's top-64). Identical
   truncation for both models makes the comparison fair and avoids infinite
   NLL when the true token falls outside the beam.
2. **Calibration.** ECE with 10 equal-width confidence bins on top-1
   confidence vs empirical accuracy, for both models — raw, and after
   fitting a post-hoc scalar temperature on the train split.
3. **Diversity vs temperature.** At T ∈ {0.5, 0.8, 1.0, 1.5}: 100 val
   contexts × 50 samples each. Report distinct-sample fraction and sample
   entropy for Model A and the beam sampler. Additionally report **validity
   rate** (sampled byte string is a real vocab entry — measured only) for
   the beam sampler and the independent sampler. Expected headline figure:
   the independent sampler's validity collapses as T rises while the beam
   sampler's holds.

## Edge cases & determinism

- True token outside the beam → handled by the coverage metric; the beam is
  never extended by consulting the vocabulary.
- All sampling uses seeded `np.random.default_rng`; beam ties break by
  stable sort. Stage C rerun must produce byte-identical JSON.

## Testing

`sampler.py` self-tests on a tiny grid (4 byte values × 3 positions) where
the exact joint distribution is enumerable by brute force:

1. Beam output equals the brute-force top-k (order and scores).
2. Sampling frequencies over 50K draws match renormalized probabilities
   within tolerance.
3. `temperature → 0` returns the argmax string for random logit grids.
4. Independent sampler at T→0 also equals argmax (degenerate check).

Guardrail reruns after implementation: `python3 kronecker_codec.py` (smoke)
and `python3 experiments.py 1a` (100% invariant), plus stage A/B reruns to
confirm their numbers are unchanged by the refactor.

## Deliverables / done criteria

- `sampler.py` with passing self-tests.
- `train_lm.py C` producing the three metric blocks in
  `results/lm_results.json["sampling"]`, deterministic across reruns.
- README §4 gains "Proof 4 — sampling without a head" with the numbers;
  README §7 item 1 and CLAUDE.md open-work item 1 marked done.
- No regression in stages A/B or the codec invariants.

## Addendum (found during planning, 2026-08-14)

`train_lm.py`'s corpus is the project's own markdown files (`../*.md`,
`./*.md`), which drift with every doc edit — today's README changes already
made the recorded Proof 3 numbers (0.196 / 0.136, vocab 1,885) irreproducible,
and Task 9's doc edits would break stage C determinism. Resolution: snapshot
the markdown files into a committed `corpus/` directory, point `load_corpus()`
at the snapshot only, and re-baseline Proof 3 once (numbers in README and
CLAUDE.md updated with a re-baseline note). This touches an "established
result" and therefore requires explicit user approval, requested at plan
review.

## Addendum 2 (code review of stage C, 2026-08-14): fair-metric amendments

Review of the implemented metric 1 found the renormalized top-64 NLL
materially flatters Model B: B's top-64 captures ~28% of its true probability
mass vs ~95% for A, so renormalization forgives B ~1.26 nats vs ~0.05 for A,
and B's covered-NLL averages over its easiest 34.5% of examples. Amendments
(all additive; nothing removed):

1. **`nll_full` becomes the headline NLL:** mean −log p(true token) under each
   model's FULL normalized distribution, over ALL evaluated examples — exact
   for A (full softmax) and for B (factorized joint scored directly on the
   true byte string; ground-truth measurement, still vocab-free generation).
   No truncation bias, no coverage asymmetry.
2. **`topk_mass`** (mean captured probability mass of the top-64) is recorded
   per model so the truncation asymmetry is visible.
3. The old renormalized metric is kept as **`nll_top64_renorm`** with coverage,
   for the truncation story only — never as the headline.
4. **Temperature fitting moves to a held-out calibration slice**
   (`val[N_EVAL:2*N_EVAL]`), not train, and **`nll_fitted`** is recorded so the
   quantity tau optimizes is visible next to `ece_fitted`; ECE must be
   captioned as "ECE of the truncated top-64 distribution".
5. Cosmetic: `lpA_k` cast to float64 to match B's path.

## Out of scope

- Vocab-aware ranking or trie-snapping (item 4 of the paper queue).
- Noise-injection sampling (Approach C) — discussed in the paper as an
  alternative, not implemented.
- Any change to the frozen codec design decisions.

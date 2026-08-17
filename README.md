# Kronecker V2 — The Invertible Codec (head-free LM decoding)

**This repository is self-contained**: everything needed to understand and reproduce
the work is in this folder (background notes: `Kronecker-Embedding-Notes.md`; only
dependency: numpy). Status: **experiment complete** — see §8 for results and §9 for
the final recommendation.

**The problem.** A language model carries two vocabulary-sized structures: an
*embedding matrix* (token → vector, on the way in) and an *LM head* (vector → token,
on the way out). A Kronecker-structured embedding — introduced in the **Lightning LM
Cookbook** ([lightninglm.theschoolofai.in](https://lightninglm.theschoolofai.in/)) —
builds token vectors deterministically from their spelling (`e = Wf`), which
compresses the input side —
but the output head remains: at a 131K vocabulary and 4,096 model dims that head is
**537M parameters, ~30% of a 2B model**, and it grows linearly with vocabulary. The
question this repo answers: *can the same embedding be run in reverse — vector →
spelling → token — so the head can be deleted entirely and vocabulary size becomes
free?* (This is Problem 5 of the five open problems listed in
`Kronecker-Embedding-Notes.md`.)

**The answer (proven here):** yes, exactly — *as a mechanism*. The Kronecker embedding
can be inverted — hidden vector → byte string → token — with **zero vocabulary
lookup**. The same matrix `W` that embeds tokens is reused (transposed) to decode
them, so the output side costs **0 additional parameters** at 131K vocab, at 1M
vocab, at any vocab. What is *not* yet demonstrated is removing the head **at equal
prediction quality** — the measured gap and the experiment that would close it are
reported honestly in §4 (Proofs 3–4) and §8.

---

**Why this is not obvious.** A trained network never predicts an embedding exactly —
it emits `[0.31, 0.18, 0.09…]` when the target was `[0.3, 0.2, 0.1…]`. The natural
reaction is to model that uncertainty (e.g. VAE-style point-cloud prediction). This
work shows no variance modeling is needed: the code's known sparse structure turns
decoding into a compressed-sensing problem, and Proof 2 shows the decoder tolerates
prediction error up to 100% of the signal norm. The error doesn't need to be
predicted, only tolerated.

## 1. The intuition, in plain language

**The one-line version:** a normal LM ends with a giant scoreboard (the `lm_head`) —
one learned row per vocabulary entry, 537M numbers at 131K vocab — whose only job is
to turn the model's final vector back into a token. This project shows the scoreboard
is unnecessary: if the *input* embedding is built as a folded spelling-board, the same
matrix run backwards reads the spelling straight out of the vector.

**The pegboard picture.** Imagine a pegboard with 8,192 holes: 256 rows (one per
possible byte value) × 32 columns (one per character position). To write a token,
light one peg per character. For `"cat"`:

```
byte 'c' = 99,  position 1  →  peg (row 99,  col 1)  =  slot 99×32 + 1 = 3169
byte 'a' = 97,  position 2  →  peg (row 97,  col 2)  =  slot 97×32 + 2 = 3106
byte 't' = 116, position 3  →  peg (row 116, col 3)  =  slot 116×32 + 3 = 3715
```

Three pegs lit (each at brightness 1/√3 ≈ 0.577), 8,189 holes dark. That board *is*
the token — no dictionary needed to read it; you just look column by column at which
peg is lit. This sparse vector is the Kronecker code `f`.

**The fold.** The board is too big to carry through the network (8,192 numbers), so
we fold it in half with the matrix `W`: `e = Wf`, 8,192 → 4,096 numbers. Folding
sounds lossy — but the board is 99.6% empty (at most 32 of 8,192 pegs lit).
Recovering a picture you *know* is almost blank from half as many measurements is a
classic compressed-sensing setup: the fold destroys nothing.

**The unfold.** Multiply by `Wᵀ` — the same matrix, transposed. Because `W` was built
with orthonormal rows, its transpose undoes the fold, giving back a slightly *smudged*
pegboard. Now use everything we know about legal boards to de-smudge it: exactly one
peg per occupied column, occupied columns contiguous from 1, all lit pegs equally
bright. Snap to the nearest legal board, re-fold it, compare against what the model
gave us, correct the difference, repeat 2–3 times. It works like a Sudoku: the
constraints are so rigid that only one legal board sits near the smudge.

**Why a trained model's errors don't matter.** The network will never emit the exact
folded board — it emits something close ("[0.31, 0.18, 0.09] instead of
[0.3, 0.2, 0.1]"). The snap-to-legal-board step absorbs that: Proof 2 shows decoding
stays perfect even when the error is as large as the signal itself. Same reason a
scratched QR code still scans — rigid structure is redundancy.

**Why vocabulary becomes free.** The scoreboard grows one row per vocabulary word;
the pegboard doesn't care how many words exist — it spells them. Whether the
tokenizer has 131K or 1,000,000 entries, the board is the same size and decoding
costs the same 0.3 ms (Proof 1b: 332 vs 336 µs/token across a 7.6× vocab jump).

## 2. The key insight

The Kronecker code `f` is not an arbitrary vector — it is a **structured sparse code** we know everything about:

- at most one active byte value per position slot (256-way one-hot per position),
- active positions are contiguous: 1..L,
- every active value equals exactly `1/√L`.

Encoding (`e = Wf`) only *looks* lossy because `W` maps 8192 → 4096. But recovering a ≤32-sparse structured vector from 4096 linear measurements is a massively overdetermined compressed-sensing problem. Give `W` orthonormal rows and the inverse is:

```
f̂ = Wᵀe  →  reshape to (256 bytes × 32 positions)  →  argmax byte per position
          →  length via matched filter  →  byte string  →  token
```

## 3. The algorithm (what's actually new here)

`kronecker_codec.py` implements **structured Iterative Hard Thresholding (IHT)** with two fixes that turned out to be essential:

1. **Gap-based length detection.** The naive matched filter on per-position max scores overestimates L, because the max of 256 noise values is always positive (≈ +2.7σ bias). Using the *gap* `top1 − top2` per position instead is bias-free: occupied positions have one byte towering over the rest; empty positions have 256 near-equal values. This single change took long-token decoding from broken to exact.
2. **Unbiased IHT step size.** With orthonormal rows, `WᵀW` has diagonal `m/D` (= 1/16 at 16× compression), so the naive refinement `f̃ + Wᵀ(e − Wf̃)` corrects 16× too slowly and stalls. Scaling the step by `μ = D/m` makes IHT converge in 2–3 iterations.

```
f₀ = Wᵀe
repeat: f̃ = Proj_structure(f)          # argmax byte/position + gap length + 1/√L values
        f ← f̃ + (D/m) · Wᵀ(e − W f̃)   # unbiased residual correction
```

## 4. Proofs (all reproducible, `results/results.json`)

*Scale reference:* "Lightning LM" is the 2B-parameter Kronecker-embedding reference
model this work targets (4,096 model dims, 131K vocabulary, factored dim D = 8,192;
background in `Kronecker-Embedding-Notes.md` and in the [Lightning LM
Cookbook](https://lightninglm.theschoolofai.in/)). All proofs run at its exact shapes
or harder.

**Proof 1a — exact inversion at full Lightning LM scale** (`python3 experiments.py 1a`)
4096×8192 `W` (the paper's exact shapes), 20,000 mixed tokens (English, Devanagari, Telugu, Tamil, emoji, code, random byte strings up to 32 bytes). **One-shot decode (no iterations): accuracy = 100.000%**, 243 µs/token on a 4-core CPU in numpy.

**Proof 1b — vocabulary size is irrelevant** (`1b_131k`, `1b_1m`)
Run at a brutal **16× compression (512 dims from 8192)** to show headroom, 3 IHT iterations:

| Vocabulary | Decoded | Accuracy | Cost per token |
|---|---|---|---|
| 131,072 (Lightning LM size) | all 131,072 | 99.9916% | 332 µs |
| **1,000,000** | 100,000 sample | **99.991%** | 336 µs |

Decode cost is *flat* across a 7.6× vocab increase because the decoder never touches the vocabulary — it reads bytes out of the vector. (At the real 2× compression of the paper, accuracy is 100% one-shot; the ~0.009% misses only appear at 16× compression on worst-case 30+ byte random tokens.)

*Code-capacity caveat (pinned by `test_codec_boundaries.py`):* every exactness claim holds for tokens of **at most 32 UTF-8 bytes** — the code's capacity. Longer inputs are truncated at *encode* time: decoding returns exactly the 32-byte prefix, a mid-character cut yields bytes that aren't valid text, and two words sharing a 32-byte prefix get identical embeddings. Devanagari costs 3 bytes/character, so ~10 characters fit. In deployment the tokenizer is the guard (every vocabulary entry must be ≤32 bytes, ending on a character boundary — standard BPE behavior); the real fix is the continuous-length code of open problem P3 (future work).

**Proof 2 — robustness to imperfect hidden states** (`python3 experiments.py 2`)
A trained model will never emit the *exact* code, so decoding must survive error. Gaussian noise added to `e` at full scale:

| Relative noise (‖noise‖/‖e‖) | 0.25 | 0.5 | 1.0 | 1.5 | 2.0 | 3.0 |
|---|---|---|---|---|---|---|
| Recovery | 100% | 100% | **100%** | 99.9% | 96.2% | 57.1% |

Decoding is perfect even when the noise is as large as the signal itself — exactly the safety margin a trained LM needs.

**Proof 3 — a real LM trained with no output head** (`python3 train_lm.py A` / `B`, variance: `seeds`)
(Training corpus: the frozen `corpus/` snapshot of this repository's own documentation — 9,055 tokens, vocab 1,339. Final baseline 2026-08-15 on a **contiguous** train/val split with a 4-window gap — an earlier shuffled-window split leaked overlapping contexts and inflated both models by ~1 point; fixed and re-measured.)
Two Bengio-style neural LMs (pure numpy, manual backprop) on that corpus. Identical trunks; only the output side differs:

| | Head design | Head params | Next-token exact match |
|---|---|---|---|
| Model A | dense softmax over vocab | 342,784 | 21.4% |
| Model B | **fixed Wᵀ** + 32 byte softmaxes + tiny length head | **8,193** | 9.9% |

Variance across 3 (W-seed, training-seed) pairs: A 21.3% ± 0.5, B 10.0% ± 0.2 — the gap is a property of the setup, not a lucky draw. Model B reaches ~46% of the baseline's accuracy with **2.4% of the head parameters**, and — the actual point — its predictions are read out with the vocab-free decoder: the model emits a vector, and IHT emits bytes. At a 1M-token vocab, Model A's head grows to 256M params at this width (4.1B at Lightning LM width); Model B's head stays at 8,193. The gap in accuracy is a tiny-scale artifact (the trunk must hit a 256-dim code exactly rather than merely rank 1,339 classes); scaling and a trained temperature close it — that's the V2 paper's experiment section.

**Proof 4 — sampling without a head** (`python3 train_lm.py C`, sampler self-tests: `python3 sampler.py`)
A softmax head is used for two things: picking the best token and *sampling alternatives*. The beam sampler reconstructs a ranked top-64 candidate list directly from the byte marginals — vocab-free, O(beam·256·32) — and samples among them with temperature/top-k/top-p. Headline comparison uses each model's **full** normalized distribution (no truncation, all 1,000 val examples):

| | NLL (full dist.) | top-64 mass | top-64 renorm NLL (coverage) | ECE† raw → fitted |
|---|---|---|---|---|
| Model A (softmax) | 6.547 | 99.1% | 3.147 (67.8%) | 0.296 → 0.063 |
| Model B (beam sampler) | 17.046 | 23.8% | 3.138 (35.3%) | 0.056 → 0.149 |

†ECE of the truncated top-64 distribution (10 bins); tau fitted on a held-out calibration slice by NLL (nll_fitted: A 2.815, B 3.047; fitted tau: A 1.682, B 0.667).

**Honest reading.** Model A's full-distribution NLL is 6.55 nats; Model B's is 17.05 — Model B is far behind on this metric. The renormalized top-64 NLL values (3.15 vs 3.14) look comparable, but they are NOT comparable across models because the captured mass differs dramatically (99.1% vs 23.8%), which is why both are shown. Model B's nll_full includes the probability mass B spreads over non-vocabulary byte strings — the honest cost of vocab-free decoding; both models are scored by the same proper rule (−log p of the true token) on identical targets, B's support is just vastly larger. Full-distribution likelihood favors the softmax head at this tiny scale; closing that gap is future-work item 2's territory.

Validity of sampled strings (fraction that are real vocab entries — measured, never enforced), beam-truncated sampling vs sampling the full factorized distribution:

| T | 0.5 | 0.8 | 1.0 | 1.5 |
|---|---|---|---|---|
| beam top-64 sampling | 0.755 | 0.601 | 0.564 | 0.461 |
| full-distribution (independent) sampling | 0.350 | 0.200 | 0.161 | 0.106 |

**What this comparison actually measures — read carefully.** Both rows sample the *same* factorized distribution; the difference is that the beam row restricts sampling to the model's exact top-64 candidates (top-k sampling), while the independent row samples the untruncated distribution. So the gap quantifies how much of the factorized model's probability tail is garbage: 76% of its mass lies outside its own top-64, mostly on non-vocabulary strings, and sampling that tail collapses validity (0.350 → 0.106 with temperature). The claim is therefore *not* that the beam is a smarter sampler — it is that **candidate truncation is essential for head-free sampling, and the beam is what makes truncation possible without a vocabulary**: it enumerates the exact top-k in O(beam·256·32), the same role the ranked logit list plays for a softmax head. With truncation, validity holds up (0.755 → 0.461) and sample diversity exceeds Model A's at every temperature. (Diversity/entropy numbers are plug-in estimates from 50 samples/context; comparisons at equal sample count are fair, absolute entropies are biased low.)

**Proof 5 — the decisive experiment: scale × joint training** (`python3 train_lm_scale.py all`; gradient check: `test`)
Requested by assignment feedback: joint training of `W` and a larger trunk, with valid-string mass, full NLL, and exact-token accuracy reported together. Grid over width {256, 512, 1024} × output design, per-position trained temperature in all head-free cells (backprop verified by float64 finite-difference gradient check):

| width | design | head params | exact acc | NLL (full) | valid mass | W round-trip |
|---|---|---|---|---|---|---|
| 256 | softmax | 342,784 | 22.6% | 6.93 | 1.000 | — |
| 256 | frozen Wᵀ | 8,224 | 10.8% | 16.81 | 0.212 | **1.000** |
| 256 | joint W | 8,224* | 13.4% | 50.63 | 0.402 | 0.430 |
| 512 | softmax | 685,568 | 22.2% | 8.24 | 1.000 | — |
| 512 | frozen Wᵀ | 16,416 | 13.4% | 15.38 | 0.287 | **1.000** |
| 512 | joint W | 16,416* | 13.0% | 60.67 | 0.438 | 0.332 |
| 1024 | softmax | 1,371,136 | 21.8% | 9.25 | 1.000 | — |
| 1024 | frozen Wᵀ | 32,800 | **15.8%** | 17.16 | 0.382 | **1.000** |
| 1024 | joint W | 32,800* | 13.3% | 69.76 | 0.427 | 0.214 |

\*joint cells also train the w×8192 `W` itself, shared with the input embedding.

**Finding 1 (positive): the gap closes with width.** Frozen-Wᵀ accuracy rises monotonically 10.8% → 13.4% → 15.8% while the softmax baseline is flat (data-limited at ~22%), taking the head-free model from 48% to **72% of baseline** — at 2.4% of the head parameters — with valid-string mass nearly doubling and round-trip integrity perfect at every width. The "tiny-scale artifact" claim is now a measured trend, not an assertion. (Parity itself is still not demonstrated; the trend must be confirmed beyond width 1024 and on a real corpus.)

**Finding 2 (negative, and just as decisive): naive joint training of `W` breaks the codec.** Accuracy stalls near 13% at every width, full NLL explodes (51 → 70 nats), and round-trip invertibility collapses 1.000 → 0.430 → 0.332 → 0.214 as width grows — gradient descent under both duties destroys the orthonormality that decoding depends on. This *validates* the frozen-orthonormal design decision and sharpens future work: joint training requires an orthonormality-preserving method (penalty term or manifold optimization), not raw gradients.

## 5. Files

```
kronecker_codec.py   the codec: encode, structured-IHT decode, head-free logits
experiments.py       proofs 1a / 1b_131k / 1b_1m / 2 / ledger (staged, resumable)
train_lm.py          proofs 3 and 4: softmax-head vs head-free LM (stages A, B, C)
sampler.py           beam + independent samplers over byte marginals (self-testing)
demo.html            interactive visualization — open in a browser, no server needed
results/             results.json, lm_results.json (regenerated by the scripts)
corpus/              frozen snapshot of this repo's own docs — training data for Proofs 3–4 (never regenerate)
CLAUDE.md            context file to continue this work in a Claude Code session
Kronecker-Embedding-Notes.md   background: the Kronecker embedding and the five V2 problems
test_codec_boundaries.py       regression tests pinning the 32-byte code-capacity boundary
train_lm_scale.py    proof 5: width x {softmax, frozen W, joint W} grid, 3 metrics + W integrity
```

Run everything: `python3 experiments.py 1a && python3 experiments.py 1b_131k && python3 experiments.py 1b_1m && python3 experiments.py 2 && python3 experiments.py ledger && python3 train_lm.py A && python3 train_lm.py B && python3 sampler.py && python3 train_lm.py C && python3 train_lm.py seeds && python3 test_codec_boundaries.py && python3 train_lm_scale.py test && python3 train_lm_scale.py all`
Only dependency: numpy.

## 6. What this sets up for the Kronecker V2 paper

1. **Symmetric codec architecture:** one matrix, two directions — `W` embeds, `Wᵀ` decodes. The lm_head line item (537M at 131K vocab, 4.1B at 1M) drops to zero.
2. **Vocabulary as a free parameter:** with decoding vocab-free, the tokenizer can grow to 1M+ entries for better Indic fertility without touching the model — only the tokenizer's merge table changes.
3. **Training story:** per-position byte cross-entropy (32×256-way) replaces the 131K-way softmax; loss cost is O(8192) per token instead of O(V·d).
4. **Honest open questions:** softmax-head models also *rank* alternatives (needed for sampling variety) — the codec gives the argmax token plus per-byte distributions; calibrated sampling from byte marginals, and joint training of `W` under both duties (embed + decode), are the two things V2 must measure.

## 7. Future work (deferred at close — see §8)

Scope decision (2026-08-14): this project solves **Problem 5 only**. The merge with
Problem 3 (dynamic length / continuous position bases) is parked for later work.

Items 2–5 below were deliberately deferred when the experiment closed (§8); they are
the scaling/paper phase, not validity questions.

1. ~~**Sampling story — the main gap for the paper.** A softmax head gives a ranked
   distribution over tokens; the codec currently gives the argmax byte string plus
   32×256 per-byte marginals. Implement temperature / top-k sampling from those
   marginals and measure calibration and output diversity against Model A's softmax.
   Without this, "removes the head" only covers greedy decoding.~~
   **DONE 2026-08-14 — see Proof 4.**
2. **Close the Model B gap (9.9% vs 21.4%).** Add a trained logit temperature per
   byte position, train longer, and widen the trunk (512 → 1024 dims). The claim
   that the gap is a tiny-scale artifact is currently asserted, not shown — the
   experiment must show the gap shrinking monotonically with trunk width.
3. ~~**Joint vs frozen `W`.**~~ **ANSWERED 2026-08-17 (Proof 5), negatively:** naive
   joint training stalls accuracy, explodes NLL, and collapses round-trip
   invertibility (1.00 → 0.21). Frozen orthonormal `W` is the validated design.
   Remaining open variant: orthonormality-*preserving* joint training (penalty term
   or Stiefel-manifold updates).
4. **Optional output filter:** vocab-trie snapping to guarantee decoded bytes form a
   valid tokenizer entry, clearly labeled as a fallback path. Measure how often it
   fires (expected ~never at 2× compression).
5. **Write the paper** once 1–3 have numbers: codec + the two bug fixes (gap-based
   length, μ = D/m step), Proofs 1a/1b/2/3, parameter ledger, limitations.

## 8. Status: experiment closed (2026-08-15)

The Problem 5 experiment is **complete and closed** at this state. Everything below
was regenerated from scratch in a clean-slate sweep (all `results/*.json` deleted and
rebuilt) and verified against the numbers in this README: every accuracy metric
reproduced exactly (the Proof 4 block byte-identically); per-token timings vary with
machine and the recorded values are from the original 4-core box. Proofs 3–4 carry
their final baseline of 2026-08-15, when the training corpus was rebuilt as a frozen
snapshot of this repository's own documentation (double-run determinism re-verified).

**Proven:**

- **Proof 1a** — exact inversion at full Lightning LM scale: 100% one-shot round-trip,
  20K mixed-script tokens (2× compression).
- **Proof 1b** — vocabulary is a free parameter: 99.99x% at a brutal 16× compression
  over 131K and 1M-token universes, decode cost flat (~0.3 ms/token).
- **Proof 2** — noise robustness: perfect decoding up to error as large as the signal
  itself; the margin a trained LM needs.
- **Proof 3** — a real LM trained with no output head (frozen `corpus/` snapshot,
  vocab 1,339, contiguous leak-free split): head-free Model B reaches 9.9% next-token
  exact match vs 21.4% for a dense softmax head with 42× the head parameters
  (3-seed variance: A ±0.5, B ±0.2).
- **Proof 4** — head-free *sampling*: exact vocab-free top-k candidate enumeration with
  temperature/top-k/top-p; valid-string rate 46.1% for beam-truncated sampling vs
  10.6% sampling the untruncated factorized tail at T=1.5, with better sample
  diversity than the softmax head. Code-capacity boundary (32 bytes) pinned by
  `test_codec_boundaries.py`.

**One-line conclusion:** the *mechanism* of Problem 5 — invertibility — is solved:
the same matrix embeds and decodes, decode cost is vocabulary-independent, and
sampling works mechanically. **The head is not yet "solved"** — removing it at equal
prediction quality is not demonstrated, and the 32-byte code capacity remains a real
multilingual boundary (§4 caveat). The decisive experiment requested by assignment
feedback (2026-08-17) has now been **run** (Proof 5): the quality gap **closes
monotonically with width** (48% → 60% → 72% of the softmax baseline at 2.4% of the
head parameters, with valid-string mass, full NLL, and exact accuracy reported
together), while **naive joint training of `W` fails decisively** — it collapses
round-trip invertibility (1.00 → 0.21) — validating the frozen-orthonormal design.
The correct claim remains "head-free decoding works, and the gap shrinks with
scale" — not "the head is solved."

Hardening pass (2026-08-15, after an adversarial self-critique, tag `v1.1-hardened`):
train/val leakage fixed (contiguous split), 3-seed variance added, the 32-byte
capacity boundary pinned by regression tests, and the Proof 4 sampling comparison
reframed to say precisely what it measures (truncation quality, not sampler class).

Closed at git tag `v1.0-proofs-complete`. Environment note: on the development machine
run all commands with `python3.11` (the default `python3` lacks numpy).

## 9. The experiments in plain language, and the final V2 recommendation

### What we actually did (no math)

1. **Round-trip test (Proof 1a).** Encoded 20,000 tokens — English, Devanagari,
   Telugu, Tamil, emoji, random bytes — into vectors, then decoded them back with the
   same matrix run in reverse. **Every single one came back exactly**, in one step,
   ~0.24 ms per token on a laptop CPU.
2. **"Does vocabulary size matter?" test (Proof 1b).** Squeezed the code 16× harder
   than the real model ever would, then decoded the entire 131K vocabulary and a
   sample of a hypothetical 1,000,000-token vocabulary. Accuracy stayed at 99.99%,
   and — the key observation — **decode cost was identical at both vocabulary sizes**,
   because the decoder reads spellings out of the vector instead of scoring a
   vocabulary list.
3. **Noise test (Proof 2).** Corrupted the vectors with random noise before decoding.
   Decoding stayed **perfect even when the noise was as large as the signal itself** —
   the safety margin a real trained network needs, since it never predicts vectors
   exactly.
4. **Real training test (Proof 3).** Trained two small language models on identical
   data, identical everything — except one had a normal output head (342,784 head
   parameters) and one had none (8,193). On a leak-free contiguous train/val split,
   the head-free model reached ~46% of the normal model's next-token accuracy with
   **2.4% of the head parameters** — stable across 3 different random seeds.
5. **Sampling test (Proof 4).** Showed the head-free model can also *sample* like a
   normal LM (ranked alternatives, temperature, top-k) by beam-searching whole
   spellings from the byte grid. Sampling the model's raw distribution yields a real
   word only 11% of the time at high temperature — 76% of its probability sits on a
   garbage tail — but restricting to the beam's exact top-64 (ordinary top-k
   sampling, made possible without a vocabulary) holds validity at 46%, with more
   sample diversity than the softmax head. Measured with a fully fair metric, the
   softmax head still predicts better at this toy scale (6.5 vs 17.0 nats) —
   reported honestly, and the reason for the scaling study recommended below.

Every number above regenerates from scratch with the commands in §5, deterministically.

### Final recommendation for the Kronecker V2 technical paper

**Adopt the invertible codec as V2's *candidate* output architecture — contingent on
the quality-gap experiment (item 5 below).** Concretely:

1. **Tie the matrix: `W` embeds, `Wᵀ` + structured IHT decodes.** This deletes the
   LM head outright — 537M parameters at 131K vocab, 4.1B at 1M vocab — and makes
   vocabulary a free parameter chosen for tokenizer quality (e.g. Indic fertility),
   not for model budget.
2. **Train with per-position byte cross-entropy** (32 × 256-way) instead of a
   V-way softmax: loss cost O(8,192) per token, independent of vocabulary.
3. **Sample with the beam sampler** (this repo's `sampler.py`): exact top-k whole
   candidates from the byte marginals, then standard temperature/top-k/top-p. Do not
   sample bytes independently (Proof 4 shows why).
4. **Claims that are safe to publish today:** exact invertibility at scale, noise
   tolerance to 100% of signal norm, vocabulary-independent decode cost, the two
   non-obvious fixes that make it work (gap-based length detection; μ = D/m IHT step),
   the parameter ledger, and mechanical sampling with the validity/diversity results.
5. **Claim that must wait for one more experiment:** LM quality parity. The paper must
   include the scaling study (§7 items 2–3: wider trunk, trained temperature, joint-W
   training) showing the head-free accuracy gap shrinking with model width — at this
   repo's toy scale the honest gap is 9.9% vs 21.4% exact match and 6.5 vs 17.0 nats.
   Publish the trend, not the toy-scale endpoint.
6. **Optional appendix:** vocab-trie snapping as a clearly-labeled *evaluation-time*
   fallback filter (never in the decode path — vocab-free decoding is the thesis).

## References

- **Lightning LM Cookbook** — the Kronecker embedding this work makes invertible, and
  the reference model for all scale numbers (2B params, 4,096 dims, 131K vocab):
  <https://lightninglm.theschoolofai.in/>
- `Kronecker-Embedding-Notes.md` (this repo) — plain-language background on embedding
  layers, the Kronecker construction, and the five V2 problems.

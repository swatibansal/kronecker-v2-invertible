# Kronecker V2 — Invertible Codec (head-free decoding)

Context file for Claude Code sessions in this folder. Read fully before touching code.

**PROJECT STATUS: decisive experiment COMPLETE (2026-08-17).** Proofs 1a–5 done
(tags `v1.0-proofs-complete`, `v1.1-hardened`). Claims discipline per instructor
feedback: **invertibility (the mechanism) is solved; the head is NOT to be described
as "solved"** — but Proof 5 (train_lm_scale.py) now shows the quality gap closing
monotonically with width (48% → 60% → 72% of the softmax baseline at widths
256/512/1024) and shows naive joint training of W destroys invertibility (round-trip
1.00 → 0.21) — frozen orthonormal W is the validated design. Remaining before any
"solved" claim: parity beyond width 1024 on a real corpus, and the 32-byte
multilingual boundary (P3). Established results below and the frozen `corpus/`
snapshot must be preserved.

## What this project is

Research prototype for "Kronecker Embedding V2": making the Lightning LM Kronecker
embedding (lightninglm.theschoolofai.in) *invertible*, so the same matrix `W` that
embeds tokens (`e = Wf`) also decodes hidden states back to byte strings (`Wᵀ` +
structured IHT). This removes the LM head (537M params at 131K vocab, 30% of the
2B seed) and makes vocabulary size a free parameter (1M vocab costs nothing extra).
This solves Problem 5 of the five V2 problems; the problem list and background are
in `Kronecker-Embedding-Notes.md` (in this repo). Goal: material for a technical paper.

## Established results — do NOT regress these without explicit user approval

- Full Lightning LM scale (W: 4096×8192, orthonormal rows), 20K mixed tokens
  (English/Devanagari/Telugu/Tamil/emoji/random bytes): **100% one-shot round-trip**
  (iters=1), ~243 µs/token CPU.
- 16× compression (512×8192), 3 IHT iterations: **99.9916%** over all 131,072
  vocab tokens; **99.991%** on a 100K sample of a 1,000,000-token universe;
  decode cost flat (~332–336 µs/token) across vocab sizes.
- Noise robustness at full scale: 100% recovery up to relative noise 1.0;
  99.9% at 1.5; 96.2% at 2.0.
- Head-free LM (train_lm.py): Model B (fixed Wᵀ + 32 byte softmaxes + length head,
  8,193 head params) reaches 9.9% next-token exact match vs 21.4% for a dense
  softmax head with 342,784 params, on the frozen corpus (9,055 tokens, vocab 1,339).
  3-seed variance: A ±0.5, B ±0.2 (stage `seeds`). (Final baseline 2026-08-15:
  corpus = frozen snapshot of this repo's own docs; CONTIGUOUS train/val split with
  4-window gap — the earlier shuffled-window split leaked and inflated both models.)
- Head-free sampling (sampler.py + train_lm.py stage C, Proof 4): full-distribution NLL
  A 6.547 / B 17.046 nats; beam-truncated sampling validity 0.461 vs untruncated 0.106
- Scale × joint-W grid (train_lm_scale.py, Proof 5): frozen-Wᵀ exact acc rises
  10.8% → 13.4% → 15.8% over widths 256/512/1024 (softmax flat ~22%); ratio
  48% → 72% at 2.4% of head params; W round-trip 1.0 at every width. Naive joint
  training of W: NLL 51–70 nats, round-trip collapses to 0.21 — do NOT retry
  without orthonormality preservation. Gradient check: `train_lm_scale.py test`.
  at T=1.5; determinism verified (byte-identical across reruns). Metrics in
  `results/lm_results.json["sampling"]`.

## Frozen design decisions

- Code structure: slot = byte_value * POS_DIM + position; active values = 1/√L;
  positions contiguous 1..L; POS_DIM = 32, CHAR_DIM = 256, factored D = 8192.
- W has orthonormal ROWS (QR-based init). W Wᵀ = I_model. Never plain Gaussian
  for headline results.
- Length detection MUST use the top1−top2 gap statistic, not the raw per-position
  max (raw max has a +2.7σ noise bias and overestimates L — this was the first bug).
- IHT residual step MUST be scaled by μ = D/m (WᵀW diagonal is m/D; without μ,
  IHT stalls — this was the second bug). 3 iterations is the standard setting.
- Decoding never consults the vocabulary. Vocab-free decode is the thesis;
  any vocab-snapping fallback must be clearly labeled as a fallback path.

## Environment / how to run

- Pure numpy (no torch — install was blocked in the original sandbox; keep the
  numpy implementation as the reference even if torch is added later).
- On the development machine run everything with `python3.11` — the default
  `python3` (Homebrew) has no numpy. Command blocks below say `python3` for
  portability; substitute `python3.11` locally.
- Stages are sized to run in <3 min each on a small 4-core box with ~3 GB RAM:
  keep decode chunk sizes ≤8,192 rows at D=8192 (32K-row chunks OOM-killed at 3 GB).

```bash
python3 kronecker_codec.py            # smoke test: 5 words round-trip
python3 experiments.py 1a             # full-scale exactness      -> results/results.json
python3 experiments.py 1b_131k        # 131K vocab @16x compression
python3 experiments.py 1b_1m          # 1M-token universe, 100K sample
python3 experiments.py 2              # noise robustness curve
python3 experiments.py ledger         # parameter accounting
python3 train_lm.py A                 # baseline softmax-head LM  -> results/lm_results.json
python3 train_lm.py B                 # head-free LM
python3 sampler.py                    # sampler self-tests
python3 train_lm.py C                 # sampling evaluation (Proof 4)
python3 train_lm.py seeds             # 3-seed variance for Proof 3
python3 test_codec_boundaries.py      # 32-byte capacity boundary regression tests
python3 train_lm_scale.py test        # gradient check for the joint-W backprop
python3 train_lm_scale.py all         # Proof 5 grid -> results/lm_scale_results.json

```

W matrices are cached at /tmp/W_{model_dim}_{seed}.npy by experiments.py.

## Guardrails

- After any change to kronecker_codec.py, rerun the smoke test AND experiments.py 1a;
  the 100% full-scale round-trip is the invariant that must never break.
- Results JSONs are merged in place by stage; delete results/*.json only to
  regenerate everything from scratch.
- Report accuracies honestly with the compression ratio and iteration count —
  100% claims are only valid at 2× compression / one-shot; 16× results are
  99.99x% and must not be rounded up.
- demo.html must stay a single self-contained file (no CDN, no server).
- train_lm.py trains ONLY from the frozen corpus/ snapshot; never re-glob live markdown or regenerate corpus/ — that silently changes Proofs 3–4.

## Future work (deferred at close 2026-08-14 — reopening requires user intent)

1. DONE 2026-08-14 (Proof 4: sampler.py + train_lm.py stage C; metrics in results/lm_results.json["sampling"]) — Calibrated sampling from per-byte marginals (softmax heads rank alternatives;
   byte-factorized heads need a story for temperature/top-k sampling).
2. ~~Joint training of W under both duties vs frozen orthonormal W~~ — ANSWERED
   2026-08-17 (Proof 5): naive joint training collapses invertibility; frozen wins.
   Open variant: orthonormality-preserving joint training (penalty / Stiefel).
3. Trained logit temperature and longer training for Model B to close the 9.9% vs
   21.4% gap; scale trunk beyond 256 dims.
4. Vocab-trie snapping as an optional output filter (guarantee decoded bytes form
   a valid tokenizer entry; measure how often it fires).
5. ~~Merge with Problem 3 (dynamic length / continuous position basis)~~ —
   OUT OF SCOPE per user decision 2026-08-14: this project solves Problem 5 only.
   Parked for later work; the IHT decoder remains the machinery that would make
   non-orthogonal position bases invertible.

# Byte-Marginal Sampling (Proof 4) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement vocab-free temperature/top-k sampling from Model B's 256×32 byte marginals (beam sampler + independent baseline) and measure NLL, calibration, and diversity against Model A's softmax head.

**Architecture:** A new standalone `sampler.py` (pure numpy) enumerates top-k whole byte strings by beam search over positions — exact for this factorized model when beam ≥ k — and samples among them. A new stage `C` in `train_lm.py` retrains Models A/B deterministically (rng-state restore makes stage C reproduce the standalone models exactly) and writes all metrics to `results/lm_results.json["sampling"]`.

**Tech Stack:** Python 3, numpy only. No new dependencies. Spec: `docs/superpowers/specs/2026-08-14-byte-marginal-sampling-design.md`.

**Runtime budget:** every command below completes in <3 min on the 4-core/3 GB box. If stage C exceeds 3 min, reduce `N_EVAL` from 1000 to 500 (it is a named constant).

**Hard invariants (from CLAUDE.md):** `kronecker_codec.py` is NOT modified by this plan. After all tasks, `python3 kronecker_codec.py` and `python3 experiments.py 1a` must still show 100% round-trip. Proof 3 accuracies are re-baselined ONCE in Task 5 (corpus freeze — user-approved); after that, stages A/B/C must be byte-identical across reruns.

---

### Task 1: Initialize git repository

The project folder is not yet a git repo (user was informed during design; commits are part of this workflow).

**Files:** Create: `.gitignore`

- [x] **Step 1: Init repo and ignore caches**

```bash
cd /Users/bansalswati/Claude/Projects/Personal/Kronecker-V2-Invertible
git init
printf '__pycache__/\n*.pyc\n' > .gitignore
```

- [x] **Step 2: Baseline commit of the existing project**

```bash
git add -A
git commit -m "chore: baseline before Proof 4 (byte-marginal sampling)"
```

Expected: commit succeeds, listing CLAUDE.md, README.md, kronecker_codec.py, experiments.py, train_lm.py, demo.html, results/, docs/.

---

### Task 2: `sampler.py` — beam_candidates (TDD)

**Files:**
- Create: `sampler.py` (module + inline self-tests; run via `python3 sampler.py`)

- [x] **Step 1: Write the failing test (brute-force reference + beam exactness)**

Create `sampler.py` with the docstring, `_log_softmax`, the brute-force reference, and the test — but NOT `beam_candidates` yet:

```python
"""
Proof 4 — sampling from byte-position marginals, without a head.

All functions operate on a byte-logit grid (char_dim, pos_dim) and length
logits (pos_dim,). Vocab-free: candidates are whole byte strings enumerated
by beam search over positions; the vocabulary is never consulted.

Because the joint factorizes over positions (score = sum of per-position
byte log-probs + length log-prob), a beam of width >= k returns the EXACT
top-k strings: every prefix of a true top-k string is itself among the k
best prefixes of its length.

Self-tests: python3 sampler.py
"""
import numpy as np


def _log_softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=axis, keepdims=True))


def _brute_force(byte_logits, len_logits):
    """Exact joint distribution by enumeration — test reference only.
    Only feasible on tiny grids (C^P terms)."""
    import itertools
    C, P = byte_logits.shape
    logp = _log_softmax(byte_logits, axis=0)
    loglen = _log_softmax(len_logits)
    out = []
    for L in range(1, P + 1):
        for combo in itertools.product(range(C), repeat=L):
            s = sum(logp[b, p] for p, b in enumerate(combo)) + loglen[L - 1]
            out.append((bytes(combo), float(s)))
    out.sort(key=lambda t: (-t[1], t[0]))
    return out


def run_tests():
    C, P = 4, 3                                  # 4+16+64 = 84 possible strings
    for seed in range(5):
        r = np.random.default_rng(seed)
        bl = r.standard_normal((C, P))
        ll = r.standard_normal(P)
        bf = _brute_force(bl, ll)
        bc = beam_candidates(bl, ll, k=10, beam=16)
        assert [s for s, _ in bc] == [s for s, _ in bf[:10]], f"beam!=brute seed {seed}"
        assert np.allclose([v for _, v in bc], [v for _, v in bf[:10]], atol=1e-9)
    print("test 1 PASS: beam == brute-force top-k (5 seeds)")


if __name__ == "__main__":
    run_tests()
```

- [x] **Step 2: Run to verify it fails**

Run: `python3 sampler.py`
Expected: `NameError: name 'beam_candidates' is not defined`

- [x] **Step 3: Implement `beam_candidates`**

Insert between `_log_softmax` and `_brute_force`:

```python
def beam_candidates(byte_logits, len_logits, k=64, beam=128):
    """Top-k whole byte strings by joint log-prob.
    joint(b_1..b_L) = sum_p logP(b_p | pos p) + logP(L).

    Returns a list of (byte_string, joint_logprob) sorted by descending
    log-prob; ties break deterministically (stable sorts, shorter-length
    block first). Cost O(beam * C * P) — independent of any vocabulary.
    """
    C, P = byte_logits.shape
    logp = _log_softmax(byte_logits, axis=0)            # (C, P)
    loglen = _log_softmax(len_logits)                   # (P,)
    scores = np.zeros(1, dtype=np.float64)              # current prefix scores
    pref = np.zeros((1, 0), dtype=np.int64)             # current prefix bytes
    all_scores, all_prefs = [], []                      # terminated, per length
    for p in range(P):
        ext = scores[:, None] + logp[:, p][None, :]     # (B, C) extensions
        flat = ext.ravel()
        if flat.size > beam:
            idx = np.argpartition(-flat, beam - 1)[:beam]
            idx = idx[np.argsort(-flat[idx], kind="stable")]
        else:
            idx = np.argsort(-flat, kind="stable")
        rows, cols = idx // C, idx % C
        pref = np.concatenate([pref[rows], cols[:, None]], axis=1)
        scores = flat[idx]
        all_scores.append(scores + loglen[p])           # terminate at L = p+1
        all_prefs.append(pref)
    allsc = np.concatenate(all_scores)
    offs = np.cumsum([0] + [len(s) for s in all_scores])
    order = np.argsort(-allsc, kind="stable")[:k]
    out = []
    for o in order:
        blk = int(np.searchsorted(offs, o, side="right")) - 1
        bb = all_prefs[blk][o - offs[blk]]
        out.append((bb.astype(np.uint8).tobytes(), float(allsc[o])))
    return out
```

- [x] **Step 4: Run to verify it passes**

Run: `python3 sampler.py`
Expected: `test 1 PASS: beam == brute-force top-k (5 seeds)`

- [x] **Step 5: Commit**

```bash
git add sampler.py
git commit -m "feat: beam_candidates — exact vocab-free top-k byte strings"
```

---

### Task 3: `sampler.py` — sample_from_candidates (TDD)

**Files:** Modify: `sampler.py`

- [x] **Step 1: Write the failing tests**

Append to `run_tests()` (before the final print if one exists; keep test 1 intact):

```python
    # test 2: T=0 is greedy; sampling frequencies match renormalized joint
    r = np.random.default_rng(7)
    bl = r.standard_normal((C, P))
    ll = r.standard_normal(P)
    bf = _brute_force(bl, ll)
    cands = beam_candidates(bl, ll, k=84, beam=128)     # all 84 strings
    assert len(cands) == 84
    assert sample_from_candidates(cands, temperature=0) == bf[0][0]
    logs = np.array([v for _, v in cands])
    probs = np.exp(logs - logs.max()); probs /= probs.sum()
    srng = np.random.default_rng(11)
    N = 50_000
    counts = {}
    for _ in range(N):
        s = sample_from_candidates(cands, temperature=1.0, rng=srng)
        counts[s] = counts.get(s, 0) + 1
    emp = np.array([counts.get(s, 0) / N for s, _ in cands])
    assert np.abs(emp - probs).max() < 0.01
    assert np.abs(emp - probs).sum() < 0.05
    print("test 2 PASS: T=0 greedy; frequencies match joint probabilities")

    # test 3: top_k and top_p restrict support correctly
    srng = np.random.default_rng(12)
    top5 = {s for s, _ in cands[:5]}
    for _ in range(2000):
        assert sample_from_candidates(cands, 1.0, top_k=5, rng=srng) in top5
    srng = np.random.default_rng(14)
    support = {s for s, _ in cands[: int(np.searchsorted(np.cumsum(probs), 0.9) + 1)]}
    for _ in range(2000):
        assert sample_from_candidates(cands, 1.0, top_p=0.9, rng=srng) in support
    print("test 3 PASS: top_k / top_p restrict support")
```

- [x] **Step 2: Run to verify it fails**

Run: `python3 sampler.py`
Expected: test 1 passes, then `NameError: name 'sample_from_candidates' is not defined`

- [x] **Step 3: Implement**

Insert after `beam_candidates`:

```python
def sample_from_candidates(candidates, temperature=1.0, top_k=None, top_p=None,
                           rng=None):
    """Sample one candidate payload (first tuple element) from tempered,
    renormalized log-probs. Candidates must be sorted by descending log-prob
    (beam_candidates output, or any (payload, logprob) list — e.g. Model A's
    (token_id, logprob)). temperature=0 -> greedy (first candidate)."""
    if temperature <= 0:
        return candidates[0][0]
    logs = np.array([lp for _, lp in candidates], dtype=np.float64) / temperature
    if top_k is not None:
        logs = logs[:top_k]
    p = np.exp(logs - logs.max())
    p /= p.sum()
    if top_p is not None:
        keep = int(np.searchsorted(np.cumsum(p), top_p) + 1)
        p = p[:keep] / p[:keep].sum()
    return candidates[int(rng.choice(len(p), p=p))][0]
```

- [x] **Step 4: Run to verify it passes**

Run: `python3 sampler.py`
Expected: tests 1–3 all PASS (takes ~2–3 s for the 50K draws).

- [x] **Step 5: Commit**

```bash
git add sampler.py
git commit -m "feat: temperature/top-k/top-p sampling over beam candidates"
```

---

### Task 4: `sampler.py` — independent_sample baseline (TDD)

**Files:** Modify: `sampler.py`

- [x] **Step 1: Write the failing test**

Append to `run_tests()`:

```python
    # test 4: independent baseline — argmax at T=0, correct length marginals
    L0 = int(ll.argmax()) + 1
    argmax_s = bytes(int(b) for b in bl.argmax(axis=0)[:L0])
    assert independent_sample(bl, ll, temperature=0) == argmax_s
    srng = np.random.default_rng(13)
    pl = np.exp(_log_softmax(ll))
    lens = np.array([len(independent_sample(bl, ll, 1.0, rng=srng))
                     for _ in range(N)])
    emp_l = np.array([(lens == L).mean() for L in range(1, P + 1)])
    assert np.abs(emp_l - pl).max() < 0.01
    print("test 4 PASS: independent sampler argmax at T=0 + length marginals")
    print("ALL SAMPLER TESTS PASS")
```

- [x] **Step 2: Run to verify it fails**

Run: `python3 sampler.py`
Expected: tests 1–3 pass, then `NameError: name 'independent_sample' is not defined`

- [x] **Step 3: Implement**

Insert after `sample_from_candidates`:

```python
def independent_sample(byte_logits, len_logits, temperature=1.0, rng=None):
    """Baseline sampler: draw L from the tempered length softmax, then each
    of the L bytes independently from its tempered per-position softmax.
    temperature=0 -> argmax length + argmax bytes."""
    if temperature <= 0:
        L = int(len_logits.argmax()) + 1
        return bytes(int(b) for b in byte_logits.argmax(axis=0)[:L])
    pl = np.exp(_log_softmax(len_logits / temperature))
    L = int(rng.choice(len(pl), p=pl)) + 1
    pb = np.exp(_log_softmax(byte_logits / temperature, axis=0))
    return bytes(int(rng.choice(pb.shape[0], p=pb[:, p])) for p in range(L))
```

- [x] **Step 4: Run to verify it passes**

Run: `python3 sampler.py`
Expected: `ALL SAMPLER TESTS PASS`

- [x] **Step 5: Commit**

```bash
git add sampler.py
git commit -m "feat: independent per-position sampler (baseline)"
```

---

### Task 5: Freeze the corpus, refactor `train_lm.py`, re-baseline Proof 3

**Why this task exists:** `load_corpus()` globs `../*.md` and `./*.md` — the training corpus is the project's own documentation. Editing README/CLAUDE.md (done 2026-08-14, and again in Task 9) changes the corpus, so the recorded Proof 3 numbers (acc 0.196 / 0.136, vocab 1,885) are already not exactly reproducible, and stage C determinism would break on every doc edit. Fix: snapshot the markdown files into `corpus/` once, point `load_corpus()` at the snapshot only, and re-baseline Proof 3. **This re-baseline was explicitly approved by the user (plan review, 2026-08-14)** as required by the CLAUDE.md guardrail on established results.

Stage C must also retrain the exact same Model A and Model B as the standalone stages. The module-level `rng` is consumed at import time (the shuffle) and then by each run function; running A then B in one process would give B a different rng state than a standalone B run. Fix: snapshot the post-import rng state and restore it at the top of each run function.

**Files:**
- Create: `corpus/` (snapshot of the current markdown files)
- Modify: `train_lm.py`, `README.md` (Proof 3 numbers), `CLAUDE.md` (established results)

- [x] **Step 0a: Snapshot the corpus**

```bash
cd /Users/bansalswati/Claude/Projects/Personal/Kronecker-V2-Invertible
mkdir -p corpus
for f in ./*.md; do cp "$f" "corpus/local_$(basename "$f")"; done
for f in ../*.md; do cp "$f" "corpus/parent_$(basename "$f")"; done
ls corpus/
```

Expected: `local_CLAUDE.md local_Kronecker-Embedding-Notes.md local_README.md parent_CLAUDE.md parent_ERA-V5-Mixture-Curriculum-Guiding-Summary.md parent_ERA-V5-Session-Summary.md` (prefixes avoid the CLAUDE.md name collision between the two directories). `corpus/` is committed and NEVER regenerated — it is the frozen dataset.

- [x] **Step 0b: Point `load_corpus` at the snapshot only**

Replace the existing `load_corpus` in `train_lm.py` with:

```python
def load_corpus():
    """FROZEN dataset: the corpus/ snapshot taken 2026-08-14. Do not re-glob
    the live markdown files — they drift with every doc edit, which would
    silently change Proof 3/4 numbers."""
    txt = ""
    for p in sorted(glob.glob("corpus/*.md")):
        with open(p, encoding="utf-8") as f:
            txt += f.read() + "\n"
    return txt
```

- [x] **Step 1: Snapshot rng state after the train/val split**

After the line `print(f"train {len(train):,} windows, val {len(val):,}")` add:

```python
_POST_IMPORT_RNG_STATE = rng.bit_generator.state

def _reset_rng():
    """Restore rng to its post-import state so stage C retrains the exact
    same models as standalone stages A and B (byte-identical weights)."""
    rng.bit_generator.state = _POST_IMPORT_RNG_STATE
```

- [x] **Step 2: run_model_A — reset rng, return weights**

First line of `run_model_A` body becomes `_reset_rng()` (before the `U, b = init(...)` line). Change its return to:

```python
    return ok / len(val), CTX * DIM * HID + HID + HID * V, HID * V, \
        {"U": U, "b": b, "Ha": Ha}
```

- [x] **Step 3: run_model_B — reset rng, return weights**

First line of `run_model_B` body becomes `_reset_rng()`. Change its return to:

```python
    return ok / len(val), okb / tot_b, CTX * DIM * HID + HID + HID * 32 + 1, \
        HID * 32 + 1, {"U": U, "b": b, "Hl": Hl, "S": S}
```

- [x] **Step 4: Fix the callers in `__main__`**

```python
    if stage == "A":
        accA, totA, headA, _ = run_model_A(steps=2000)
```
and
```python
    elif stage == "B":
        accB, byteB, totB, headB, _ = run_model_B(steps=2000)
```
(The current `else:` becomes `elif stage == "B":`; stage C is added in Task 6.)

- [x] **Step 5: Re-baseline Proof 3 on the frozen corpus**

Run: `python3 train_lm.py A && python3 train_lm.py B`
Expected: new vocab size and accuracies in the same ballpark as before (A ≈ 0.15–0.25, B ≈ 0.10–0.18, A > B). Note the printed `vocab`, `next-token acc` for A and B, and B's `per-byte acc`. Then run BOTH again:

```bash
python3 train_lm.py A && python3 train_lm.py B
```

Expected: byte-identical accuracies to the first pair of runs (determinism on the frozen corpus). If not identical, the rng handling is wrong — STOP and fix.

- [x] **Step 6: Update the recorded Proof 3 numbers**

With the new numbers from Step 5:

- `README.md` §4 Proof 3: update the vocab count (was 1,885), both accuracy cells (was 19.6% / 13.6%), the "~70% of the baseline's accuracy" sentence if the ratio moved, and Model A's head-param count (`HID * V` = 256 × new vocab; was 482,560). Append to the Proof 3 intro: *"(Re-baselined 2026-08-14 on the frozen `corpus/` snapshot; the corpus previously drifted with the project's own docs.)"*
- `CLAUDE.md` "Established results" bullet 4: same number updates, same re-baseline note.
- `CLAUDE.md` open-work item 3 and `README.md` §7 item 2 mention "13.6% vs 19.6%": update to the new pair.

- [x] **Step 7: Commit**

```bash
git add corpus/ train_lm.py results/lm_results.json README.md CLAUDE.md
git commit -m "feat: freeze training corpus; return weights; re-baseline Proof 3"
```

---

### Task 6: Stage C part 1 — truncated candidate sets, NLL, coverage, ECE, fitted temperature

> **SUPERSEDED IN PART by spec Addendum 2 (fair metrics, 2026-08-14):** the code below
> was implemented as written, then amended in commit 4cc6f21 — `nll_full` headline via
> `_b_true_logprob`, `topk_mass`, tau fitted on held-out `val[N_EVAL:2*N_EVAL]` (not
> train), `nll_fitted` recorded, `lpA_k` float64. Re-executing this plan verbatim would
> rebuild the pre-review version; follow the spec addendum + train_lm.py as merged.

**Files:** Modify: `train_lm.py`

- [x] **Step 1: Add stage-C constants and helpers**

Add after the `_reset_rng` definition:

```python
# ---------------- Stage C: sampling evaluation (Proof 4) ----------------
from sampler import beam_candidates, sample_from_candidates, independent_sample

K, BEAM = 64, 128
N_EVAL, N_CTX, N_SAMP = 1000, 100, 50
TEMPS = [0.5, 0.8, 1.0, 1.5]
BYTES_SET = set(BYTES)

def _b_grids(vb, WB):
    """Model B byte-position logits (N,256,32) incl. trained temperature S,
    and length logits (N,32)."""
    _, h = trunk_forward(vb, WB["U"], WB["b"])
    return (h @ codec.W).reshape(len(vb), 256, 32) * WB["S"], h @ WB["Hl"]

def _truncated(WA, WB, windows):
    """Per-example top-K truncations for both models.
    Returns {"A": (lp_k, true_idx), "B": (lp_k, true_idx)} where lp_k is
    (N, K) log-probs sorted desc and true_idx is (N,) position of the true
    next token in the top-K list, or -1 if not covered."""
    N = len(windows)
    _, hA = trunk_forward(windows, WA["U"], WA["b"])
    lpA = hA @ WA["Ha"]
    lpA = lpA - lpA.max(1, keepdims=True)
    lpA = lpA - np.log(np.exp(lpA).sum(1, keepdims=True))
    topA = np.argsort(-lpA, axis=1, kind="stable")[:, :K]
    lpA_k = np.take_along_axis(lpA, topA, axis=1)
    trueA = np.full(N, -1)
    rows, cols = np.where(topA == windows[:, CTX][:, None])
    trueA[rows] = cols
    F, Ll = _b_grids(windows, WB)
    lpB_k = np.zeros((N, K))
    trueB = np.full(N, -1)
    for i in range(N):
        cands = beam_candidates(F[i], Ll[i], k=K, beam=BEAM)
        lpB_k[i] = [v for _, v in cands]
        tb = BYTES[windows[i, CTX]]
        for j, (s, _) in enumerate(cands):
            if s == tb:
                trueB[i] = j
                break
    return {"A": (lpA_k, trueA), "B": (lpB_k, trueB)}

def _metrics(lp_k, true_idx, tau):
    """(mean NLL over covered, coverage, ECE-10) of the renormalized top-K
    distribution at post-hoc temperature tau. Top-1 is always index 0
    (lists are sorted desc; tau > 0 preserves order)."""
    z = lp_k / tau
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    cov = true_idx >= 0
    nll = -np.log(p[cov, true_idx[cov]] + 1e-12).mean()
    conf, correct = p[:, 0], (true_idx == 0)
    bins = np.minimum((conf * 10).astype(int), 9)
    ece = 0.0
    for b in range(10):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(nll), float(cov.mean()), float(ece)

def _fit_tau(lp_k, true_idx):
    """Post-hoc scalar temperature minimizing covered NLL (grid search)."""
    best, best_tau = np.inf, 1.0
    for t in np.geomspace(0.25, 4.0, 49):
        nll, _, _ = _metrics(lp_k, true_idx, t)
        if nll < best:
            best, best_tau = nll, float(t)
    return best_tau
```

- [x] **Step 2: Add run_stage_C (metrics part) and the `__main__` branch**

Add after `_fit_tau`:

```python
def run_stage_C():
    print("stage C: retraining Model A and Model B (seeded, deterministic)")
    accA, _, _, WA = run_model_A(steps=2000)
    accB, byteB, _, _, WB = run_model_B(steps=2000)
    # Stages A and B must have been run (and recorded) after the corpus freeze.
    ref = json.load(open("results/lm_results.json"))
    assert abs(accA - ref["model_A"]["acc"]) < 1e-12 \
        and abs(accB - ref["model_B"]["acc"]) < 1e-12, \
        "stage C retraining does not reproduce the recorded A/B models"
    out = {"k": K, "beam": BEAM, "n_eval": N_EVAL,
           "n_contexts": N_CTX, "n_samples": N_SAMP}
    T_ev = _truncated(WA, WB, val[:N_EVAL])
    T_tr = _truncated(WA, WB, train[:N_EVAL])
    for m in ("A", "B"):
        nll, cov, ece_raw = _metrics(*T_ev[m], tau=1.0)
        tau = _fit_tau(*T_tr[m])
        _, _, ece_fit = _metrics(*T_ev[m], tau=tau)
        out[f"model_{m}"] = {"nll": nll, "coverage": cov, "ece_raw": ece_raw,
                             "ece_fitted": ece_fit, "fitted_tau": tau}
        print(f"  model {m}: top-{K} NLL {nll:.3f} coverage {cov:.3f} "
              f"ECE {ece_raw:.3f} -> {ece_fit:.3f} (tau {tau:.2f})")
    return out
```

In `__main__`, after the `elif stage == "B":` block add:

```python
    else:  # stage C — sampling evaluation
        RES["sampling"] = run_stage_C()
```

(The existing `json.dump` at the end persists it.)

- [x] **Step 3: Run and sanity-check**

Run: `python3 train_lm.py C`
Expected: retrain prints, then both model lines. Sanity: no assertion failure; `coverage` in (0, 1] for both; Model A coverage likely > 0.8; all NLL/ECE finite. Must finish in <3 min — if not, set `N_EVAL = 500` and rerun.

- [x] **Step 4: Commit**

```bash
git add train_lm.py results/lm_results.json
git commit -m "feat: stage C — top-K NLL, coverage, ECE, fitted temperature"
```

---

### Task 7: Stage C part 2 — diversity, validity, determinism check

**Files:** Modify: `train_lm.py`

- [x] **Step 1: Add the diversity block to run_stage_C**

Insert before `return out` in `run_stage_C`:

```python
    ctx = val[:N_CTX]
    F, Ll = _b_grids(ctx, WB)
    _, hA = trunk_forward(ctx, WA["U"], WA["b"])
    lA = hA @ WA["Ha"]
    candsB = [beam_candidates(F[i], Ll[i], k=K, beam=BEAM) for i in range(N_CTX)]
    candsA = []
    for i in range(N_CTX):
        lp = lA[i] - lA[i].max()
        lp = lp - np.log(np.exp(lp).sum())
        top = np.argsort(-lp, kind="stable")[:K]
        candsA.append([(int(t), float(lp[t])) for t in top])
    srng = np.random.default_rng(42)
    div = []
    for T in TEMPS:
        row = {"T": T}
        for name, cl in (("A", candsA), ("beam", candsB)):
            distinct, ent, valid = [], [], []
            for i in range(N_CTX):
                samples = [sample_from_candidates(cl[i], T, rng=srng)
                           for _ in range(N_SAMP)]
                c = {}
                for s in samples:
                    c[s] = c.get(s, 0) + 1
                pr = np.array(list(c.values())) / N_SAMP
                distinct.append(len(c) / N_SAMP)
                ent.append(float(-(pr * np.log(pr)).sum()))
                if name == "beam":
                    valid.append(float(np.mean([s in BYTES_SET for s in samples])))
            row[f"distinct_{name}"] = float(np.mean(distinct))
            row[f"entropy_{name}"] = float(np.mean(ent))
            if name == "beam":
                row["validity_beam"] = float(np.mean(valid))
        iv = [float(np.mean([independent_sample(F[i], Ll[i], T, rng=srng)
                             in BYTES_SET for _ in range(N_SAMP)]))
              for i in range(N_CTX)]
        row["validity_independent"] = float(np.mean(iv))
        div.append(row)
        print(f"  T={T}: distinct A {row['distinct_A']:.3f} beam "
              f"{row['distinct_beam']:.3f} | validity beam "
              f"{row['validity_beam']:.3f} indep {row['validity_independent']:.3f}")
    out["diversity"] = div
```

- [x] **Step 2: Run stage C fully**

Run: `python3 train_lm.py C`
Expected: metric lines from Task 6 plus one line per temperature. Sanity: `validity_independent` decreases as T rises and sits well below `validity_beam` at T=1.5 (this is the headline figure); `distinct_*` increases with T for both models. Under 3 min.

- [x] **Step 3: Determinism check (frozen requirement)**

```bash
python3 -c "import json; json.dump(json.load(open('results/lm_results.json'))['sampling'], open('/tmp/s1.json','w'), indent=2)"
python3 train_lm.py C
python3 -c "import json; json.dump(json.load(open('results/lm_results.json'))['sampling'], open('/tmp/s2.json','w'), indent=2)"
diff /tmp/s1.json /tmp/s2.json && echo DETERMINISTIC
```

Expected: `DETERMINISTIC` (no diff output). If it differs, find the unseeded randomness before proceeding.

- [x] **Step 4: Commit**

```bash
git add train_lm.py results/lm_results.json
git commit -m "feat: stage C — diversity vs temperature, validity rates"
```

---

### Task 8: Guardrail reruns (codec invariants untouched)

**Files:** none modified — verification only.

- [x] **Step 1: Codec smoke test**

Run: `python3 kronecker_codec.py`
Expected: all 5 words print `exact=True`.

- [x] **Step 2: Full-scale round-trip invariant**

Run: `python3 experiments.py 1a`
Expected: accuracy 1.0 reported; `results/results.json` `proof1a_fullscale.accuracy` remains `1.0`.

- [x] **Step 3: Sampler self-tests once more**

Run: `python3 sampler.py`
Expected: `ALL SAMPLER TESTS PASS`

- [x] **Step 4: Commit any results-file churn**

```bash
git add -A
git commit -m "test: guardrail reruns — codec invariants intact" || echo "nothing to commit"
```

---

### Task 9: Documentation — Proof 4 in README, check off item 1

**Files:**
- Modify: `README.md` (§4 proofs, §5 files, §7 next steps)
- Modify: `CLAUDE.md` (open work list, run commands)

- [x] **Step 1: Add Proof 4 to README §4**

After the Proof 3 block, add the section below, replacing each `<...>` with the measured value from `results/lm_results.json["sampling"]` (these are run outputs, available after Task 7):

```markdown
**Proof 4 — sampling without a head** (`python3 train_lm.py C`, sampler self-tests: `python3 sampler.py`)
A softmax head is used for two things: picking the best token and *sampling alternatives*. The beam sampler reconstructs a ranked top-64 candidate list directly from the byte marginals — vocab-free, O(beam·256·32) — and samples among them with temperature/top-k/top-p. Headline comparison uses each model's FULL normalized distribution (no truncation, all val examples):

| | NLL (full dist.) | top-64 mass | top-64 renorm NLL (coverage) | ECE† raw → fitted |
|---|---|---|---|---|
| Model A (softmax) | <model_A.nll_full> | <model_A.topk_mass> | <model_A.nll_top64_renorm> (<coverage>) | <ece_raw> → <ece_fitted> |
| Model B (beam sampler) | <model_B.nll_full> | <model_B.topk_mass> | <model_B.nll_top64_renorm> (<coverage>) | <ece_raw> → <ece_fitted> |

†ECE of the truncated top-64 distribution (10 bins); tau fitted on a held-out calibration slice by NLL (nll_fitted: A <model_A.nll_fitted>, B <model_B.nll_fitted>).

State the honest reading in prose: Model B's full-distribution NLL vs Model A's (report the actual gap and direction — the renormalized top-64 numbers are NOT comparable across models because captured mass differs, which is why both are shown).

Validity of sampled strings (fraction that are real vocab entries — measured, never enforced), beam sampler vs the naive independent-per-position baseline:

| T | 0.5 | 0.8 | 1.0 | 1.5 |
|---|---|---|---|---|
| beam sampler | <validity_beam per T> |
| independent baseline | <validity_independent per T> |

The independent baseline's validity collapses with temperature while the beam sampler's holds — sampling whole candidate strings, not independent bytes, is what makes head-free sampling usable. (Diversity/entropy numbers are plug-in estimates from 50 samples/context; comparisons between models at equal sample count are fair, absolute entropies are biased low.)
```

- [x] **Step 2: README housekeeping**

- §5 file list: add `sampler.py       beam + independent samplers over byte marginals (self-testing)`.
- §5 run-everything line: append `&& python3 sampler.py && python3 train_lm.py C`.
- §7 item 1: mark done, e.g. prefix with `~~` ... `~~ DONE 2026-08-14 — see Proof 4.` (keep the original text readable).

- [x] **Step 3: CLAUDE.md housekeeping**

- Open work item 1: mark `DONE 2026-08-14 (Proof 4: sampler.py + train_lm.py stage C)`.
- Add to the run-commands block: `python3 sampler.py            # sampler self-tests` and `python3 train_lm.py C         # sampling evaluation (Proof 4)`.

- [x] **Step 4: Commit**

```bash
git add README.md CLAUDE.md
git commit -m "docs: Proof 4 — head-free sampling results; check off paper-queue item 1"
```

---

## Done criteria (from the spec)

- `sampler.py` self-tests pass; stage C metrics in `results/lm_results.json["sampling"]`, byte-identical across reruns.
- Stages A/B report the re-baselined 0.180 / 0.109 (frozen corpus, Task 5) byte-identically across reruns; codec smoke + 1a still 100%.
- README Proof 4 with measured numbers; item 1 checked off in README §7 and CLAUDE.md.

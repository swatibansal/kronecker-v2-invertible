"""
Proof 3 — a real language model trained WITHOUT an output head.

Two neural probabilistic LMs (Bengio-style, pure numpy, manual backprop) share
an IDENTICAL trunk and differ ONLY in the output side:

  Model A (baseline): trunk -> dense softmax head over the vocab
                      head params = hidden * V           (grows with vocab)
  Model B (ours):     trunk -> FIXED W^T (the same matrix the input embedding
                      uses) -> 32 per-position byte softmaxes (+ tiny length head)
                      head params = hidden * 32 = 8,192  (vocab-independent)

Model B never sees "token IDs" on the output side: it is trained to place its
hidden state near the target token's Kronecker CODE, and predictions are read
out with the vocab-free IHT decoder from kronecker_codec.py.

Corpus: the frozen corpus/ snapshot (taken 2026-08-14). Metric: next-token
exact-match accuracy on a held-out split — directly comparable across the two
output designs.
"""

import glob, json, os, re, time
import numpy as np
from kronecker_codec import KroneckerCodec

rng = np.random.default_rng(0)

# ---------------- data ----------------
def load_corpus():
    """FROZEN dataset: a snapshot of this repository's own documentation
    (README, CLAUDE.md, background notes), taken 2026-08-15. Do not re-glob
    the live markdown files — they drift with every doc edit, which would
    silently change Proof 3/4 numbers."""
    files = sorted(glob.glob("corpus/*.md"))
    assert len(files) == 3, f"frozen corpus corrupted: {files}"
    txt = ""
    for p in files:
        with open(p, encoding="utf-8") as f:
            txt += f.read() + "\n"
    return txt

tokens = re.findall(r"[A-Za-zऀ-ॿ]+|[0-9]+|[^\sA-Za-z0-9ऀ-ॿ]",
                    load_corpus().lower())
tokens = [t[:32] for t in tokens]
vocab = sorted(set(tokens))
tok2id = {t: i for i, t in enumerate(vocab)}
ids = np.array([tok2id[t] for t in tokens])
V = len(vocab)
print(f"corpus: {len(tokens):,} tokens, vocab {V:,}")

CTX, DIM, HID = 4, 256, 256
codec = KroneckerCodec(model_dim=DIM, char_dim=256, pos_dim=32, seed=3)
EMB = codec.encode_batch(vocab).astype(np.float32)          # frozen input codes
BYTES = [t.encode("utf-8")[:32] for t in vocab]
BYTE_TARGET = np.zeros((V, 32), dtype=np.int64)             # byte value per pos
LENS = np.array([len(b) for b in BYTES])
for i, b in enumerate(BYTES):
    BYTE_TARGET[i, :len(b)] = np.frombuffer(b, dtype=np.uint8)

X_ids = np.lib.stride_tricks.sliding_window_view(ids, CTX + 1).copy()
# CONTIGUOUS split (leakage fix, 2026-08-15): windows overlap with stride 1, so a
# shuffled split leaks — a val window's answer is reconstructible from its shifted
# train neighbours. Val = the corpus tail; a CTX-window gap removes any window that
# shares tokens with the val region.
n_val = max(2000, len(X_ids) // 10)
train, val = X_ids[: -(n_val + CTX)], X_ids[-n_val:]
print(f"train {len(train):,} windows, val {len(val):,} (contiguous, {CTX}-window gap)")
_POST_IMPORT_RNG_STATE = rng.bit_generator.state

def _reset_rng(rng_seed=None):
    """Restore rng to its post-import state so stage C retrains the exact
    same models as standalone stages A and B (byte-identical weights).
    With rng_seed set, seed a fresh stream instead (seed-variance stage)."""
    if rng_seed is None:
        rng.bit_generator.state = _POST_IMPORT_RNG_STATE
    else:
        rng.bit_generator.state = np.random.default_rng(rng_seed).bit_generator.state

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

def _b_true_logprob(F, Ll, tgt):
    """log p(true byte string) under B's FULL factorized joint (no truncation)."""
    lsb = F - F.max(1, keepdims=True)
    lsb = lsb - np.log(np.exp(lsb).sum(1, keepdims=True))      # (N,256,32)
    lsl = Ll - Ll.max(1, keepdims=True)
    lsl = lsl - np.log(np.exp(lsl).sum(1, keepdims=True))      # (N,32)
    tb, Ls = BYTE_TARGET[tgt], LENS[tgt]
    rows = np.arange(len(tgt))[:, None]
    per_pos = lsb[rows, tb, np.arange(32)[None, :]]
    mask = np.arange(32)[None, :] < Ls[:, None]
    return (per_pos * mask).sum(1) + lsl[np.arange(len(tgt)), Ls - 1]

def _truncated(WA, WB, windows):
    """Per-example top-K truncations for both models.
    Returns {"A": (lp_k, true_idx, true_lp), "B": (lp_k, true_idx, true_lp)}
    where lp_k is (N, K) log-probs sorted desc, true_idx is (N,) position of
    the true next token in the top-K list (or -1 if not covered), and true_lp
    is (N,) log p(true token) under the FULL (untruncated) distribution."""
    N = len(windows)
    _, hA = trunk_forward(windows, WA["U"], WA["b"])
    lpA = (hA @ WA["Ha"]).astype(np.float64)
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
    trueA_lp = lpA[np.arange(N), windows[:, CTX]]
    trueB_lp = _b_true_logprob(F, Ll, windows[:, CTX])
    return {"A": (lpA_k, trueA, trueA_lp), "B": (lpB_k, trueB, trueB_lp)}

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
    T_cal = _truncated(WA, WB, val[N_EVAL:2 * N_EVAL])
    for m in ("A", "B"):
        lp_k, ti, tlp = T_ev[m]
        nll_r, cov, ece_raw = _metrics(lp_k, ti, 1.0)
        tau = _fit_tau(T_cal[m][0], T_cal[m][1])
        nll_fit, _, ece_fit = _metrics(lp_k, ti, tau)
        out[f"model_{m}"] = {
            "nll_full": float(-tlp.mean()),
            "nll_top64_renorm": nll_r, "coverage": cov,
            "topk_mass": float(np.exp(lp_k).sum(1).mean()),
            "ece_raw": ece_raw, "ece_fitted": ece_fit,
            "nll_fitted": nll_fit, "fitted_tau": tau}
        print(f"  model {m}: NLL(full) {-tlp.mean():.3f} | top-{K} renorm NLL {nll_r:.3f} "
              f"cov {cov:.3f} mass {np.exp(lp_k).sum(1).mean():.3f} | "
              f"ECE {ece_raw:.3f} -> {ece_fit:.3f} (tau {tau:.2f}, NLL_fit {nll_fit:.3f})")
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
    return out

# ---------------- shared trunk ----------------
def init(shape, scale=None):
    scale = scale or 1.0 / np.sqrt(shape[0])
    return (rng.standard_normal(shape) * scale).astype(np.float32)

class Adam:
    def __init__(self, params, lr=2e-3):
        self.p, self.lr, self.t = params, lr, 0
        self.m = [np.zeros_like(x) for x in params]
        self.v = [np.zeros_like(x) for x in params]
    def step(self, grads):
        self.t += 1
        for i, (x, g) in enumerate(zip(self.p, grads)):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            mh = self.m[i] / (1 - 0.9 ** self.t)
            vh = self.v[i] / (1 - 0.999 ** self.t)
            x -= self.lr * mh / (np.sqrt(vh) + 1e-8)

def trunk_forward(batch, U, b):
    x = EMB[batch[:, :CTX]].reshape(len(batch), CTX * DIM)   # frozen embeddings
    a = x @ U + b
    h = np.tanh(a)
    return x, h

def trunk_backward(x, h, dh, U):
    da = dh * (1 - h * h)
    return x.T @ da, da.sum(0), None  # dU, db

def softmax_ce(logits, target_ids):
    logits = logits - logits.max(1, keepdims=True)
    p = np.exp(logits); p /= p.sum(1, keepdims=True)
    loss = -np.log(p[np.arange(len(p)), target_ids] + 1e-12).mean()
    p[np.arange(len(p)), target_ids] -= 1
    return loss, p / len(p)

# ---------------- Model A: dense softmax head ----------------
def run_model_A(steps=3000, bs=256, rng_seed=None):
    _reset_rng(rng_seed)
    U, b = init((CTX * DIM, HID)), np.zeros(HID, np.float32)
    Ha = init((HID, V))
    opt = Adam([U, b, Ha])
    for s in range(steps):
        batch = train[rng.integers(0, len(train), bs)]
        x, h = trunk_forward(batch, U, b)
        loss, dlog = softmax_ce(h @ Ha, batch[:, CTX])
        dU, db, _ = trunk_backward(x, h, dlog @ Ha.T, U)
        opt.step([dU, db, h.T @ dlog])
        if s % 500 == 0:
            print(f"  A step {s}: loss {loss:.3f}", flush=True)
    # eval: exact next-token match
    ok = 0
    for i in range(0, len(val), 4096):
        vb = val[i:i + 4096]
        _, h = trunk_forward(vb, U, b)
        ok += ((h @ Ha).argmax(1) == vb[:, CTX]).sum()
    return ok / len(val), CTX * DIM * HID + HID + HID * V, HID * V, \
        {"U": U, "b": b, "Ha": Ha}

# ---------------- Model B: head-free (fixed W^T + tiny length head) ----------
def run_model_B(steps=3000, bs=256, rng_seed=None):
    _reset_rng(rng_seed)
    U, b = init((CTX * DIM, HID)), np.zeros(HID, np.float32)
    Hl = init((HID, 32))                     # length head: 8,192 params total
    S = np.float32(12.0)                     # single FIXED logit scale (training it
                                             # is open-work item 3; counted in head params)
    opt = Adam([U, b, Hl])
    Wf = codec.W                              # (DIM, 8192) FIXED — reused, untrained
    for s in range(steps):
        batch = train[rng.integers(0, len(train), bs)]
        tgt = batch[:, CTX]
        x, h = trunk_forward(batch, U, b)
        F = (h @ Wf).reshape(bs, 256, 32) * S          # byte-position logits
        # per-position byte CE, masked beyond token length
        Ls = LENS[tgt]; mask = np.arange(32)[None, :] < Ls[:, None]
        Fm = F - F.max(1, keepdims=True)
        P = np.exp(Fm); P /= P.sum(1, keepdims=True)
        tb = BYTE_TARGET[tgt]                           # (bs, 32)
        rows = np.arange(bs)[:, None]
        loss_b = -(np.log(P[rows, tb, np.arange(32)[None, :]] + 1e-12) * mask).sum() / mask.sum()
        dF = P.copy(); dF[rows, tb, np.arange(32)[None, :]] -= 1
        dF *= (mask[:, None, :] / mask.sum())
        # length head CE
        loss_l, dlogl = softmax_ce(h @ Hl, Ls - 1)
        dh = (dF.reshape(bs, -1) * S) @ Wf.T + dlogl @ Hl.T
        dU, db, _ = trunk_backward(x, h, dh, U)
        opt.step([dU, db, h.T @ dlogl])
        if s % 500 == 0:
            print(f"  B step {s}: byte-loss {loss_b:.3f} len-loss {loss_l:.3f}", flush=True)
    # eval: VOCAB-FREE decode — argmax byte per position + length head
    ok = okb = tot_b = 0
    for i in range(0, len(val), 4096):
        vb = val[i:i + 4096]
        _, h = trunk_forward(vb, U, b)
        F = (h @ Wf).reshape(len(vb), 256, 32)
        Lh = (h @ Hl).argmax(1) + 1
        bb = F.argmax(1)
        tgt = vb[:, CTX]
        for j in range(len(vb)):
            pred = bytes(int(v) for v in bb[j, :Lh[j]])
            true = BYTES[tgt[j]]
            ok += pred == true
            m = min(len(pred), len(true))
            okb += sum(pred[k] == true[k] for k in range(m))
            tot_b += len(true)
    return ok / len(val), okb / tot_b, CTX * DIM * HID + HID + HID * 32 + 1, \
        HID * 32 + 1, {"U": U, "b": b, "Hl": Hl, "S": S}

# ---------------- Stage seeds: variance across random draws ----------------
def run_stage_seeds():
    """Retrain A and B under 3 different (W-seed, training-seed) pairs and
    report mean +/- std, quantifying sensitivity to both the frozen-W draw
    and the training randomness. Pair (3, headline) is the canonical run."""
    global codec, EMB
    base_codec, base_EMB = codec, EMB
    pairs = [(3, None), (4, 101), (5, 102)]      # (W seed, training rng seed)
    accsA, accsB = [], []
    for wseed, tseed in pairs:
        if wseed == 3:
            codec, EMB = base_codec, base_EMB
        else:
            codec = KroneckerCodec(model_dim=DIM, char_dim=256, pos_dim=32, seed=wseed)
            EMB = codec.encode_batch(vocab).astype(np.float32)
        accA, _, _, _ = run_model_A(steps=2000, rng_seed=tseed)
        accB, _, _, _, _ = run_model_B(steps=2000, rng_seed=tseed)
        accsA.append(float(accA)); accsB.append(float(accB))
        print(f"  W-seed {wseed}, train-seed {tseed or 'headline'}: "
              f"A {accA:.4f}  B {accB:.4f}", flush=True)
    codec, EMB = base_codec, base_EMB
    return {"pairs": [[w, t if t is not None else 0] for w, t in pairs],
            "acc_A": accsA, "acc_B": accsB,
            "mean_A": float(np.mean(accsA)), "std_A": float(np.std(accsA)),
            "mean_B": float(np.mean(accsB)), "std_B": float(np.std(accsB))}

if __name__ == "__main__":
    import sys
    stage = sys.argv[1] if len(sys.argv) > 1 else "A"
    os.makedirs("results", exist_ok=True)
    path = "results/lm_results.json"
    RES = json.load(open(path)) if os.path.exists(path) else {"vocab": V}
    RES["vocab"] = V
    t0 = time.perf_counter()
    if stage == "A":
        accA, totA, headA, _ = run_model_A(steps=2000)
        print(f"Model A (softmax head): next-token acc {accA:.4f}, head params {headA:,}")
        RES["model_A"] = {"acc": float(accA), "head_params": int(headA),
                          "total_params": int(totA), "runtime_s": time.perf_counter() - t0}
    elif stage == "B":
        accB, byteB, totB, headB, _ = run_model_B(steps=2000)
        print(f"Model B (head-free)   : next-token acc {accB:.4f}, per-byte acc {byteB:.4f}, head params {headB:,}")
        RES["model_B"] = {"acc": float(accB), "byte_acc": float(byteB),
                          "head_params": int(headB), "total_params": int(totB),
                          "runtime_s": time.perf_counter() - t0}
    elif stage == "C":  # sampling evaluation
        RES["sampling"] = run_stage_C()
    elif stage == "seeds":  # variance across W-seed and training-seed draws
        RES["seed_variance"] = run_stage_seeds()
    else:
        raise SystemExit(f"unknown stage {stage!r}; use A, B, C, or seeds")
    json.dump(RES, open(path, "w"), indent=2)
    print("Saved", path)

"""
The decisive experiment (assignment feedback, 2026-08-17): does the head-free
quality gap close with scale and with joint training of W?

Grid: trunk/model width w in {256, 512, 1024}  x  output side in
  softmax  - dense trained head over the vocab (baseline; head = w x V)
  frozen   - fixed orthonormal W^T + 32 byte softmaxes, trained per-position
             temperature S_p (32 params) + length head (head = w*32 + 32)
  joint    - same as frozen but W is TRAINED under BOTH duties: it embeds the
             input tokens AND decodes the output (fully tied, w x 8192 params
             shared with the input side, initialized orthonormal)

Every cell reports the instructor's three metrics TOGETHER, plus one integrity
metric of our own:
  exact_acc   - vocab-free next-token exact match (byte argmax + length head)
  nll_full    - mean -log p(true token) under the FULL normalized distribution
  valid_mass  - mean total probability assigned to real vocabulary strings
                (exactly computable at vocab 1,339; softmax baseline = 1.0)
  roundtrip   - encode+decode round-trip accuracy of the final W over the whole
                vocab (3 IHT iters) — does training W destroy invertibility?

Usage (each cell is a separate, deterministic, resumable invocation):
  python3 train_lm_scale.py test            # gradient check (float64, tiny w)
  python3 train_lm_scale.py <width> <mode>  # one cell, e.g. 512 joint
  python3 train_lm_scale.py all             # all 9 cells
Results merge into results/lm_scale_results.json.
"""
import json, os, sys, time
import numpy as np
from kronecker_codec import KroneckerCodec
from train_lm import (train, val, CTX, V, vocab, BYTES, BYTE_TARGET, LENS,
                      Adam, softmax_ce)

WIDTHS = [256, 512, 1024]
MODES = ["softmax", "frozen", "joint"]
STEPS, BS = 2000, 256

SLOT_IDX = BYTE_TARGET * 32 + np.arange(32)[None, :]        # (V, 32)
MASKV = (np.arange(32)[None, :] < LENS[:, None])            # (V, 32)
SQL = (1.0 / np.sqrt(LENS)).astype(np.float64)              # (V,)


def embed(W, tok_ids):
    """e = W f for a batch of token ids, computed live from W (n, w)."""
    sl = SLOT_IDX[tok_ids]                                   # (n, 32)
    msk = MASKV[tok_ids]                                     # (n, 32)
    g = W[:, sl.ravel()].T.reshape(len(tok_ids), 32, W.shape[0])
    return (g * msk[:, :, None]).sum(1) * SQL[tok_ids][:, None]


def embed_backward(dW, de, tok_ids):
    """Scatter-add input-duty gradients into dW (in place)."""
    sl = SLOT_IDX[tok_ids]                                   # (n, 32)
    msk = MASKV[tok_ids]
    contrib = de * SQL[tok_ids][:, None]                     # (n, w)
    rows, poss = np.where(msk)
    np.add.at(dW.T, sl[rows, poss], contrib[rows])


def _log_softmax(x, axis):
    x = x - x.max(axis=axis, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=axis, keepdims=True))


def forward_backward(params, batch, mode, EMB=None):
    """One training step's loss and analytic gradients (pure function so the
    gradient check can call it). params: dict; batch: (bs, CTX+1) ids."""
    bs = len(batch)
    tgt = batch[:, CTX]
    U, b = params["U"], params["b"]
    if mode == "joint":
        e = embed(params["W"], batch[:, :CTX].ravel())
        x = e.reshape(bs, -1)                                # (bs, CTX*w)
    else:
        x = EMB[batch[:, :CTX]].reshape(bs, -1)
    a = x @ U + b
    h = np.tanh(a)
    grads = {}
    if mode == "softmax":
        loss, dlog = softmax_ce(h @ params["Ha"], tgt)
        dh = dlog @ params["Ha"].T
        grads["Ha"] = h.T @ dlog
    else:
        W, S_p, Hl = params["W"], params["S_p"], params["Hl"]
        F_raw = (h @ W).reshape(bs, 256, 32)
        F = F_raw * S_p[None, None, :]
        Ls = LENS[tgt]
        mask = np.arange(32)[None, :] < Ls[:, None]
        Fm = F - F.max(1, keepdims=True)
        P = np.exp(Fm); P /= P.sum(1, keepdims=True)
        tb = BYTE_TARGET[tgt]
        rows = np.arange(bs)[:, None]
        pcols = np.arange(32)[None, :]
        loss_b = -(np.log(P[rows, tb, pcols] + 1e-12) * mask).sum() / mask.sum()
        dF = P.copy(); dF[rows, tb, pcols] -= 1
        dF *= (mask[:, None, :] / mask.sum())
        loss_l, dlogl = softmax_ce(h @ Hl, Ls - 1)
        loss = loss_b + loss_l
        grads["S_p"] = (F_raw * dF).sum((0, 1))
        dF_raw = (dF * S_p[None, None, :]).reshape(bs, -1)
        dh = dF_raw @ W.T + dlogl @ Hl.T
        grads["Hl"] = h.T @ dlogl
        dW = h.T @ dF_raw                                    # output duty
        if mode == "joint":
            grads["W"] = dW
        # frozen mode: W has no gradient
    da = dh * (1 - h * h)
    grads["U"] = x.T @ da
    grads["b"] = da.sum(0)
    if mode == "joint":
        de = (da @ U.T).reshape(bs * CTX, -1)                # input duty
        embed_backward(grads["W"], de, batch[:, :CTX].ravel())
    return loss, grads, h


# ---------------- evaluation ----------------
def _grids(h, W, S_p, Hl):
    F = (h @ W).reshape(len(h), 256, 32) * S_p[None, None, :]
    return F, h @ Hl


def _score_all_vocab(F_i, l_i):
    """log p(v) for every vocab string v under one example's grids. (V,)"""
    lsb = _log_softmax(F_i, axis=0)                          # (256, 32)
    lsl = _log_softmax(l_i, axis=-1)                         # (32,)
    per = lsb[BYTE_TARGET, np.arange(32)[None, :]]           # (V, 32)
    return (per * MASKV).sum(1) + lsl[LENS - 1]


def eval_headfree(params, W):
    S_p, Hl = params["S_p"], params["Hl"]
    ok = 0
    nll, mass = [], []
    for i in range(0, len(val), 512):
        vb = val[i:i + 512]
        if "EMB" in params:
            x = params["EMB"][vb[:, :CTX]].reshape(len(vb), -1)
        else:
            x = embed(W, vb[:, :CTX].ravel()).reshape(len(vb), -1)
        h = np.tanh(x @ params["U"] + params["b"])
        F, Ll = _grids(h, W, S_p, Hl)
        Lh = Ll.argmax(1) + 1
        bb = F.argmax(1)
        tgt = vb[:, CTX]
        for j in range(len(vb)):
            pred = bytes(int(v) for v in bb[j, :Lh[j]])
            ok += pred == BYTES[tgt[j]]
            scores = _score_all_vocab(F[j], Ll[j])
            nll.append(-scores[tgt[j]])
            mass.append(np.exp(scores).sum())
    return ok / len(val), float(np.mean(nll)), float(np.mean(mass))


def eval_softmax(params, EMB):
    ok = 0
    nll = []
    for i in range(0, len(val), 2048):
        vb = val[i:i + 2048]
        x = EMB[vb[:, :CTX]].reshape(len(vb), -1)
        h = np.tanh(x @ params["U"] + params["b"])
        logits = h @ params["Ha"]
        lp = _log_softmax(logits, axis=1)
        ok += (logits.argmax(1) == vb[:, CTX]).sum()
        nll.extend(-lp[np.arange(len(vb)), vb[:, CTX]])
    return ok / len(val), float(np.mean(nll)), 1.0


def roundtrip_acc(W, width):
    """Encode+decode the whole vocab with (possibly trained) W, 3 IHT iters."""
    c = KroneckerCodec.__new__(KroneckerCodec)
    c.model_dim, c.char_dim, c.pos_dim, c.factored_dim = width, 256, 32, 8192
    c.W = W.astype(np.float32)
    ok = 0
    for i in range(0, V, 4096):
        ids = np.arange(i, min(i + 4096, V))
        E = embed(W, ids).astype(np.float32)
        dec = c.decode_batch(E, iters=3)
        ok += sum(d == BYTES[t] for d, t in zip(dec, ids))
    return ok / V


# ---------------- one grid cell ----------------
def run_cell(width, mode, steps=STEPS, bs=BS):
    t0 = time.perf_counter()
    rng = np.random.default_rng([width, MODES.index(mode), 7])
    codec = KroneckerCodec(model_dim=width, char_dim=256, pos_dim=32, seed=3)
    W0 = codec.W.astype(np.float64)
    EMB = embed(W0, np.arange(V)).astype(np.float32)
    def init(shape):
        return (rng.standard_normal(shape) / np.sqrt(shape[0])).astype(np.float32)
    params = {"U": init((CTX * width, width)), "b": np.zeros(width, np.float32)}
    if mode == "softmax":
        params["Ha"] = init((width, V))
        head = width * V
        train_list = ["U", "b", "Ha"]
    else:
        params["Hl"] = init((width, 32))
        params["S_p"] = np.full(32, 12.0)
        head = width * 32 + 32
        train_list = ["U", "b", "Hl", "S_p"]
        params["W"] = W0.copy() if mode == "joint" else W0   # frozen: read-only
        if mode == "joint":
            train_list.append("W")
    W_used = params.get("W", W0)
    opt = Adam([params[k] for k in train_list])
    for s in range(steps):
        batch = train[rng.integers(0, len(train), bs)]
        if mode == "joint":
            loss, grads, _ = forward_backward(params, batch, mode)
        else:
            loss, grads, _ = forward_backward(params, batch, mode, EMB=EMB)
        opt.step([grads[k] for k in train_list])
        if s % 500 == 0:
            print(f"  {width}/{mode} step {s}: loss {loss:.3f}", flush=True)
    if mode == "softmax":
        acc, nll, mass = eval_softmax(params, EMB)
        rt = None
    else:
        if mode == "frozen":
            params["EMB"] = EMB
        acc, nll, mass = eval_headfree(params, W_used)
        rt = roundtrip_acc(W_used, width)
    out = {"width": width, "mode": mode, "head_params": int(head),
           "exact_acc": float(acc), "nll_full": float(nll),
           "valid_mass": float(mass),
           "roundtrip": (float(rt) if rt is not None else None),
           "compression": f"{8192 // width}x",
           "runtime_s": round(time.perf_counter() - t0, 1)}
    print(f"  -> {width}/{mode}: acc {acc:.4f}  NLL {nll:.3f}  "
          f"mass {mass:.3f}  roundtrip {rt}", flush=True)
    return out


# ---------------- gradient check ----------------
def grad_check():
    """Finite-difference check of the joint-mode backward pass (float64)."""
    width = 64
    rng = np.random.default_rng(0)
    codec = KroneckerCodec(model_dim=width, seed=9, dtype=np.float64)
    params = {"U": rng.standard_normal((CTX * width, width)) * 0.05,
              "b": np.zeros(width),
              "Hl": rng.standard_normal((width, 32)) * 0.05,
              "S_p": np.full(32, 3.0),
              "W": codec.W.astype(np.float64).copy()}
    batch = train[:8]
    loss0, grads, _ = forward_backward(params, batch, "joint")
    eps, worst = 1e-5, 0.0
    for name in ("W", "U", "S_p", "Hl", "b"):
        P = params[name]
        flat = P.ravel()
        idxs = rng.choice(flat.size, size=min(6, flat.size), replace=False)
        for ix in idxs:
            old = flat[ix]
            flat[ix] = old + eps
            lp, _, _ = forward_backward(params, batch, "joint")
            flat[ix] = old - eps
            lm, _, _ = forward_backward(params, batch, "joint")
            flat[ix] = old
            num = (lp - lm) / (2 * eps)
            ana = grads[name].ravel()[ix]
            rel = abs(num - ana) / max(1e-8, abs(num) + abs(ana))
            worst = max(worst, rel)
            assert rel < 1e-4, f"grad mismatch {name}[{ix}]: num {num} ana {ana}"
    print(f"GRADIENT CHECK PASS (worst rel err {worst:.2e})")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "test"
    if arg == "test":
        grad_check()
        sys.exit(0)
    os.makedirs("results", exist_ok=True)
    path = "results/lm_scale_results.json"
    R = json.load(open(path)) if os.path.exists(path) else {}
    cells = ([(w, m) for w in WIDTHS for m in MODES] if arg == "all"
             else [(int(arg), sys.argv[2])])
    for w, m in cells:
        R[f"w{w}_{m}"] = run_cell(w, m)
        json.dump(R, open(path, "w"), indent=2)
    print("merged ->", path)

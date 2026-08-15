"""
Proofs 1 & 2 for the invertible Kronecker codec (Problem 5).

Staged so each stage runs in a couple of minutes on a small CPU box:

  python3 experiments.py 1a       # full LightningLM scale (4096 x 8192), one-shot decode
  python3 experiments.py 1b_131k  # 131,072-token vocab, full decode, 16x compression
  python3 experiments.py 1b_1m    # 1,000,000-token universe, decode 100K sample
  python3 experiments.py 2        # noise robustness at full scale
  python3 experiments.py ledger   # parameter accounting

Each stage merges its numbers into results/results.json.
Decoding NEVER consults the vocabulary — that is the whole point.
"""

import json, os, sys, time
import numpy as np
from kronecker_codec import KroneckerCodec

rng = np.random.default_rng(42)
os.makedirs("results", exist_ok=True)
RES_PATH = "results/results.json"
R = json.load(open(RES_PATH)) if os.path.exists(RES_PATH) else {}


def save():
    json.dump(R, open(RES_PATH, "w"), indent=2)
    print("merged ->", RES_PATH)


def get_codec(model_dim, seed, cache=True):
    path = f"/tmp/W_{model_dim}_{seed}.npy"
    c = KroneckerCodec.__new__(KroneckerCodec)
    c.model_dim, c.char_dim, c.pos_dim = model_dim, 256, 32
    c.factored_dim = 8192
    if cache and os.path.exists(path):
        c.W = np.load(path)
        return c
    t0 = time.perf_counter()
    full = KroneckerCodec(model_dim=model_dim, seed=seed)
    print(f"built orthonormal W ({model_dim}x8192) in {time.perf_counter()-t0:.1f}s")
    if cache:
        np.save(path, full.W)
    return full


def random_token(max_len=32):
    L = int(rng.integers(1, max_len + 1))
    return bytes(rng.integers(0, 256, L, dtype=np.uint8).tolist())


def make_vocab(n):
    words = ["the","of","and","apple","apples","a","extraordinarily",
             "नमस्ते","भारत","తెలుగు","தமிழ்","🎯","😀","def","return","self",
             "embedding","kronecker","transformer","attention"]
    vocab, seen = [], set()
    for w in words:
        b = w.encode("utf-8")[:32]
        if b not in seen:
            seen.add(b); vocab.append(b)
    while len(vocab) < n:
        b = random_token()
        if b not in seen:
            seen.add(b); vocab.append(b)
    return vocab


def encode_bytes(codec, batch):
    E = np.empty((len(batch), codec.model_dim), dtype=codec.W.dtype)
    for j, b in enumerate(batch):
        idx = np.array([bb * codec.pos_dim + p for p, bb in enumerate(b)])
        E[j] = codec.W[:, idx].sum(axis=1) / np.sqrt(len(b))
    return E


def roundtrip(codec, vocab, chunk, iters):
    ok, t_dec = 0, 0.0
    for i in range(0, len(vocab), chunk):
        batch = vocab[i:i + chunk]
        E = encode_bytes(codec, batch)
        t0 = time.perf_counter()
        dec = codec.decode_batch(E, iters=iters)
        t_dec += time.perf_counter() - t0
        ok += sum(d == b for d, b in zip(dec, batch))
        print(f"  ...{min(i+chunk,len(vocab)):,}/{len(vocab):,}", flush=True)
    return ok / len(vocab), t_dec / len(vocab) * 1e6


stage = sys.argv[1] if len(sys.argv) > 1 else "ledger"

if stage == "1a":
    print("Proof 1a: full LightningLM scale (4096 x 8192), ONE-SHOT decode (iters=1)")
    codec = get_codec(4096, seed=0)
    vocab = make_vocab(20_000)
    acc, usec = roundtrip(codec, vocab, chunk=4096, iters=1)
    R["proof1a_fullscale"] = {"model_dim": 4096, "factored_dim": 8192,
                              "compression": "2x", "decode_iters": 1,
                              "vocab_tested": 20_000, "accuracy": acc,
                              "usec_per_token_decode": usec}
    print(f"accuracy = {acc:.6f} ({usec:.1f} us/token)")

elif stage == "1b_131k":
    print("Proof 1b-i: 131,072-token vocab at 16x compression (512 dims), 3 IHT iters")
    codec = get_codec(512, seed=1)
    vocab = make_vocab(131_072)
    acc, usec = roundtrip(codec, vocab, chunk=8_192, iters=3)
    R.setdefault("proof1b", {})["v131k"] = {"vocab": 131_072, "decoded": 131_072,
                                            "accuracy": acc, "usec_per_token": usec}
    print(f"accuracy = {acc:.6f} ({usec:.1f} us/token)")

elif stage == "1b_1m":
    print("Proof 1b-ii: 1,000,000-token universe, decode a 100K random sample")
    codec = get_codec(512, seed=1)
    vocab = make_vocab(1_000_000)
    sample_idx = rng.choice(len(vocab), 100_000, replace=False)
    sample = [vocab[i] for i in sample_idx]
    acc, usec = roundtrip(codec, sample, chunk=8_192, iters=3)
    R.setdefault("proof1b", {})["v1m"] = {"vocab": 1_000_000, "decoded": 100_000,
                                          "accuracy": acc, "usec_per_token": usec}
    print(f"accuracy = {acc:.6f} ({usec:.1f} us/token)")

elif stage == "2":
    print("Proof 2: noise robustness, full scale (4096), 2,000 tokens, 3 IHT iters")
    codec = get_codec(4096, seed=0)
    vocab = make_vocab(2_000)
    E = encode_bytes(codec, vocab)
    enorm = float(np.linalg.norm(E, axis=1).mean())
    R["proof2"] = {"mean_e_norm": enorm, "curve": []}
    for rel in [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]:
        En = E + rng.standard_normal(E.shape).astype(np.float32) * (
            rel * enorm / np.sqrt(4096))
        dec = codec.decode_batch(En, iters=3)
        acc = sum(d == b for d, b in zip(dec, vocab)) / len(vocab)
        R["proof2"]["curve"].append({"relative_noise": rel, "accuracy": acc})
        print(f"  relative noise {rel:>4.2f}: accuracy = {acc:.4f}", flush=True)

elif stage == "ledger":
    V, D, dm = 131_072, 8192, 4096
    R["ledger"] = {
        "baseline_lm_head_params_131k": V * dm,
        "factorized_head_params_tied": 0,
        "factorized_head_params_untied": D * dm,
        "lm_head_at_1M_vocab": 1_000_000 * dm,
        "factorized_head_at_1M_vocab_tied": 0,
    }
    print("lm_head @131K = {:,}; tied factorized head = 0; lm_head @1M would be {:,}"
          .format(V * dm, 1_000_000 * dm))

save()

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


def beam_candidates(byte_logits, len_logits, k=64, beam=128):
    """Top-k whole byte strings by joint log-prob.
    joint(b_1..b_L) = sum_p logP(b_p | pos p) + logP(L).

    Returns a list of (byte_string, joint_logprob) sorted by descending
    log-prob; ties break deterministically (stable sorts, shorter-length
    block first). Exactness and canonical ordering assume no exact score
    ties (measure-zero for continuous logits): ties at the beam-pruning
    cutoff are resolved by argpartition's reproducible-but-arbitrary order,
    not a canonical rule. Cost O(beam * C * P) — independent of any
    vocabulary.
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


def sample_from_candidates(candidates, temperature=1.0, top_k=None, top_p=None,
                           rng=None):
    """Sample one candidate payload (first tuple element) from tempered,
    renormalized log-probs. Candidates must be sorted by descending log-prob
    (beam_candidates output, or any (payload, logprob) list — e.g. Model A's
    (token_id, logprob)). temperature=0 -> greedy (first candidate)."""
    if temperature <= 0:
        return candidates[0][0]
    if rng is None:
        raise ValueError("rng is required when temperature > 0")
    logs = np.array([lp for _, lp in candidates], dtype=np.float64) / temperature
    if top_k is not None:
        logs = logs[:top_k]
    p = np.exp(logs - logs.max())
    p /= p.sum()
    if top_p is not None:
        keep = int(np.searchsorted(np.cumsum(p), top_p) + 1)
        p = p[:keep] / p[:keep].sum()
    return candidates[int(rng.choice(len(p), p=p))][0]


def independent_sample(byte_logits, len_logits, temperature=1.0, rng=None):
    """Baseline sampler: draw L from the tempered length softmax, then each
    of the L bytes independently from its tempered per-position softmax.
    temperature=0 -> argmax length + argmax bytes."""
    if temperature <= 0:
        L = int(len_logits.argmax()) + 1
        return bytes(int(b) for b in byte_logits.argmax(axis=0)[:L])
    if rng is None:
        raise ValueError("rng is required when temperature > 0")
    pl = np.exp(_log_softmax(len_logits / temperature))
    L = int(rng.choice(len(pl), p=pl)) + 1
    pb = np.exp(_log_softmax(byte_logits / temperature, axis=0))
    return bytes(int(rng.choice(pb.shape[0], p=pb[:, p])) for p in range(L))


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


if __name__ == "__main__":
    run_tests()

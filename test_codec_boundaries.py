"""
Regression tests pinning the codec's 32-byte capacity boundary (a documented
V1 limitation, README §4 caveat). These do NOT modify kronecker_codec.py —
they make the boundary behavior part of the test suite so it can never change
silently.

Run: python3 test_codec_boundaries.py
"""
import numpy as np
from kronecker_codec import KroneckerCodec


def run_tests():
    c = KroneckerCodec(model_dim=512, seed=1)

    # 1. Tokens at or under 32 bytes round-trip exactly (the proven envelope).
    for w in ["a", "extraordinarily", "नमस्ते", "🎯", "x" * 32]:
        tok, bs = c.decode(c.encode(w))
        assert bs == w.encode("utf-8")[:32] and len(w.encode("utf-8")) <= 32
        assert tok == w, f"round-trip failed inside the envelope: {w!r}"
    print("test 1 PASS: exact round-trip for tokens <= 32 bytes")

    # 2. A >32-byte token is truncated at ENCODE time; decode returns exactly
    #    the 32-byte prefix (never the full word, never garbage).
    w = "अन्तरराष्ट्रीयकरण"                     # 17 chars, 51 UTF-8 bytes
    b = w.encode("utf-8")
    assert len(b) > 32
    tok, bs = c.decode(c.encode(w))
    assert bs == b[:32], "decode must return exactly the 32-byte prefix"
    # 32 bytes cuts mid-character for 3-byte Devanagari: not valid UTF-8.
    assert tok is None, "mid-character cut must surface as text=None, not garbage"
    print("test 2 PASS: >32-byte token -> exact 32-byte prefix, text=None on mid-char cut")

    # 3. Two different words sharing a 32-byte prefix COLLIDE: identical
    #    embeddings, hence indistinguishable. Pinned so the limitation is
    #    never accidentally papered over without a design change.
    w2 = w + "म्"
    assert w2 != w and w2.encode("utf-8")[:32] == b[:32]
    assert np.allclose(c.encode(w), c.encode(w2)), "prefix collision expected"
    print("test 3 PASS: >32-byte prefix collision pinned (identical embeddings)")

    # 4. Devanagari inside the envelope (10 chars x 3 bytes = 30 bytes) is fine.
    w3 = "भारतभारतभा"
    assert len(w3.encode("utf-8")) <= 32
    tok, _ = c.decode(c.encode(w3))
    assert tok == w3, "Devanagari inside the envelope must round-trip exactly"
    print("test 4 PASS: 10-char Devanagari (30 bytes) round-trips exactly")
    print("ALL BOUNDARY TESTS PASS")


if __name__ == "__main__":
    run_tests()

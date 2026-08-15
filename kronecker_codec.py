"""
Kronecker Codec — an INVERTIBLE Kronecker embedding (Problem 5).

Forward  (encode): token bytes -> sparse factored code f -> e = W f
Backward (decode): e -> f_hat = W^T e -> per-position byte argmax -> bytes -> token

Key facts this file implements:
  * f is (<= POS_DIM)-sparse with EXACTLY known structure: at most one active
    byte slot per position, all active values equal to 1/sqrt(L).
  * If W has orthonormal rows (W W^T = I), then W^T is a perfect
    "analysis operator": f_hat = W^T W f preserves enough of f that a
    structured argmax recovers the byte string exactly.
  * Length L is recovered with a matched filter: L_hat maximizes
    (sum of top per-position scores over first L positions) / sqrt(L).

No vocabulary lookup is needed to decode. Vocab size is irrelevant to cost.
"""

import numpy as np


class KroneckerCodec:
    def __init__(self, model_dim=4096, char_dim=256, pos_dim=32, seed=0,
                 orthonormal=True, dtype=np.float32):
        self.model_dim = model_dim
        self.char_dim = char_dim
        self.pos_dim = pos_dim
        self.factored_dim = char_dim * pos_dim
        assert model_dim <= self.factored_dim
        rng = np.random.default_rng(seed)
        A = rng.standard_normal((self.factored_dim, model_dim)).astype(dtype)
        if orthonormal:
            # QR gives Q (factored_dim x model_dim) with orthonormal COLUMNS;
            # W = Q^T then has orthonormal ROWS: W W^T = I_model.
            Q, _ = np.linalg.qr(A)
            self.W = Q.T.astype(dtype)          # (model_dim, factored_dim)
        else:
            self.W = (A / np.sqrt(model_dim)).T.astype(dtype)

    # ---------------- forward ----------------
    def slots(self, token: str):
        """(slot indices, L) for a token's UTF-8 bytes. Layout: slot = b*POS + p."""
        bs = token.encode("utf-8")[: self.pos_dim]
        L = len(bs)
        idx = np.array([b * self.pos_dim + p for p, b in enumerate(bs)], dtype=np.int64)
        return idx, L

    def encode(self, token: str) -> np.ndarray:
        """token -> e (model_dim,). e = W f, computed as a sparse gather-sum."""
        idx, L = self.slots(token)
        return self.W[:, idx].sum(axis=1) / np.sqrt(L)

    def encode_batch(self, tokens) -> np.ndarray:
        E = np.empty((len(tokens), self.model_dim), dtype=self.W.dtype)
        for i, t in enumerate(tokens):
            E[i] = self.encode(t)
        return E

    # ---------------- inverse ----------------
    def _project_structure(self, f_hat):
        """Project dense f_hat (N, factored_dim) onto the valid code structure:
        one byte per position, contiguous length L (matched filter), values 1/sqrt(L).
        Returns (sparse structured f_tilde, best_bytes, L_hat)."""
        N = f_hat.shape[0]
        F = f_hat.reshape(N, self.char_dim, self.pos_dim)
        best_bytes = F.argmax(axis=1)                                    # (N, pos)
        # Length detector uses the GAP top1 - top2 per position, not the raw max:
        # occupied positions have one byte far above the rest (large gap), while
        # empty positions see 256 near-equal noise values (tiny gap). The raw max
        # is biased upward (max of 256 noise values is always positive), which
        # fools a matched filter into overestimating L; the gap is bias-free.
        top2 = -np.partition(-F, 1, axis=1)[:, :2, :]                    # (N, 2, pos)
        gap = top2[:, 0, :] - top2[:, 1, :]
        cum = np.cumsum(gap, axis=1)
        Ls = np.arange(1, self.pos_dim + 1, dtype=np.float64)
        L_hat = (cum / np.sqrt(Ls)).argmax(axis=1) + 1                   # (N,)
        f_tilde = np.zeros_like(f_hat)
        rows = np.arange(N)
        for p in range(self.pos_dim):
            active = L_hat > p
            slots = best_bytes[:, p] * self.pos_dim + p
            f_tilde[rows[active], slots[active]] = 1.0 / np.sqrt(L_hat[active])
        return f_tilde, best_bytes, L_hat

    def decode_batch(self, E: np.ndarray, iters: int = 3):
        """Vectorized decode of E (N, model_dim) -> list of byte strings.

        Structured Iterative Hard Thresholding (IHT):
            f_0   = W^T e
            f_t+1 = Proj_structure( f_t_struct + W^T (e - W f_t_struct) )
        One iteration = plain per-position argmax (enough at 2x compression);
        more iterations recover exactness at much higher compression."""
        f_hat = E @ self.W                                  # W^T e for each row
        f_tilde, best_bytes, L_hat = self._project_structure(f_hat)
        # Step size D/m unbiases the gradient step: W^T W has diagonal m/D when
        # W has orthonormal rows, so without mu the correction is 16x too small
        # at 16x compression and IHT stalls.
        mu = self.factored_dim / self.model_dim
        for _ in range(max(0, iters - 1)):
            residual = E - f_tilde @ self.W.T               # e - W f_tilde
            f_tilde, best_bytes, L_hat = self._project_structure(
                f_tilde + mu * (residual @ self.W))
        return [bytes(int(b) for b in bb[:l]) for bb, l in zip(best_bytes, L_hat)]

    def decode(self, e: np.ndarray, iters: int = 3):
        """e -> (token string or None, byte string). Vocab-free."""
        bs = self.decode_batch(e[None, :], iters=iters)[0]
        try:
            return bs.decode("utf-8"), bs
        except UnicodeDecodeError:
            return None, bs

    # ---------------- head-free "logits" ----------------
    def byte_position_logits(self, h: np.ndarray) -> np.ndarray:
        """Hidden state -> (char_dim, pos_dim) logits. This replaces the lm_head:
        cost O(model_dim * factored_dim) REGARDLESS of vocabulary size, and the
        matrix is the SAME W used by the input embedding (0 extra parameters)."""
        return (self.W.T @ h).reshape(self.char_dim, self.pos_dim)


if __name__ == "__main__":
    codec = KroneckerCodec(model_dim=512, char_dim=256, pos_dim=32, seed=1)
    for w in ["a", "apple", "नमस्ते", "🎯", "extraordinarily"]:
        tok, bs = codec.decode(codec.encode(w))
        print(f"{w!r:22} -> encode -> decode -> {tok!r}  exact={tok == w}")

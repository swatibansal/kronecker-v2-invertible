# Transformer Embedding Layers & Kronecker Embeddings — Background Notes

*Background for this repository. Reference: the [Lightning LM Cookbook
paper](https://lightninglm.theschoolofai.in/), whose Kronecker embedding this work
extends.*

---

## Part 1 — What the embedding layer actually is

A transformer can't read text; it reads vectors. The tokenizer turns text into
integers, and the embedding layer converts each integer into a vector a neural
network can process.

**The dimensions intuition.** A point in 3D tells you where something is. Add time,
velocity, acceleration, energy… and each new dimension stores more about that point.
An embedding dimension in the thousands is bandwidth: everything a word can mean in
every context must fit in it. That is what lets "apple" hold fruit, company, and
"apple of my eye" at once, and "bank" hold money, river, and road-banking. As with
CNN kernels, the network invents dimensions humans wouldn't have designed.

**The sizes (reference-model numbers).** Vocabulary 131,072 (a power of two — GPU
kernels prefer it, so 101K rounds up to 131K), embedding dim ~8K. That is roughly
**1B parameters per matrix**, and it appears twice (input embedding + output head) →
~2B untied. Under AdamW every trainable parameter carries ~16 bytes of optimizer
state, so the embedding layer alone can consume ~40% of an 80 GB accelerator before
a single attention block is placed. A healthy budget is closer to 25%.

**It's a gather, not a matmul.** The embedding layer is usually described as a matrix
multiplication against a one-hot vector. Mathematically true, operationally
misleading: the real operation is a dictionary read — nearly free even at 1M vocab.
The backward pass mirrors this: a token that appeared 67 times in the batch gets 67
gradient contributions accumulated into its row; rows that never appeared get nothing.

**Zipf and the starving rows.** Language is Zipf-distributed — a few tokens dominate,
most are rare — so rare-token rows train slowly. For Indic languages this compounds:
less data overall, and important words seen even less often. This is a core reason
adaptive optimizers exist, and why embedding design matters disproportionately for
lower-resource languages.

**Tied vs untied heads.** The input embedding (V×d) and output head (d×V) are shape
inverses. Tying them saves ~1B parameters at this scale and acts as a mild
regularizer — but the benefit is generally reported only for small models (GPT-2 and
Gemma tie; Llama-2 at 7B does not). The reference model keeps them untied. Note also:
the embedding matrix is the one layer that cannot be low-ranked, even after
deployment.

**Other anchors.** Token IDs travel as int64; a training batch carries token IDs +
position IDs + loss mask as the big three. Embeddings start random (no word2vec warm
start). Tokenizer and embedding are one design surface: vocabulary size pulls
fertility (tokens per word) down but parameter cost up. Position encodings come in
four families (learned absolute, sinusoidal, RoPE, ALiBi); RoPE/ALiBi live inside
attention. Positions never seen in training are never learned, whatever the learning
rate.

## Part 2 — The Kronecker embedding

Motivation: instead of storing a giant V×d table, build each token's vector in real
time from its spelling. Deeper reasons: table-based models never see spelling (they
don't really know 69 from 96), can't absorb multi-word units ("New Delhi", even
"the United States of America" fits in 26 bytes as one token), and break on typos —
a spelling-aware embedding degrades gracefully instead.

The construction:

1. A **32-byte bucket** per token — raw UTF-8, so anything is representable.
   "apple" fills 5 slots; 27 stay empty.
2. Each byte maps through **fixed, untrained machinery** (the same matrices forever),
   with a **position component per slot** (slot 0 for 'a', slot 1 for 'p', …). Total
   fixed machinery: 256 byte identities × 32 position identities.
3. **Collapse:** combine all slot vectors with length normalization.
4. One **trainable adapter** projects the built vector to model width — the only
   trainable part. Design principle: implement the structure, but let the network opt
   out (if the raw built vector is good enough, the adapter can learn an identity).

Result at reference scale: ~1B embedding parameters → tens of millions trainable, a
~16× memory saving on the input side. Cost is independent of vocabulary size; unseen
and misspelled words still get deterministic, spelling-aware embeddings ("training"
and "trainer" share initial bytes for free).

Why exactly 32 bytes: build-dim ÷ 32 ≈ 256 ≈ the byte alphabet — bucket × alphabet
must fit the build dimension. Doubling to 64 bytes forces a ~16K build dim, which is
expensive.

**Known limitations of V1:** (1) Indic scripts pay 3 UTF-8 bytes per character (a
consequence of how the byte standard allocated its space), so Hindi fits only ~10
characters per token and long words get cut; (2) "apple" and "a" both burn all 32
slots; (3) the trainable adapter is sensitive to abrupt data-mixture changes (loss
spikes; needs warm-up and slow curriculum); (4) **it is not invertible on the output
side** — the original design left the LM head in place.

*(Precise notation used in this repo, matching the Lightning LM paper: the code is a
sparse indicator vector — slot b·32 + p gets value 1/√L — with a projection from
D = 8,192 to model width 4,096; ~33.55M projection params vs a 537M head table at
width 4,096.)*

## Part 3 — The five V2 problems

Kronecker V2 is the follow-up design effort. Five open problems, of which this
repository solves the fifth:

**P1 — Math-homomorphic embeddings.** Make the embedding of a number carry the number:
reserve channels beyond the 32 text slots — a linear channel where vector addition =
value addition, a log-magnitude channel where addition = multiplication, multi-scale
copies for dynamic range. Success test: decode exact results of +, −, × done purely
in vector space.

**P2 — Multimodal codec.** Kronecker's real pattern is content-identity ⊗
position-identity: text = byte ⊗ slot; image = quantized patch code ⊗ 2-D position;
audio = quantized frame ⊗ time slot. One shared width, three cheap modality
projections.

**P3 — Dynamic length / the 32-slot waste.** "apple" and "a" both consume all 32
slots, and Indic pays triple. Sketch: replace one-hot positions with a continuous
(relative p/L) basis so any length maps into the same dimensions — no cropping, no
Hindi penalty. Costs orthogonality, which is exactly what P5's decoder machinery
compensates for.

**P4 — The Fourier alternative.** Each character = a wave, a word = the sum of its
waves, decoding = FFT peak-finding. Fast, accelerator-friendly, and solves P1–P3 in
one stroke if wave collisions can be controlled.

**P5 — Invertibility / killing the output head. ← chosen and solved here.**

## Part 4 — Why P5, and how the solution answers the standard objection

The blocker that kept V1 non-invertible: the codec is deterministic forward, but a
neural network never predicts the exact code — the target is [0.3, 0.2, 0.1, …] and
the net emits [0.31, 0.18, 0.09, …]. Very close, not the same. The natural directions
are variance modeling (VAE-style point clouds) or nearest-neighbor search against the
vocabulary (which reintroduces a vocabulary-sized computation, and fails early in
training when nothing is close).

The solution built here needs neither: the Kronecker code is a *structured sparse*
vector (≤32 active slots, one byte per position, values 1/√L), and recovering it from
the model-width vector is a compressed-sensing problem with a closed-form attack —
Wᵀ plus a structure projection, iterated (structured IHT). The "close but not the
same" objection is answered by the noise proof: decoding stays **100% exact until the
prediction error is as large as the signal itself** — a far bigger tolerance ball
than any trained network needs. The prediction error is real; it doesn't need to be
predicted, only tolerated. And killing the output head removes the second ~1B matrix
— the other half of the embedding layer's accelerator budget.

Full design, four proofs (exact inversion at reference scale, vocab-independence up
to 1M tokens, noise robustness, head-free training + sampling), code and interactive
demo:

**→ `README.md`** (with `CLAUDE.md` for Claude Code sessions).

# Changelog

Release notes for **mantissa-autoencoder**, newest first — in the family's
style (see mantissa/RELEASES.md): what shipped, what was measured, what was
deliberately not done.

---

## v0.2.0 (December 29, 2026)

- Memory added by one epoch plus `reconstruct` on 1000 images: `denoise_ae`
  166 -> 21 MiB, `bottleneck_ae` 46 -> 2, `srcnn` 120 -> 10. Same bits out.
- `fit(..., momentum=0.9)`. Without it these networks need far more epochs: the
  compression model was worse than the average training image after the five the
  benchmark used to run.
- `fit(..., optimizer="adam")`: with lr 0.003 the compression model reaches
  17.5 dB instead of 14.3 in 20 epochs, denoising 17.7 instead of 16.5.
- `fit(..., ramp=True)` raises the learning rate over the first 5% of the steps and
  lowers it to zero over the second half. Against the best fixed rate, Adam:
  compression 19.0 dB instead of 17.6 (five seeds), denoising on 20,000 images 19.0
  instead of 18.5 (three seeds).
- Training that diverges stops with an error.
- `fit(..., noise=0.3)`: Gaussian noise from the model's own seed, so two runs
  match. Callables still work.
- `anomaly_scores(..., relative=True)`. The plain error follows how much ink an
  image has and misses the held-out digit 1 entirely (AUC 0.11).
- `psnr` refuses shapes that differ, `roc_auc` refuses nan, `fit` takes uint8
  images and refuses nan.
- Needs mantissa-cnn 0.3.0 and mantissa-nn 0.2.0.

## v0.1.2 — 2026-07-19

Dense and Flatten come from mantissa-nn. No change in behavior.

## v0.1.1 — 2026-07-14

The adoption release: `Upsample2D` moves onto the engine's new
nearest-neighbor primitive (mantissa v0.2.3, `Session.upsample2d` /
`upsample2d_backward`), feature-detected per call — the numpy expressions
stay verbatim as the oracle path and the fallback for `backend="numpy"`
and older engines. Nothing breaks without v0.2.3; it is just slower.

**Why**: this package's own docstring claimed the numpy upsample ran "at
memcpy speed" and a primitive "would buy nothing". Measured, both claims
were false — the broadcast-assign forward ran at 4 vs 74 GB/s and the
fused `np.sum(axis=(3,5))` backward was ~9× under a plain slice-add
(interleaved length-k reduction axes degenerate numpy's iterator). The
docstrings now carry the measured numbers instead.

**Measured** (M4, protocol shapes):
- Primitive vs numpy per stage: fwd 200→41 / 416→37 µs, bwd 739→21 /
  1415→30 µs (up to 47×).
- denoise_ae sanity fit (fashion_mnist 2000-subset, median of 5):
  **2231 → 1549 ms (−31%)**.
- Official benchmark: TF's fit lead on the decoder-heavy tasks narrowed
  from ~1.5× to **1.14–1.17×**; ours now leads batch reconstruct on all
  four tasks (35–45 ms). Deterministic task metrics moved zero digits —
  all decoder scales are 2, where the C block-sum backward is bit-exact.

**Deliberately not done**: `sgd_update_list` adoption — the step contract
is per-layer and the layers live in mantissa_cnn; harvesting another
package's parameter tensors to bypass its `step()` is not this package's
call. Recorded for a coordinated change.

Requires `mantissa-core >= 0.2.3` for the fast path (declared as a soft
requirement: the package imports and runs against older engines via the
numpy fallback).

---

## v0.1.0 — 2026-07-13

Initial release: convolutional autoencoders (`Autoencoder` with MSE +
mini-batch SGD, `Upsample2D`/`Reshape` decoder layers) on top of
mantissa-cnn's layers, backends and datasets; a cited three-model zoo
(denoise_ae — Vincent et al. 2008; bottleneck_ae — Hinton & Salakhutdinov
2006; srcnn — Dong et al. 2014) and four benchmark task recipes
(denoise, compress with honest 19.6× byte accounting, anomaly via
reconstruction error, super-resolution) measured against torch and
TensorFlow re-expressions of the same architectures.

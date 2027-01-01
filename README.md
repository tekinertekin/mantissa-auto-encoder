# mantissa-autoencoder

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-3776AB.svg)
[![Base](https://img.shields.io/badge/base-mantissa--cnn-4B8BBE.svg)](https://github.com/tekinertekin/mantissa-cnn)
[![Engine](https://img.shields.io/badge/engine-mantissa-00599C.svg)](https://github.com/tekinertekin/mantissa)

**Classic autoencoders, with a C engine.**

Convolutional autoencoders (`fit` / `encode` / `decode` / `reconstruct`)
built on top of [mantissa-cnn](https://github.com/tekinertekin/mantissa-cnn):
its Conv2D / MaxPool2D / Flatten / Dense layers and its
[mantissa](https://github.com/tekinertekin/mantissa) C-engine and pure-numpy
backends are reused, not reimplemented. This
package adds only what an autoencoder needs on top of a classifier: the two
decoder layers (`Upsample2D`, `Reshape`), an MSE-trained `Autoencoder`, a
three-model zoo, and helpers for the four tasks autoencoders are classically
used for — denoising, compression, anomaly detection, super-resolution.

Deliberately minimal, like the rest of the family: NCHW images (float32, or
uint8 to save memory), pixel MSE, SGD with optional momentum or Adam. No autograd
graph. The convolutions and the nearest-neighbor upsample run in C on
zero-copy float32 buffers; the loss is memory-bound array movement and stays in
numpy. Scratch memory is allocated once and reused, and only what the backward
pass needs is kept: training `denoise_ae` for an epoch and reconstructing 1000
images adds 21 MiB.

## The mantissa family

Part of the **mantissa** family: a low-precision engine written in C, with
small Python packages built on top. Each package sits under the one it depends
on — ⭐ marks where you are, and every other name links to its repo.

- [mantissa](https://github.com/tekinertekin/mantissa) — low-precision neural-network engine in C (the core)
  - [mantissa-perceptron](https://github.com/tekinertekin/mantissa-perceptron) — perceptron & ADALINE, the linear classics
  - [mantissa-nn](https://github.com/tekinertekin/mantissa-nn) — shared neural-net primitives (layers, engine binding)
    - [mantissa-cnn](https://github.com/tekinertekin/mantissa-cnn) — convolutional networks for images
      - ⭐ **mantissa-auto-encoder** — autoencoders for denoising & super-resolution *(you are here)*
      - [mantissa-interpret](https://github.com/tekinertekin/mantissa-interpret) — CNN interpretability (occlusion, saliency, Grad-CAM)
      - [mantissa-embed](https://github.com/tekinertekin/mantissa-embed) — CNN metric learning (image embeddings for similarity & retrieval)
    - [mantissa-mlp](https://github.com/tekinertekin/mantissa-mlp) — multilayer perceptrons, fully-connected nets
    - [mantissa-rnn](https://github.com/tekinertekin/mantissa-rnn) — a simple recurrent network for sequences
      - [mantissa-gru](https://github.com/tekinertekin/mantissa-gru) — a gated recurrent unit


## Install

```sh
pip install mantissa-autoencoder
```

From checkouts: clone [mantissa](https://github.com/tekinertekin/mantissa),
[mantissa-nn](https://github.com/tekinertekin/mantissa-nn),
[mantissa-cnn](https://github.com/tekinertekin/mantissa-cnn) and this repo side
by side, then

```sh
pip install ./mantissa ./mantissa-nn ./mantissa-cnn
pip install -e "./mantissa-auto-encoder[dev]"
```

Datasets are read from `./data`, or from the directory in `MANTISSA_AE_DATA`;
the layout is the same as mantissa-cnn's, so that can be its `data/`.

## Quickstart

```sh
# nothing downloads implicitly — fetch once:
python -m mantissa_autoencoder.datasets download fashion_mnist
```

```python
from mantissa_autoencoder import models, datasets, tasks

X_train, _, X_test, _ = datasets.load("fashion_mnist")   # labels unused
ae = models.denoise_ae()                 # C engine; backend="numpy" also works
print(ae.summary())

# the denoising recipe: corrupt the INPUT, reconstruct the clean target
ae.fit(X_train, epochs=5, batch_size=32, lr=0.003, optimizer="adam",
       noise=0.3, verbose=True)      # lr=0.01, ramp=True: 0.5 dB better

noisy = tasks.add_gaussian_noise(X_test, sigma=0.3)
print("PSNR noisy   :", tasks.psnr(noisy, X_test))
print("PSNR denoised:", tasks.psnr(ae.reconstruct(noisy), X_test))
```

Or compose your own from mantissa-cnn's layers plus the two added here:

```python
from mantissa_cnn import Conv2D, MaxPool2D, Flatten, Dense
from mantissa_autoencoder import Autoencoder, Upsample2D, Reshape

ae = Autoencoder(
    encoder_layers=[Conv2D(16, 3, pad=1), MaxPool2D(2),
                    Flatten(), Dense(32)],           # 784 pixels -> 32 floats
    decoder_layers=[Dense(16 * 14 * 14, act="relu"), Reshape((16, 14, 14)),
                    Upsample2D(2), Conv2D(1, 3, pad=1, act="identity")],
    seed=0)
```

## New to autoencoders? The idea, and the four things it buys

An autoencoder is a network trained to output its own input. That sounds
useless until you make it *hard*: the **encoder** squeezes the image down —
pooling away resolution, or all the way to a few numbers — into a
**bottleneck** code, and the **decoder** has to rebuild the image from that
code alone. Reconstruction error is the whole training signal (no labels),
so the only way to do well is for the code to keep what actually matters
about the image and drop the rest. The compression *is* the learning.

<img src="https://raw.githubusercontent.com/tekinertekin/mantissa-auto-encoder/main/assets/concepts/autoencoder.png" width="380" alt="autoencoder schema: input through encoder to a code, decoder reconstructs the input">

**Why our decoders upsample-then-convolve.** A decoder must grow small
feature maps back to image size. The obvious inverse of convolution —
transposed convolution — overlaps its kernel footprints unevenly and stamps
a checkerboard pattern into the output. Nearest-neighbor resize followed by
a plain convolution cannot produce that artifact by construction, at the
same parameter cost (Odena, Dumoulin & Olah, 2016, "Deconvolution and
Checkerboard Artifacts", *Distill*). That is `Upsample2D` + `Conv2D`
everywhere in this zoo, and why there is no `ConvTranspose2D`.

**Denoising.** Corrupt the input, keep the target clean, and the identity
shortcut is gone: the network can only succeed by learning what digits and
sleeves *look like* and using that to fill in what the noise destroyed.
Denoising started as a way to force robust features, not as an application —
the cleaned-up image was the byproduct (Vincent, Larochelle, Bengio &
Manzagol, 2008, "Extracting and Composing Robust Features with Denoising
Autoencoders", *ICML*).

**Compression.** Make the bottleneck a handful of numbers and the code
becomes a learned, lossy compression of the image — Hinton & Salakhutdinov
squeezed MNIST digits through 30 floats and reconstructed recognizably,
beating PCA at equal dimension because the mapping is nonlinear (2006,
"Reducing the Dimensionality of Data with Neural Networks", *Science*
313(5786)). Our compress task quantizes the 32-float code to uint8 and
counts real shipped bytes: 40 per image against the 784-byte original.

**Anomaly detection.** Train on normal data only. The autoencoder learns to
reconstruct what it has seen — and only that. Feed it something it never saw
and the reconstruction goes wrong, so per-sample reconstruction error is an
anomaly score, no anomaly labels needed at training time (Sakurada & Yairi,
2014, "Anomaly Detection Using Autoencoders with Nonlinear Dimensionality
Reduction", *MLSDA*). It has a catch: the error also grows with how much there
is to reconstruct. Our task holds digit 1 out of training, and since a 1 has the
least ink of all digits, the plain error ranks the unseen 1s *lowest*.
`anomaly_scores(..., relative=True)` divides by the image's own energy; the
results below report both.

**Super-resolution.** Upscale a low-res image by simple interpolation
outside the net, then train a small stack of convolutions to refine that
blurry guess toward the original — SRCNN showed three conv layers
(extraction → mapping → reconstruction) beat the classical
sparse-coding pipeline (Dong, Loy, He & Tang, 2014/2016, "Image
Super-Resolution Using Deep Convolutional Networks", *TPAMI* 38(2)). No
bottleneck here; it earns its place as the input→target form of the same
MSE trainer.

**Deliberate non-goals.** U-Net's skip connections pass encoder maps
straight to the decoder, which needs a graph, not a chain — out of scope
for `Sequential`-style stacks (Ronneberger, Fischer & Brox, 2015, "U-Net:
Convolutional Networks for Biomedical Image Segmentation", *MICCAI*, is the
pointer). Variational autoencoders sample the code through the
reparameterization trick and add a KL term — machinery this trainer does
not have (Kingma & Welling, 2014, "Auto-Encoding Variational Bayes",
*ICLR*).

<sub>Autoencoder schema by Michela Massi, via
[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Autoencoder_schema.png),
licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) —
redistributed here with attribution, scaled to 500 px.</sub>

## Model zoo

Honest names: classic recipes at small-image scale, with deviations from
the papers flagged in each docstring.

| model | architecture | paper |
|-------|--------------|-------|
| `denoise_ae` | Conv 16 → pool → Conv 32 → pool ‖ Upsample → Conv 16 → Upsample → Conv 1 (identity); spatial 32@7×7 latent. Conv body instead of the paper's dense stacks — flagged | Vincent, Larochelle, Bengio & Manzagol (2008), "Extracting and Composing Robust Features with Denoising Autoencoders", *ICML* |
| `bottleneck_ae` | same conv body around Flatten → Dense(32) ‖ Dense → Reshape; a 32-float linear code (theirs was 30, RBM-pretrained — flagged) | Hinton & Salakhutdinov (2006), "Reducing the Dimensionality of Data with Neural Networks", *Science* 313(5786) |
| `srcnn` | Conv 32@5×5 → Conv 16@3×3 → Conv 1@3×3, size-preserving; input is nearest-upscaled low-res, upscaled *outside* the net (paper uses bicubic — flagged) | Dong, Loy, He & Tang (2014/2016), "Image Super-Resolution Using Deep Convolutional Networks", *TPAMI* 38(2) |

## Datasets

`mnist` and `fashion_mnist`, NCHW float32 in [0, 1]. Nothing downloads
implicitly: `python -m mantissa_autoencoder.datasets download <name|all>` does.
`subset()` gives seeded stratified slices.

## Results

<!-- BEGIN:BENCH (bench/speed.py + bench/plots.py output; do not edit outside these markers) -->
Protocol (`bench/protocol.py`): the **same architecture, re-expressed layer-for-layer in each
framework** (`torch.nn.Sequential` eager, `tf.keras.Sequential`, our
encoder/decoder stacks — parameter counts asserted equal by
`python -m bench.contenders`), identical hyperparameters everywhere —
SGD with momentum 0.9, lr 0.01, batch 32, 20 epochs, MSE, seed 0 — on stratified
2000-train / 1000-test subsets, CPU only. Epochs and momentum were chosen on our
own model and the test subset, and given to everyone. Fit wall-time is the median
of 3 repeats, contenders in random order; reconstruct is a batch
pass over the 1000-image test subset, median of 20 calls;
peak RSS is one fresh subprocess per (contender, task) that fits and
reconstructs once, import cost included (torch in batches of 32, as the others do by themselves). Reconstructions are clipped to [0, 1]. Task metrics come from the models the benchmark itself trained.
`vanilla numpy` is our pure-numpy reference backend — no mantissa engine —
showing what the C core buys.

**denoise** — fashion_mnist, Gaussian σ 0.3 on the input only; the noisy
test input scores 12.77 dB against clean, the average training image 10.66:

| contender | fit (s) ↓ | reconstruct (ms) ↓ | PSNR (dB) ↑ | peak RSS (MB) ↓ |
|---|---:|---:|---:|---:|
| **ours (mantissa)** | 1.32 | 8.3 | 16.46 | 56 |
| vanilla numpy | 24.75 | 178.4 | 16.46 | 155 |
| torch | 15.91 | 43.8 | 16.49 | 270 |
| tensorflow | 5.13 | 53.8 | 16.52 | 601 |

**compress** — mnist through a 32-float code, then uint8-quantized: 32
code bytes + an 8-byte range header = 40 B/image vs the 784-byte uint8
original, **19.6×**. The average training image scores 11.69 dB:

| contender | fit (s) ↓ | reconstruct (ms) ↓ | PSNR @ 19.6× (dB) ↑ | peak RSS (MB) ↓ |
|---|---:|---:|---:|---:|
| **ours (mantissa)** | 1.33 | 9.4 | 14.39 | 57 |
| vanilla numpy | 25.34 | 180.8 | 14.39 | 158 |
| torch | 15.87 | 46.3 | 14.19 | 268 |
| tensorflow | 5.17 | 55.9 | 14.39 | 598 |

**anomaly** — mnist, digit 1 held out of training (1800 fit samples),
held-out 1s positive. The score is the reconstruction error, divided by the
image's energy or plain:

| contender | fit (s) ↓ | reconstruct (ms) ↓ | AUC, relative ↑ | AUC, plain | peak RSS (MB) ↓ |
|---|---:|---:|---:|---:|---:|
| **ours (mantissa)** | 1.23 | 9.2 | 0.651 | 0.107 | 56 |
| vanilla numpy | 22.65 | 180.4 | 0.651 | 0.107 | 158 |
| torch | 14.31 | 43.1 | 0.647 | 0.088 | 269 |
| tensorflow | 4.63 | 55.2 | 0.684 | 0.128 | 589 |

**superres** — mnist 28 → 14 (2×2 mean) → nearest-upscaled back to 28
outside the net, `srcnn` refines; the nearest-upscaled input scores
17.82 dB:

| contender | fit (s) ↓ | reconstruct (ms) ↓ | PSNR (dB) ↑ | peak RSS (MB) ↓ |
|---|---:|---:|---:|---:|
| **ours (mantissa)** | 1.37 | 10.2 | 22.89 | 64 |
| vanilla numpy | 27.49 | 176.6 | 22.89 | 200 |
| torch | 21.82 | 73.4 | 22.83 | 287 |
| tensorflow | 7.26 | 59.0 | 22.82 | 633 |

![median fit time per task per contender](https://raw.githubusercontent.com/tekinertekin/mantissa-auto-encoder/main/assets/fit_time.png)
![task metric per contender, one panel per task with its baseline](https://raw.githubusercontent.com/tekinertekin/mantissa-auto-encoder/main/assets/task_metrics.png)
![peak RSS per task per contender](https://raw.githubusercontent.com/tekinertekin/mantissa-auto-encoder/main/assets/peak_rss.png)

The galleries below are the models the benchmark trained — same seed,
same test image, nothing retrained or cherry-picked:

![denoising gallery: clean, noisy, ours, torch, tensorflow](https://raw.githubusercontent.com/tekinertekin/mantissa-auto-encoder/main/assets/gallery_denoise.png)
![super-resolution gallery: nearest input, ours, torch, tensorflow, ground truth](https://raw.githubusercontent.com/tekinertekin/mantissa-auto-encoder/main/assets/gallery_superres.png)

**What the numbers say.**

- **Fit: ours is fastest on all four tasks**, 3.8–5.3× ahead of tensorflow and
  12–16× of torch in eager mode. The numpy backend takes 18–20× as long.
- **Reconstruct: the same**, 4.7–7.2× ahead of torch and 5.8–6.5× of tensorflow.
- **These are numbers for an M4**, where mantissa-core runs the larger layers on the
  [matrix unit](https://github.com/tekinertekin/mantissa#the-matrix-unit-arm-sme2).
  Without it the lead over tensorflow was 1.4–1.6×, so expect smaller margins on
  other machines.
- **Memory: 56–64 MB**, against 268–287 for torch and 589–633 for tensorflow. Importing
  them accounts for 172 and 459 of those, importing ours for 21.
- **Quality is the same for everyone**, as it should be for one architecture
  trained one way: denoising gains 3.7 dB on its input, super-resolution 5 dB on
  the nearest-neighbor upscale. The compressor is only 2.5–2.7 dB better than one
  fixed average image for all digits, and PCA with as many code values (32, not
  quantized) reaches 18.0 dB. 20 epochs of plain SGD with momentum leave it at the
  level of PCA with eight.
- **Adam gets further in the same 20 epochs**: 17.5 dB instead of 14.3 for the
  compressor, 17.7 instead of 16.5 for denoising (`optimizer="adam", lr=0.003`,
  means of three and two seeds). The table stays with SGD, which every framework
  here computes the same way.
- **Anomaly detection does not work well here, for anyone.** The plain
  reconstruction error puts the held-out 1s *below* the familiar digits, because
  a 1 has the least ink and so the least to get wrong. Relative to its energy the
  error points the right way, at an AUC of 0.65–0.68. The
  distance to the average training image, divided the same way, does better on
  this digit (0.90) but is no general answer: with each digit held out in turn it
  averages 0.57.

**Fairness caveats.** TF's graph tracing is excluded from fit timing: each model
is compiled and reset before the clock starts. torch runs eager, its default mode. CPU only — no MPS/Metal for
anyone. The per-batch denoise corruption uses each framework's native
RNG (numpy / `torch.randn` / a `tf.data` map) — same distribution,
different streams. Keras is NHWC, so its dense bottleneck connects to a
permuted flatten — identical parameter count and function class. Thread
settings left at each framework's defaults and recorded in the JSON. All
raw samples live in `bench/results/results.json` (regenerable,
gitignored).

**Environment.** Apple M4 · Python 3.9.6 · numpy 2.0.2 · torch 2.8.0 ·
tensorflow 2.20.0 · mantissa-core 0.3.0, mantissa-nn 0.3.1 · 2027-01-01.
Reproduce: `python -m bench.contenders && python -m bench.speed &&
python -m bench.plots`.
<!-- END:BENCH -->

### Methodology

Identical architectures, subsets, epochs, batch size, learning rate and
seeds for every contender; timings are medians over repeats in random order on
one machine, library versions recorded in the results JSON. Peak RSS is
measured per contender in a fresh subprocess because that is what a user
pays. *Measure, don't assume.*

## License

MIT — © Tekin Ertekin. Base package:
[mantissa-cnn](https://github.com/tekinertekin/mantissa-cnn); engine:
[mantissa](https://github.com/tekinertekin/mantissa) — same author, MIT.

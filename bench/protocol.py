"""Benchmark protocol constants, the same for every contender.

Revised for v0.2.0. The first protocol (5 epochs, no momentum) ended before the
networks had learned anything: on the compression task every contender did worse
than printing the average training image (10.6 dB against 11.7). Epochs and
momentum were chosen by sweeping our own model, on the same subset; the other
frameworks got what came out, untuned.

Contenders: ours (mantissa engine), ours (numpy backend), torch,
tensorflow — the same architecture re-expressed layer-for-layer in each,
identical hyperparameters, CPU only. Metrics per (task, contender): fit
wall-time (median of the repeats), the task metric (PSNR for
denoise/compress/superres, AUC for anomaly), and peak RSS in a fresh
subprocess with import cost included.

Task recipes (dataset, model, task parameters) are pinned in
:data:`mantissa_autoencoder.tasks.TASKS`.
"""
N_TRAIN = 2000          # stratified subset sizes, mantissa_autoencoder.datasets.subset
N_TEST = 1000
SEED = 0
EPOCHS = 20
BATCH_SIZE = 32
LR = 0.01
MOMENTUM = 0.9
REPEATS = 3             # every contender once per round, median reported

TASKS = ("denoise", "compress", "anomaly", "superres")
CONTENDERS = ("ours (mantissa)", "vanilla numpy", "torch", "tensorflow")
METRICS = ("fit_s", "task_metric", "peak_rss_mb")

"""Delayed conversion feedback modelling on the Criteo Sponsored Search logs.

Modules
-------
``data``          reading, audit, encoding and time splits of the raw dump
``stream``        what is knowable about every click at a given instant
``net``           the encoder, the heads and the fixed-budget trainer
``baselines``     Vanilla, the naive reference point
``chapelle_dfm``  Chapelle (2014) DFM: censored likelihood with an exponential delay
``ddfm``          DDFM (CIKM 2023): dual losses weighted by two latent variables
``miss``          MISS (AAAI 2024): multi-window heads plus a softmax synthesizer
``replay``        predict-then-ingest streaming replay
``metrics``       AUC, AP, NLL, CVR bias and ECE
``plots``         the four figures, with Chinese axis labels
"""

__all__ = [
    "data",
    "stream",
    "net",
    "baselines",
    "chapelle_dfm",
    "ddfm",
    "miss",
    "replay",
    "metrics",
    "plots",
]

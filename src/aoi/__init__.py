"""AOI brake-caliper inspection: preprocessing, decision policy, metrics."""
from .decision import Decision, decide, sweep_tau
from .metrics import accuracy, auroc, auto_pass_rate, confusion, escape_rate
from .preprocess import foreground_mask, foreground_ratio, preprocess

__all__ = ["Decision", "decide", "sweep_tau", "accuracy", "auroc",
           "auto_pass_rate", "confusion", "escape_rate",
           "foreground_mask", "foreground_ratio", "preprocess"]

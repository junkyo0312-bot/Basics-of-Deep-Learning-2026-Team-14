"""Use current-prefix FC2 reconstruction at the original OFP MLP hook."""
from contextlib import contextmanager
import importlib
from numbers import Integral
from pathlib import Path
import tempfile


def select_plan(widths, targets, scores):
    import numpy as np
    import torch
    if not widths or not len(widths) == len(targets) == len(scores):
        raise ValueError('Expected one target and score vector per block.')
    plan = []
    for width, target, score in zip(widths, targets, scores):
        if isinstance(target, bool) or not isinstance(target, Integral) or not 1 <= target <= width:
            raise ValueError('Invalid target width.')
        score = np.asarray(score)
        if score.shape != (width,) or not np.isfinite(score).all():
            raise ValueError('Invalid score vector.')
        # Exactly the original OFP removal convention, including ties.
        removed = torch.topk(torch.from_numpy(score), k=width-target, largest=False).indices
        keep = torch.ones(width, dtype=torch.bool)
        keep[removed] = False
        plan.append(torch.nonzero(keep, as_tuple=False).flatten().tolist())
    return plan


@contextmanager
def sequential_pruning(fixed, module=None, select=None, steps=None, widths=None):
    """Restore the process-local hook even when pruning or checkpoint export fails."""
    if fixed['metadata'].get('source_split') != 'train' or not fixed['calibration_batches']:
        raise ValueError('Sequential reconstruction requires nonempty train crops.')
    module = module or importlib.import_module('nuwa.method.pruning')
    if widths is None:
        from nuwa.model.vit import hidden_sizes
        widths = hidden_sizes
    if steps is None:
        from .sequential_ops import seq_steps
        steps = seq_steps
    select = select or select_plan
    original = module.prune_mlps

    def prune(model, targets, scores, feature_paths, strategy='optimize'):
        if strategy != 'optimize':
            raise ValueError('Sequential compensation requires optimize strategy.')
        plan = select(widths(model), targets, scores)
        with tempfile.TemporaryDirectory(prefix='nuwa_single_sequential_') as work:
            return steps(model, plan, fixed['calibration_batches'], Path(work))

    module.prune_mlps = prune
    try:
        yield
    finally:
        module.prune_mlps = original

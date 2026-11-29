"""Run one OFP method from an anchor, without historical experiment folders."""
import argparse
from contextlib import nullcontext
import gc
import tempfile

from .common import (load_settings, new_output, path, portable, read_json,
                     run_guarded, source_hashes, write_json)
from .improve import DEFAULTS, commands
from .references import apply_reference, resolve_reference

METHODS = {
    'taylor': ('taylor', 'global'),
    'sequential': ('activation', 'sequential'),
    'combined': ('taylor', 'sequential'),
}


def plan(settings, output, method, evaluate=False):
    if method not in METHODS:
        raise ValueError('Unknown method: ' + str(method))
    importance, compensation = METHODS[method]
    # Reuse only command construction, never execute the paired experiment.
    paired = commands(settings, output)
    index = 0 if importance == 'activation' else 1
    prune = paired[index]
    prune[prune.index('--out-dir') + 1] = str(path(output) / method)
    result = [prune]
    if evaluate:
        comparison = paired[-1]
        start = comparison.index('--edge') + 1
        end = comparison.index('--out-dir', start)
        comparison[start:end] = [method + '=' + str(path(output) / method / 'edge.pth')]
        result.append(comparison)
    return result


def collect_stable_crops(settings):
    """Fix RNG before dataset construction as in the completed dog experiment."""
    import random
    import numpy as np
    import torch
    from .data import collect_fixed_train_crops
    previous = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        seed = settings['seed']
        random.seed(seed)
        np.random.seed(seed)
        torch.set_rng_state(torch.Generator(device='cpu').manual_seed(seed).get_state())
        return collect_fixed_train_crops(settings)
    finally:
        random.setstate(previous[0])
        np.random.set_state(previous[1])
        torch.set_rng_state(previous[2])


def default_backend(command, fixed, importance, compensation):
    from .common import call_main
    from .ofp import make_ofp_feature_collector, run_main_with_collector
    if command[0] != 'prune':
        return call_main(command)
    if compensation == 'sequential':
        try:
            from .sequential_backend import sequential_pruning
        except ImportError as error:
            raise RuntimeError('Sequential backend missing: merge PR #2 after PR #1.') from error
        context = sequential_pruning(fixed)
    else:
        context = nullcontext()
    # Global features are collected for compatibility with the original scoring
    # adapter. Sequential mode discards these and recollects each current prefix.
    with tempfile.TemporaryDirectory(prefix='nuwa_single_features_') as work:
        base_collector = make_ofp_feature_collector(fixed, importance, {}, work)
        def collector(*args, **kwargs):
            scores, paths, metadata = base_collector(*args, **kwargs)
            metadata.update(single_method=True, importance=importance,
                            compensation=compensation)
            if compensation == 'sequential':
                metadata['reconstruction_target'] = 'original_local_fc2_on_current_prefix_post_gelu_features'
            return scores, paths, metadata
        with context:
            return run_main_with_collector(command, collector, importance)


def execute(settings, reference_value, output, method, evaluate=False, dry_run=False,
            backend=None, crop_collector=None):
    if method not in METHODS:
        raise ValueError('Unknown method: ' + str(method))
    if settings['strategy'] != 'optimize':
        raise ValueError('Single-method runs require strategy=optimize.')
    reference = resolve_reference(reference_value, settings)
    settings = apply_reference(settings, reference)
    planned = plan(settings, output, method, evaluate)
    importance, compensation = METHODS[method]
    if dry_run:
        from .common import print_commands
        print('Single method:', method, '| ranking:', importance, '| FC2:', compensation)
        print('No SKP training. No other method. Evaluation:', evaluate)
        print_commands(planned)
        return {'method': method, 'commands': planned}
    backend = backend or default_backend
    crop_collector = crop_collector or collect_stable_crops
    output = new_output(output)
    write_json(output / 'input_reference.json', reference)
    write_json(output / 'experiment_settings.json', {
        'settings': settings, 'method': method, 'importance': importance,
        'compensation': compensation, 'evaluation_requested': evaluate,
        'source_sha256': source_hashes(),
        'implementation': 'single_method_current_prefix_v1',
    })

    def operation():
        fixed = crop_collector(settings)
        if fixed['metadata'].get('source_split') != 'train':
            raise ValueError('Only train crops are allowed for ranking and calibration.')
        write_json(output / 'fixed_crops_metadata.json', fixed['metadata'])
        backend(planned[0], fixed, importance, compensation)
        checkpoint = output / method / 'edge.pth'
        if not checkpoint.is_file():
            raise RuntimeError('Pruning did not produce edge.pth.')
        report_file = checkpoint.parent / 'ofp_report.json'
        report = read_json(report_file)
        report.update(importance=importance, compensation=compensation, method=method)
        write_json(report_file, report)
        if importance == 'taylor':
            old, new = checkpoint.parent/'activation_scores.npz', checkpoint.parent/'taylor_scores.npz'
            if old.is_file() and not new.exists():
                old.rename(new)
        del fixed
        gc.collect()
        if evaluate:
            backend(planned[1], None, importance, compensation)
            if read_json(output/'comparison/comparison.json').get('status') != 'complete':
                raise RuntimeError('Requested evaluation is incomplete.')
        result = {'completed': True, 'method': method, 'checkpoint': portable(checkpoint),
                  'evaluated': evaluate,
                  'comparison': portable(output/'comparison/comparison.md') if evaluate else None}
        write_json(output/'experiment_result.json', result)
        print('Model:', checkpoint)
        return result
    return run_guarded(output, operation)


def main(argv=None, default_method=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=tuple(METHODS), default=default_method,
                        required=default_method is None)
    parser.add_argument('--reference', required=True,
                        help='anchor reference JSON, anchor folder, or anchor.pth')
    parser.add_argument('--settings', help='Optional OFP settings JSON; species/split follow the anchor')
    parser.add_argument('--out-dir', required=True, help='New output folder; existing folders are rejected')
    parser.add_argument('--device', help='auto, cpu, cuda:0, ...')
    parser.add_argument('--pruning-rate', type=float, help='Fraction of model MACs to remove, e.g. 0.4')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--calibration-samples', type=int)
    parser.add_argument('--importance-samples', type=int, help='Ranking train crops; omitted uses settings/full train')
    parser.add_argument('--evaluate', action='store_true', help='Also evaluate baseline/anchor/this one model on validation')
    parser.add_argument('--dry-run', action='store_true', help='Validate reference and print plan without GPU execution')
    args = parser.parse_args(argv)
    settings = load_settings(args.settings, DEFAULTS)
    for key in ('device','pruning_rate','seed','calibration_samples','importance_samples'):
        if getattr(args, key) is not None:
            settings[key] = getattr(args, key)
    if settings['seed'] < 0 or not 0 < settings['pruning_rate'] < 1:
        parser.error('seed must be nonnegative and pruning-rate must be between 0 and 1')
    for key in ('calibration_samples','importance_samples'):
        if settings[key] is not None and settings[key] <= 0:
            parser.error(key + ' must be positive')
    return execute(settings, args.reference, args.out_dir, args.method,
                   evaluate=args.evaluate, dry_run=args.dry_run)


if __name__ == '__main__':
    main()

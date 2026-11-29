"""The current-prefix hook changes only the requested run and restores on failure."""
from pathlib import Path
from types import SimpleNamespace
import unittest

from ..sequential_backend import sequential_pruning
from ..sequential_ops import seq_steps


class SequentialBackendChecks(unittest.TestCase):
    def test_hook_routes_shared_calibration_and_restores_after_failure(self):
        original = object()
        module = SimpleNamespace(prune_mlps=original)
        batch = object()
        fixed = {'metadata':{'source_split':'train'}, 'calibration_batches':[batch]}
        model = object()
        seen = []
        def select(widths, targets, scores):
            self.assertEqual((widths, targets, scores), ([4],[2],['scores']))
            return [[0,3]]
        def steps(actual, plan, batches, directory):
            seen.append((actual, plan, batches, directory.is_dir()))
            raise RuntimeError('sequential failed')
        with self.assertRaisesRegex(RuntimeError, 'sequential failed'):
            with sequential_pruning(fixed, module=module, select=select, steps=steps, widths=lambda m:[4]):
                module.prune_mlps(model,[2],['scores'],['unused global features'])
        self.assertIs(module.prune_mlps, original)
        self.assertEqual(seen, [(model, [[0,3]], [batch], True)])

    def test_features_are_collected_after_previous_layer_replacement(self):
        model = SimpleNamespace(widths=[4,4])
        seen = []
        def collect(actual, batches, index, destination):
            seen.append((index, list(actual.widths)))
            return {'captured':index}
        def replace(actual, index, kept, destination):
            actual.widths[index] = len(kept)
            return {'kept_indices':list(kept)}
        reports = seq_steps(model, [[0,1],[2,3]], [object()], Path('.'),
                            collect=collect, replace=replace, widths=lambda m:m.widths)
        self.assertEqual(seen, [(0,[4,4]),(1,[2,4])])
        self.assertEqual(len(reports), 2)

    def test_non_train_calibration_is_rejected_before_hook_changes(self):
        module = SimpleNamespace(prune_mlps=object())
        original = module.prune_mlps
        with self.assertRaises(ValueError):
            with sequential_pruning({'metadata':{'source_split':'val'},'calibration_batches':[1]},module=module):
                self.fail('Unexpected context entry')
        self.assertIs(module.prune_mlps, original)


if __name__ == '__main__':
    unittest.main()

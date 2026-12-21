import unittest
from unittest.mock import Mock

from util.checkpoint import model_state, restore_memory


class CheckpointTests(unittest.TestCase):
    def test_prefer_ema_and_fall_back_to_model(self):
        self.assertEqual(model_state({"model_ema": {"w": 1}, "model": {"w": 2}}), {"w": 1})
        for ckpt in ({"model_ema": None, "model": {"w": 2}}, {"model": {"w": 2}}):
            self.assertEqual(model_state(ckpt), {"w": 2})
        with self.assertRaisesRegex(ValueError, "model"):
            model_state({"optimizer": {}})

    def test_restore_saved_bank(self):
        criterion = Mock()
        state = dict(feature_bank=1, cluster_centers=2, full_label=3, update_count=4)
        restore_memory(criterion, {"cluster_criterion": state})
        criterion.load_state_dict.assert_called_once_with(state, strict=False)

    def test_missing_or_incomplete_bank(self):
        criterion = Mock()
        for state in (None, {}, {"feature_bank": 1, "cluster_centers": 2}):
            with self.assertRaisesRegex(ValueError, "cluster_criterion"):
                restore_memory(criterion, {"cluster_criterion": state})
        criterion.load_state_dict.assert_not_called()

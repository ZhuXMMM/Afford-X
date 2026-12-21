"""Checkpoint fields used by the detector and mask training and evaluation paths."""


def model_state(checkpoint):
    """Training saves a null model_ema when EMA is disabled."""
    state = checkpoint.get("model_ema") or checkpoint.get("model")
    if not state:
        raise ValueError("Expected an Afford-X checkpoint with model or model_ema weights.")
    return state


def restore_memory(criterion, checkpoint):
    """Require the buffers read by ClusterCriterion.infer_choice."""
    state = checkpoint.get("cluster_criterion") or {}
    required = ("feature_bank", "cluster_centers", "full_label")
    missing = [key for key in required if state.get(key) is None]
    if missing:
        raise ValueError(
            "Missing cluster_criterion buffers: " + ", ".join(missing)
            + ". Use a distilled checkpoint with a saved memory bank for this dataset."
        )
    # Older inference checkpoints may omit the training-only update_count.
    criterion.load_state_dict(state, strict=False)

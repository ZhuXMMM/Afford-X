#!/usr/bin/env bash
source scripts/launch.sh

evaluate "$1" "$2" \
    --valid_batch_size 8 --num_workers 4 \
    --output-dir "logs/pronoun_mask/test" \
    --mask_model smallconv \
    --no_contrastive_align_loss \
    "${@:3}"

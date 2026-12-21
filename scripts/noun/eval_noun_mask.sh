#!/usr/bin/env bash
source scripts/launch.sh

evaluate "$1" "$2" \
    --valid_batch_size 6 --num_workers 5 \
    --output-dir "logs/noun_mask/test" \
    --verb_noun_input \
    --mask_model smallconv \
    --no_contrastive_align_loss \
    "${@:3}"

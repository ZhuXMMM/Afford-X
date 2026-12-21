#!/usr/bin/env bash
source scripts/launch.sh

evaluate "$1" "$2" \
    --valid_batch_size 12 --num_workers 4 \
    --output-dir "logs/distill_mask/test" \
    --cluster --cluster_memory_size 1024 --cluster_num 3 \
    --mask_model smallconv \
    --no_contrastive_align_loss \
    "${@:3}"

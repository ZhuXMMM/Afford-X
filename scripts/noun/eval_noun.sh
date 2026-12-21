#!/usr/bin/env bash
source scripts/launch.sh

evaluate "$1" "$2" \
    --valid_batch_size 6 --num_workers 5 \
    --output-dir "logs/noun/test" \
    --verb_noun_input \
    --no_contrastive_align_loss \
    "${@:3}"

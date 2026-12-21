#!/usr/bin/env bash
source scripts/launch.sh

launch lvis \
    --train_batch_size 18 \
    --valid_batch_size 18 \
    --ema --text_encoder_lr 1e-5 --lr 5e-5 --lr_fusion 8e-5 \
    --num_workers 4 \
    --output-dir 'logs/noun/lvis' \
    --eval_skip 1 \
    --verb_noun_input \
    --fusion --verb_att \
    "$@"

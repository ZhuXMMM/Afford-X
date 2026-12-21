#!/usr/bin/env bash
source scripts/launch.sh

launch lvis \
    --train_batch_size 5 \
    --valid_batch_size 12 \
    --load "${1:?Specify the pronoun student checkpoint followed by the noun teacher checkpoint}" \
    --load_noun "${2:?Specify the noun teacher checkpoint as the second argument}" \
    --ema --text_encoder_lr 1e-5 --lr 8e-5 --lr_fusion 5e-6 \
    --num_workers 5 \
    --output-dir 'log/distill/lvis' \
    --eval_skip 1 \
    --distillation \
    --cluster \
    --cluster_memory_size 1024 \
    --cluster_num 3 \
    --cluster_feature_loss 1e4 \
    --fusion --verb_att \
    "${@:3}"

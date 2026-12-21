#!/usr/bin/env bash
source scripts/launch.sh

launch cocotasks \
    --train_batch_size 4 \
    --valid_batch_size 8 \
    --frozen_weights "${1:?Specify the trained detector checkpoint}" \
    --mask_model smallconv \
    --no_aux_loss \
    --ema --text_encoder_lr 1e-8 --lr 1e-5 --lr_fusion 1e-5 \
    --num_workers 4 \
    --output-dir 'logs/distill_mask/cocotasks' \
    --eval_skip 1 \
    --fusion --verb_att \
    --cluster \
    --cluster_memory_size 1024 \
    --cluster_num 3 \
    --no_contrastive_align_loss \
    "${@:2}"

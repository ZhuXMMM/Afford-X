#!/usr/bin/env bash
source scripts/launch.sh

launch cocotasks \
    --train_batch_size 6 \
    --valid_batch_size 12 \
    --frozen_weights "${1:?Specify the trained detector checkpoint}" \
    --ema --text_encoder_lr 1e-5 --lr 5e-6 --lr_fusion 1e-5 \
    --num_workers 4 \
    --output-dir 'logs/pronoun_mask/cocotasks' \
    --eval_skip 1 \
    --mask_model smallconv \
    --no_aux_loss \
    --no_contrastive_align_loss \
    --fusion --verb_att \
    "${@:2}"

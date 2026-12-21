#!/usr/bin/env bash
source scripts/launch.sh

launch lvis \
    --train_batch_size 3 \
    --valid_batch_size 6 \
    --frozen_weights "${1:?Specify the trained detector checkpoint}" \
    --ema --text_encoder_lr 1e-5 --lr 5e-5  --lr_fusion 8e-5 \
    --num_workers 4 \
    --output-dir 'logs/noun_mask/lvis' \
    --eval_skip 1 \
    --verb_noun_input \
    --mask_model smallconv \
    --no_aux_loss \
    --no_contrastive_align_loss \
    --fusion --verb_att \
    "${@:2}"

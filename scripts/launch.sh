# Shared by the training and evaluation scripts. Run from the repository root.
set -eo pipefail

launch() {
    local dataset="$1"
    shift
    local -a config
    case "$dataset" in
        cocotasks) config=(configs/tdod.json) ;;
        coco)      config=(configs/tdod_coco.json --load_word_full) ;;
        lvis)      config=(configs/tdod_lvis.json --load_word_full --load_full) ;;
        *) echo "Unknown dataset '$dataset'. Choose cocotasks, coco or lvis." >&2; return 2 ;;
    esac

    python -m torch.distributed.launch \
        --master_port="${MASTER_PORT:-23456}" --nproc_per_node="${NPROC_PER_NODE:-4}" \
        --use_env main.py --dataset_config "${config[@]}" "$@"
}

evaluate() {
    local dataset="${1:?Specify cocotasks, coco or lvis, followed by a checkpoint path}"
    local checkpoint="${2:?Specify the checkpoint path after the dataset}"
    shift 2
    launch "$dataset" --eval --load "$checkpoint" --ema --fusion --verb_att "$@"
}

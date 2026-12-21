# Afford-X

**Generalizable and Slim Affordance Reasoning for Task-Oriented Manipulation**

IEEE Transactions on Pattern Analysis and Machine Intelligence, 2026

Xiaomeng Zhu<sup>†</sup>, [Yuyang Li](https://yuyangli.com/)<sup>†</sup>, [Leiyao Cui](https://lycui.com/), [Pengfei Li](https://philipflyg.github.io/), [Huan-ang Gao](https://c7w.tech/), [Yixin Zhu](https://yzhu.io/)<sup>✉</sup>, [Hao Zhao](https://sites.google.com/view/fromandto)<sup>✉</sup>

<sup>†</sup> Equal contribution · <sup>✉</sup> Corresponding author

[Paper](https://doi.org/10.1109/TPAMI.2026.3722040) · [arXiv](https://arxiv.org/abs/2503.03556) · [Project page](https://zhuxmmm.github.io/Afford-X/) · [Annotations](https://drive.google.com/drive/folders/1lJIyLsFNLeRWpmpO1CmTnv5k3xqXFUB5?usp=drive_link) · [Robot manipulation](https://github.com/YuyangLee/Afford-X-Manip)

Afford-X predicts which objects in an image can serve a given task. For example, given “clean a bottle with something”, the model should locate a suitable cleaning tool. This repository contains the PyTorch training and evaluation code for object detection and instance segmentation.

<p align="center"><img src="media/teaser.png" width="720" alt="Afford-X datasets, model and task-oriented manipulation examples"></p>

## Data and checkpoints

Download the **annotations** and **images** separately. The shared annotation folder contains `COCO-Aff.zip` and `LVIS-Aff.zip`. The model links in the last column point to separate checkpoint files.

| Dataset | Script argument | Tasks | Annotations | Checkpoint |
| --- | --- | ---: | --- | --- |
| COCO-Tasks | `cocotasks` | 14 | [COCO-Tasks](https://github.com/coco-tasks/dataset) | [COCO-Tasks.pth](https://drive.google.com/file/d/1XMy2eBrW6SOrLMI3NpGdDztxRbFvlkpY/view?usp=sharing) |
| COCO-Aff | `coco` | 1,144 | [COCO-Aff.zip in Drive](https://drive.google.com/drive/folders/1lJIyLsFNLeRWpmpO1CmTnv5k3xqXFUB5?usp=drive_link) | [COCO-Aff.pth](https://drive.google.com/file/d/1hTmZheupK3IY8LcOj0mwESEvXDkkh7Us/view?usp=drive_link) ‡ |
| LVIS-Aff | `lvis` | 1,496 | [LVIS-Aff.zip in Drive](https://drive.google.com/drive/folders/1lJIyLsFNLeRWpmpO1CmTnv5k3xqXFUB5?usp=drive_link) | [LVIS-Aff.pth](https://drive.google.com/file/d/11BOEOh7UNKwp3EwcURij44vQpFyRgJ60/view?usp=drive_link) ‡ |

‡ **Checkpoint access** · The original COCO-Aff and LVIS-Aff model links currently prompt for Google sign-in. Public download access has not been verified. The annotation archives cannot be used as model weights.

### Prepare the files

1. Get the appropriate train and validation images from [COCO](https://cocodataset.org/#download). Place the image directories under `data/images/`.
2. Unzip the annotations. Point `refexp_ann_path` in your dataset JSON directly at the directory containing files such as `task_1_train.json` and `task_1_test.json`. For evaluation, the loader uses the test annotations.
3. Keep the category and task mappings supplied in [data/](data/). If your paths differ, edit `coco_path`, `refexp_ann_path` and `catid2name_path` in the corresponding config.

| Config | Image directories | Default annotation directory | Category mapping |
| --- | --- | --- | --- |
| [COCO-Tasks](configs/tdod.json) | `train2014`, `val2014` | `data/coco-tasks/annotations/` | `data/id2name.json` |
| [COCO-Aff](configs/tdod_coco.json) | `train2014`, `val2014` | `data/coco-tasks1000_general_prefer/` | `data/id2name.json` |
| [LVIS-Aff](configs/tdod_lvis.json) | `train2017`, `val2017` | `data/coco-tasks-lvis_1.5k_600_preference/` | `data/name2id_lvis.json` |

For LVIS-Aff, the loader resolves the final two components of each image's `coco_url` relative to `coco_path`. Keep both 2017 image directories available.

## Environment

Run commands from the repository root. The scripts use Bash, CUDA and the NCCL distributed backend. The dependency list targets Python 3.8. Install a compatible CUDA build of PyTorch and torchvision for your machine.

```bash
conda create -n affordx python=3.8 -y
conda activate affordx
python -m pip install -r requirements.txt
```

The default backbone and encoder load pretrained ResNet-101 and RoBERTa-base weights on first use. For a local copy of RoBERTa-base, append `--text_encoder_type /path/to/roberta-base` to the commands below. The directory must contain the model and tokenizer files.

The default is four GPU processes on port 23456. Set `NPROC_PER_NODE=1` for one GPU and `MASTER_PORT` to choose a different port. Keep the distributed launcher even for single-GPU runs because the memory bank uses a process group.

## Evaluate a checkpoint

Use the dataset argument that matches the checkpoint. For example, after placing the COCO-Tasks segmentation checkpoint in `ckpt/`, run

```bash
NPROC_PER_NODE=1 bash scripts/distillation/eval_distill_mask.sh cocotasks ckpt/COCO-Tasks.pth
```

All evaluation scripts take a dataset argument followed by a checkpoint path. The distilled model uses the student and its saved memory bank. If the checkpoint lacks the required `cluster_criterion` buffers, evaluation stops with an error.

| Model | Detection | Segmentation |
| --- | --- | --- |
| Verb-Noun teacher | [eval_noun.sh](scripts/noun/eval_noun.sh) | [eval_noun_mask.sh](scripts/noun/eval_noun_mask.sh) |
| Verb-Pronoun student | [eval_pronoun.sh](scripts/pronoun/eval_pronoun.sh) | [eval_pronoun_mask.sh](scripts/pronoun/eval_pronoun_mask.sh) |
| Distilled student | [eval_distill.sh](scripts/distillation/eval_distill.sh) | [eval_distill_mask.sh](scripts/distillation/eval_distill_mask.sh) |

### Generalization experiments

The default configs evaluate the full validation lists. The exact task lists for Table VI (80 unseen tasks), Table VII (20 shared-category and 20 novel-category tasks), and supplementary Fig. A7 (10 new tasks and their support examples) are not included in this repository.

**Task IDs are local to each dataset.** Use the task phrases in `data/todo_coco.npy` and `data/todo_lvis.npy` to check correspondence. For example, LVIS-Aff task 1145 and COCO-Aff task 622 have the same phrase. Filtering by ID range alone cannot recover the unseen-task splits.

For a custom subset of the same dataset, copy its JSON config, edit `combine_datasets_val` (for example, `["tdod_3", "tdod_7"]`) and append `--dataset_config configs/my_subset.json` to the evaluation command. Keep the original task IDs so each example uses the correct memory row. The reported per-task scores use those IDs.

## Train

The following COCO-Tasks example trains two detectors, distills the noun teacher into the pronoun student and then trains a segmentation head. Each training stage writes `checkpoint.pth` under its output directory.

```bash
bash scripts/noun/noun_cocotasks.sh
bash scripts/pronoun/pronoun_cocotasks.sh
bash scripts/distillation/distill_cocotasks.sh \
    logs/pronoun/cocotasks/checkpoint.pth logs/noun/cocotasks/checkpoint.pth
bash scripts/distillation/distill_mask_cocotasks.sh \
    logs/distill/cocotasks/checkpoint.pth
```

For COCO-Aff or LVIS-Aff use the matching `_coco.sh` or `_lvis.sh` scripts and the paths produced by those runs. [The launcher](scripts/launch.sh) selects the dataset config and vocabulary flags together. Additional arguments are forwarded to [main.py](main.py). Values in the selected JSON config override matching command-line options.

- **Detection distillation** takes the pronoun student checkpoint first (`--load`) and the noun teacher checkpoint second (`--load_noun`).
- **Mask training** takes one detector checkpoint (`--frozen_weights`). The COCO-Tasks pronoun mask script uses the COCO-Aff pronoun mask hyperparameters as starting defaults.
- **Memory bank** initialization, updates and inference are in [ClusterCriterion](models/mdetr.py). [K-means](models/kmeans.py) computes the prototypes. The supplied distillation scripts use 1,024 memory entries and three clusters per task.

## Robot manipulation

See [Afford-X-Manip](https://github.com/YuyangLee/Afford-X-Manip) for Isaac Sim and OmniGibson setup, scene assets, GraspNet, cuRobo and robot execution scripts. The repository includes [task-to-object mappings](https://github.com/YuyangLee/Afford-X-Manip/blob/main/data/tasks.json) and a [sample configuration](https://github.com/YuyangLee/Afford-X-Manip/blob/main/cfg/config.yaml). For the optional segmentation component, see [Segment Anything](https://github.com/facebookresearch/segment-anything).

## Tests

Run `python -m unittest discover -s tests -v` to check launcher arguments and checkpoint handling without downloading datasets or starting GPU workers.

## Citation

```bibtex
@article{zhu2026affordx,
  title   = {{Afford-X}: Generalizable and Slim Affordance Reasoning for Task-Oriented Manipulation},
  author  = {Zhu, Xiaomeng and Li, Yuyang and Cui, Leiyao and Li, Pengfei and Gao, Huan-Ang and Zhu, Yixin and Zhao, Hao},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year    = {2026},
  volume  = {48},
  number  = {11},
  pages   = {15079--15096},
  doi     = {10.1109/TPAMI.2026.3722040}
}
```

## License and acknowledgments

The code is released under the [MIT License](LICENSE). Please follow the terms of the respective datasets, models and third-party assets.

We thank [COCO-Tasks](https://coco-tasks.github.io/), [Microsoft COCO](https://cocodataset.org/#home), [GGNN](https://github.com/yassersouri/task-driven-object-detection), [MDETR](https://github.com/ashkamath/mdetr), [DETR](https://github.com/facebookresearch/detr), [Detectron2](https://github.com/facebookresearch/detectron2) and [TOIST](https://github.com/AIR-DISCOVER/TOIST).

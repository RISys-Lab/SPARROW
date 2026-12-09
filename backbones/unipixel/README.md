# SPARROW on UniPixel-3B

SPARROW's two components added to [UniPixel-3B](https://github.com/PolyU-ChenLab/UniPixel):

* **Target-Specific Tracked Features (TSF)**, used in training only.
* **Dual-prompt initialization**: a box chosen by the filtration head from the D-DETR proposals is decoded together
  with the `<seg>` prompt.

One checkpoint is used for every benchmark.

## Models

| Model | Box chosen from | Hugging Face |
|---|---|---|
| **SPARROW-UniPixel-3B** | a dedicated `[BOX]` token, as in the paper | [RISys-Lab/sparrow-unipixel-3b](https://huggingface.co/RISys-Lab/sparrow-unipixel-3b) |
| SPARROW-UniPixel-3B, no `[BOX]` token | the `<seg>` token | [RISys-Lab/sparrow-unipixel-3b-no-box-token](https://huggingface.co/RISys-Lab/sparrow-unipixel-3b-no-box-token) |

Each holds only what SPARROW adds to UniPixel-3B (about 120 MB): the LoRA adapter, the `<seg>` head, the SAM2 decoder,
and the box and filtration heads. The two score the same.

## Results

| Benchmark | UniPixel-3B (paper) | + SPARROW (paper) | SPARROW-UniPixel-3B | no `[BOX]` token |
|---|---|---|---|---|
| Ref-DAVIS17 val J&F | 74.2 | 76.4 | 74.89 | 74.49 |
| MeViS valid_u J&F | 59.7 | 60.7 | 60.19 | 59.99 |
| Ref-YouTube-VOS val J&F | 70.5 | 70.7 | 69.82 | 70.12 |
| VidSTG interrogative mIoU | 41.25 | 46.74 | 48.95 | 48.82 |
| VideoGCG mIoU | 52.0 | 54.5 | 60.3 | 60.3 |

* **VidSTG:** every 5th test sample (2,061 of 10,303), with corrected ground-truth boxes (see [Notes](#notes)).
  Declarative queries: 63.64 and 63.38.
* **VideoGCG:** mevis_gcg + vidstg_gcg. Both models get METEOR 0.169 and CIDEr 1.036.
* **Ref-YouTube-VOS** is scored locally against the valid annotations, not on the official server. MeViS val (scored
  only by the server) was not run.
* **Inference settings:** the box is used only when it agrees with the box of the `<seg>` mask (IoU of at least 0.3),
  and `<seg>` also prompts the last frame. These settings were chosen on Ref-DAVIS17 and MeViS valid_u, which are
  also reported above.

## Setup

**Code.** [`setup.sh`](setup.sh) clones UniPixel at the commit SPARROW was built on and applies
[`sparrow.patch`](sparrow.patch). Run it in the folder that should hold the code. To run every benchmark, set up the
three backbones side by side (`UniPixel/`, `GLUS/`, `VideoGLaMM/`), because the VidSTG rescoring script comes from
the [VideoGLaMM setup](../videoglamm).

```bash
bash /path/to/SPARROW/backbones/unipixel/setup.sh   # creates ./UniPixel
cd UniPixel
```

**Environment.** Install UniPixel's environment as described in its README. We used Python 3.11, PyTorch 2.6 with
CUDA 12.4, transformers 4.53.3 and flash-attn 2.7.4. SPARROW also needs:

```bash
pip install scikit-learn scikit-image pycocoevalcap
```

**Checkpoints.** The base model, the D-DETR proposer from SPARROW's detection pretraining, and the SPARROW checkpoint:

```bash
huggingface-cli download PolyU-ChenLab/UniPixel-3B --local-dir model_zoo/UniPixel-3B
huggingface-cli download RISys-Lab/sparrow-det-pretrain --local-dir model_zoo/det \
    --include "checkpoint-360360/config.json" "checkpoint-360360/pytorch_model.bin"
mv model_zoo/det/checkpoint-360360 model_zoo/ddetr_sam2
huggingface-cli download RISys-Lab/sparrow-unipixel-3b --local-dir work_dirs/sparrow-unipixel-3b
```

**Data.** `data/` follows UniPixel's layout (MeViS, Ref-YouTube-VOS, Ref-DAVIS17, ReVOS, RefCOCO/+/g). SPARROW adds:

* VidSTG, HC-STVG and the VideoGCG sets from VideoGLaMM's data release, under `data/video_dataset/`;
* the Ref-YouTube-VOS valid masks at `data/ref_youtube_vos/New/valid/Annotations`, for local scoring.

The dataset paths are set in `unipixel/dataset/sub_classes/segmentation.py`.

## Evaluation

One command runs every benchmark (about 3 hours on one RTX A6000; inference peaks at about 31 GB). Scores go to
`work_dirs/sparrow-unipixel-3b/results/`, together with a MeViS val submission for the official server.

```bash
bash scripts/sparrow_3b.sh eval_all work_dirs/sparrow-unipixel-3b
```

`eval_all` scores VidSTG with the uncorrected boxes. For the VidSTG numbers in the table:

```bash
python unipixel/eval/infer_grounding.py --model_path work_dirs/sparrow-unipixel-3b --dataset_name vidstg --split test \
    --video_dataset_dir data/video_dataset/ --vis_save_path out/vidstg --stride 5
cd ../VideoGLaMM/VideoGLaMM && python utils/vidstg_rescore.py $OLDPWD/out/vidstg/vidstg   # VideoGLaMM environment
```

## Training

* **Stage 1** trains TSF, a LoRA adapter (rank 16), the `<seg>` head and the SAM2 decoder, with jittered
  ground-truth boxes as joint prompts.
* **Stage 2** trains only the filtration head, and the `[BOX]` token, on the frozen Stage 1 model. The `[BOX]`
  embedding starts as a copy of `<seg>`'s.

The released models were trained in continued runs. Stage 1 ran 6,000 steps, then 3,000 more with VidSTG and
HC-STVG sentence grounding added. The heads were trained for about 11,000 Stage 2 steps in total. The commands
below follow the same schedule. Running Stage 2 as one long run is untested.

```bash
bash scripts/sparrow_3b.sh stage1 work_dirs/stage1_part1 --max_steps 6000              # about 22 h, 22 GB
BASE=work_dirs/stage1_part1 bash scripts/sparrow_3b.sh stage1 work_dirs/stage1 --max_steps 3000 \
    --datasets mevis,ref_youtube_vos,ref_davis17:4,revos,mevis_gcg:3,vidstg_gcg:2,hcstvg_gcg,vidstg_ref,hcstvg_ref
BASE=work_dirs/stage1 bash scripts/sparrow_3b.sh stage2 work_dirs/sparrow-unipixel-3b --max_steps 11000 \
    --datasets mevis,ref_youtube_vos,ref_davis17:4,revos,mevis_gcg,vidstg_gcg,refcoco,refcoco+,refcocog,vidstg_ref,hcstvg_ref \
    --sparrow_box_token True                                                           # leave out for no [BOX] token
# inference settings
python -c "import json; p = 'work_dirs/sparrow-unipixel-3b/config.json'; c = json.load(open(p)); c.update(
box_mode='joint', box_score_thr=1.01, box_fallback='top1', box_gate=0.3, box_unique=False, seg_prompt_frames=2)
json.dump(c, open(p, 'w'), indent=2)"
```

## Notes

* **VidSTG ground-truth boxes.** VidSTG's `test.json` stores boxes as corners (x1, y1, x2, y2). The grounding loader
  reads them as (x, y, w, h) and adds the origin again, which enlarges the ground-truth boxes. All VidSTG numbers
  above are rescored with the boxes read correctly. With the enlarged boxes, the same predictions score 35.07.

# SPARROW on VideoGLaMM: one checkpoint for all benchmarks

A separate re-implementation of SPARROW on the public [VideoGLaMM](https://github.com/mbzuai-oryx/VideoGLaMM) code,
trained once and used unchanged for all five benchmarks. It is not the code or the checkpoints behind the paper's
VideoGLaMM numbers; those are described in the [main README](../../README.md).

**What it uses at inference.** On this backbone, the filtration head's box prompts lowered the scores, so they are
switched off. The model keeps SPARROW's training: TSF and joint-prompt alignment in Stage 1, and the filtration head
in Stage 2. At inference it prompts `[SEG]` on 8 frames. Each extra frame's prompt is kept only when it agrees with
the frame-0 track (mean mask IoU of at least 0.1).

## Model

| Model | Hugging Face |
|---|---|
| **SPARROW-VideoGLaMM, one checkpoint** | [RISys-Lab/sparrow-videoglamm-unified](https://huggingface.co/RISys-Lab/sparrow-videoglamm-unified) |

It holds only what SPARROW adds to the VideoGLaMM checkpoint (about 100 MB): the LoRA adapter, the `[SEG]` projection,
the projector, and the box and filtration heads.

## Results

| Benchmark | VideoGLaMM (paper) | VideoGLaMM (our run) | + SPARROW (paper) | SPARROW-VideoGLaMM, one checkpoint |
|---|---|---|---|---|
| Ref-DAVIS17 val J&F | 69.5 | 67.10 | 76.8 | 69.09 |
| MeViS valid_u J&F | 48.5 | 48.28 | 57.4 | 50.12 |
| Ref-YouTube-VOS val J&F | 66.8 | 59.39 | 68.9 | 60.61 |
| VidSTG interrogative mIoU | 39.66 | 38.50 | 45.06 | 38.90 |
| VideoGCG mIoU | 62.34 | 65.98 | 65.59 | 66.70 |

* **VidSTG:** every 10th test sample (1,031 of 10,303), with corrected ground-truth boxes (see the
  [UniPixel notes](../unipixel/README.md#notes)). Declarative queries: 47.10 for VideoGLaMM and 47.25 for this model.
* **VideoGCG:** mevis_gcg + vidstg_gcg with greedy decoding. Recall 0.601, METEOR 0.208 and CIDEr 1.549 (VideoGLaMM in
  our run: 0.597, 0.200 and 1.370).
* **Ref-YouTube-VOS** is scored locally against the valid annotations, not on the official server. MeViS val was not
  run.
* **Inference settings:** 8 prompt frames and the 0.1 gate were chosen on Ref-DAVIS17 and Ref-YouTube-VOS val, and
  checked on MeViS valid_u, all of which are reported above. Most of the gain over VideoGLaMM comes from these
  settings: with `[SEG]` on frame 0 only, the same checkpoint scores 66.07 on Ref-DAVIS17, 48.58 on MeViS valid_u
  and 57.72 on Ref-YouTube-VOS.

## Setup

**Code.** [`setup.sh`](setup.sh) clones VideoGLaMM at the commit SPARROW was built on and applies
[`sparrow.patch`](sparrow.patch). Ref-DAVIS17 and MeViS are scored with the [GLUS setup](../glus)'s scripts and
Ref-YouTube-VOS with the [UniPixel setup](../unipixel)'s script, so set up the three backbones side by side.

```bash
bash /path/to/SPARROW/backbones/videoglamm/setup.sh   # creates ./VideoGLaMM; the code is in VideoGLaMM/VideoGLaMM
cd VideoGLaMM/VideoGLaMM
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

**Environment.** Install VideoGLaMM's environment as described in its README. We used PyTorch 2.6, transformers 4.41,
peft 0.11 and deepspeed 0.17. SPARROW also needs:

```bash
pip install nncore scipy pycocotools
```

**Checkpoints.** Put VideoGLaMM's released checkpoint in `checkpoints/VideoGLaMM`, `sam2_hiera_large.pt` in
`checkpoints/`, and `OpenGVLab/InternVideo2-Stage2_1B-224p-f4` in the code folder, as described in VideoGLaMM's
README. Then download the D-DETR proposer and the SPARROW checkpoint:

```bash
huggingface-cli download RISys-Lab/sparrow-det-pretrain --local-dir checkpoints/det \
    --include "checkpoint-360360/config.json" "checkpoint-360360/pytorch_model.bin"
mv checkpoints/det/checkpoint-360360 checkpoints/ddetr_sam2
huggingface-cli download RISys-Lab/sparrow-videoglamm-unified --local-dir work_dirs/sparrow-videoglamm-unified
```

**Data.** `video_dataset/` follows VideoGLaMM's layout (MeViS, Ref-YouTube-VOS, Ref-DAVIS17, VidSTG, HC-STVG and
the VideoGCG sets). The readers also accept the Sa2VA copies of MeViS, Ref-YouTube-VOS and Ref-DAVIS17
(`mask_dict.pkl` without `meta.json`).

## Evaluation

One evaluation job needs about 16 GB. `eval_mevis.py`, `eval_grounding.py` and `eval_gcg_infer.py` resume an
interrupted run.

```bash
run="--llava_version_or_path checkpoints/VideoGLaMM --use_sam2_video_branch --base_model_type vgpt|phi3
     --video_dataset_dir ./video_dataset --sparrow_ckpt work_dirs/sparrow-videoglamm-unified"
G=../../GLUS; U=../../UniPixel   # scoring scripts of the other two setups
D=/path/to/davis17               # Ref-DAVIS17 in Sa2VA's layout: meta_expressions/valid/meta_expressions.json, valid/mask_dict.pkl
# Ref-DAVIS17 (244 expressions). eval_davis.py waits forever if predictions are missing: check for 244 folders.
python eval_mevis.py $run --dataset_name "ReferDAVIS|valid" --vis_save_path out/davis
(cd $G && python utils/eval_davis.py --mevis_pred_path $OLDPWD/out/davis/ReferDAVIS____valid_output \
    --mevis_exp_path $D/meta_expressions/valid/meta_expressions.json --mevis_mask_path $D/valid/mask_dict.pkl \
    --save_name davis.json)
# MeViS valid_u (about 3.5 h)
python eval_mevis.py $run --dataset_name "MEVIS|valid_u" --vis_save_path out/mevis
(cd $G && python utils/eval_mevis.py --mevis_exp_path $OLDPWD/video_dataset/mevis/valid_u/meta_expressions.json \
    --mevis_mask_path $OLDPWD/video_dataset/mevis/valid_u/mask_dict.json \
    --mevis_pred_path $OLDPWD/out/mevis/MEVIS____valid_u_output --save_name $OLDPWD/out/mevis_per_exp.json)
# Ref-YouTube-VOS valid, scored with UniPixel's script in the UniPixel environment
python eval_mevis.py $run --dataset_name "ReferYouTubeVOS|valid" --vis_save_path out/ytvos
(cd $U && python unipixel/eval/eval_seg.py ref_youtube_vos $OLDPWD/out/ytvos/ReferYouTubeVOS____valid_output)
# VidSTG, every 10th sample (about 5 h), then rescored with corrected boxes
python eval_grounding.py $run --dataset_name vidstg --stride 10 --vis_save_path out/vidstg
python utils/vidstg_rescore.py out/vidstg/vidstg
# VideoGCG on mevis_gcg + vidstg_gcg (about 3 h), greedy decoding
python eval_gcg_infer.py $run --greedy --dataset_name video_gcg --val_datasets "mevis_gcg||vidstg_gcg" --vis_save_path out/gcg
python eval_gcg_metrics.py --vis_save_path out/gcg --eval_miou --eval_recall --eval_caption
```

`python utils/vidstg_rescore.py <folder>/vidstg` also rescores the VidSTG runs of the UniPixel and GLUS setups.

## Training

* **Stage 1** trains TSF, a LoRA adapter (rank 16), the `[SEG]` projection and the image projector, with jittered
  ground-truth boxes as joint prompts. VideoGLaMM's SAM2 decoder stays frozen.
* **Stage 2** trains only the filtration head on the frozen Stage 1 model.

```bash
common="--version checkpoints/VideoGLaMM --dataset_dir ./dataset --video_dataset_dir ./video_dataset
        --refer_vos_data ytvos||davis17 --num_frames_for_sam 8 --use_sam_version v2 --train_mask_decoder False
        --precision bf16 --batch_size 1 --epochs 1 --logs_base_dir work_dirs/logs --ckpt_base_dir work_dirs
        --print_freq 10 --workers 4"
# Stage 1 (about 12.5 h on one RTX A6000)
deepspeed --num_gpus 1 --master_port 29531 train_ds_with_videogptplus.py $common --exp_name stage1 \
    --dataset "refer_vos||mevis||mevis_gcg||vidstg_gcg||hcstvg_gcg" --sample_rates_for_datasets 3,3,1,1,1 \
    --grad_accumulation_steps 4 --steps_per_epoch 2500 --lr 1e-4 --lora_r 16 --lora_alpha 32 \
    --lora_target_modules qkv_proj,o_proj --sparrow_stage mask_aligned --use_tsf True --box_prompt_drop 0.5
# Stage 2 (about 2.5 h)
deepspeed --num_gpus 1 --master_port 29532 train_ds_with_videogptplus.py $common --exp_name sparrow-videoglamm-unified \
    --dataset "refer_vos||mevis||vidstg_gcg||hcstvg_gcg" --sample_rates_for_datasets 3,3,1,1 \
    --grad_accumulation_steps 2 --steps_per_epoch 3000 --lr 2e-4 --lora_r 0 --sparrow_stage filter \
    --base_partial work_dirs/stage1
# inference settings
python -c "import json; p = 'work_dirs/sparrow-videoglamm-unified/sparrow_config.json'; c = json.load(open(p));
c.update(box_mode='off', seg_prompt_frames=8, seg_prompt_gate=0.1); json.dump(c, open(p, 'w'))"
```

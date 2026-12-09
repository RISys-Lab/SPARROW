# SPARROW on GLUS

SPARROW added to [GLUS-A](https://github.com/GLUS-video/GLUS) (LLaVA-7B with SAM2 Hiera-L):

* **Target-Specific Tracked Features (TSF)**, used in training only.
* **Dual-prompt initialization on every frame GLUS prompts:** a box chosen by the filtration head from the D-DETR
  proposals is decoded together with the `[SEG]` prompt.

One checkpoint is used for every benchmark.

## Models

| Model | Box chosen from | Hugging Face |
|---|---|---|
| **SPARROW-GLUS** | a dedicated `[BOX]` token, as in the paper | [RISys-Lab/sparrow-glus](https://huggingface.co/RISys-Lab/sparrow-glus) |
| SPARROW-GLUS, no `[BOX]` token | the `[SEG]` token | [RISys-Lab/sparrow-glus-no-box-token](https://huggingface.co/RISys-Lab/sparrow-glus-no-box-token) |

Each holds only what SPARROW adds to GLUS-A (about 115 MB): the LoRA adapter, the `[SEG]` projection, the projector,
and the box and filtration heads. GLUS-A's own SAM2 decoder is kept. The two score the same.

## Results

| Benchmark | GLUS-A (paper) | GLUS-A (our run) | + SPARROW (paper) | SPARROW-GLUS | no `[BOX]` token |
|---|---|---|---|---|---|
| Ref-DAVIS17 val J&F | 72.9 | 72.85 | 75.5 | 73.71 | 73.75 |
| MeViS valid_u J&F | 59.8 | 59.55 | 61.9 | 59.57 | 59.65 |
| Ref-YouTube-VOS val J&F | 67.3 | 67.07 | 69.1 | 66.71 | 66.74 |
| VidSTG interrogative mIoU | 29.92 | 29.13 | 35.17 | 35.53 | 35.13 |
| VideoGCG mIoU (own protocol, see below) | | 76.29 | | 76.30 | 76.25 |

* **VidSTG:** every 5th test sample (2,061 of 10,303), with corrected ground-truth boxes (see the
  [UniPixel notes](../unipixel/README.md#notes)). Declarative queries: 49.64 and 49.48.
* **VideoGCG:** GLUS cannot write captions. Instead, each ground-truth phrase is prompted as a referring expression,
  and predicted and ground-truth masks are paired one to one (mevis_gcg + vidstg_gcg, 205 samples). These numbers
  compare SPARROW with GLUS-A only. The paper's protocol gives GLUS-A 45.86 and SPARROW 47.91.
* **Ref-YouTube-VOS** is scored locally against the valid annotations, not on the official server. MeViS val was not
  run.
* **Inference settings:** the box is used when its filtration score is at least 0.2. This threshold was chosen on
  Ref-DAVIS17, which is also reported above.

## Setup

**Code.** [`setup.sh`](setup.sh) clones GLUS at the commit SPARROW was built on and applies
[`sparrow.patch`](sparrow.patch). Ref-YouTube-VOS is scored with the [UniPixel setup](../unipixel)'s script and VidSTG
is rescored with the [VideoGLaMM setup](../videoglamm)'s script, so set up the three backbones side by side.

```bash
bash /path/to/SPARROW/backbones/glus/setup.sh   # creates ./GLUS
cd GLUS
export PYTHONPATH=.:model/segment-anything-2
```

**Environment.** Install GLUS's environment as described in its README. We used PyTorch 2.6, transformers 4.41,
peft 0.11 and deepspeed 0.17. SPARROW also needs:

```bash
pip install scikit-image nncore ffmpeg-python
```

**Checkpoints.**

```bash
huggingface-cli download Swindl/GLUS-A --local-dir checkpoints/GLUS-A
huggingface-cli download RISys-Lab/sparrow-det-pretrain --local-dir checkpoints/det \
    --include "checkpoint-360360/config.json" "checkpoint-360360/pytorch_model.bin"
mv checkpoints/det/checkpoint-360360 checkpoints/ddetr_sam2
huggingface-cli download RISys-Lab/sparrow-glus --local-dir work_dirs/sparrow-glus
```

**Data.** `data/` follows GLUS's layout (`mevis`, `Refer-YouTube-VOS`, `DAVIS17`, `LVVIS`, `ReVOS`). SPARROW adds
VidSTG and the VideoGCG sets from VideoGLaMM's data release, as `data/video_dataset` and `data/videoglamm_gcg`.

## Evaluation

Run one benchmark at a time on one GPU; inference takes about 23 GB. `inference_iter.py` skips finished expressions,
so an interrupted run resumes; delete the half-written expression folder first.

```bash
ckpt="--version checkpoints/GLUS-A --sparrow_ckpt work_dirs/sparrow-glus --context_frame_num 4 --question_frame_num 4"
# Ref-DAVIS17 (about 1 h). eval_davis.py waits forever if predictions are missing: check for 244 expression folders.
python inference_iter.py $ckpt --dataset_dir data --val_set davis17 --set_name valid --vis_save_path out/davis
python utils/eval_davis.py --mevis_pred_path out/davis --save_name davis.json \
    --mevis_exp_path data/DAVIS17/meta_expressions/valid/meta_expressions.json --mevis_mask_path data/DAVIS17/valid/mask_dict.pkl
# MeViS valid_u (about 3.5 h)
python inference_iter.py $ckpt --dataset_dir data --val_set mevis --set_name valid_u --vis_save_path out/mevis
python utils/eval_mevis.py --mevis_pred_path out/mevis --save_name out/mevis_per_exp.json \
    --mevis_exp_path data/mevis/valid_u/meta_expressions.json --mevis_mask_path data/mevis/valid_u/mask_dict.json
# Ref-YouTube-VOS valid (about 1.5 h), scored with UniPixel's script in the UniPixel environment
python inference_iter.py $ckpt --dataset_dir data --val_set refyoutube_vos --set_name valid --vis_save_path out/ytvos
(cd ../UniPixel && python unipixel/eval/eval_seg.py ref_youtube_vos $OLDPWD/out/ytvos)
# VidSTG, every 5th sample (about 45 min), rescored with corrected boxes in the VideoGLaMM environment
python inference_grounding.py --version checkpoints/GLUS-A --sparrow_ckpt work_dirs/sparrow-glus --stride 5 --vis_save_path out/vidstg
(cd ../VideoGLaMM/VideoGLaMM && python utils/vidstg_rescore.py $OLDPWD/out/vidstg/vidstg)
# VideoGCG (about 45 min)
python inference_gcg.py $ckpt --save_json out/gcg.json --vis_save_path out/gcg_tmp
```

## Training

* **Stage 1** trains TSF, a LoRA adapter (rank 16), the `[SEG]` projection, the projector and the SAM2 decoder, with
  jittered ground-truth boxes as joint prompts.
* **Stage 2** trains only the filtration head on the frozen Stage 1 model.
* Stage 1's SAM2 decoder is then dropped, so GLUS-A's decoder is used at test time (it scores higher).
* The `[BOX]` model trains Stage 2 again from that checkpoint, adding the `[BOX]` token. Its embedding starts as a
  copy of `[SEG]`'s.

```bash
common="--version checkpoints/GLUS-A --dataset_dir data --sam_config sam2_hiera_l.yaml --vision_pretrained none
        --dataset refer_video_seg --no_eval --log_base_dir work_dirs --context_frame_num 4 --question_frame_num 4
        --total_question_frame_num 4 --print_freq 10 --workers 4
        --refer_video_seg_data mevis||refyoutube_vos||davis17||revos||lvvis||vidstg --sample_rates 40,150,4,30,30,25"
# Stage 1 (about 11 h on one RTX A6000)
deepspeed --num_gpus 1 --master_port 29521 train_ds.py $common --exp_name stage1 \
    --sparrow_stage mask_aligned --use_tsf --box_prompt_drop 0.5 --lora_r 16 --lora_alpha 32 \
    --lora_target_modules q_proj,k_proj,v_proj,o_proj --lora_lr 1e-4 --lr 2e-5 \
    --batch_size 2 --grad_accumulation_steps 4 --max_steps 2500
# Stage 2 (about 1.2 h)
deepspeed --num_gpus 1 --master_port 29522 train_ds.py $common --exp_name stage2 \
    --sparrow_stage filter --base_partial work_dirs/stage1 --ddetr_model_path checkpoints/ddetr_sam2 --lr 2e-4 \
    --batch_size 2 --grad_accumulation_steps 2 --max_steps 2000
# drop Stage 1's SAM2 decoder: this is the model without the [BOX] token
python -c "
import os, shutil, torch
w = torch.load('work_dirs/stage2/sparrow_weights.pt', map_location='cpu', weights_only=True)
w['model'] = {k: v for k, v in w['model'].items() if not k.startswith('model.visual_model.sam_mask_decoder.')}
os.makedirs('work_dirs/sparrow-glus-no-box-token', exist_ok=True)
torch.save(w, 'work_dirs/sparrow-glus-no-box-token/sparrow_weights.pt')
shutil.copy('work_dirs/stage2/sparrow_config.json', 'work_dirs/sparrow-glus-no-box-token')"
# the [BOX] model: Stage 2 again with the [BOX] token (2,000 steps of 4 samples, as 4 resumable epochs)
deepspeed --num_gpus 1 --master_port 29523 train_ds.py $common --exp_name sparrow-glus \
    --sparrow_stage filter --base_partial work_dirs/sparrow-glus-no-box-token --ddetr_model_path checkpoints/ddetr_sam2 \
    --lr 2e-4 --batch_size 1 --grad_accumulation_steps 4 --epochs 4 --steps_per_epoch 500 --box_token
```

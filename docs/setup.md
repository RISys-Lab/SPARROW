# Setup and Inference

How to install SPARROW, download the checkpoints and run inference.

## Installation

Clone the repository:
```bash
git clone https://github.com/RISys-Lab/SPARROW.git
cd SPARROW
```

We provide two dependency files: `environment.yml` (recommended) and `requirements.txt` (fallback).

#### Option A: Conda (Recommended)

```bash
conda env create -f environment.yml
conda activate sparrow
```

#### Option B: Pip (Manual)

```bash
conda create -n sparrow python=3.11.11 -y
conda activate sparrow
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install --upgrade pip
```

## Additional Dependencies

**1. MMCV**
You need to [build MMCV from source](https://mmcv.readthedocs.io/en/latest/get_started/build.html).

> **Note:** Ensure you change the MMCV version to `2.1.0`.

**2. Flash Attention (for training)**

```bash
pip install ninja
pip install flash-attn --no-build-isolation
```

## Checkpoints

Download the required checkpoints before running the project. Store the checkpoints in the following locations:
- Put most project checkpoints under `checkpoints/`
- Put the Hugging Face checkpoints below under `checkpoints_hf/`
- Store **InternVideo2** in the base repository under `OpenGVLab/InternVideo2-Stage2_1B-224p-f4/`

Expected directory structure:
```bash
SPARROW/
├── checkpoints/
│   ├── sam2_hiera_large.pt
│   ├── VideoGPTPlus-Phi3-SAM2-8frame-tunevlproj-epoch29/
│   └── sparrow-finetune/
├── checkpoints_hf/
│   ├── ddetr_sam2/
│   └── MBZUAI/
│       └── VideoGPT-plus_Phi3-mini-4k/
│           ├── mvbench/
│           └── vcgbench/
├── OpenGVLab/
│   └── InternVideo2-Stage2_1B-224p-f4/
└── ...
```
Download the checkpoints from the following sources:

* SAM2 checkpoints: [Download Here](https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt). Place the file at:
`checkpoints/sam2_hiera_large.pt`

* InternVideo2 checkpoint: [Download Here](https://huggingface.co/OpenGVLab/InternVideo2-Stage2_1B-224p-f4). Place the folder at: `OpenGVLab/InternVideo2-Stage2_1B-224p-f4/`

* VideoGLaMM checkpoint: [Download Here](https://mbzuaiac-my.sharepoint.com/:f:/g/personal/shehan_munasinghe_mbzuai_ac_ae/Etucj3LuqdRDocrle_8eJbcB8C11u-020AX7fwIYWJh-dg?e=uPanYM). Place the contents under: `checkpoints/VideoGPTPlus-Phi3-SAM2-8frame-tunevlproj-epoch29/`

* SPARROW checkpoint: [Download Here](https://huggingface.co/RISys-Lab/sparrow-finetune). Place the folder at: `checkpoints/sparrow-finetune/`

* SPARROW detection pretrain checkpoint: [Download Here](https://huggingface.co/RISys-Lab/sparrow-det-pretrain). Choose any checkpoint from this repository, rename it to ddetr_sam2, and place it under: `checkpoints_hf/ddetr_sam2/`

* VideoGPT-plus Phi3-mini-4k checkpoint: [Download Here](https://huggingface.co/MBZUAI/VideoGPT-plus_Phi3-mini-4k). Place the folder at: `checkpoints_hf/MBZUAI/VideoGPT-plus_Phi3-mini-4k/`

## Quick Run

After setting up the environment and downloading the checkpoints, you can run inference on **either an image or a video**.

```bash
python chat.py \
  --llava_version_or_path checkpoints/sparrow-finetune \
  --input_path /path/to/input.mp4 \
  --prompt_text "Please segment the ....." \
  --vis_save_path vis_output/chat_output \
  --proposal_debug_modes both
```

Arguments:

* --llava_version_or_path
Path to the SPARROW checkpoint.

* --input_path
Path to the input image or video.

* --prompt_text
Text prompt describing what object or region to segment.

* --vis_save_path
Directory where visualization outputs will be saved.

* --proposal_debug_modes
Debug visualization mode (both, proposal, or none).

Example (Video):
```bash
python chat.py \
  --llava_version_or_path checkpoints/sparrow-finetune \
  --input_path assets/example_video.mp4 \
  --prompt_text "Please segment the horse jumping." \
  --vis_save_path vis_output/chat_output \
  --proposal_debug_modes both
```

Example (Image):
```bash
python chat.py \
  --llava_version_or_path checkpoints/sparrow-finetune \
  --input_path assets/example_image.jpg \
  --prompt_text "Please segment the person." \
  --vis_save_path vis_output/chat_output \
  --proposal_debug_modes both
```

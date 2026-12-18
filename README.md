<div align="center">

<img src="assets/sparrow.png" alt="SPARROW" width="110">

<h1>SPARROW</h1>

<h3>Learning Spatial Precision and Temporal Referential Consistency in Pixel-Grounded Video MLLMs</h3>

<p>
  <img src="https://img.shields.io/badge/Venue-CVPR%202026-4B5FC1?style=flat-square" alt="Venue: CVPR 2026">
  <a href="https://arxiv.org/abs/2603.12382"><img src="https://img.shields.io/badge/Paper-arXiv-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="Paper: arXiv"></a>
  <a href="https://risys-lab.github.io/SPARROW"><img src="https://img.shields.io/badge/Project-Page-2E8B57?style=flat-square&logo=googlechrome&logoColor=white" alt="Project: Page"></a>
  <a href="https://huggingface.co/RISys-Lab/sparrow-finetune"><img src="https://img.shields.io/badge/Models-Hugging%20Face-E08A00?style=flat-square&logo=huggingface&logoColor=white" alt="Models: Hugging Face"></a>
  <a href="https://huggingface.co/datasets/RISys-Lab/sparrow-dataset"><img src="https://img.shields.io/badge/Datasets-Hugging%20Face-E08A00?style=flat-square&logo=huggingface&logoColor=white" alt="Datasets: Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-6E7781?style=flat-square" alt="License: Apache 2.0"></a>
</p>

<p><img src="assets/divider.svg" alt="" width="100%" height="3"></p>

<p>Mohamad Alansari<sup>*</sup>, Naufal Suryanto<sup>*</sup>, Divya Velayudhan, Sajid Javed, Naoufel Werghi, Muzammal Naseer</p>

<p><sub>Khalifa University &nbsp; <sup>*</sup> Equal contribution</sub></p>

<p>
  <a href="#-news">News</a> &nbsp;•&nbsp;
  <a href="#-overview">Overview</a> &nbsp;•&nbsp;
  <a href="#-models">Models</a> &nbsp;•&nbsp;
  <a href="#-data">Data</a> &nbsp;•&nbsp;
  <a href="#-getting-started">Getting&nbsp;Started</a> &nbsp;•&nbsp;
  <a href="#-training">Training</a> &nbsp;•&nbsp;
  <a href="#-evaluation">Evaluation</a> &nbsp;•&nbsp;
  <a href="#-results">Results</a> &nbsp;•&nbsp;
  <a href="#-citation">Citation</a> &nbsp;•&nbsp;
  <a href="#-license">License</a>
</p>

<p><img src="assets/divider.svg" alt="" width="100%" height="3"></p>

</div>

## 📰 News

- **2026-12-09:** SPARROW on UniPixel-3B and GLUS, and a one-checkpoint VideoGLaMM version, with code and checkpoints (see [More Backbones](#more-backbones)).
- **2026-03-13:** SPARROW project page is now available!
- **2026-02-21:** Our paper has been accepted to CVPR 2026!

### Release Plan & Checklist

We are releasing SPARROW code, models, and datasets. Track our progress here:

<details>
  <summary><b>View checklist</b></summary>

#### 1) Code & Inference
- [x] Release SPARROW code.
- [x] Add inference examples.
- [ ] Add MeViS and Ref-YTVOS inference examples.

#### 2) Models
- [x] Release pretrained SPARROW.
- [x] Release SPARROW on UniPixel-3B and GLUS.
- [ ] Release per-dataset finetuned SPARROW.

#### 3) Data & Training
- [x] Add dataset preparation guide.
- [x] Add training instructions.

</details>

## 🔍 Overview

**SPARROW** introduces a novel approach to learning spatial precision and temporal referential consistency in pixel-grounded video Multi-modal Large Language Models (MLLMs). 

<p align="center">
  <img src='assets/Fig1.png' width="80%">
</p>

**Comparison of temporal consistency and initialization quality in video object segmentation:**

* (a) The baseline method suffers from temporal drift, leading to inconsistent segmentation of the same object across frames.  
* (b) Noisy or unstable initialization propagates segmentation errors through subsequent frames.  
* (c) Our proposed **Target-Specific Tracked Feature** mitigates drift by maintaining consistent object grounding over time.  
* (d) The **Dual-Prompt Initialization** strategy improves segmentation precision and stability during early frames.

## 🧠 Models

To play with SPARROW, please download the model weights from Hugging Face. We additionally provide pretrained checkpoints from intermediate training stages so you can start from any point to customize training.

| Training stage | Required checkpoints | Link |
| :--- | :--- | :--- |
| **Detection pretraining** | SAM2-L | [🤗 Link](https://huggingface.co/RISys-Lab/sparrow-det-pretrain) |
| **Finetuned Models** | SPARROW | [🤗 Link](https://huggingface.co/RISys-Lab/sparrow-finetune) |
| **Refer-DAVIS17** | SPARROW | [🤗 Link](https://huggingface.co/RISys-Lab/sparrow-finetune-davis17) |

SPARROW checkpoints for UniPixel-3B, GLUS and a one-checkpoint VideoGLaMM version are listed under [More Backbones](#more-backbones).

### More Backbones

SPARROW is also released on UniPixel-3B and GLUS, together with a separate re-implementation on VideoGLaMM. Each of
these uses **one checkpoint for every benchmark**. Their code is a small patch on top of the original repository,
applied by a setup script. Each guide covers setup, evaluation and training.

| Model | Base model | Checkpoint | Guide |
| :--- | :--- | :--- | :--- |
| **SPARROW-UniPixel-3B** | UniPixel-3B | [🤗 sparrow-unipixel-3b](https://huggingface.co/RISys-Lab/sparrow-unipixel-3b) | [backbones/unipixel](backbones/unipixel) |
| SPARROW-UniPixel-3B, no `[BOX]` token | UniPixel-3B | [🤗 sparrow-unipixel-3b-no-box-token](https://huggingface.co/RISys-Lab/sparrow-unipixel-3b-no-box-token) | [backbones/unipixel](backbones/unipixel) |
| **SPARROW-GLUS** | GLUS-A | [🤗 sparrow-glus](https://huggingface.co/RISys-Lab/sparrow-glus) | [backbones/glus](backbones/glus) |
| SPARROW-GLUS, no `[BOX]` token | GLUS-A | [🤗 sparrow-glus-no-box-token](https://huggingface.co/RISys-Lab/sparrow-glus-no-box-token) | [backbones/glus](backbones/glus) |
| **SPARROW-VideoGLaMM, one checkpoint** | VideoGLaMM | [🤗 sparrow-videoglamm-unified](https://huggingface.co/RISys-Lab/sparrow-videoglamm-unified) | [backbones/videoglamm](backbones/videoglamm) |

The "no `[BOX]` token" models choose the box from the segmentation token instead of a dedicated `[BOX]` token. They
score the same as the `[BOX]` models.

Results of these checkpoints (the paper's results are under [Results](#-results)):

| Model | MeViS val<sup>u</sup> J&F | Ref-YTVOS J&F | Ref-DAVIS17 J&F | VidSTG mIoU | VideoGCG mIoU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| SPARROW-UniPixel-3B | 60.19 | 69.82 | 74.89 | 48.95 | 60.3 |
| SPARROW-UniPixel-3B, no `[BOX]` token | 59.99 | 70.12 | 74.49 | 48.82 | 60.3 |
| SPARROW-GLUS | 59.57 | 66.71 | 73.71 | 35.53 | 76.30\* |
| SPARROW-GLUS, no `[BOX]` token | 59.65 | 66.74 | 73.75 | 35.13 | 76.25\* |
| SPARROW-VideoGLaMM, one checkpoint | 50.12 | 60.61 | 69.09 | 38.90 | 66.70 |

* VidSTG: interrogative queries on every 5th test sample (every 10th for VideoGLaMM), with corrected ground-truth
  boxes.
* Ref-YouTube-VOS is scored locally, not on the official server. MeViS val was not run.
* \*GLUS cannot write captions, so its VideoGCG score uses a different protocol and is not comparable with the others.
* The inference settings were chosen on Ref-DAVIS17 and MeViS val<sup>u</sup> (and Ref-YouTube-VOS for VideoGLaMM),
  which are also reported here. Each guide has the details.

## 📂 Data

The training and evaluation data is on Hugging Face: [RISys-Lab/sparrow-dataset](https://huggingface.co/datasets/RISys-Lab/sparrow-dataset). See the [dataset guide](Dataset.md) for preparation steps.

## 🚀 Getting Started

### Installation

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

### Additional Dependencies

**1. MMCV**
You need to [build MMCV from source](https://mmcv.readthedocs.io/en/latest/get_started/build.html).

> **Note:** Ensure you change the MMCV version to `2.1.0`.

**2. Flash Attention (for training)**

```bash
pip install ninja
pip install flash-attn --no-build-isolation
```

### Checkpoints

Download the required checkpoints before running the project. Store the checkpoints in the following locations:
- Put most project checkpoints under `checkpoints/`
- Put the Hugging Face checkpoints below under `checkpoints_hf/`
- Store **InternVideo2** in the base repository under `OpenGVLab/InternVideo2-Stage2_1B-224p-f4/`

Expected directory structure:
```bash
SPARROW/
├── checkpoints/
│   ├── sam2_hiera_large.pt
│   ├── VideoGLaMM/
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

### Quick Run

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

<a id="training"></a>

## 🔧 Training

### Stage 1: Detection Pretraining

For detailed instructions on setting up and running the initial detection pretraining phase, please refer to **[`README_STAGE1.md`](./README_STAGE1.md)**.

### Stage 2 and 3: Full Model Training

For detailed instructions on ```Stage 1: Target-Specific Information Injection``` and ```Stage2: Task Adaptation: Filter-Only Fine-Tuning```, please refer to **[`README_TRAIN.md`](./README_TRAIN.md)**.

*(Further training instructions and stages will be released soon)*

## 🧪 Evaluation

Ref-DAVIS17 ([Download Here](https://huggingface.co/RISys-Lab/sparrow-finetune-davis17)):
```bash
python eval/eval_referdavis_infer.py
python eval/eval_referdavis_metrics.py
```

For the models under [More Backbones](#more-backbones), see each model's guide.

## 📊 Results

SPARROW achieves state-of-the-art and consistently improves performance across the referring video object segmentation, video visual grounding, and grounded conversation generation benchmarks.

<table align="center"> <thead>
  <tr> <th rowspan="2">Method</th> <th colspan="2">MeViS</th> <th colspan="2">RVOS</th> <th rowspan="2">VidSTG<br>mIoU</th> <th rowspan="2">VideoGCG<br>mIoU</th> </tr>
  <tr> <th>val<br>J&amp;F</th> <th>val<sup>u</sup><br>J&amp;F</th> <th>Ref-YTVOS<br>J&amp;F</th> <th>Ref-DAVIS17<br>J&amp;F</th> </tr>
</thead>
<tbody>
  <tr align="center"> <td>UniPixel</td> <td>53.1</td> <td>59.7</td> <td>70.5</td> <td>74.2</td> <td>41.25</td> <td>52.0</td> </tr>
  <tr align="center"> <td>UniPixel + SPARROW</td> <td><b>54.4</b></td> <td><b>60.7</b></td> <td><b>70.7</b></td> <td><b>76.4</b></td> <td><b>46.74</b></td> <td><b>54.5</b></td> </tr>
  <tr align="center"> <td>GLUS</td> <td>51.3</td> <td>59.8</td> <td>67.3</td> <td>72.9</td> <td>29.92</td> <td>45.86</td> </tr>
  <tr align="center"> <td>GLUS + SPARROW</td> <td><b>53.2</b></td> <td><b>61.9</b></td> <td><b>69.1</b></td> <td><b>75.5</b></td> <td><b>35.17</b></td> <td><b>47.91</b></td> </tr>
  <tr align="center"> <td>VideoGLaMM</td> <td>45.2</td> <td>48.5</td> <td>66.8</td> <td>69.5</td> <td>39.66</td> <td>62.34</td> </tr>
  <tr align="center"> <th>VideoGLaMM + SPARROW</th> <th>47.5</th> <th>57.4</th> <th>68.9</th> <th>76.8</th> <th>45.06</th> <th>65.59</th> </tr>
</tbody>
</table>

## 📝 Citation

If you find SPARROW useful in your research, please consider citing our paper:

```bibtex
@inproceedings{alansari2026sparrow,
  title={SPARROW: Learning Spatial Precision and Temporal Referential Consistency in Pixel-Grounded Video MLLMs},
  author={Alansari, Mohamad and Suryanto, Naufal and Velayudhan, Divya and Javed, Sajid and Werghi, Naoufel and Naseer, Muzammal},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2026}
}
```

## 📜 License

The code in this repository is licensed under the [Apache License 2.0](LICENSE). Code adapted from other projects keeps its original license and copyright notices. Datasets and model weights hosted on Hugging Face are covered by the terms on their own pages.

---

<p align="center">
  <a href="https://github.com/RISys-Lab"><img src="https://github.com/RISys-Lab.png?size=200" alt="RISys-Lab" width="40"></a><br>
  <sub>Developed at <a href="https://github.com/RISys-Lab"><b>Robust Intelligent Systems Lab (RISys-Lab)</b></a>, Khalifa University</sub>
</p>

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
- **2026-03-30:** The SPARROW [models](#-models) and [training data](#-data) are on Hugging Face.
- **2026-03-13:** The [project page](https://risys-lab.github.io/SPARROW/) is online, and the paper is on [arXiv](https://arxiv.org/abs/2603.12382).
- **2026-02-21:** SPARROW is accepted to CVPR 2026.

## 🔍 Overview

SPARROW helps video multimodal LLMs segment the right object and keep following it. It adds **Target-Specific Tracked Features**, which reduce drift over time, and **Dual-Prompt Initialization**, which gives a more precise first mask.

<p align="center">
  <img src="assets/Fig1.png" alt="SPARROW compared with a baseline: less drift over time and cleaner first masks" width="80%">
</p>

### Start Here

| I want to… | Go to |
| --- | --- |
| Segment an object in my image or video | [Quick inference](#quick-inference) |
| Install SPARROW and download the checkpoints | [Setup guide](docs/setup.md) |
| Download the models or data | [Models](#-models) · [Data](#-data) |
| Use SPARROW on UniPixel or GLUS | [More Backbones](#more-backbones) |
| Train SPARROW | [Training](#-training) |

## 🧠 Models

| Model | Purpose |
| --- | --- |
| [sparrow-finetune](https://huggingface.co/RISys-Lab/sparrow-finetune) | Main SPARROW model, used by the demo below |
| [sparrow-finetune-davis17](https://huggingface.co/RISys-Lab/sparrow-finetune-davis17) | Fine-tuned for Ref-DAVIS17 |
| [sparrow-det-pretrain](https://huggingface.co/RISys-Lab/sparrow-det-pretrain) | Box proposer that every SPARROW model uses |

<a id="-more-backbones"></a>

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

The "no `[BOX]` token" models choose the box from the segmentation token and score about the same. Each guide lists the full results.

## 📂 Data

The training data is on Hugging Face: [sparrow-dataset](https://huggingface.co/datasets/RISys-Lab/sparrow-dataset). See the [dataset guide](Dataset.md) to prepare it.

## 🚀 Getting Started

```bash
git clone https://github.com/RISys-Lab/SPARROW.git
cd SPARROW
conda env create -f environment.yml
conda activate sparrow
```

Then follow the [setup guide](docs/setup.md) to build MMCV and download the checkpoints.

### Quick Inference

```bash
python chat.py \
  --llava_version_or_path checkpoints/sparrow-finetune \
  --input_path assets/example_video.mp4 \
  --prompt_text "Please segment the horse jumping." \
  --vis_save_path vis_output/chat_output
```

`--input_path` takes a video or an image. The [setup guide](docs/setup.md#quick-run) explains the other options.

<a id="training"></a>

## 🔧 Training

1. Pretrain the box proposer: [detection pretraining guide](README_STAGE1.md).
2. Train SPARROW: [full training guide](README_TRAIN.md).

## 🧪 Evaluation

Evaluate [sparrow-finetune-davis17](https://huggingface.co/RISys-Lab/sparrow-finetune-davis17) on Ref-DAVIS17:

```bash
python eval/eval_referdavis_infer.py
python eval/eval_referdavis_metrics.py
```

For UniPixel, GLUS and the one-checkpoint version, see the guides under [More Backbones](#more-backbones).

## 📊 Results

SPARROW improves all three base models on every benchmark.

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

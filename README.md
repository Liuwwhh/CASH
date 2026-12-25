# CASH: Capacity-Aware Selective Hashing for Continual Cross-Modal Retrieval

[![Python](https://img.shields.io/badge/Python-3.10-3776AB)](#)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0.1-EE4C2C)](#)
[![Platform](https://img.shields.io/badge/Platform-linux--64-2ea44f)](#)
[![Task](https://img.shields.io/badge/Task-Continual%20Cross--Modal%20Hashing-6f42c1)](#)

Official PyTorch implementation of **“Do More with Less: Capacity-Aware Selective Hashing for Continual Cross-Modal Retrieval”** (TPAMI submission/manuscript).

---

## 🧭 Table of Contents

- [🖼️ Figures](#cash-figures)
- [📝 Abstract](#cash-abstract)
- [🧠 Overview](#cash-overview)
- [🗂️ Repository Structure](#cash-repository-structure)
- [📦 Datasets](#cash-datasets)
- [🛠️ Requirements](#cash-requirements)
- [🚀 Quick Start](#cash-quick-start)
- [🎛️ Key Arguments](#cash-key-arguments)
- [📈 Outputs](#cash-outputs)
- [♻️ Reproducibility Notes](#cash-reproducibility-notes)

---

<a name="cash-figures"></a>

## 🖼️ Figures

### Abstract Overview

<p align="center">
  <img src="./Figure/Figure1.png" width="66%" alt="Figure 1: Overview">
  <br>
  <em><strong>Figure 1.</strong> Abstract overview: motivation and core components.</em>
</p>

---

### Framework

<p align="center">
  <img src="./Figure/Figure2.png" width="100%" alt="Figure 2: Framework">
  <br>
  <em><strong>Figure 2.</strong> Framework: two-stage pipeline and module-level design.</em>
</p>

---

<a name="cash-abstract"></a>

## 📝 Abstract

Although cross-modal hashing enables efficient large-scale retrieval by encoding multimodal data into compact binary representations, its fixed code length and binary nature impose a fundamental capacity constraint that hinders continual adaptation to growing data streams and emerging semantic concepts. Existing continual cross-modal hashing methods typically resort to re-indexing or code expansion to accommodate new tasks, which either incur prohibitive computational costs or disrupt the consistency of the established Hamming space. More fundamentally, under a fixed bit budget, the continual accumulation of semantic information inevitably saturates the limited representation capacity, leading to intensified bit collisions and degraded neighborhood structures, and thereby exacerbating the stability-plasticity conflict that limits long-term retrieval performance. To address this, we propose **Capacity-Aware Selective Hashing (CASH)**, which significantly improves Hamming-space utilization through bit-level selective allocation under a fixed capacity budget, enabling stable continual learning while preserving long-term code compatibility. CASH employs a coarse-fine dual-branch hashing network to provide complementary global and fine-grained code candidates, and introduces a task-prompt-conditioned bit-selection mechanism that dynamically assigns each bit to the branch with the higher discriminative utility, effectively mitigating bit collisions and cross-task interference. To further ensure stability, the multimodal encoders are frozen, and incremental adaptation is achieved via lightweight task prompts. Extensive experiments under standard incremental protocols demonstrate that our CASH consistently outperforms SOTA baselines in both retrieval accuracy and long-term stability across task partition schemes.

---

<a name="cash-overview"></a>

## 🧠 Overview

Overview of the proposed CASH framework.

- *Stage I: Task-Specific Multimodal Learning.*<br>
  The multimodal encoders are frozen, and task-specific prompts are introduced for each task. Multi-prompt cross-attention aggregates multiple prompt tokens to enrich features for each modality.

- *Stage II: Prompt-Masked Bit Localization.*<br>
  Task discriminators gate residual prompt injection and feed enhanced features into the coarse-fine dual-branch hashing network. A task-prompt-conditioned bit-selection mechanism predicts a bit-wise probability mask to fuse coarse and fine hash code candidates on a per-bit basis, yielding fixed-length multimodal hash codes that are appended to a unified database for continual cross-modal retrieval.

---

<a name="cash-repository-structure"></a>

## 🗂️ Repository Structure

```text
.
├── Figure/        # overview and framework diagrams
├── requirements.txt
├── main.py        # sequential training and evaluation
├── model.py       # CASH model: dual-branch hashing + prompts + mask + attention
├── train.py       # per-task training loop, validation, and continual evaluation
├── load_data.py   # dataloader + task-wise .mat feature loading
└── utils.py       # metrics (mAP@K), losses, logging, CSV export, seeding
```
---

<a name="cash-datasets"></a>

## 📦 Datasets

1. Download datasets (MSCOCO and NUSWIDE)

```text
MSCOCO-Balanced
url: https://pan.baidu.com/s/1d43aIScpKsoxgPucVLfXzg?pwd=2026
code: 2026

NUSWIDE-Balanced
url: https://pan.baidu.com/s/12vnyVsIa-sKVkm69E3m57w?pwd=2026
code: 2026

MSCOCO-Imbalance
url: https://pan.baidu.com/s/1rvkp5XturvLCITIr0d-Cjw?pwd=2026
code: 2026

NUSWIDE-Imbalance
url: https://pan.baidu.com/s/1islyOdA4kbXVwebtdToQiw?pwd=2026
code: 2026
```

---

2. Point `--data_path` to the parent directory of `--dataset_name`. For example, `--data_path ./data --dataset_name MSCOCO` reads `./data/MSCOCO/`. The loader also accepts `MSCOCO_NoMean` and `NUSWIDE_NoMean` with their respective filename conventions.

---

3. Dataset Partition Protocols

The following table summarizes the task partition settings used in our continual cross-modal retrieval experiments on **MSCOCO** and **NUSWIDE**. For each dataset, we report the number of **query**, **training**, and **database** samples, together with the corresponding **semantic categories** assigned to each incremental task. We consider both **balanced** and **imbalanced** partition protocols. In the balanced setting, categories are distributed more evenly across tasks to provide a relatively uniform incremental stream; in the imbalanced setting, task sizes vary significantly to better simulate realistic non-stationary data arrival. Specifically, **MSCOCO** is divided into **5 tasks with 16 categories per task**, while **NUSWIDE** is divided into **5 tasks with 16/16/16/16/17 categories**, respectively. Unless otherwise stated, all experiments follow these predefined task splits for fair comparison and reproducibility.

<table>
  <tr>
    <th>Datasets</th>
    <th>Partition</th>
    <th>Subset</th>
    <th>Task 1</th>
    <th>Task 2</th>
    <th>Task 3</th>
    <th>Task 4</th>
    <th>Task 5</th>
  </tr>

  <!-- MSCOCO -->
  <tr>
    <td rowspan="8">MSCOCO<br>16/16/16/16/16</td>
    <td rowspan="4">Balanced</td>
    <td>Query Samples</td>
    <td>600</td>
    <td>600</td>
    <td>600</td>
    <td>600</td>
    <td>600</td>
  </tr>
  <tr>
    <td>Training Samples</td>
    <td>2,402</td>
    <td>2,250</td>
    <td>2,313</td>
    <td>2,620</td>
    <td>2,558</td>
  </tr>
  <tr>
    <td>Database Samples</td>
    <td>6,605</td>
    <td>6,224</td>
    <td>6,382</td>
    <td>7,150</td>
    <td>6,996</td>
  </tr>
  <tr>
    <td>Categories</td>
    <td>bicycle, car, bus, train, fire hydrant, stop sign, bench, cat, sheep, tennis racket, bottle, knife, orange, carrot, tv, keyboard</td>
    <td>person, dog, suitcase, snowboard, baseball bat, baseball glove, wine glass, spoon, apple, donut, bed, laptop, remote, microwave, toaster, book</td>
    <td>truck, boat, traffic light, horse, elephant, handbag, frisbee, sports ball, cup, pizza, cake, potted plant, clock, vase, scissors, hair drier</td>
    <td>airplane, bird, tie, skis, kite, surfboard, fork, bowl, hot dog, couch, toilet, oven, sink, refrigerator, teddy bear, toothbrush</td>
    <td>motorcycle, parking meter, cow, bear, zebra, giraffe, backpack, umbrella, skateboard, banana, sandwich, broccoli, chair, mouse, dining table, cell phone</td>
  </tr>
  <tr>
    <td rowspan="4">Imbalanced</td>
    <td>Query Samples</td>
    <td>2,124</td>
    <td>956</td>
    <td>116</td>
    <td>484</td>
    <td>437</td>
  </tr>
  <tr>
    <td>Training Samples</td>
    <td>7,647</td>
    <td>3,444</td>
    <td>418</td>
    <td>1,743</td>
    <td>1,574</td>
  </tr>
  <tr>
    <td>Database Samples</td>
    <td>19,118</td>
    <td>8,611</td>
    <td>1,046</td>
    <td>4,357</td>
    <td>3,934</td>
  </tr>
  <tr>
    <td>Categories</td>
    <td>person, bicycle, car, motorcycle, airplane, bus, train, truck, boat, traffic light, fire hydrant, stop sign, parking meter, bench, bird, cat</td>
    <td>dog, horse, sheep, cow, elephant, bear, zebra, giraffe, backpack, umbrella, handbag, tie, suitcase, frisbee, skis, snowboard</td>
    <td>sports ball, kite, baseball bat, baseball glove, skateboard, surfboard, tennis racket, bottle, wine glass, cup, fork, knife, spoon, bowl, banana, apple</td>
    <td>sandwich, broccoli, orange, carrot, hot dog, pizza, donut, cake, chair, couch, potted plant, bed, dining table, toilet, tv, laptop</td>
    <td>mouse, remote, keyboard, cell phone, microwave, oven, toaster, sink, refrigerator, book, clock, vase, scissors, teddy bear, hair drier, toothbrush</td>
  </tr>

  <!-- NUSWIDE -->
  <tr>
    <td rowspan="8">NUSWIDE<br>16/16/16/16/17</td>
    <td rowspan="4">Balanced</td>
    <td>Query Samples</td>
    <td>1,500</td>
    <td>1,500</td>
    <td>1,500</td>
    <td>1,500</td>
    <td>1,500</td>
  </tr>
  <tr>
    <td>Training Samples</td>
    <td>5,430</td>
    <td>6,024</td>
    <td>6,194</td>
    <td>6,061</td>
    <td>6,091</td>
  </tr>
  <tr>
    <td>Database Samples</td>
    <td>15,430</td>
    <td>16,559</td>
    <td>16,986</td>
    <td>16,652</td>
    <td>16,727</td>
  </tr>
  <tr>
    <td>Categories</td>
    <td>book, elk, fire, flags, flowers, fox, frost, nighttime, ocean, person, reflection, sign, snow, soccer, toy, train</td>
    <td>beach, bear, bridge, clouds, cow, dancing, earthquake, fish, house, military, plants, sports, sun, temple, whales, window</td>
    <td>airport, boats, cat, computer, glacier, map, mountain, railroad, rainbow, road, rocks, sky, statue, sunset, tree, valley</td>
    <td>castle, dog, food, garden, harbor, leaf, moon, plane, police, sand, swimmers, tower, town, water, waterfall, wedding</td>
    <td>animal, birds, buildings, cars, cityscape, coral, grass, horses, lake, protest, running, street, surf, tattoo, tiger, vehicle, zebra</td>
  </tr>
  <tr>
    <td rowspan="4">Imbalanced</td>
    <td>Query Samples</td>
    <td>1,796</td>
    <td>1,489</td>
    <td>1,252</td>
    <td>2,261</td>
    <td>1,602</td>
  </tr>
  <tr>
    <td>Training Samples</td>
    <td>6,469</td>
    <td>5,363</td>
    <td>4,508</td>
    <td>8,140</td>
    <td>5,768</td>
  </tr>
  <tr>
    <td>Database Samples</td>
    <td>16,172</td>
    <td>13,407</td>
    <td>11,269</td>
    <td>20,349</td>
    <td>14,419</td>
  </tr>
  <tr>
    <td>Categories</td>
    <td>airport, animal, beach, bear, birds, boats, book, bridge, buildings, cars, castle, cat, cityscape, clouds, computer, coral</td>
    <td>cow, dancing, dog, earthquake, elk, fire, fish, flags, flowers, food, fox, frost, garden, glacier, grass, harbor</td>
    <td>horses, house, lake, leaf, map, military, moon, mountain, nighttime, ocean, person, plane, plants, police, protest, railroad</td>
    <td>rainbow, reflection, road, rocks, running, sand, sign, sky, snow, soccer, sports, statue, street, sun, sunset, surf</td>
    <td>swimmers, tattoo, temple, tiger, tower, town, toy, train, tree, valley, vehicle, water, waterfall, wedding, whales, window, zebra</td>
  </tr>
</table>

---

<a name="cash-requirements"></a>

## 🛠️ Requirements

### Environment

* Python 3.10 and PyTorch 2.0.1
* Linux with a CUDA-capable GPU for training

---

### Install dependencies

```bash
git clone https://github.com/Liuwwhh/CASH.git
cd CASH
conda create -n cash python=3.10 -y
conda activate cash
python -m pip install -r requirements.txt
python main.py --help
```

> The pinned dependencies are listed in [requirements.txt](requirements.txt). Select a CUDA-enabled PyTorch build compatible with your GPU.

---

<a name="cash-quick-start"></a>

## 🚀 Quick Start

### 1) Prepare data

Place the feature and label files under `<data_path>/<dataset_name>/`.

Each task has nine HDF5-backed MATLAB files. Replace `split` with `train`, `test` or `database` and `t` with the zero-based task index. For five tasks, `t` runs from 0 to 4.

| Dataset | Filename pattern | Dataset key inside each file |
| --- | --- | --- |
| MS COCO | `split_t_image.mat`, `split_t_text.mat`, `split_t_label.mat` | `split_t_image`, `split_t_text`, **`split_t_lab`** |
| NUS-WIDE | `split_task_t_image.mat`, `split_task_t_text.mat`, `split_task_t_label.mat` | The filename without `.mat` |

For example, the first MS COCO training labels are stored under `train_0_lab` in `train_0_label.mat`. The loader transposes each matrix into sample-major order. Image, text and label rows must refer to the same samples in the same order.

> Use precomputed **512-dimensional** features for both images and text.

---

### 2) Train & Evaluate (continual protocol)

Train across five tasks and evaluate retrieval for individual tasks, their average and the combined database. Choose an available GPU and a distinct `--runid` for each experiment.

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
  --data_path ./data \
  --dataset_name MSCOCO \
  --output_dir ./outputs \
  --runid coco_16 \
  --num_tasks 5 \
  --bit 16 \
  --prompt_mode share
```

---

<a name="cash-key-arguments"></a>

## 🎛️ Key Arguments

* `--dataset_name` selects `MSCOCO`, `NUSWIDE` or the corresponding `_NoMean` variant.
* `--num_tasks` sets the number of sequential tasks (default 5).
* `--bit` sets the fixed code length (default 16).
* `--prompt_mode` controls how the modalities use prompts.
  * `share` uses the same prompts for images and text (default).
  * `separate` learns independent prompts for each modality.
* `--prompt_length` sets the number of prompt tokens per task (default 10).
* `--epoch` and `--batch_size` default to 100 epochs per task and 64 samples per batch.
* `--learning_rate` starts at `0.00001` for the first task. Later tasks start at one tenth of this rate.
* `--old_dataset_code_is_useful` controls the use of historical database codes.
  * `True` reuses the stored codes (default).
  * `False` re-encodes the database for evaluation.

---

<a name="cash-outputs"></a>

## 📈 Outputs

Each run writes three folders under `--output_dir`.

* `checkpoints/<runid>/` stores model weights and cached image and text codes.
* `logs/<runid>/` contains the run log and retrieval scores.
* `csv_result/<runid>/` contains a CSV with two **mAP@1000** matrices.
  * Image-to-text retrieval (I→T)
  * Text-to-image retrieval (T→I)

Each row corresponds to a completed task. The first `num_tasks` columns give per-task scores, with zeros for unseen tasks. The next column averages the scores over the tasks seen so far. The following column records retrieval over the combined tasks starting at the second stage. The last column is reserved and remains zero.

---

<a name="cash-reproducibility-notes"></a>

## ♻️ Reproducibility Notes

* Set the random seed with `--seed` (default 88).
* Select a GPU with `CUDA_VISIBLE_DEVICES` when launching `main.py`.
* The trainer saves the checkpoint when the sum of I→T and T→I mAP@1000 improves on the current task’s `test` queries.
* For fair comparisons, keep the same task partition protocol and feature extraction setting as described in the paper.

# Sci-JEPA 1.0 — Explanation kit

**Inside the representation space of Sci-JEPA 1.0**: every layer, for 1,000 unseen test papers, with metadata,
masked predictions, counterfactual edits, nearest papers, attention, analyses and animations.

<p align="center"><img src="animations/0_pipeline.gif" width="760" alt="How Sci-JEPA 1.0 turns a paper into vectors"></p>

Sci-JEPA 1.0 is a joint-embedding predictive model of scientific papers. A paper is split into typed
*knowledge units* (KUs: context, question, method, procedure, result, interpretation, limitation, claim,
evidence, implication). A frozen text encoder (gte-modernbert, 768-d) embeds each unit. An 8-block
relational graph transformer (R-GAT, 512-d) then reads the units of the paper together with its 7 most
related papers. During training one unit is hidden and the model learns to **predict its representation**
from the rest. It was trained on 2.78 M arXiv papers up to 2023; everything here comes from **2025–26 test
papers it has never seen**.

This repository contains the export plus the code that made it. It is meant for interpretability research:
what the layers encode, how the space differs from the text encoder's space, and what the model uses.

---

## Contents

- [Key findings](#key-findings)
- [What is in the folder](#what-is-in-the-folder)
- [Quick start](#quick-start)
- Parts: [1 Geometry](#1-geometry-is-the-space-healthy) ·
  [2 Layer journey](#2-the-layer-journey-what-changes-from-input-to-output) ·
  [3 Probes](#3-probes-what-can-be-read-out-of-each-layer) ·
  [4 Neighbourhoods](#4-neighbourhoods-what-a-units-neighbours-share-with-it) ·
  [5 Context papers](#5-context-papers-how-much-do-the-7-related-papers-matter) ·
  [6 Attention](#6-attention-where-each-unit-looks) ·
  [7 Predictions](#7-masked-prediction-hide-a-unit-predict-it) ·
  [8 Counterfactual edits](#8-counterfactual-edits-true-finding-vs-edited-copy) ·
  [9 Nearest papers](#9-nearest-papers-input-space-vs-sci-jepa-space)
- [Reproduce](#reproduce) · [Caveats](#caveats) · [Sharing](#sharing-and-citation)

---

## Key findings

From 1,000 test papers and 21,420 knowledge units (`results/results.json`):

| # | Finding | Evidence |
|---|---|---|
| 1 | **The model rebuilds the text space.** The final layer shares little structure with its own input. | linear CKA(final, gte) = **0.18**; only **6.6 %** of a unit's 10 nearest units are the same as in gte space |
| 2 | **The space is organised by the role of a unit, not by its paper.** | among a unit's 10 nearest units: same type **33 % → 95 %**, same paper **40 % → 5 %** (gte → final) |
| 3 | **Field information peaks in the middle and fades at the top.** | field probe accuracy: gte 28 %, block 3 **49 %**, final 33 % (majority class 8 %) |
| 4 | **No representation collapse.** | effective rank 429 of 512 at the final layer; anisotropy 0.02 (gte: 0.53) |
| 5 | **The 7 context papers change the units only slightly.** Result units change most. | cos(paper alone, with context) = 0.99 at the final layer (results: 0.95); 1–4 % of attention goes to context papers |
| 6 | **Each block has a clear attention job.** | blocks 2–3 → paper hub (~57 %), blocks 5–6 → the unit's own sentences (~51 %), block 7 → other units of the paper (64 %) |
| 7 | **Hidden units are predicted far above chance.** | leave-one-out MRR 0.51 (**~138× chance**); forward 0.71, inverse 0.75, abduction 0.41 |
| 8 | **Edited findings are hard to tell apart.** No shared "edit direction" exists. | the true unit beats its edited copy in only 57–61 % of pairs; edit difference vectors are nearly orthogonal (mean cos ≈ 0.005) |
| 9 | **Sci-JEPA finds different related papers than the text encoder.** | only **12 %** overlap of top-10 neighbours; the same-field share is similar (34.5 % vs 32.2 %) |

> **Caveat for finding 2 and the probes:** the model receives each unit's **type as an input embedding**, so
> type is trivially decodable (100 %) from the first layer on. The finding is that type *dominates the
> geometry* (nearest neighbours), not that the model discovers types.

---

## What is in the folder

```
Sci-JEPA-1.0-Explanation-github/
├── README.md                 ← you are here
├── data/                     ← the export (818 MB) — see docs/DATA_CARD.md
│   ├── papers.parquet        1,000 papers: arXiv id, year, field, the 7 context papers
│   ├── kus.parquet           21,420 knowledge units: type, full text, snippet, flags, role edges
│   ├── sentences.parquet     81,474 sentence nodes
│   ├── text_gte.npy          (21420, 768)      input: frozen gte-modernbert vectors
│   ├── layers_in_context.npy (21420, 10, 512)  every layer, paper + 7 context papers (as at test time)
│   ├── layers_alone.npy      (21420, 10, 512)  every layer, the paper alone
│   ├── target_alone.npy      (21420, 512)      EMA target encoder (the evaluation's keys)
│   ├── hub_layers_in_context.npy, sentence_final_in_context.npy
│   ├── attention_in_context.npy (21420, 8, 8, 2, 28)  attention mass by block, head, own/context, relation
│   ├── predictions.parquet/.npy  24,420 masked queries (leave-one-out + 3 reasoning tasks)
│   ├── edits.parquet/.npy        7,487 true-vs-edited pairs
│   ├── knn.parquet, train_sample.*  10 nearest papers in gte space and Sci-JEPA space (+20k training papers)
│   └── manifest.json         checkpoint, shapes, layer & relation names, sha256 of every file
├── results/                  results.json (all numbers), summary.md (tables)
├── figures/                  1_geometry.png … 8_edits.png
├── animations/               0_pipeline.gif … 8_probes.gif
├── src/
│   ├── export_representations.py  makes data/ (needs the model code + index; 1 GPU, 21 min)
│   ├── analyze.py                 makes results/ + figures/ (CPU, 15 min)
│   ├── animate.py                 makes animations/ (CPU)
│   ├── load_example.py            minimal loading example (numpy + pandas only)
│   └── style.py                   shared colours
├── jobs/                     Slurm scripts (GWDG Grete)
└── docs/
    ├── DATA_CARD.md          every file and column
    ├── ANALYSIS_GUIDE.md     what is computed + suggested next analyses (SAEs, lenses, patching, …)
    └── SHARING.md            terms of use
```

**Layer axis (10):** `0` input projection (+ type embedding) · `1…8` output of block 1…8 · `9` final
LayerNorm (= `SciJEPA.embed()`). **"Last layer"** = index 9; **"last 5 layers"** = indices 4–8 (blocks 4–8).

---

## Quick start

```bash
pip install -r requirements.txt
python src/load_example.py --data data
```

```python
import numpy as np, pandas as pd
kus    = pd.read_parquet("data/kus.parquet")                  # one row per knowledge unit
papers = pd.read_parquet("data/papers.parquet")
L      = np.load("data/layers_in_context.npy", mmap_mode="r")  # (n_ku, 10, 512), float16

last   = L[:, 9].astype(np.float32)        # final layer
last5  = L[:, 4:9].astype(np.float32)      # blocks 4..8
gte    = np.load("data/text_gte.npy").astype(np.float32)       # what the model was given

# every vector row i  ↔  kus.iloc[i]  (text, type, paper, field, ...)
results = kus[kus.ku_type == "result"]
print(results[["paper_id", "field", "snippet"]].head())
```

Use **centred cosine** (subtract the mean vector) when comparing vectors, and hold out **papers**, not units,
when training probes.

---

## 1. Geometry: is the space healthy?

<p align="center"><img src="figures/1_geometry.png" width="760"></p>

- **What:** effective rank (RankMe), participation ratio and anisotropy (mean cosine of random pairs) per layer.
- **Read it:** a collapsed JEPA would have a tiny effective rank. A high mean cosine means all vectors point the same way.
- **What we see:** no collapse; the final layer uses 429 of 512 effective dimensions. The participation
  ratio dips in blocks 4–6 (≈20–35): the middle of the network concentrates variance in a few directions, and
  blocks 7–8 spread it out again. The text encoder is strongly anisotropic (0.53); Sci-JEPA's output is not (0.02).

## 2. The layer journey: what changes from input to output

<p align="center"><img src="animations/1_layer_journey_type.gif" width="640" alt="KUs moving through the layers, coloured by type"></p>
<p align="center"><img src="animations/1_layer_journey_field.gif" width="640" alt="KUs moving through the layers, coloured by field"></p>

- **What:** 2,500 knowledge units, projected with t-SNE at every layer. Each layer's map starts from the previous one, so points move only as much as their neighbourhoods change.
- **Read it:** colour = type of unit (top) or field of the paper (bottom).
- **What we see:** in gte space units mix by paper and topic. Through the blocks they sort into
  role clusters (claims with claims, results with results). Field structure is visible in the middle blocks
  and weaker at the top.

<p align="center"><img src="figures/2_cka.png" width="520"></p>

Linear CKA between all representations. Neighbouring blocks are similar to each other, but the final layer
is far from gte (0.18). The context-encoder output and the EMA target encoder are almost the same (0.98).

## 3. Probes: what can be read out of each layer

<p align="center"><img src="animations/8_probes.gif" width="680" alt="probe accuracy growing layer by layer"></p>

| representation | KU type | field | quantitative | control |
|---|---|---|---|---|
| gte input | 0.80 | 0.28 | 0.84 | 0.10 |
| block 3 | 1.00* | **0.49** | **0.96** | 0.10 |
| final | 1.00* | 0.33 | 0.93 | 0.11 |
| majority class | 0.27 | 0.08 | 0.58 | 0.10 |

\* type is an input to the model (see caveat). Logistic regression, 3-fold, papers held out. The control task
(a random label per paper × type; Hewitt & Liang 2019) stays at chance, so the probes are not memorising.
Full table: `results/summary.md`.

## 4. Neighbourhoods: what a unit's neighbours share with it

<p align="center"><img src="figures/4_knn.png" width="760"></p>

For each unit, take its 10 nearest units at each layer. In gte space 40 % of them come from the **same
paper**: a text encoder groups by topic and wording. In Sci-JEPA's final layer 95 % have the **same role**
and only 5 % come from the same paper. The model has moved from "what is this paper about" to "what kind of
statement is this", which is what a predictor of hidden units needs. The overlap with gte neighbours falls
sharply at the input projection (to 36 %) and again in blocks 4–6 (26 % → 9 %).

## 5. Context papers: how much do the 7 related papers matter?

<p align="center"><img src="animations/3_context_shift.gif" width="640" alt="final layer alone vs with context papers"></p>
<p align="center"><img src="figures/5_context_effect.png" width="760"></p>

- **What:** the same units encoded alone and with their 7 context papers (`papers.context_papers`).
- **What we see:** the change is small (cos 0.99 at the final layer). It is largest for **results,
  interpretations, procedures and questions** (0.95–0.97), the units that refer to findings and setups
  other papers share. Claims and evidence barely move.

## 6. Attention: where each unit looks

<p align="center"><img src="animations/7_attention.gif" width="640" alt="attention mass per block"></p>
<p align="center"><img src="figures/6_attention.png" width="760"></p>

The encoder attends only along graph edges. For each knowledge-unit token we sum its attention by the kind of
token attended (`attention_in_context.npy`, per block and head). Blocks 2–3 read the **paper hub** (the
field token), blocks 5–6 read the unit's **own sentences** (block 1 and block 8 too, partly), and blocks 4 and 7 mix
with the **other units of the paper**. Context papers receive 1–4 % of attention, only through same-type links (`lit` edges). This matches
part 5.

## 7. Masked prediction: hide a unit, predict it

<p align="center"><img src="animations/4_prediction.gif" width="760" alt="hide the result, rank all results"></p>
<p align="center"><img src="figures/7_predictions.png" width="700"></p>

| task | what is visible | MRR | hits@1 | × chance |
|---|---|---|---|---|
| leave-one-out | everything except the unit (and what restates it) | 0.51 | 0.29 | 138 |
| forward | problem, method, procedure → predict the **result** | 0.71 | 0.53 | 95 |
| inverse | problem, result → predict the **method** | 0.75 | 0.58 | 100 |
| abduction | result, procedure → predict the **claim** | 0.41 | 0.23 | 198 |

The prediction (`predictions.npy`) is compared with the target-encoder key of every unit of the same type in
the 1,000 papers (bank of 1,000 to 5,772). This bank is simpler than the paper's evaluation (balanced pools of
related units), so these numbers are not the paper's numbers.

## 8. Counterfactual edits: true finding vs. edited copy

<p align="center"><img src="animations/5_edits.gif" width="560" alt="true vs edited unit"></p>
<p align="center"><img src="figures/8_edits.png" width="760"></p>

7,487 pairs of a real unit and an edited copy: **direction** flipped (2,150), **number** changed (3,360), or
a term **substituted** (1,977). Negation edits are absent because a wording-only detector spots all of them,
so the evaluation filters them out. The prediction prefers the true unit in 61 % (direction), 57 % (number)
and 61 % (substitution) of pairs, above chance but far from reliable. The difference vectors
(edited − true) share no common direction, even within one kind (mean cos ≈ 0.005), and a probe recovers
the kind only at 54 %. The model has no single linear "this finding was flipped" axis.

## 9. Nearest papers: input space vs Sci-JEPA space

<p align="center"><img src="animations/6_neighbours.gif" width="640" alt="nearest papers in gte space vs Sci-JEPA space"></p>

The 10 nearest papers of every test paper, among the 1,000 test papers plus 20,000 training papers
(`knn.parquet`). The two spaces agree on only 12 % of neighbours, with similar field purity (34.5 % gte,
32.2 % Sci-JEPA). The animation shows the paper whose neighbourhood changes most. `train_sample.parquet`
gives the question snippet of each training neighbour, so you can read why papers are close.

---

## Reproduce

```bash
# 1) export (GPU, 21 min, 30 GB RAM; needs the Sci-JEPA 1.0 code and the corpus index)
sbatch jobs/export.sbatch            # N_PAPERS=5000 sbatch jobs/export.sbatch for a larger export
# 2) analyses + animations (CPU)
sbatch jobs/analyze.sbatch
# or locally, from data/ only:
python src/analyze.py --data data --out results --fig figures
python src/animate.py --data data --results results --out animations
```

All views are built with the evaluation's own code (`Sampler.neighbourhood`, `build_view`, `build_instance`), so
every vector is the one the model computes at test time. The final layer in `layers_alone.npy` was checked against a direct
forward pass (max difference 1e-3, float16 rounding).

## Caveats

- **Checkpoint:** Sci-JEPA 1.0 = reference seed 2, `best.safetensors` (identical to the released weights; chosen on validation).
- **Papers:** test papers with a 2025/26 arXiv id and ≤ 24 units (24,243 of 40,000 qualify), 1,000 drawn
  stratified by field (seed 0). Test papers dated only by an OpenAlex record year are excluded.
- **Type is an input:** see the caveat under the key findings.
- **Projections** (t-SNE) are for intuition only; every number comes from the full 512-d vectors.
- **Prediction ranks** use the bank of exported papers, not the paper's evaluation pools.

## Sharing and citation

Shared for research collaboration; see [docs/SHARING.md](docs/SHARING.md) (non-commercial, no redistribution before the
paper is public). Data details: [docs/DATA_CARD.md](docs/DATA_CARD.md). Next analyses:
[docs/ANALYSIS_GUIDE.md](docs/ANALYSIS_GUIDE.md).

*Sci-JEPA 1.0 is the first model of the SCI-JEPA family. Citation will be added when the paper is public.*

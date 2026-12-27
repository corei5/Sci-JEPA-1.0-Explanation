# Data card: every file in `data/`

All vectors are row-aligned with a table: row `i` of a `*_layers*.npy`, `text_gte.npy`, `target_alone.npy` or
`attention_in_context.npy` file is row `i` (`ku_row`) of `kus.parquet`. Floats are stored as `float16`
(cast with `.astype(np.float32)` before doing maths).

## Tables

### `papers.parquet` (one row per exported test paper)
| column | meaning |
|---|---|
| `paper_row` | 0..N-1, the key used by the other files |
| `paper_index` | row of the paper in the full Sci-JEPA 1.0 index (2.84 M papers) |
| `paper_id` | arXiv id (all exported papers have a 25xx/26xx arXiv id) |
| `year`, `field`, `subfield_id`, `domain` | metadata from the index (subfield is an id; names are not stored in the index) |
| `n_kus` | number of knowledge units of the paper (all of them are in the export) |
| `context_papers`, `context_paper_index` | the 7 papers the evaluation sampler puts next to this paper (JSON lists) |
| `context_same_subfield`, `context_cited` | how many of the 7 share the subfield / are linked by a citation |

### `kus.parquet` (one row per knowledge unit, KU)
| column | meaning |
|---|---|
| `ku_row` | key; row in every KU-level `.npy` |
| `paper_row`, `paper_index`, `paper_id`, `field` | its paper |
| `comp_id` | row of the KU in the full index |
| `ku_type` | context, question, method, procedure, result, interpretation, limitation, claim, evidence, implication |
| `text` | full KU text (what gte-modernbert encoded) |
| `snippet` | first ~240 characters |
| `quantitative`, `challenged`, `cites_figure` | flags from the index |
| `role_edges` | JSON list of `[other ku_row, relation]` inside the paper (motivates, supported_by, …) |

### `sentences.parquet`
Sentence nodes of the KUs (the model also sees each KU's sentences as small nodes). `ku_row`, `order`, `text`;
vector = row of `sentence_final_in_context.npy` (final layer only).

### `predictions.parquet` + `predictions.npy`
One row per masked query. `task` = `leave-one-out` (one query per KU: the KU and what restates it are hidden,
everything else visible) or `forward` / `inverse` / `abduction` (the paper's reasoning tasks: only the
template's given unit types stay visible). `predictions.npy[pred_row]` is the predictor's output (512-d).
`rank_in_bank`: rank of the true KU's target key among all same-type KUs of the exported papers (1 = best),
`bank_size`, `cos_true`, `best_wrong_ku_row`, `cos_best_wrong`.

> These ranks use a simple bank (all same-type KUs of the exported papers). The paper uses balanced hard pools
> of 100 related units, so the numbers are not the paper's numbers.

### `edits.parquet` + `edits.npy`
KUs that have a counterfactual edit in the index (kinds: direction, negation, number, substitution; edits that a
wording-only detector spots are filtered out, as in the evaluation). `edits.npy[edit_row] = [true key, edited key]`
(target encoder, each encoded inside its own paper). `cos_pred_true`, `cos_pred_edit`, `true_wins`.

### `knn.parquet`, `train_sample.parquet`
10 nearest papers of every exported paper among the exported test papers + a random sample of 20,000
training papers (≤ 2023), in two spaces: `gte_input` (mean gte vector of the paper's KUs) and
`sci_jepa_target` (mean target-encoder vector). Centred cosine.

## Arrays

| file | shape | content |
|---|---|---|
| `text_gte.npy` | (n_ku, 768) | frozen `Alibaba-NLP/gte-modernbert-base` embedding of each KU text = model input |
| `layers_in_context.npy` | (n_ku, 10, 512) | context encoder, paper + 7 context papers |
| `layers_alone.npy` | (n_ku, 10, 512) | context encoder, the paper alone |
| `hub_layers_in_context.npy` | (n_paper, 10, 512) | the paper's hub token |
| `target_alone.npy` | (n_ku, 512) | EMA target encoder (final norm), paper alone: the evaluation's keys |
| `sentence_final_in_context.npy` | (n_sent, 512) | final layer of sentence nodes |
| `attention_in_context.npy` | (n_ku, 8, 8, 2, R+1) | attention mass per block, head, [own paper, context papers], relation of the attended token; last index = itself |
| `paper_{gte,target,context}_mean.npy` | (n_paper, ·) | paper vectors (mean over KUs) |
| `train_sample_{gte,final}.npy` | (20000, ·) | paper vectors of the training sample |

**Layer axis (10):** `0` input projection (+ type embedding), `1..8` output of block 1..8 (residual stream,
before the final norm), `9` final LayerNorm = `SciJEPA.embed()`. The "last 5 layers" are `4..8`
(+ `9` for the normalised output). Names are in `manifest.json["layer_names"]`; relation names for the
attention buckets in `manifest.json["relation_names"]`.

## Provenance
- Model: Sci-JEPA 1.0 = reference seed 2 of the full study, `best.safetensors` (bit-identical to the Hugging Face
  release file `model.safetensors`; selected on the **validation** reasoning index).
- Papers: test split (2025–26), only papers with a 25xx/26xx arXiv id (11,670 test papers dated only by OpenAlex
  record year are excluded), ≤ 24 KUs (so every KU is in the view), stratified by field, seed 0.
- `manifest.json` lists the sha256 of every file.

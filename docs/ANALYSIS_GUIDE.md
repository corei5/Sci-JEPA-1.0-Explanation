# Analysis guide: what this export supports, and what to try next

Each item names the files to use. Items 1–9 are already computed by `src/analyze.py`; items 10–18 are
suggested next steps from current interpretability practice.

## Already computed (`results/results.json`, `figures/`)
1. **Geometry per layer**: effective rank (RankMe, Garrido et al. 2023), participation ratio, anisotropy
   (Ethayarajh 2019). JEPA models can collapse; this checks it layer by layer.
2. **Linear CKA** (Kornblith et al. 2019) between gte input, every block, the final norm, the paper-alone
   final layer and the EMA target encoder.
3. **Linear probes** with papers held out (GroupKFold) for KU type, field and the quantitative flag, plus a
   control task (random label per paper × type; Hewitt & Liang 2019). Selectivity = task − control.
4. **Neighbourhood structure**: among a KU's 10 nearest KUs, how many are from the same paper, of the same
   type, from the same field; overlap with the gte input neighbours.
5. **Context effect**: cos(paper alone, paper + 7 context papers) per layer and KU type.
6. **Attention profile**: attention mass by relation and by own paper vs context papers, per block.
7. **Masked prediction**: rank of the true KU per task and KU type.
8. **Counterfactual edits**: does the prediction prefer the true unit over its edited copy, per edit kind;
   coherence of edit directions (`edits.npy[:,1] − edits.npy[:,0]`).
9. **Paper neighbours**: input space vs model space (field purity, overlap).

## Suggested next steps
10. **Sparse autoencoders / dictionary learning** on the final layer (Bricken et al. 2023; Cunningham et al. 2023).
    21k KUs are enough for a small dictionary (e.g. 2k features, TopK SAE); for a few thousand features
    re-run the export with `--n_papers 20000` (≈ 400k KUs, one GPU hour). Label features with `kus.text`.
11. **Predictor lens** (analogue of the logit / tuned lens, nostalgebraist 2020; Belrose et al. 2023): feed
    block-k states to the predictor and track the rank of the true unit by depth. Needs the model code
    (`src/export_representations.py` shows how to build the views).
12. **Activation patching / causal tracing** (Meng et al. 2022): swap one context paper or one KU between two
    papers and measure the change in `predictions`. `papers.context_paper_index` gives the exact context.
13. **Concept directions** (TCAV, Kim et al. 2018; linear representation hypothesis, Park et al. 2024): from the
    metadata (quantitative, challenged, field, edit kind) fit directions and test whether they are linear and
    shared across layers.
14. **Representational similarity analysis** with LLM embeddings of the same texts (`kus.text`): what does the
    graph encoder add beyond a text model? Compare the RSA matrices to `text_gte.npy`.
15. **Intrinsic dimension** (TwoNN, Facco et al. 2017) per layer and per KU type.
16. **Attribution on inputs**: integrated gradients over the input KU vectors (Sundararajan et al. 2017) or
    occlusion of single KUs / context papers (cheap with the code: drop a token and re-encode).
17. **Attention vs. importance**: compare `attention_in_context.npy` with occlusion results; attention alone is not
    an explanation (Jain & Wallace 2019; Wiegreffe & Pinter 2019).
18. **Edit steering**: add the mean `direction` edit vector to a result's key and check whether nearest
    neighbours flip to the opposite finding.

## Notes
- Compare layers with centred cosine (subtract the mean): raw cosines are dominated by one shared direction.
- The final layer is LayerNorm-ed (all vectors have similar norm); blocks 1–8 are not.
- Hold out **papers**, not KUs, in every probe: KUs of one paper share context.

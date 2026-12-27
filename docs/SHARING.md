# Sharing and use

This export is shared **for research collaboration** on the interpretability of Sci-JEPA 1.0.

- **Status:** Sci-JEPA 1.0 is under review (ICML 2027). Please do not publish results, figures or data from this
  export before the review ends without agreeing with the authors first.
- **Model licence:** the weights card states CC BY-NC 4.0; the final licence of code and data is not yet fixed.
  Until then: non-commercial research use within the collaboration, no redistribution.
- **Texts:** `kus.parquet`, `sentences.parquet` and `edits.parquet` hold LLM-written structured summaries of arXiv
  papers. Arxiv licences vary per paper; a public release should ship ids + vectors only, or check licences.
- **Test set:** these are test papers of the Sci-JEPA benchmark. Do not train a model on them that is later
  evaluated on the same test split.
- **Large files:** `data/` (~0.5–1 GB) is not meant for git. Share it as a folder (project storage group, or
  Academic Cloud / ownCloud), or Git LFS / Zenodo for a public version.
- **Citation:** please cite the Sci-JEPA 1.0 paper once it is public (BibTeX will be added here).

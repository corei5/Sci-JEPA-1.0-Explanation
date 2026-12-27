"""
Export the representation space of Sci-JEPA 1.0 for interpretability research.

For N test papers (2025-26, arXiv id only) this writes, under --out:

  papers.parquet            one row per paper: id, year, field, subfield id, context papers, ...
  kus.parquet               one row per knowledge unit (KU): type, full text, snippet, flags, role edges
  sentences.parquet         one row per sentence node of the exported KUs
  text_gte.npy              (n_ku, 768)  frozen gte-modernbert input features (the model's input)
  layers_in_context.npy     (n_ku, 10, 512) context encoder, paper + 7 context papers (as at test time)
  layers_alone.npy          (n_ku, 10, 512) context encoder, the paper alone
                            layer axis: 0 = input projection (+ type embedding), 1..8 = output of block 1..8
                            (residual stream, before the final norm), 9 = final LayerNorm (= what embed() returns)
  hub_layers_in_context.npy (n_paper, 10, 512) the paper's hub token, same layers
  target_alone.npy          (n_ku, 512)  EMA target encoder, paper alone: the keys the evaluation ranks
  sentence_final_in_context.npy (n_sent, 512) final layer of the sentence nodes
  attention_in_context.npy  (n_ku, 8 layers, 8 heads, 2, n_rel+1) attention mass of each KU token, summed by
                            [own paper | context papers] x [relation of the attended token]; last bucket = itself
  predictions.parquet/.npy  one masked query per KU (leave-one-out) + the three reasoning tasks
  edits.parquet/.npy        KUs with counterfactual edits: true key, edited keys, prediction scores
  train_sample.parquet + train_sample_{gte,final}.npy  paper vectors of a random training sample (neighbour search)
  knn.parquet               10 nearest papers of every exported paper, in input (gte) space and in model space
  manifest.json             what was run, with which checkpoint, sizes, sha256 of every file

Views are built with the evaluation's own code (Sampler.neighbourhood, build_view, build_instance), so every
vector is the one the model computes during testing.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def rel_names():
    from sci_jepa_v3.data import ku_schema as S
    from sci_jepa_v3.data.graph_index import N_RELS
    names = {S.REL_NONE: "none", S.REL_SAME_PAPER: "same_paper", S.REL_MEMBER: "member_of_hub"}
    names.update({v: k for k, v in S.REL_ID.items()})
    for n in ("CITES", "SAME_FIELD", "SAME_SUBFIELD", "DO", "SENT_OF", "SAME_KU", "NEXT", "SHARE", "LIT"):
        if hasattr(S, f"REL_{n}"):
            names[getattr(S, f"REL_{n}")] = n.lower()
    return [names.get(i, f"rel_{i}") for i in range(N_RELS)]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="folder with config.json + best.safetensors")
    ap.add_argument("--weights", default="best")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_papers", type=int, default=1000)
    ap.add_argument("--n_train_sample", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--arxiv_only", type=int, default=1, help="keep only papers with a 25xx/26xx arXiv id")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    from sci_jepa_v3.evaluation.saved_models import load_saved_model
    from sci_jepa_v3.evaluation.tasks import variant_keys
    from sci_jepa_v3.data.graph_index import COMP_TYPES, HUB, N_RELS
    from sci_jepa_v3.data.instances import Sampler, build_view, build_instance, collate, collate_views, SENT_TYPE
    from sci_jepa_v3.data.ku_schema import TEMPLATES, MP_KINDS
    from sci_jepa_v3.models.model import to_device

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("device", dev)
    model, gi, cfg = load_saved_model(args.model, dev, weights=args.weights)
    model.eval()
    for blk in list(model.context.blocks) + list(model.target.blocks) + list(model.predictor.blocks):
        if hasattr(blk, "att"):
            blk.att.fused = False                       # same maths; lets us read the attention weights
    log("model + index loaded", f"{time.time() - t0:.0f}s", "papers", gi.n_papers, "KUs", gi.n_comps)
    RN = rel_names()
    L = len(model.context.blocks)
    cap = cfg.max_comp_per_paper
    rng = np.random.default_rng(args.seed)

    # ------------------------------------------------------------------ 1. choose the papers
    test = np.asarray(gi.papers("test"))
    pid = lambda p: str(gi.paper_ids[int(p)])
    arx = re.compile(r"^(25|26)\d{2}\.\d{4,5}(v\d+)?$")
    ok = []
    for p in test:
        n = len(gi.paper_comps[int(p)])
        if n < 1 or n > cap:                            # <= cap: every KU is in the view, no random subset
            continue
        if args.arxiv_only and not arx.match(pid(p)):
            continue
        ok.append(int(p))
    ok = np.asarray(ok)
    log("eligible test papers", len(ok), "of", len(test))
    if len(ok) == 0:
        sys.exit("no eligible papers")
    fields = gi.paper_field[ok]
    uf, cnt = np.unique(fields, return_counts=True)
    quota = np.maximum(1, np.round(cnt / cnt.sum() * args.n_papers)).astype(int)
    while quota.sum() > min(args.n_papers, len(ok)):
        quota[np.argmax(quota)] -= 1
    chosen = []
    for f, q in zip(uf, quota):
        pool = ok[fields == f]
        chosen += list(rng.choice(pool, size=min(q, len(pool)), replace=False))
    left = np.setdiff1d(ok, chosen)
    if len(chosen) < args.n_papers and len(left):
        chosen += list(rng.choice(left, size=min(args.n_papers - len(chosen), len(left)), replace=False))
    papers = np.asarray(sorted(int(p) for p in chosen))
    log("chosen papers", len(papers))

    # context papers exactly as the test sampler draws them
    samp = Sampler(gi, cfg, "test", args.seed)
    nbhd = {int(p): [int(q) for q in samp.neighbourhood(int(p))] for p in papers}

    # ------------------------------------------------------------------ 2. KU / paper tables
    comp_text = gi.texts()[0]
    ku_rows, comps_of = [], {}
    for r, p in enumerate(papers):
        cs = np.asarray(gi.paper_comps[int(p)])
        comps_of[int(p)] = cs
        for c in cs:
            c = int(c)
            ku_rows.append({"ku_row": len(ku_rows), "paper_row": r, "paper_index": int(p), "paper_id": pid(p),
                            "comp_id": c, "ku_type": COMP_TYPES[int(gi.comp_type[c])],
                            "text": str(comp_text[c]), "snippet": str(gi.comp_snippet[c]),
                            "quantitative": bool(gi.comp_quantitative[c]), "challenged": bool(gi.comp_challenged[c]),
                            "cites_figure": bool(gi.comp_cites_figure[c]),
                            "field": str(gi.field_names[gi.paper_field[int(p)]])})
    kus = pd.DataFrame(ku_rows)
    row_of = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(kus.paper_index, kus.comp_id))}
    comp_row = {int(c): i for i, c in enumerate(kus.comp_id)}
    kus["role_edges"] = [json.dumps([[comp_row[int(d)], RN[int(rr)]] for d, rr in gi.comp_edges.get(int(c), ())
                                     if int(d) in comp_row]) for c in kus.comp_id]
    kus["n_role_edges"] = [len(json.loads(e)) for e in kus.role_edges]
    nK = len(kus)
    log("KUs", nK)

    def paper_meta(p):
        return {"paper_index": int(p), "paper_id": pid(p), "year": int(gi.paper_year[p]),
                "field": str(gi.field_names[gi.paper_field[p]]), "subfield_id": int(gi.paper_subfield[p]),
                "domain": str(gi.domain_names[gi.paper_domain[p]]) if hasattr(gi, "domain_names") else "",
                "split": gi.split_of.get(int(p), "") if isinstance(getattr(gi, "split_of", None), dict) else ""}

    prow = []
    for r, p in enumerate(papers):
        m = paper_meta(int(p)); m["paper_row"] = r; m["n_kus"] = int(len(comps_of[int(p)]))
        m["context_papers"] = json.dumps([pid(q) for q in nbhd[int(p)][1:]])
        m["context_paper_index"] = json.dumps(nbhd[int(p)][1:])
        m["context_same_subfield"] = int(sum(gi.paper_subfield[q] == gi.paper_subfield[p] for q in nbhd[int(p)][1:]))
        m["context_cited"] = int(sum((int(p), q) in gi.cites_pairs or (q, int(p)) in gi.cites_pairs
                                     for q in nbhd[int(p)][1:]))
        prow.append(m)
    pap = pd.DataFrame(prow)

    # ------------------------------------------------------------------ 3. encoder states
    D = cfg.d_model
    lay_ctx = np.zeros((nK, L + 2, D), np.float16)
    lay_alone = np.zeros((nK, L + 2, D), np.float16)
    hub_ctx = np.zeros((len(papers), L + 2, D), np.float16)
    tgt = np.zeros((nK, D), np.float32)
    att = np.zeros((nK, L, cfg.n_heads, 2, N_RELS + 1), np.float16)
    gte = gi.comp_x[kus.comp_id.values].astype(np.float32)
    sent_rows, sent_vecs = [], []

    def run(enc, views, layers=True, capture=False):
        v = to_device(collate_views(views, [np.zeros(len(x["type"]), bool) for x in views]), dev)
        for blk in enc.blocks:
            blk.att.capture = capture
        h0 = enc.inp(v["x"]) + enc.type_emb(v["type"])
        if enc.ch_proj is not None and "ch" in v:
            h0 = h0 + enc.ch_proj(v["ch"].to(h0.dtype))
        out, ls = enc(v, return_layers=True)
        atts = [blk.att.last_att for blk in enc.blocks] if capture else None
        for blk in enc.blocks:
            blk.att.capture, blk.att.last_att = False, None
        stack = torch.stack([h0] + ls + [out], 2) if layers else out      # (B, T, L+2, D)
        return v, stack, atts

    sl = {"sent": SENT_TYPE}
    with torch.no_grad():
        for s in range(0, len(papers), args.batch):
            P = papers[s:s + args.batch]
            vc, va = [], []
            for p in P:
                nb = nbhd[int(p)]
                comps = [comps_of[int(p)]] + [np.asarray(gi.paper_comps[q])[:cap] if len(gi.paper_comps[q]) <= cap
                                               else rng.choice(gi.paper_comps[q], cap, replace=False) for q in nb[1:]]
                vc.append(build_view(gi, nb, comps, cfg))
                va.append(build_view(gi, [int(p)], comps[:1], cfg))
            v, H, A = run(model.context, vc, capture=True)
            rel, slot, comp, typ = v["rel"], v["slot"], v["comp"], v["type"]
            T = rel.shape[-1]
            own = slot == 0
            bucket = rel + N_RELS * (slot[:, None, :] > 0).long()           # (B, T, T): relation x own/context
            eye = torch.eye(T, dtype=torch.bool, device=dev)[None]
            bucket = torch.where(eye, torch.full_like(bucket, 2 * N_RELS), bucket)   # itself
            for b, p in enumerate(P):
                r_p = int(np.searchsorted(papers, p))
                ks = torch.nonzero(own[b] & (comp[b] >= 0) & (typ[b] != HUB)).flatten()
                rows = [row_of[(int(p), int(comp[b, k]))] for k in ks.tolist()]
                lay_ctx[rows] = H[b, ks].half().cpu().numpy()
                hk = int(torch.nonzero(own[b] & (typ[b] == HUB))[0, 0])
                hub_ctx[r_p] = H[b, hk].half().cpu().numpy()
                sk = torch.nonzero(own[b] & (typ[b] == SENT_TYPE)).flatten()
                if "sent" in vc[b]:
                    for k in sk.tolist():
                        sid = int(vc[b]["sent"][k]); kc = int(vc[b]["sent_of"][k])
                        sent_rows.append({"sent_row": len(sent_rows), "ku_row": row_of[(int(p), kc)], "sent_id": sid,
                                          "order": int(vc[b]["sord"][k]),
                                          "text": str(gi.sent_text[sid]) if hasattr(gi, "sent_text") else ""})
                    if len(sk):
                        sent_vecs.append(H[b, sk, -1].half().cpu().numpy())
                for li, a in enumerate(A):                                     # (B, H, T, T)
                    ab = a[b, :, ks]                                           # (H, k, T)
                    bk = bucket[b, ks].unsqueeze(0).expand_as(ab)
                    agg = torch.zeros(ab.shape[0], ab.shape[1], 2 * N_RELS + 1, device=dev).scatter_add_(-1, bk, ab.float())
                    self_m = agg[..., -1:]
                    agg = torch.cat([agg[..., :N_RELS], agg[..., N_RELS:2 * N_RELS]], -1).view(ab.shape[0], ab.shape[1], 2, N_RELS)
                    agg = torch.cat([agg, torch.cat([self_m, torch.zeros_like(self_m)], -1).unsqueeze(-1)], -1)
                    att[rows, li] = agg.permute(1, 0, 2, 3).half().cpu().numpy()
            v, H, _ = run(model.context, va)
            vt, Z, _ = run(model.target, va, layers=False)
            for b, p in enumerate(P):
                ks = torch.nonzero((v["comp"][b] >= 0) & (v["type"][b] != HUB)).flatten()
                rows = [row_of[(int(p), int(v["comp"][b, k]))] for k in ks.tolist()]
                lay_alone[rows] = H[b, ks].half().cpu().numpy()
                tgt[rows] = Z[b, ks].float().cpu().numpy()
            if s % (args.batch * 8) == 0:
                log(f"encoded {s + len(P)}/{len(papers)} papers")
    sents = pd.DataFrame(sent_rows)
    sent_vecs = np.concatenate(sent_vecs) if sent_vecs else np.zeros((0, D), np.float16)

    # ------------------------------------------------------------------ 4. masked predictions
    keyn = F.normalize(torch.as_tensor(tgt), dim=-1)
    ktype = kus.ku_type.values
    preds, pvec = [], []
    jobs = [(r, "leave-one-out", None) for r in range(nK)]
    for p in papers:
        ty = {COMP_TYPES[int(gi.comp_type[c])]: int(c) for c in comps_of[int(p)][::-1]}   # first KU of each type
        for task in ("forward", "inverse", "abduction"):
            given, targets = TEMPLATES[task]
            c = next((ty[t] for t in targets if t in ty), None)
            if c is not None:
                jobs.append((row_of[(int(p), c)], task, set(given)))
    log("prediction queries", len(jobs))
    irng = np.random.default_rng(args.seed + 1)
    with torch.no_grad():
        for s in range(0, len(jobs), args.batch * 2):
            J = jobs[s:s + args.batch * 2]
            insts = [build_instance(gi, int(kus.comp_id[r]), nbhd[int(kus.paper_index[r])], cfg, irng,
                                    given=g, train=False) for r, _, g in J]
            pred, _ = model.predict(to_device(collate(insts), dev))
            pred = pred.float().cpu()
            q = F.normalize(pred, dim=-1)
            for b, (r, task, _) in enumerate(J):
                same = np.nonzero(ktype == ktype[r])[0]
                sc = (keyn[same] @ q[b]).numpy()
                true = float((keyn[r] @ q[b]).item())
                rank = 1 + int((sc > true).sum())
                own_paper = kus.paper_row.values[same] == kus.paper_row[r]
                best_wrong = same[np.argmax(np.where(same == r, -9, sc))]
                preds.append({"pred_row": len(preds), "ku_row": r, "task": task, "ku_type": ktype[r],
                              "cos_true": true, "rank_in_bank": rank, "bank_size": len(same),
                              "best_wrong_ku_row": int(best_wrong), "cos_best_wrong": float(sc[same == best_wrong][0]),
                              "n_visible_tokens": int(len(insts[b]["ctx"]["type"])),
                              "same_paper_in_bank": int(own_paper.sum())})
            pvec.append(pred.half().numpy())
            if (s // (args.batch * 2)) % 50 == 0:
                log(f"predicted {s + len(J)}/{len(jobs)}")
    preds = pd.DataFrame(preds)
    pvec = np.concatenate(pvec)

    # ------------------------------------------------------------------ 5. counterfactual edits
    mp_text = gi.texts()[1]
    loo = preds[preds.task == "leave-one-out"].set_index("ku_row")
    erows, evec = [], []
    with torch.no_grad():
        for r in range(nK):
            c = int(kus.comp_id[r])
            var = list(gi.mp_of.get(c, []))
            if not var:
                continue
            K = variant_keys(model, gi, cfg, dev, c, var).float().cpu()
            q = F.normalize(torch.as_tensor(pvec[int(loo.loc[r, "pred_row"])]).float(), dim=-1)
            Kn = F.normalize(K, dim=-1)
            for j, vr in enumerate(var):
                erows.append({"edit_row": len(erows), "ku_row": r, "mp_row": int(vr),
                              "kind": MP_KINDS[int(gi.mp_kind[vr])], "edited_text": str(mp_text[int(vr)]),
                              "edited_snippet": str(gi.mp_snippet[int(vr)]),
                              "cos_pred_true": float(Kn[0] @ q), "cos_pred_edit": float(Kn[1 + j] @ q),
                              "cos_true_edit": float(Kn[0] @ Kn[1 + j]),
                              "true_wins": bool(float(Kn[0] @ q) > float(Kn[1 + j] @ q))})
                evec.append(np.stack([K[0].numpy(), K[1 + j].numpy()]).astype(np.float16))
    edits = pd.DataFrame(erows)
    evec = np.stack(evec) if evec else np.zeros((0, 2, D), np.float16)
    log("edit pairs", len(edits))

    # ------------------------------------------------------------------ 6. nearest papers
    train = np.asarray(gi.papers("train"))
    tr = np.sort(rng.choice(train, size=min(args.n_train_sample, len(train)), replace=False))
    tr_gte, tr_fin = np.zeros((len(tr), gte.shape[1]), np.float32), np.zeros((len(tr), D), np.float32)
    with torch.no_grad():
        for s in range(0, len(tr), args.batch * 4):
            T_ = tr[s:s + args.batch * 4]
            views, cl = [], []
            for p in T_:
                cs = np.asarray(gi.paper_comps[int(p)])
                if len(cs) > cap:
                    cs = rng.choice(cs, cap, replace=False)
                cl.append(cs); views.append(build_view(gi, [int(p)], [cs], cfg))
            v, Z, _ = run(model.target, views, layers=False)
            for b in range(len(T_)):
                k = (v["comp"][b] >= 0) & (v["type"][b] != HUB)
                tr_fin[s + b] = Z[b, k].float().mean(0).cpu().numpy()
                tr_gte[s + b] = gi.comp_x[cl[b]].astype(np.float32).mean(0)
            if (s // (args.batch * 4)) % 40 == 0:
                log(f"train sample {s + len(T_)}/{len(tr)}")
    trm = pd.DataFrame([paper_meta(int(p)) for p in tr])
    trm["question_snippet"] = [next((str(gi.comp_snippet[int(c)]) for c in gi.paper_comps[int(p)]
                                     if COMP_TYPES[int(gi.comp_type[c])] in ("question", "context")), "") for p in tr]

    te_gte = np.stack([gte[kus.paper_row.values == r].mean(0) for r in range(len(papers))])
    te_fin = np.stack([tgt[kus.paper_row.values == r].mean(0) for r in range(len(papers))])
    te_ctx = np.stack([lay_ctx[kus.paper_row.values == r, -1].astype(np.float32).mean(0) for r in range(len(papers))])
    names = [("test", pid(p)) for p in papers] + [("train", pid(p)) for p in tr]
    knn = []
    for space, A, B in (("gte_input", te_gte, tr_gte), ("sci_jepa_target", te_fin, tr_fin)):
        X = np.concatenate([A, B]); X = X - X.mean(0)
        X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
        S = X[:len(papers)] @ X.T
        S[np.arange(len(papers)), np.arange(len(papers))] = -9
        top = np.argsort(-S, axis=1)[:, :10]
        for r in range(len(papers)):
            for k, j in enumerate(top[r]):
                knn.append({"paper_row": r, "space": space, "k": k + 1, "neighbour_split": names[j][0],
                            "neighbour_id": names[j][1], "neighbour_row": int(j if j < len(papers) else j - len(papers)),
                            "cos": float(S[r, j])})
    knn = pd.DataFrame(knn)

    # ------------------------------------------------------------------ 7. write
    o = lambda n: os.path.join(args.out, n)
    pap.to_parquet(o("papers.parquet")); kus.to_parquet(o("kus.parquet")); sents.to_parquet(o("sentences.parquet"))
    preds.to_parquet(o("predictions.parquet")); edits.to_parquet(o("edits.parquet"))
    trm.to_parquet(o("train_sample.parquet")); knn.to_parquet(o("knn.parquet"))
    arrays = {"text_gte.npy": gte.astype(np.float16), "layers_in_context.npy": lay_ctx, "layers_alone.npy": lay_alone,
              "hub_layers_in_context.npy": hub_ctx, "target_alone.npy": tgt.astype(np.float16),
              "sentence_final_in_context.npy": sent_vecs, "attention_in_context.npy": att,
              "predictions.npy": pvec, "edits.npy": evec, "paper_gte_mean.npy": te_gte.astype(np.float16),
              "paper_target_mean.npy": te_fin.astype(np.float16), "paper_context_mean.npy": te_ctx.astype(np.float16),
              "train_sample_gte.npy": tr_gte.astype(np.float16), "train_sample_final.npy": tr_fin.astype(np.float16)}
    for n, a in arrays.items():
        np.save(o(n), a)
    man = {"model": os.path.abspath(args.model), "weights": args.weights, "seed": args.seed,
           "device": str(dev), "n_papers": len(papers), "n_kus": nK, "n_sentences": len(sents),
           "n_predictions": len(preds), "n_edit_pairs": len(edits), "n_train_sample": len(tr),
           "layer_names": ["input_projection"] + [f"block_{i}" for i in range(1, L + 1)] + ["final_norm"],
           "relation_names": RN, "attention_buckets": "axis3: 0=own paper, 1=context papers; axis4: relation id "
           "(relation_names), last index = the token itself (axis3=0)",
           "ku_types": COMP_TYPES, "edit_kinds": list(MP_KINDS),
           "config": {k: getattr(cfg, k) for k in ("d_model", "enc_layers", "pred_layers", "n_heads", "feat_dim",
                                                    "n_subgraphs", "max_comp_per_paper", "embed_model", "encoder")},
           "seconds": round(time.time() - t0, 1),
           "shapes": {n: list(a.shape) for n, a in arrays.items()}}
    man["sha256"] = {n: sha(o(n)) for n in sorted(os.listdir(args.out)) if n.endswith((".npy", ".parquet"))}
    json.dump(man, open(o("manifest.json"), "w"), indent=1)
    log("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

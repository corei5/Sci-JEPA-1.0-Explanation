"""
Standard interpretability analyses of the exported representation space (CPU only, a few minutes).

    python src/analyze.py --data data --out results --fig figures

Writes results/*.json (+ results/summary.md) and figures/*.png:
  1 geometry      effective rank (RankMe), participation ratio, anisotropy, per layer
  2 cka           linear CKA between every pair of representations
  3 probes        linear probes per layer (KU type, field, quantitative) + a control task (Hewitt & Liang 2019)
  4 knn           neighbourhood structure per layer: same paper / same type / same field among 10-NN, overlap with input
  5 context       how much the 7 context papers move each KU, per layer and type
  6 attention     where each KU attends, per layer (own paper by relation, context papers)
  7 predictions   masked-KU prediction quality in this 1000-paper bank, per task and KU type
  8 edits         counterfactual edit pairs: does the prediction prefer the true unit; edit directions
  9 neighbours    nearest papers in input space vs model space
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from style import GROUP, GROUPS, GROUP_COLOR, SERIES, INK2, MUTED, OTHER, EDIT_COLOR, plt  # noqa: E402


def unit(X):
    X = X - X.mean(0)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def eff_rank(X):
    s = np.linalg.svd(X - X.mean(0), compute_uv=False)
    p = s / s.sum()
    pr = (s ** 2).sum() ** 2 / (s ** 4).sum()
    return float(np.exp(-(p * np.log(p + 1e-12)).sum())), float(pr)


def cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    hsic = np.linalg.norm(X.T @ Y) ** 2
    return float(hsic / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y) + 1e-12))


def probe(X, y, groups, folds=3, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    acc = []
    for tr, te in GroupKFold(folds).split(X, y, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=0.5))
        clf.fit(X[tr], y[tr]); acc.append((clf.predict(X[te]) == y[te]).mean())
    return float(np.mean(acc))


def knn_idx(X, k=10):
    U = unit(X.astype(np.float32))
    out = np.zeros((len(U), k), np.int64)
    for s in range(0, len(U), 4096):
        S = U[s:s + 4096] @ U.T
        S[np.arange(len(S)), np.arange(s, s + len(S))] = -9
        out[s:s + len(S)] = np.argpartition(-S, k, axis=1)[:, :k]
    return out


def md(df):
    """DataFrame -> GitHub markdown table (no tabulate dependency)."""
    df = df.reset_index()
    fmt = lambda v: f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)
    rows = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    rows += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--out", default="results")
    ap.add_argument("--fig", default="figures"); ap.add_argument("--max_ku", type=int, default=8000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.fig, exist_ok=True)
    d = lambda n: os.path.join(a.data, n)
    man = json.load(open(d("manifest.json")))
    kus = pd.read_parquet(d("kus.parquet")); pap = pd.read_parquet(d("papers.parquet"))
    LC = np.load(d("layers_in_context.npy")).astype(np.float32)
    LA = np.load(d("layers_alone.npy")).astype(np.float32)
    TG = np.load(d("target_alone.npy")).astype(np.float32)
    GT = np.load(d("text_gte.npy")).astype(np.float32)
    names = man["layer_names"]
    short = ["in"] + [f"B{i}" for i in range(1, len(names) - 1)] + ["final"]
    rng = np.random.default_rng(0)
    sub = np.sort(rng.choice(len(kus), size=min(a.max_ku, len(kus)), replace=False))
    kus["group"] = kus.ku_type.map(GROUP).fillna("Other")
    reps = {"gte input": GT}
    reps.update({f"{s}": LC[:, i] for i, s in enumerate(short)})
    reps["final (alone)"] = LA[:, -1]; reps["target (EMA)"] = TG
    R = {"n_papers": len(pap), "n_kus": len(kus), "layers": short}

    # 1 geometry ---------------------------------------------------------------
    geo = {}
    for n, X in reps.items():
        er, pr = eff_rank(X[sub]); U = unit(X[sub])
        i, j = rng.integers(len(U), size=(2, 20000))
        raw = X[sub] / (np.linalg.norm(X[sub], axis=1, keepdims=True) + 1e-8)
        geo[n] = {"effective_rank": er, "participation_ratio": pr, "dim": int(X.shape[1]),
                  "anisotropy_mean_cos": float((raw[i] * raw[j]).sum(1).mean()),
                  "centred_mean_cos": float((U[i] * U[j]).sum(1).mean()), "mean_norm": float(np.linalg.norm(X[sub], axis=1).mean())}
    R["geometry"] = geo
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    xs = short
    ax[0].plot(xs, [geo[s]["effective_rank"] for s in xs], color=SERIES[0], marker="o", ms=4)
    ax[0].axhline(geo["gte input"]["effective_rank"], color=MUTED, ls="--", lw=1); ax[0].text(0, geo["gte input"]["effective_rank"], " gte input", color=INK2, va="bottom", fontsize=8)
    ax[0].set_title("Effective rank (RankMe) per layer"); ax[0].set_ylabel("effective rank")
    ax[1].plot(xs, [geo[s]["anisotropy_mean_cos"] for s in xs], color=SERIES[1], marker="o", ms=4)
    ax[1].set_title("Anisotropy: mean cosine of random KU pairs"); ax[1].set_ylabel("mean cos")
    fig.tight_layout(); fig.savefig(os.path.join(a.fig, "1_geometry.png"), dpi=130); plt.close(fig)

    # 2 CKA ----------------------------------------------------------------------
    keys = list(reps)
    M = np.array([[cka(reps[x][sub], reps[y][sub]) for y in keys] for x in keys])
    R["cka"] = {"order": keys, "matrix": M.round(4).tolist()}
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
    ax.set_xticks(range(len(keys)), keys, rotation=60, ha="right", fontsize=8); ax.set_yticks(range(len(keys)), keys, fontsize=8)
    for i in range(len(keys)):
        for j in range(len(keys)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white" if M[i, j] > .6 else INK2)
    fig.colorbar(im, fraction=.046); ax.set_title("Linear CKA between representations")
    fig.tight_layout(); fig.savefig(os.path.join(a.fig, "2_cka.png"), dpi=130); plt.close(fig)

    # 3 probes -------------------------------------------------------------------
    g = kus.paper_row.values[sub]
    tasks = {"KU type": kus.ku_type.values[sub], "field": kus.field.values[sub],
             "quantitative": kus.quantitative.values[sub].astype(int)}
    prng = np.random.default_rng(1)                       # control: a random label per (paper, type) -> memorisation only
    ctrl = pd.Series(list(zip(g, kus.ku_type.values[sub]))).map(
        {k: prng.integers(10) for k in set(zip(g, kus.ku_type.values[sub]))}).values
    tasks["control (random)"] = ctrl
    pr = {t: {n: probe(reps[n][sub], y, g) for n in keys} for t, y in tasks.items()}
    maj = {t: float(pd.Series(y).value_counts(normalize=True).iloc[0]) for t, y in tasks.items()}
    R["probes"] = {"accuracy": pr, "majority_baseline": maj, "cv": "3-fold GroupKFold by paper, logistic regression"}
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, t in enumerate(tasks):
        c = OTHER if t.startswith("control") else SERIES[i]
        ax.plot(keys, [pr[t][n] for n in keys], marker="o", ms=4, color=c, label=t)
    ax.set_ylabel("held-out accuracy"); ax.set_title("Linear probes per representation (papers held out)")
    ax.tick_params(axis="x", rotation=45); ax.legend(ncol=4, fontsize=8, loc="lower center", bbox_to_anchor=(.5, 1.08))
    fig.tight_layout(); fig.savefig(os.path.join(a.fig, "3_probes.png"), dpi=130); plt.close(fig)

    # 4 kNN structure ------------------------------------------------------------
    P, T, Fd = kus.paper_row.values[sub], kus.ku_type.values[sub], kus.field.values[sub]
    nn = {n: knn_idx(reps[n][sub]) for n in keys}
    kn = {}
    for n in keys:
        I = nn[n]
        kn[n] = {"same_paper": float((P[I] == P[:, None]).mean()), "same_type": float((T[I] == T[:, None]).mean()),
                 "same_field_other_paper": float(((Fd[I] == Fd[:, None]) & (P[I] != P[:, None])).mean()),
                 "overlap_with_gte": float(np.mean([len(set(x) & set(y)) / 10 for x, y in zip(I, nn["gte input"])])),
                 "overlap_with_final": float(np.mean([len(set(x) & set(y)) / 10 for x, y in zip(I, nn["final"])]))}
    R["knn"] = kn
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, m in enumerate(["same_paper", "same_type", "same_field_other_paper", "overlap_with_gte"]):
        ax.plot(keys, [kn[n][m] for n in keys], marker="o", ms=4, color=SERIES[i], label=m.replace("_", " "))
    ax.set_ylabel("share of 10 nearest KUs"); ax.set_title("What a KU's nearest neighbours share with it")
    ax.tick_params(axis="x", rotation=45); ax.legend(ncol=4, fontsize=8, loc="lower center", bbox_to_anchor=(.5, 1.08))
    fig.tight_layout(); fig.savefig(os.path.join(a.fig, "4_knn.png"), dpi=130); plt.close(fig)

    # 5 context effect -----------------------------------------------------------
    cosl = (LC * LA).sum(-1) / (np.linalg.norm(LC, axis=-1) * np.linalg.norm(LA, axis=-1) + 1e-8)   # (n, L+2)
    R["context_effect"] = {"cos_alone_vs_context_per_layer": dict(zip(short, cosl.mean(0).round(4).tolist())),
                           "final_by_type": kus.assign(c=cosl[:, -1]).groupby("ku_type").c.mean().round(4).to_dict()}
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for gname in GROUPS:
        m = kus.group.values == gname
        if m.any():
            ax.plot(short, 1 - cosl[m].mean(0), marker="o", ms=3, color=GROUP_COLOR[gname], label=gname)
    ax.set_ylabel("1 − cos(alone, in context)"); ax.set_title("How much the 7 context papers change each KU")
    ax.legend(ncol=7, fontsize=8, loc="lower center", bbox_to_anchor=(.5, 1.08))
    fig.tight_layout(); fig.savefig(os.path.join(a.fig, "5_context_effect.png"), dpi=130); plt.close(fig)

    # 6 attention ----------------------------------------------------------------
    AT = np.load(d("attention_in_context.npy"), mmap_mode="r").astype(np.float32).mean(2)   # (n, L, 2, R+1) head mean
    RN = man["relation_names"] + ["self"]
    own, ctx = AT[:, :, 0].mean(0), AT[:, :, 1].mean(0)                                       # (L, R+1)
    buckets = {"itself": own[:, -1], "own hub": own[:, RN.index("member_of_hub")],
               "own sentences": own[:, RN.index("sent_of")] if "sent_of" in RN else 0 * own[:, 0],
               "own KUs, role edge": own[:, 3:3 + 15].sum(1),
               "own KUs, no edge": own[:, RN.index("same_paper")],
               "context: same-type KU": ctx[:, RN.index("lit")] if "lit" in RN else 0 * own[:, 0],
               "context: other": ctx.sum(1) - (ctx[:, RN.index("lit")] if "lit" in RN else 0)}
    R["attention"] = {k: v.round(4).tolist() for k, v in buckets.items()}
    R["attention"]["context_share_per_layer"] = ctx.sum(1).round(4).tolist()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bottom = np.zeros(own.shape[0]); x = np.arange(own.shape[0])
    cols = SERIES[:6] + [OTHER]
    for (k, v), c in zip(buckets.items(), cols):
        ax.bar(x, v, bottom=bottom, color=c, label=k, width=.7, edgecolor="white", linewidth=1); bottom += v
    ax.set_xticks(x, [f"B{i + 1}" for i in x]); ax.set_ylabel("attention mass (mean over KUs, heads)")
    ax.set_title("Where a KU token attends, per block"); ax.legend(ncol=4, fontsize=7, loc="lower center", bbox_to_anchor=(.5, 1.08))
    fig.tight_layout(); fig.savefig(os.path.join(a.fig, "6_attention.png"), dpi=130); plt.close(fig)

    # 7 predictions --------------------------------------------------------------
    pq = pd.read_parquet(d("predictions.parquet"))
    pq["rr"] = 1 / pq.rank_in_bank; pq["chance_rr"] = [np.mean(1 / np.arange(1, b + 1)) for b in pq.bank_size]
    pq["hit1"] = pq.rank_in_bank == 1
    agg = pq.groupby("task").agg(n=("rr", "size"), MRR=("rr", "mean"), chance=("chance_rr", "mean"),
                                 hits1=("hit1", "mean"), cos_true=("cos_true", "mean"), cos_best_wrong=("cos_best_wrong", "mean"))
    agg["x_chance"] = agg.MRR / agg.chance
    loo = pq[pq.task == "leave-one-out"].merge(kus[["ku_row", "group"]], on="ku_row")
    bytype = loo.groupby("ku_type").agg(n=("rr", "size"), MRR=("rr", "mean"), chance=("chance_rr", "mean"), bank=("bank_size", "mean"))
    bytype["x_chance"] = bytype.MRR / bytype.chance
    R["predictions"] = {"by_task": agg.round(4).reset_index().to_dict("records"),
                        "leave_one_out_by_type": bytype.round(4).reset_index().to_dict("records"),
                        "note": "rank of the true KU among all same-type KUs of the exported papers (target-encoder keys); "
                                "simpler than the paper's balanced hard pools, so numbers differ from the paper"}
    fig, ax = plt.subplots(figsize=(8, 3.4))
    bt = bytype.sort_values("x_chance")
    ax.barh(bt.index, bt.x_chance, color=[GROUP_COLOR.get(GROUP.get(t, ""), OTHER) for t in bt.index], height=.6)
    for i, v in enumerate(bt.x_chance):
        ax.text(v, i, f" {v:.1f}×", va="center", fontsize=8, color=INK2)
    ax.axvline(1, color=MUTED, ls="--", lw=1); ax.set_xlabel("MRR ÷ chance MRR (1 = chance)")
    ax.set_title("Hide one KU, predict it: how well the true KU is ranked"); ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(os.path.join(a.fig, "7_predictions.png"), dpi=130); plt.close(fig)

    # 8 edits --------------------------------------------------------------------
    ed = pd.read_parquet(d("edits.parquet"))
    if len(ed):
        EV = np.load(d("edits.npy")).astype(np.float32)
        diff = EV[:, 1] - EV[:, 0]; Du = diff / (np.linalg.norm(diff, axis=1, keepdims=True) + 1e-8)
        kinds = ed.kind.values
        coh = {}
        for k in np.unique(kinds):
            m = kinds == k; X = Du[m]
            if m.sum() > 2:
                S = X @ X.T; coh[k] = float((S.sum() - np.trace(S)) / (m.sum() * (m.sum() - 1)))
        between = float(np.mean([Du[kinds == x].mean(0) @ Du[kinds == y].mean(0)
                                 for x in coh for y in coh if x < y])) if len(coh) > 1 else float("nan")
        kprobe = probe(Du, kinds, ed.ku_row.values) if len(np.unique(kinds)) > 1 else float("nan")
        R["edits"] = {"by_kind": ed.groupby("kind").agg(n=("true_wins", "size"), true_wins=("true_wins", "mean"),
                                                        cos_true_edit=("cos_true_edit", "mean")).round(4).reset_index().to_dict("records"),
                      "direction_coherence_within_kind": coh, "mean_direction_cos_between_kinds": between,
                      "edit_kind_probe_accuracy_from_difference": kprobe}
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        for k in EDIT_COLOR:
            m = kinds == k
            if m.any():
                ax[0].scatter(ed.cos_pred_edit[m], ed.cos_pred_true[m], s=9, color=EDIT_COLOR[k], alpha=.5, label=k, linewidths=0)
        lo, hi = ed[["cos_pred_edit", "cos_pred_true"]].values.min(), ed[["cos_pred_edit", "cos_pred_true"]].values.max()
        ax[0].plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls="--"); ax[0].set_xlabel("cos(prediction, edited unit)")
        ax[0].set_ylabel("cos(prediction, true unit)"); ax[0].set_title("Above the line = prefers the true unit"); ax[0].legend(fontsize=8)
        bk = ed.groupby("kind").true_wins.mean()
        ax[1].bar(bk.index, bk.values, color=[EDIT_COLOR.get(k, OTHER) for k in bk.index], width=.6)
        ax[1].axhline(.5, color=MUTED, ls="--", lw=1); ax[1].set_ylim(0, 1); ax[1].set_title("Share of pairs won by the true unit")
        for i, v in enumerate(bk.values):
            ax[1].text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=INK2)
        fig.tight_layout(); fig.savefig(os.path.join(a.fig, "8_edits.png"), dpi=130); plt.close(fig)

    # 9 neighbours ---------------------------------------------------------------
    kq = pd.read_parquet(d("knn.parquet")); tr = pd.read_parquet(d("train_sample.parquet"))
    fld = {("test", r.paper_id): r.field for r in pap.itertuples()}
    fld.update({("train", r.paper_id): r.field for r in tr.itertuples()})
    kq["own_field"] = pap.field.values[kq.paper_row.values]
    kq["same_field"] = [fld.get((s, i)) == f for s, i, f in zip(kq.neighbour_split, kq.neighbour_id, kq.own_field)]
    sets = {sp: kq[kq.space == sp].groupby("paper_row").neighbour_id.apply(set) for sp in kq.space.unique()}
    ov = float(np.mean([len(sets["gte_input"][r] & sets["sci_jepa_target"][r]) / 10 for r in sets["gte_input"].index]))
    R["neighbours"] = {"same_field_share": kq.groupby("space").same_field.mean().round(4).to_dict(),
                       "test_neighbour_share": kq.assign(t=kq.neighbour_split == "test").groupby("space").t.mean().round(4).to_dict(),
                       "overlap_gte_vs_model_top10": ov}

    json.dump(R, open(os.path.join(a.out, "results.json"), "w"), indent=1, default=float)
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write(f"# Results ({len(pap)} papers, {len(kus)} KUs)\n\n")
        f.write("## Geometry\n\n" + md(pd.DataFrame(geo).T) + "\n\n")
        f.write("## Probes (accuracy)\n\n" + md(pd.DataFrame(pr)) + f"\n\nmajority: {maj}\n\n")
        f.write("## kNN structure\n\n" + md(pd.DataFrame(kn).T) + "\n\n")
        f.write("## Predictions\n\n" + md(agg) + "\n\n" + md(bytype) + "\n\n")
        if "edits" in R:
            f.write("## Edits\n\n" + json.dumps(R["edits"], indent=1, default=float) + "\n\n")
        f.write("## Neighbours\n\n" + json.dumps(R["neighbours"], indent=1) + "\n")
    print(open(os.path.join(a.out, "summary.md")).read())


if __name__ == "__main__":
    main()

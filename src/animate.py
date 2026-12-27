"""
One short GIF per part of the export, for readers new to the model.

    python src/animate.py --data data --results results --out animations

0_pipeline        how one paper becomes vectors (KUs -> gte -> graph with context papers -> 8 blocks -> prediction)
1_layer_journey_type / 1_layer_journey_field   KUs travelling through the layers (2-D PCA, aligned layer to layer)
3_context_shift   the same KUs encoded alone, then with their 7 context papers
4_prediction      hide a result, predict it, rank it among all results of the bank
5_edits           true unit vs its edited copy, kind by kind
6_neighbours      one paper's nearest papers in input space, then in Sci-JEPA space
7_attention       where KU tokens attend, block by block
8_probes          what a linear probe can read out, layer by layer
"""
import argparse
import textwrap
import json
import os
import sys

import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, os.path.dirname(__file__))
from style import (GROUP, GROUPS, GROUP_COLOR, SERIES, INK, INK2, MUTED, OTHER, GRID, SURFACE, EDIT_COLOR,  # noqa: E402
                   field_colors, plt)

FPS = 8


def save(anim, path):
    fig = anim._fig
    fig.subplots_adjust(top=min(fig.subplotpars.top, 0.88))   # room for titles that are set per frame
    anim.save(path, writer=PillowWriter(fps=FPS), dpi=80)
    plt.close("all")
    print("wrote", path, f"{os.path.getsize(path) / 1e6:.1f} MB")


def pca2(X, ref=None):
    X = X - X.mean(0)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    Y = X @ Vt[:2].T
    Y = Y / (Y.std(0, keepdims=True) + 1e-8)
    if ref is not None:                                   # orthogonal Procrustes: rotate/flip onto the reference
        u, _, vt = np.linalg.svd(Y.T @ ref)
        Y = Y @ (u @ vt)
    return Y


def tsne_chain(Xs, seed=0):
    """t-SNE of every stage; each stage starts from the previous stage's map, so points move smoothly and
    only as much as their neighbourhoods really change."""
    from sklearn.manifold import TSNE
    out, prev = [], "pca"
    for X in Xs:
        X = X - X.mean(0); X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
        init = prev if isinstance(prev, str) else prev / (prev[:, 0].std() + 1e-8) * 1e-4
        Y = TSNE(2, perplexity=30, init=init, random_state=seed, max_iter=750, learning_rate="auto").fit_transform(X)
        Y = Y / (Y.std(0, keepdims=True) + 1e-8)
        if out:                                            # keep orientation (rotation/flip) of the previous map
            u, _, vt = np.linalg.svd(Y.T @ out[-1]); Y = Y @ (u @ vt)
        out.append(Y); prev = Y
    return out


def ease(t):
    return t * t * (3 - 2 * t)


def journey(stages, labels, colors, title, path, legend):
    """stages: list of (n, 2) arrays; morph from one to the next."""
    frames = []
    for i in range(len(stages)):
        frames += [(i, i, 0.0)] * 5
        if i + 1 < len(stages):
            frames += [(i, i + 1, ease(k / 7)) for k in range(1, 7)]
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    lim = np.percentile(np.abs(np.concatenate(stages)), 99) * 1.1
    sc = ax.scatter(stages[0][:, 0], stages[0][:, 1], s=6, c=colors, linewidths=0, alpha=.75)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for name, c in legend:
        ax.scatter([], [], s=30, color=c, label=name)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    tt = ax.set_title(title)
    sub = ax.text(.02, .02, "", transform=ax.transAxes, fontsize=12, fontweight="bold", color=INK2)
    fig.tight_layout()

    def upd(f):
        a, b, t = frames[f]
        sc.set_offsets((1 - t) * stages[a] + t * stages[b])
        sub.set_text(labels[b] if t > .5 else labels[a])
        return sc, sub
    save(FuncAnimation(fig, upd, frames=len(frames), blit=False), path)


def pipeline(out):
    fig, ax = plt.subplots(figsize=(9, 3.6)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4)
    steps = [(0.2, "Paper\n(structured\nsummary)"), (1.6, "Knowledge\nunits (KUs)\n~21/paper"),
             (3.0, "gte-modernbert\n768-d per KU\n(frozen)"), (4.4, "Graph view\npaper + 7\ncontext papers"),
             (5.8, "8 R-GAT\nblocks\n512-d"), (7.2, "Final norm\n= KU\nembedding"), (8.6, "Predictor\n(hide a KU →\npredict it)")]
    boxes, arrows = [], []
    for i, (x, t) in enumerate(steps):
        b = FancyBboxPatch((x, 1.3), 1.15, 1.4, boxstyle="round,pad=0.04,rounding_size=0.12", fc=SURFACE, ec=GRID, lw=1.5)
        ax.add_patch(b); boxes.append((b, ax.text(x + .575, 2.0, t, ha="center", va="center", fontsize=7.5, color=MUTED)))
        if i:
            arrows.append(ax.annotate("", (x - .02, 2.0), (x - .23, 2.0), arrowprops=dict(arrowstyle="->", color=GRID, lw=1.5)))
    cap = ax.text(5, .55, "", ha="center", fontsize=9, color=INK2)
    notes = ["A test paper from 2025-26, never seen in training", "It is split into typed units: context, question, method, result, claim, ...",
             "Each unit's text becomes one vector: this is the input space (text_gte.npy)",
             "The 7 most related test papers are added, with typed edges (as in the evaluation)",
             "Each block mixes information along the graph: blocks 4-8 = the 'last 5 layers'",
             "layers_in_context.npy[:, 9]: the representation embed() returns",
             "predictions.npy: what the model expects a hidden unit to say"]
    title = ax.set_title("How Sci-JEPA 1.0 turns a paper into vectors")

    def upd(f):
        k = min(f // 6, len(steps) - 1)
        for i, (b, t) in enumerate(boxes):
            on = i <= k
            b.set_edgecolor(SERIES[0] if i == k else (INK2 if on else GRID)); b.set_linewidth(2.5 if i == k else 1.5)
            t.set_color(INK if on else MUTED)
        for i, a in enumerate(arrows):
            a.arrow_patch.set_color(INK2 if i < k else GRID)
        cap.set_text(notes[k])
        return []
    save(FuncAnimation(fig, upd, frames=6 * len(steps) + 10), os.path.join(out, "0_pipeline.gif"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="animations"); ap.add_argument("--n", type=int, default=2500)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    d = lambda n: os.path.join(a.data, n)
    man = json.load(open(d("manifest.json"))); R = json.load(open(os.path.join(a.results, "results.json")))
    kus = pd.read_parquet(d("kus.parquet")); pap = pd.read_parquet(d("papers.parquet"))
    kus["group"] = kus.ku_type.map(GROUP).fillna("Other")
    LC = np.load(d("layers_in_context.npy"), mmap_mode="r"); LA = np.load(d("layers_alone.npy"), mmap_mode="r")
    GT = np.load(d("text_gte.npy")).astype(np.float32); TG = np.load(d("target_alone.npy")).astype(np.float32)
    rng = np.random.default_rng(0)
    sub = np.sort(rng.choice(len(kus), size=min(a.n, len(kus)), replace=False))
    short = R["layers"]

    pipeline(a.out)

    # 1 layer journey ---------------------------------------------------------
    stages = tsne_chain([GT[sub]] + [LC[sub, i].astype(np.float32) for i in range(LC.shape[1])])
    final = stages[-1]
    labels = ["gte input (768-d)"] + [("input projection" if s == "in" else "final norm" if s == "final" else f"block {s[1:]}")
                                      for s in short]
    gcol = [GROUP_COLOR.get(g, OTHER) for g in kus.group.values[sub]]
    journey(stages, labels, gcol, "KUs through the layers (t-SNE), coloured by KU type", os.path.join(a.out, "1_layer_journey_type.gif"),
            [(g, GROUP_COLOR[g]) for g in GROUPS])
    fc, top = field_colors(kus.field.values)
    fcol = [fc.get(f, OTHER) for f in kus.field.values[sub]]
    journey(stages, labels, fcol, "KUs through the layers (t-SNE), coloured by field", os.path.join(a.out, "1_layer_journey_field.gif"),
            [(f[:28], fc[f]) for f in top] + [("Other", OTHER)])

    # 3 context shift ---------------------------------------------------------
    alone = tsne_chain([LC[sub, -1].astype(np.float32), LA[sub, -1].astype(np.float32)])[1]
    journey([alone, final, alone], ["paper alone", "with 7 context papers", "paper alone"], gcol,
            "Final layer: the paper alone vs. with its context papers", os.path.join(a.out, "3_context_shift.gif"),
            [(g, GROUP_COLOR[g]) for g in GROUPS])

    # 4 prediction ------------------------------------------------------------
    pq = pd.read_parquet(d("predictions.parquet")); PV = np.load(d("predictions.npy")).astype(np.float32)
    fw = pq[pq.task == "forward"].sort_values("rank_in_bank")
    if len(fw):
        ex = fw.iloc[[0, len(fw) // 4, len(fw) // 2]] if len(fw) >= 3 else fw
        ttype = kus.ku_type[int(ex.iloc[0].ku_row)]
        bank = np.nonzero(kus.ku_type.values == ttype)[0]
        Kn = TG[bank] / np.linalg.norm(TG[bank], axis=1, keepdims=True)
        jit = np.random.default_rng(3).uniform(-1, 1, len(bank))
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
        dots = ax[0].scatter(np.zeros(len(bank)), jit, s=7, color=OTHER, linewidths=0, alpha=.7,
                             label=f"all {len(bank)} {ttype} units of the bank")
        star = ax[0].scatter([], [], s=220, marker="*", color=SERIES[2], edgecolor="white", lw=1, label="the true hidden result", zorder=5)
        line = ax[0].axvline(0, color=SERIES[2], lw=1, alpha=0)
        ax[0].set_ylim(-1.6, 1.4); ax[0].set_yticks([]); ax[0].grid(axis="y", visible=False)
        ax[0].set_xlabel("cosine similarity to the model's prediction  →  higher = ranked higher")
        ax[0].legend(loc="lower left", fontsize=8, ncol=2); tt = ax[0].set_title("")
        ax[1].axis("off"); txt = ax[1].text(0, 1, "", va="top", fontsize=8, color=INK2, family="DejaVu Sans")
        per = 30
        frames = per * len(ex) + 8
        sims = [Kn @ (PV[int(e.pred_row)] / np.linalg.norm(PV[int(e.pred_row)])) for _, e in ex.iterrows()]
        lo = min(x.min() for x in sims) - .02; hi = max(x.max() for x in sims) + .02
        ax[0].set_xlim(lo, hi)

        def upd(f):
            i = min(f // per, len(ex) - 1); e = ex.iloc[i]; t = min(1, (f - i * per) / per)
            r = int(e.ku_row); sv = sims[i]; ti = int(np.nonzero(bank == r)[0][0])
            m = ease(min(1, max(0, (t - .15) / .45)))
            dots.set_offsets(np.c_[lo + m * (sv - lo), jit])
            star.set_offsets([[lo + m * (sv[ti] - lo), 1.2]] if t > .1 else np.zeros((0, 2)))
            line.set_xdata([sv[ti]] * 2); line.set_alpha(.8 if t > .6 else 0)
            pid = kus.paper_id[r]; vis = kus[(kus.paper_row == kus.paper_row[r]) & kus.ku_type.isin(["context", "question", "method", "procedure"])]
            tt.set_text(f"Forward task, arXiv:{str(pid)[:20]}: hide the result, rank all results")
            W = lambda x: textwrap.fill(x, 58, initial_indent="• ", subsequent_indent="  ")
            lines = ["VISIBLE (problem, method, procedure):"] + [W(s[:120] + "…") for s in vis.snippet.head(3)]
            if t > .6:
                lines += ["", "HIDDEN RESULT (true):", W(kus.snippet[r][:170] + "…"), "",
                          f"rank of the true result: {int(e.rank_in_bank)} of {int(e.bank_size)}",
                          f"cos(prediction, true) = {e.cos_true:.2f}"]
            txt.set_text("\n".join(lines))
            return []
        fig.tight_layout(); save(FuncAnimation(fig, upd, frames=frames), os.path.join(a.out, "4_prediction.gif"))

    # 5 edits -----------------------------------------------------------------
    ed = pd.read_parquet(d("edits.parquet"))
    if len(ed):
        kinds = [k for k in EDIT_COLOR if (ed.kind == k).any()]
        fig, ax = plt.subplots(figsize=(6.4, 5))
        lo = ed[["cos_pred_edit", "cos_pred_true"]].values.min(); hi = ed[["cos_pred_edit", "cos_pred_true"]].values.max()
        ax.plot([lo, hi], [lo, hi], color=MUTED, ls="--", lw=1); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel("cos(prediction, edited copy)"); ax.set_ylabel("cos(prediction, true unit)")
        ax.text(lo + (hi - lo) * .05, hi - (hi - lo) * .08, "prefers the TRUE unit", color=INK2, fontsize=9)
        ax.text(hi - (hi - lo) * .05, lo + (hi - lo) * .05, "prefers the EDIT", color=INK2, fontsize=9, ha="right")
        scs = {k: ax.scatter([], [], s=10, color=EDIT_COLOR[k], alpha=.55, linewidths=0, label=k) for k in kinds}
        ax.legend(loc="lower right", bbox_to_anchor=(1, .08), fontsize=8); tt = ax.set_title("")
        per = 20

        def upd(f):
            k = kinds[min(f // per, len(kinds) - 1)]; t = min(1, (f % per + 1) / (per * .7)) if f < per * len(kinds) else 1
            m = ed[ed.kind == k]; n = int(len(m) * t)
            scs[k].set_offsets(m[["cos_pred_edit", "cos_pred_true"]].values[:n] if n else np.zeros((0, 2)))
            tt.set_text(f"Edit kind: {k}   true unit wins {m.true_wins.mean():.0%} of {len(m)} pairs")
            return []
        fig.tight_layout(); save(FuncAnimation(fig, upd, frames=per * len(kinds) + 12), os.path.join(a.out, "5_edits.gif"))

    # 6 neighbours ------------------------------------------------------------
    kq = pd.read_parquet(d("knn.parquet"))
    G = np.load(d("paper_gte_mean.npy")).astype(np.float32); Fm = np.load(d("paper_target_mean.npy")).astype(np.float32)
    tg = np.load(d("train_sample_gte.npy")).astype(np.float32); tf = np.load(d("train_sample_final.npy")).astype(np.float32)
    trm = pd.read_parquet(d("train_sample.parquet"))
    sp = {s: kq[kq.space == s] for s in kq.space.unique()}
    diff = sp["gte_input"].groupby("paper_row").neighbour_id.apply(set)
    dm = sp["sci_jepa_target"].groupby("paper_row").neighbour_id.apply(set)
    q = int(min(diff.index, key=lambda r: len(diff[r] & dm[r])))     # a paper whose neighbours change most
    must = kq[(kq.paper_row == q) & (kq.neighbour_split == "train")].neighbour_row.unique()
    take = np.unique(np.concatenate([rng.choice(len(tg), size=min(3000, len(tg)), replace=False), must]))
    def coords(A, B):
        X = np.concatenate([A, B[take]]); X = X - X.mean(0); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
        return X
    Xg, Xf = coords(G, tg), coords(Fm, tf)
    Yg, Yf = tsne_chain([Xg, Xf])
    idx_of = {("test", pid): i for i, pid in enumerate(pap.paper_id)}
    idx_of.update({("train", trm.paper_id[j]): len(pap) + k for k, j in enumerate(take)})
    def nbrs(space):
        m = sp[space][sp[space].paper_row == q]
        return [idx_of[(s, i)] for s, i in zip(m.neighbour_split, m.neighbour_id) if (s, i) in idx_of]
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    base = ax.scatter(Yg[:, 0], Yg[:, 1], s=4, color=OTHER, alpha=.45, linewidths=0)
    nb = ax.scatter([], [], s=40, color=SERIES[0], edgecolor="white", lw=1, zorder=4, label="its 10 nearest papers")
    qq = ax.scatter([], [], s=180, marker="*", color=SERIES[1], edgecolor="white", lw=1, zorder=5, label=f"query: arXiv:{pap.paper_id[q]}")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False); ax.legend(loc="upper left", fontsize=8)
    tt = ax.set_title("")
    frames = [("gte_input", 0.0)] * 14 + [("move", ease(k / 12)) for k in range(1, 13)] + [("sci_jepa_target", 1.0)] * 14

    def upd(f):
        s, t = frames[f]
        Y = (1 - t) * Yg + t * Yf; base.set_offsets(Y); qq.set_offsets([Y[q]])
        if s == "move":
            nb.set_offsets(np.zeros((0, 2))); tt.set_text("…re-encoding with Sci-JEPA 1.0…")
        else:
            ii = nbrs(s); nb.set_offsets(Y[ii] if ii else np.zeros((0, 2)))
            tt.set_text("Input space (gte-modernbert): nearest papers" if s == "gte_input" else "Sci-JEPA 1.0 space: nearest papers")
        return []
    fig.tight_layout(); save(FuncAnimation(fig, upd, frames=len(frames)), os.path.join(a.out, "6_neighbours.gif"))

    # 7 attention -------------------------------------------------------------
    at = {k: np.asarray(v) for k, v in R["attention"].items() if k != "context_share_per_layer"}
    names = list(at); cols = SERIES[:6] + [OTHER]
    fig, ax = plt.subplots(figsize=(7.6, 4))
    bars = ax.barh(names, [0] * len(names), color=cols[:len(names)], height=.6)
    ax.set_xlim(0, max(v.max() for v in at.values()) * 1.15); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlabel("attention mass of a KU token (mean over KUs and heads)"); tt = ax.set_title("")
    vals = [ax.text(0, i, "", va="center", fontsize=8, color=INK2) for i in range(len(names))]
    L = len(next(iter(at.values()))); per = 10

    def upd(f):
        li = min(f // per, L - 1); nxt = min(li + 1, L - 1); t = ease((f % per) / per) if f // per < L - 1 else 0
        for i, n in enumerate(names):
            v = (1 - t) * at[n][li] + t * at[n][nxt]; bars[i].set_width(v); vals[i].set_position((v, i)); vals[i].set_text(f" {v:.2f}")
        tt.set_text(f"Where a KU looks — block {li + 1} of {L}")
        return []
    fig.tight_layout(); save(FuncAnimation(fig, upd, frames=per * L + 10), os.path.join(a.out, "7_attention.gif"))

    # 8 probes ----------------------------------------------------------------
    pr = R["probes"]["accuracy"]; keys = list(next(iter(pr.values())))
    fig, ax = plt.subplots(figsize=(8, 4)); x = np.arange(len(keys))
    lines = {t: ax.plot([], [], marker="o", ms=4, color=OTHER if t.startswith("control") else SERIES[i], label=t)[0]
             for i, t in enumerate(pr)}
    ax.set_xlim(-.5, len(keys) - .5); ax.set_ylim(0, 1.02); ax.set_xticks(x, keys, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("held-out accuracy (papers held out)"); ax.legend(ncol=4, fontsize=8, loc="lower center", bbox_to_anchor=(.5, 1.02))
    tt = ax.text(.01, .04, "", transform=ax.transAxes, color=INK2, fontsize=9)
    per = 4

    def upd(f):
        n = min(len(keys), f // per + 1)
        for t, ln in lines.items():
            ln.set_data(x[:n], [pr[t][k] for k in keys[:n]])
        tt.set_text(f"reading out from: {keys[n - 1]}")
        return []
    fig.tight_layout(); save(FuncAnimation(fig, upd, frames=per * len(keys) + 14), os.path.join(a.out, "8_probes.gif"))


if __name__ == "__main__":
    main()

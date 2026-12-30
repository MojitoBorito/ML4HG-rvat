import pandas as pd
import numpy as np
from scipy.stats import norm, beta
import argparse
import matplotlib.pyplot as plt
import os
import polars as pl

MAC_THRESHOLDS = [1, 3, 5, 10, 25, 50, 100, 200, 500]
CUBIC_TRANSITIONS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
SCORE_BETA_B = [1.5, 2, 3, 5, 10, 20]
KEYS = ["trait_idx", "gene_id"]

def score_weight_functions():
    fns = {
        "s_unweighted": lambda d: np.ones(len(d)),
        "s_lof_only": lambda d: d["is_lof"].to_numpy(dtype="float64"),
    }
    for t in CUBIC_TRANSITIONS:
        denom = abs(1 - t) ** (1 / 3) + t ** (1 / 3)
        def cubic_fn(d, t=t, denom=denom):
            s = np.clip(d["score"].to_numpy(dtype="float64"), 0.0, 1.0)
            return (np.sign(s - t) * np.abs(s - t) ** (1 / 3) + t ** (1 / 3)) / denom
        fns[f"s_cubic_t{t}"] = cubic_fn

    for b in SCORE_BETA_B:
        denom = beta.pdf(0, 1, b)  # equals b
        def beta_fn(d, b=b, denom=denom):
            s = np.clip(d["score"].to_numpy(dtype="float64"), 0.0, 1.0)
            return beta.pdf(1.0 - np.abs(s), 1, b) / denom
        fns[f"s_beta_b{b}"] = beta_fn

    return fns

def maf_weight_functions(maf_cutoff=0.001):
    fns = {
        "unweighted": lambda d: np.ones(len(d)),
        "genebass_beta25": lambda d: beta.pdf(d["MAF"], 1, 25),
    }
    for b in (2, 5):
        denom = beta.pdf(0, 1, b)
        fns[f"beta_b{b}"] = lambda d, b=b, denom=denom: beta.pdf(
            np.clip(d["MAF"] / maf_cutoff, 0, 1), 1, b
        ) / denom
    for t in MAC_THRESHOLDS:
        fns[f"mac_le_{t}"] = lambda d, t=t: (d["AC"] <= t).astype(float)
    return fns

def cct(pvals):
    p = pvals.clip(lower=1e-300)
    tan_term = np.where(p < 1e-15, 1 / (p * np.pi), np.tan((0.5 - p) * np.pi))
    T = np.nanmean(tan_term, axis=1)
    return pd.Series(0.5 - np.arctan(T) / np.pi, index=pvals.index)

def burden_stats(df, w, N_map, yty_map):
    w = np.asarray(w, dtype="float64")
    keep = w > 0
    d = df.loc[keep, KEYS + ["AC", "BETA"]]
    wk = w[keep]
    d = d.assign(xy=wk * d["AC"].to_numpy() * d["BETA"].to_numpy(),
                 xx=wk**2 * d["AC"].to_numpy())
    g = d.groupby(KEYS, observed=True)[["xy", "xx"]].sum()
    g = g[g["xx"] > 0]
    tid = g.index.get_level_values("trait_idx")
    N = N_map.reindex(tid).to_numpy()
    yty = yty_map.reindex(tid).to_numpy()
    g["beta"] = g.xy / g.xx
    g["se"] = np.sqrt((yty - g.xx * g.beta**2) / ((N - 1) * g.xx))
    g["p"] = 2 * norm.sf(np.abs(g.beta / g.se))
    return g[["beta", "se", "p", "xx"]]

def nlp(p):
    return -np.log10(np.clip(p, 1e-300, 1))

def compare_to_genebass(mine, ref, gene_col, outdir, label):
    os.makedirs(outdir, exist_ok=True)
    cmp = mine.merge(ref, left_on=KEYS, right_on=["trait_idx", gene_col])
    n_before = len(cmp)
    cols = ["p", "beta", "se", "Pvalue_Burden", "BETA_Burden", "SE_Burden"]
    cmp = cmp.replace([np.inf, -np.inf], np.nan).dropna(subset=cols)
    print(f"[{label}] matched {n_before} ({len(cmp)} without NaN) of {len(mine)} FlexRV, {len(ref)} Genebass")
    if len(cmp) < 3:
        return cmp
    cmp["lp_mine"], cmp["lp_ref"] = nlp(cmp["p"]), nlp(cmp["Pvalue_Burden"])
    diff = cmp["lp_mine"] - cmp["lp_ref"]
    print(f"   r(-log10 p) = {np.corrcoef(cmp.lp_mine, cmp.lp_ref)[0,1]:.4f}, "
          f"median |diff| = {diff.abs().median():.4f}, frac |diff|>0.5 = {(diff.abs() > 0.5).mean():.4f}")
    print(f"   r(beta) = {np.corrcoef(cmp.beta, cmp.BETA_Burden)[0,1]:.4f}, "
          f"r(se) = {np.corrcoef(cmp.se, cmp.SE_Burden)[0,1]:.4f}")

    fig, ax = plt.subplots(2, 2, figsize=(10, 9))
    lim = max(cmp.lp_mine.max(), cmp.lp_ref.max())
    ax[0, 0].scatter(cmp.lp_ref, cmp.lp_mine, s=4, alpha=0.3)
    ax[0, 0].plot([0, lim], [0, lim], "r--", lw=1)
    ax[0, 0].set(xlabel="Genebass -log10(p)", ylabel="FlexRV -log10(p)", title="Burden p-values")
    ax[0, 1].scatter((cmp.lp_mine + cmp.lp_ref) / 2, diff, s=4, alpha=0.3)
    ax[0, 1].axhline(0, color="r", ls="--", lw=1)
    ax[0, 1].set(xlabel="mean -log10(p)", ylabel="FlexRV - Genebass", title="Difference")
    for p, name in [(cmp["Pvalue_Burden"], "Genebass"), (cmp["p"], "FlexRV")]:
        o = np.sort(p.values)
        e = -np.log10(np.arange(1, len(o) + 1) / (len(o) + 1))
        ax[1, 0].scatter(e, nlp(o), s=4, label=name)
    ax[1, 0].plot([0, ax[1, 0].get_xlim()[1]], [0, ax[1, 0].get_xlim()[1]], "k--", lw=1)
    ax[1, 0].set(xlabel="Expected -log10(p)", ylabel="Observed -log10(p)", title="QQ plot")
    ax[1, 0].legend()
    bl = [cmp.BETA_Burden.min(), cmp.BETA_Burden.max()]
    ax[1, 1].scatter(cmp.BETA_Burden, cmp.beta, s=4, alpha=0.3)
    ax[1, 1].plot(bl, bl, "r--", lw=1)
    ax[1, 1].set(xlabel="Genebass BETA_Burden", ylabel="FlexRV beta", title="Effect sizes")
    fig.suptitle(label); fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"comparison_{label}.png"), dpi=150)
    plt.close(fig)
    return cmp

def compare_cct_to_genebass(cct_df, ref, gene_col, outdir, label):
    os.makedirs(outdir, exist_ok=True)
    cmp = cct_df.merge(ref, left_on=KEYS, right_on=["trait_idx", gene_col])
    n_before = len(cmp)
    cmp = cmp.replace([np.inf, -np.inf], np.nan).dropna(subset=["p_flexrv", "Pvalue_Burden"])
    print(f"[{label}_CCT] matched {n_before} ({len(cmp)} without NaN) of {len(cct_df)} FlexRV CCT, {len(ref)} Genebass")
    if len(cmp) < 3:
        return cmp

    cmp["lp_cct"] = nlp(cmp["p_flexrv"])
    cmp["lp_ref"] = nlp(cmp["Pvalue_Burden"])
    r = np.corrcoef(cmp["lp_cct"], cmp["lp_ref"])[0, 1]
    print(f"   r(-log10 p_CCT vs Genebass) = {r:.4f}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 5))

    # 1. Scatter plot: Genebass -log10(p) vs. FlexRV CCT -log10(p)
    lim = max(cmp["lp_cct"].max(), cmp["lp_ref"].max())
    ax[0].scatter(cmp["lp_ref"], cmp["lp_cct"], s=4, alpha=0.3)
    ax[0].plot([0, lim], [0, lim], "r--", lw=1)
    ax[0].set(
        xlabel="Genebass -log10(Pvalue_Burden)",
        ylabel="FlexRV CCT -log10(p_flexrv)",
        title=f"Scatter (r = {r:.3f})",
    )

    # 2. QQ plot: Expected vs. Observed -log10(p) for both
    for p, name in [(cmp["Pvalue_Burden"], "Genebass Burden"), (cmp["p_flexrv"], "FlexRV CCT")]:
        o = np.sort(p.values)
        e = -np.log10(np.arange(1, len(o) + 1) / (len(o) + 1))
        ax[1].scatter(e, nlp(o), s=4, label=name)
    xmax = ax[1].get_xlim()[1]
    ax[1].plot([0, xmax], [0, xmax], "k--", lw=1)
    ax[1].set(
        xlabel="Expected -log10(p)",
        ylabel="Observed -log10(p)",
        title="QQ plot",
    )
    ax[1].legend()

    fig.suptitle(f"{label} — Genebass Burden vs. FlexRV CCT")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"comparison_{label}_CCT.png"), dpi=150)
    plt.close(fig)
    return cmp


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FlexRV from summary statistics")
    parser.add_argument("--gene_sum_stats", required=True)
    parser.add_argument("--traits", required=True)
    parser.add_argument("--variant_sum_stats", required=True)
    parser.add_argument("--variants", required=True)
    parser.add_argument("--scores", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--gene_col", default="gene_id", choices=["gene_symbol", "gene_id"])
    parser.add_argument("--trait_batch", type=int, default=5)
    parser.add_argument("--max_traits", type=int, default=None, help="for testing only")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    
    gene_sum_stats = pd.read_parquet(args.gene_sum_stats)
    traits = pd.read_parquet(args.traits)
    variants = pd.read_parquet(args.variants)
    scores = pd.read_parquet(args.scores)

    # chromosome (variant_idx restarts per chromosome) + one row per annotation component
    parts = variants["markerID"].str.extract(r"^(?:chr)?([^:]+):(\d+)_([^/]+)/(.+)$")
    variants["chrom"] = parts[0].astype(str)
    variants["pos"] = parts[1].astype("int64")
    variants["ref"] = parts[2].astype(str)
    variants["alt"] = parts[3].astype(str)
    
    scores["chrom"] = scores["chrom"].astype(str).str.replace(r"^chr", "", regex=True)
    scores["pos"] = scores["pos"].astype("int64")
    scores["ref"] = scores["ref"].astype(str)
    scores["alt"] = scores["alt"].astype(str)
    scores = (
        scores.groupby(["chrom", "pos", "ref", "alt", "gene_id"], as_index=False)["perlof_score"]
        .max()
    )
    
    variants["comp"] = variants["annotation"].str.split("|")
    comp_df = (variants.explode("comp")[["chrom", "pos", "ref", "alt", "variant_idx", "gene", "comp"]]
                   .drop_duplicates())
    comp_df["comp"] = comp_df["comp"].str.lower()
    comp_df["variant_idx"] = comp_df["variant_idx"].astype("int64")
    comp_df["is_lof"] = comp_df["comp"].isin(["plof"]).astype("float64")
    del variants

    comp_df = comp_df.merge(
        scores, on=["chrom", "pos", "ref", "alt"], how="left"
    )
    sym_to_id = (
        comp_df.dropna(subset=["gene_id"])
        .groupby("gene")["gene_id"]
        .agg(lambda s: s.mode().iloc[0])
    )
    comp_df["gene_id"] = comp_df["gene_id"].fillna(comp_df["gene"].map(sym_to_id))
    del scores
    
    comp_df["score"] = np.where(comp_df["is_lof"] == 1.0, 1.0, comp_df["perlof_score"])
    
    # one variant table per Genebass mask: union of the mask's components, each variant once
    mask_tables = {}
    for mask in sorted(gene_sum_stats["mask"].dropna().unique()):
        comps = [c.lower() for c in mask.split("|")]
        vm = (
            comp_df[comp_df["comp"].isin(comps)]
            .groupby(["chrom", "variant_idx", "gene_id"], as_index=False)
            .agg(score=("score", "max"), is_lof=("is_lof", "max"))
        )
        vm["score"] = vm["score"].fillna(0.0)
        vm["gene_id"] = vm["gene_id"].astype("category")
        if vm.empty:
            print(f"mask '{mask}': no variants with components {comps}, skipped")
            continue
        mask_tables[mask] = vm
        print(f"mask '{mask}': {len(vm)} variants")
    print("available components:", sorted(comp_df["comp"].unique()))

    cont_idx = traits.loc[traits["trait_type"] == "continuous", "trait_idx"].tolist()
    if args.max_traits:
        cont_idx = cont_idx[:args.max_traits]
    batches = [cont_idx[i:i + args.trait_batch] for i in range(0, len(cont_idx), args.trait_batch)]

    maf_fns = maf_weight_functions()
    score_fns = score_weight_functions()
    all_wfn_names = []
    
    all_cct = []
    all_val = []  # only keep s_unweighted_* rows needed for Genebass comparison
    os.makedirs(os.path.join(args.outdir, "batches"), exist_ok=True)

    for bi, tb in enumerate(batches):
        base = (pl.scan_parquet(args.variant_sum_stats)
                  .filter(pl.col("trait_idx").is_in(tb))
                  .filter((pl.col("AC") > 0) & (pl.col("AF") > 0))
                  .select("trait_idx", "variant_idx", "chr", "AC", "AF", "BETA", "SE")
                  .collect().to_pandas())
        base["chrom"] = base["chr"].astype(str).str.replace(r"^chr", "", regex=True)
        base = base.drop(columns="chr")

        # per-trait constants from ALL variants of the trait (this batch only)
        N_map = (base["AC"] / (2 * base["AF"])).groupby(base["trait_idx"]).median()
        n_row = base["trait_idx"].map(N_map)
        yty_map = (base["AC"] * ((n_row - 1) * base["SE"]**2 + base["BETA"]**2)
                   ).groupby(base["trait_idx"]).median()
        del n_row

        flip = base["AF"] > 0.5
        base["MAF"] = np.where(flip, 1.0 - base["AF"], base["AF"])
        base["AC"]  = np.where(flip, np.round(2 * base["trait_idx"].map(N_map) - base["AC"]), base["AC"])
        base["BETA"] = np.where(flip, -base["BETA"], base["BETA"])
        base = base[base["MAF"] < 0.001]

        batch_res = []
        for mask, vm in mask_tables.items():
            df = base.merge(vm, on=["chrom", "variant_idx"], how="inner")
            if df.empty:
                continue

            w_maf_dict = {mname: mf(df) for mname, mf in maf_fns.items()}
            w_score_dict = {sname: sf(df) for sname, sf in score_fns.items()}

            for sname, ws in w_score_dict.items():
                for mname, wm in w_maf_dict.items():
                    wfn = f"{sname}_{mname}"
                    if wfn not in all_wfn_names:
                        all_wfn_names.append(wfn)
                    s = burden_stats(df, ws * wm, N_map, yty_map).reset_index()
                    s["mask"], s["wfn"] = mask, wfn
                    # Keep only the unweighted rows in memory for Genebass plots
                    if sname == "s_unweighted":
                        all_val.append(s)
                    batch_res.append(s[["mask", "trait_idx", "gene_id", "wfn", "p"]])
            del df
        del base

        if batch_res:
            b_df = pd.concat(batch_res, ignore_index=True)
            del batch_res

            # Pivot & CCT for THIS batch only (6x smaller RAM!)
            P_b = b_df.pivot_table(index=["mask", "trait_idx", "gene_id"], columns="wfn", values="p")
            del b_df
            P_b["p_flexrv"] = cct(P_b[all_wfn_names])
            all_cct.append(P_b[["p_flexrv"]].reset_index())

            # Optional: save full batch parquet if you still want all 192 p-values on disk
            P_b.to_parquet(os.path.join(args.outdir, "batches", f"flexrv_pvals_batch_{bi}.parquet"))
            del P_b

        print(f"batch {bi + 1}/{len(batches)} done", flush=True)

    P_long = pd.concat(all_cct, ignore_index=True)
    P_long.to_parquet(os.path.join(args.outdir, "flexrv_pvals_cct.parquet"))
    val_df = pd.concat(all_val, ignore_index=True)
    del all_cct, all_val

    # validation against Genebass: same mask, per weight function + CCT omnibus
    for mask in mask_tables:
        ref = gene_sum_stats[gene_sum_stats["mask"] == mask]
        safe = mask.replace("|", "_")  # [FIXED] moved above compare_cct_to_genebass

        cct_mine = P_long[P_long["mask"] == mask]
        compare_cct_to_genebass(cct_mine, ref, args.gene_col, args.outdir, safe)

        for mname in maf_fns:
            wfn = f"s_unweighted_{mname}"
            mine = val_df[(val_df["mask"] == mask) & (val_df["wfn"] == wfn)]
            compare_to_genebass(mine, ref, args.gene_col, args.outdir, f"{safe}_{wfn}")
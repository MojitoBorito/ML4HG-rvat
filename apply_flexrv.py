import pandas as pd
import numpy as np
from scipy.stats import norm, beta
import argparse
import matplotlib.pyplot as plt
import os
import polars as pl

MAC_THRESHOLDS = [1, 3, 5, 10, 25, 50, 100, 200, 500]
KEYS = ["trait_idx", "gene"]

def maf_weight_functions(maf_cutoff=0.001):
    fns = {
        "unweighted": lambda d: np.ones(len(d)),
        "genebass_beta25": lambda d: beta.pdf(d["MAF"], 1, 25),
    }
    for b in (2, 5):
        fns[f"beta_b{b}"] = lambda d, b=b: beta.pdf(np.clip(d["MAF"] / maf_cutoff, 0, 1), 1, b)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FlexRV from summary statistics")
    parser.add_argument("--gene_sum_stats", required=True)
    parser.add_argument("--traits", required=True)
    parser.add_argument("--variant_sum_stats", required=True)
    parser.add_argument("--variants", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--gene_col", default="gene_symbol", choices=["gene_symbol", "gene_id"])
    parser.add_argument("--trait_batch", type=int, default=5)
    parser.add_argument("--max_traits", type=int, default=None, help="for testing only")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    gene_sum_stats = pd.read_parquet(args.gene_sum_stats)
    traits = pd.read_parquet(args.traits)
    variants = pd.read_parquet(args.variants)

    # chromosome (variant_idx restarts per chromosome) + one row per annotation component
    variants["chrom"] = (variants["markerID"].str.split(":").str[0]
                         .astype(str).str.replace(r"^chr", "", regex=True))
    variants["comp"] = variants["annotation"].str.split("|")
    comp_df = (variants.explode("comp")[["chrom", "variant_idx", "gene", "comp"]]
                       .drop_duplicates())
    comp_df["comp"] = comp_df["comp"].str.lower()
    comp_df["variant_idx"] = comp_df["variant_idx"].astype("int64")
    del variants

    # one variant table per Genebass mask: union of the mask's components, each variant once
    mask_tables = {}
    for mask in sorted(gene_sum_stats["mask"].dropna().unique()):
        comps = [c.lower() for c in mask.split("|")]
        vm = (comp_df[comp_df["comp"].isin(comps)]
              .drop_duplicates(["chrom", "variant_idx"])[["chrom", "variant_idx", "gene"]])
        vm["gene"] = vm["gene"].astype("category")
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

    fns = maf_weight_functions()
    all_res = []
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

        for mask, vm in mask_tables.items():
            df = base.merge(vm, on=["chrom", "variant_idx"], how="inner")
            if df.empty:
                continue
            for name, f in fns.items():
                s = burden_stats(df, f(df), N_map, yty_map).reset_index()
                s["mask"], s["wfn"] = mask, name
                all_res.append(s)
            del df
        del base
        print(f"batch {bi + 1}/{len(batches)} done", flush=True)

    res = pd.concat(all_res, ignore_index=True)
    res.to_parquet(os.path.join(args.outdir, "flexrv_burden_long.parquet"))

    # FlexRV omnibus p-value per mask x trait x gene
    P = res.pivot_table(index=["mask", "trait_idx", "gene"], columns="wfn", values="p")
    P["p_flexrv"] = cct(P[list(fns)])
    P.to_parquet(os.path.join(args.outdir, "flexrv_pvals.parquet"))

    # validation against Genebass: same mask, per weight function
    for mask in mask_tables:
        ref = gene_sum_stats[gene_sum_stats["mask"] == mask]
        for name in fns:
            mine = res[(res["mask"] == mask) & (res["wfn"] == name)]
            safe = mask.replace("|", "_")
            compare_to_genebass(mine, ref, args.gene_col, args.outdir, f"{safe}_{name}")
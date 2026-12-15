import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np
from scipy.stats import norm, beta
import argparse
import matplotlib.pyplot as plt
import os
import polars as pl


MAC_THRESHOLDS = [1, 3, 5, 10, 25, 50, 100, 200, 500]

def maf_weight_functions(maf_cutoff=0.001):
    fns = {
        "unweighted": lambda d: np.ones(len(d)),
        "genebass_beta25": lambda d: beta.pdf(d["MAF"], 1, 25),
    }
    for b in (2, 5):
        # Rescaled Beta(1, b) PDF over [0, maf_cutoff] for FlexRV
        fns[f"beta_b{b}"] = lambda d, b=b: beta.pdf(np.clip(d["MAF"] / maf_cutoff, 0, 1), 1, b)
    for t in MAC_THRESHOLDS:
        fns[f"mac_le_{t}"] = lambda d, t=t: (d["AC"] <= t).astype(float)
    return fns

def cct(pvals):
    p = pvals.clip(lower=1e-300)
    tan_term = np.where(p < 1e-15, 1 / (p * np.pi), np.tan((0.5 - p) * np.pi))
    T = np.nanmean(tan_term, axis=1)
    return pd.Series(0.5 - np.arctan(T) / np.pi, index=pvals.index)


def burden_stats(df, w):
    d = df.assign(w=w)
    d = d[d.w > 0]
    d["xy"] = d.w * d.AC * d.BETA
    d["xx"] = d.w**2 * d.AC
    g = d.groupby(["trait_idx", "gene"]).agg(
        xy=("xy", "sum"), xx=("xx", "sum"),
        N=("N", "first"), yty=("yty_hat", "first"))
    g["beta"] = g.xy / g.xx
    g["se"] = np.sqrt((g.yty - g.xx * g.beta**2) / ((g.N - 1) * g.xx))
    g["p"] = 2 * norm.sf(np.abs(g.beta / g.se))
    return g[["beta", "se", "p", "xx"]]

def burden_p_all(df, w):
    return burden_stats(df, w)["p"]

def nlp(p):
    return -np.log10(np.clip(p, 1e-300, 1))

def compare_to_genebass(mine, gene_sum_stats, mask, gene_col, outdir, label):
    os.makedirs(outdir, exist_ok=True)
    #ref = gene_sum_stats[gene_sum_stats["mask"] == mask]
    cmp = mine.reset_index().merge(ref, left_on=["trait_idx", "gene"],
                                   right_on=["trait_idx", gene_col])
    print(f"[{label}] matched gene-trait pairs: {len(cmp)} of {len(mine)} FlexRV, {len(ref)} Genebass")
    if cmp.empty:
        print("No matches: check --mask and --gene_col")
        return cmp

    cmp["lp_mine"] = nlp(cmp["p"])
    cmp["lp_ref"] = nlp(cmp["Pvalue_Burden"])
    diff = cmp["lp_mine"] - cmp["lp_ref"]
    print(f"r(-log10 p) = {np.corrcoef(cmp.lp_mine, cmp.lp_ref)[0,1]:.4f}, "
          f"median |diff| = {diff.abs().median():.4f}, frac |diff|>0.5 = {(diff.abs() > 0.5).mean():.4f}")
    print(f"r(beta) = {np.corrcoef(cmp.beta, cmp.BETA_Burden)[0,1]:.4f}, "
          f"r(se) = {np.corrcoef(cmp.se, cmp.SE_Burden)[0,1]:.4f}")

    fig, ax = plt.subplots(2, 2, figsize=(10, 9))

    # 1. scatter of -log10(p)
    lim = max(cmp.lp_mine.max(), cmp.lp_ref.max())
    ax[0, 0].scatter(cmp.lp_ref, cmp.lp_mine, s=4, alpha=0.3)
    ax[0, 0].plot([0, lim], [0, lim], "r--", lw=1)
    ax[0, 0].set(xlabel="Genebass -log10(p)", ylabel="FlexRV -log10(p)", title="Burden p-values")

    # 2. difference plot
    ax[0, 1].scatter((cmp.lp_mine + cmp.lp_ref) / 2, diff, s=4, alpha=0.3)
    ax[0, 1].axhline(0, color="r", ls="--", lw=1)
    ax[0, 1].set(xlabel="mean -log10(p)", ylabel="FlexRV - Genebass", title="Difference")

    # 3. QQ plots
    for p, name in [(cmp["Pvalue_Burden"], "Genebass"), (cmp["p"], "FlexRV")]:
        o = np.sort(p.dropna().values)
        e = -np.log10(np.arange(1, len(o) + 1) / (len(o) + 1))
        ax[1, 0].scatter(e, nlp(o), s=4, label=name)
    ax[1, 0].plot([0, ax[1, 0].get_xlim()[1]], [0, ax[1, 0].get_xlim()[1]], "k--", lw=1)
    ax[1, 0].set(xlabel="Expected -log10(p)", ylabel="Observed -log10(p)", title="QQ plot")
    ax[1, 0].legend()

    # 4. effect sizes
    bl = [cmp.BETA_Burden.min(), cmp.BETA_Burden.max()]
    ax[1, 1].scatter(cmp.BETA_Burden, cmp.beta, s=4, alpha=0.3)
    ax[1, 1].plot(bl, bl, "r--", lw=1)
    ax[1, 1].set(xlabel="Genebass BETA_Burden", ylabel="FlexRV beta", title="Effect sizes")

    fig.suptitle(label)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"comparison_{label}.png"), dpi=150)
    plt.close(fig)
    return cmp


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate summary statistics")
    parser.add_argument("--gene_sum_stats", type=str, required=True, help="Path to gene-level summary statistics parquet file")
    parser.add_argument("--traits", type=str, required=True, help="Path to traits parquet file")
    parser.add_argument("--variant_sum_stats", type=str, required=True, help="Path to variant-level summary statistics parquet file")
    parser.add_argument("--variants", type=str, required=True, help="Path to variants parquet file")
    parser.add_argument("--outdir", type=str, required=True, help="Output directory for results")
    parser.add_argument("--mask", type=str, required=True, help="Genebass mask to compare against, e.g. the pLoF mask label")
    parser.add_argument("--gene_col", type=str, default="gene_symbol", choices=["gene_symbol", "gene_id"],
                        help="Genebass column that matches variants.gene")
    args = parser.parse_args()

    gene_sum_stats = pd.read_parquet(args.gene_sum_stats, engine="pyarrow")
    traits = pd.read_parquet(args.traits, engine="pyarrow")
    variants = pd.read_parquet(args.variants, engine="pyarrow")

    cont_idx = traits.loc[traits["trait_type"] == "continuous", "trait_idx"].tolist()

    # lazy scan: nothing is read yet
    lf = (pl.scan_parquet(args.variant_sum_stats)
            .filter(pl.col("trait_idx").is_in(cont_idx))
            .filter((pl.col("AC") > 0) & (pl.col("AF") > 0)))

    # pass 1: per-trait constants from ALL variants of each trait (small result)
    N = (lf.with_columns((pl.col("AC") / (2 * pl.col("AF"))).alias("N_j"))
           .group_by("trait_idx")
           .agg(pl.col("N_j").median().alias("N"))
           .collect())

    yty = (lf.join(N.lazy(), on="trait_idx")
             .with_columns((pl.col("AC") * ((pl.col("N") - 1) * pl.col("SE")**2
                                            + pl.col("BETA")**2)).alias("yty_j"))
             .group_by("trait_idx")
             .agg(pl.col("yty_j").median().alias("yty_hat"))
             .collect())

    # pass 2: only pLoF variants, with the constants attached
    #plof = pl.from_pandas(
    #    variants.loc[["variant_idx", "gene"]])   # check label

    variant_gene = pl.from_pandas(variants[["variant_idx", "gene"]])
    
    df = (lf.join(variant_gene.lazy(), on="variant_idx", how="inner")
            .join(N.lazy(), on="trait_idx")
            .join(yty.lazy(), on="trait_idx")
            .collect()
            .to_pandas())

    df["MAF"] = np.minimum(df["AF"], 1 - df["AF"])
    df = df[df["MAF"] < 0.001]
    
    P = pd.DataFrame({name: burden_p_all(df, f(df))
                      for name, f in maf_weight_functions().items()})
    p_flex = cct(P)
    
    w_single = maf_weight_functions()["mac_le_1"](df)
    mine_single = burden_stats(df, w_single)
    #compare_to_genebass(mine_single, gene_sum_stats, args.mask, args.gene_col,
    #                    args.outdir, "mac_le_1")

    # optionally the same for the other threshold functions
    #for t in MAC_THRESHOLDS:
    #    w = maf_weight_functions()[f"mac_le_{t}"](df)
    #    compare_to_genebass(burden_stats(df, w), gene_sum_stats, args.mask, args.gene_col,
    #                        args.outdir, f"mac_le_{t}")
        
    for name, f in maf_weight_functions().items():
        compare_to_genebass(burden_stats(df, f(df)), gene_sum_stats, args.mask, args.gene_col,
                            args.outdir, name)
    
    out = P.copy()
    out["p_flexrv"] = p_flex
    out.to_parquet(os.path.join(args.outdir, "flexrv_pvals.parquet"))


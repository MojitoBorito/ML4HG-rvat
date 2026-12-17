import pandas as pd
import numpy as np
from scipy.stats import norm, beta
import argparse
import matplotlib.pyplot as plt
import os
import polars as pl   # polars >= 1.0 (uses collect_schema)

MAC_THRESHOLDS = [1, 3, 5, 10, 25, 50, 100, 200, 500]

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

def burden_stats(df, w):
    d = df.assign(w=w)
    d = d[d["w"] > 0].copy()
    d["xy"] = d.w * d.AC * d.BETA
    d["xx"] = d.w**2 * d.AC
    g = d.groupby(["annotation", "trait_idx", "gene"]).agg(
        xy=("xy", "sum"), xx=("xx", "sum"),
        N=("N", "first"), yty=("yty_hat", "first"))
    g["beta"] = g.xy / g.xx
    g["se"] = np.sqrt((g.yty - g.xx * g.beta**2) / ((g.N - 1) * g.xx))
    g["p"] = 2 * norm.sf(np.abs(g.beta / g.se))
    return g[["beta", "se", "p", "xx"]]

def nlp(p):
    return -np.log10(np.clip(p, 1e-300, 1))

def compare_to_genebass(mine, ref, gene_col, outdir, label):
    """mine: DataFrame with trait_idx, gene, beta, se, p. ref: Genebass rows for ONE mask."""
    os.makedirs(outdir, exist_ok=True)
    cmp = mine.merge(ref, left_on=["trait_idx", "gene"], right_on=["trait_idx", gene_col])
    print(f"[{label}] matched gene-trait pairs: {len(cmp)} of {len(mine)} FlexRV, {len(ref)} Genebass")
    if cmp.empty:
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
        o = np.sort(p.dropna().values)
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
    #parser.add_argument("--masks", nargs="+", default=["pLoF"],
    #                    help="Genebass mask labels, e.g. pLoF 'missense|LC' 'pLoF|missense|LC'")
    parser.add_argument("--gene_col", default="gene_symbol", choices=["gene_symbol", "gene_id"])
    #parser.add_argument("--chrom_col", default=None, help="chromosome column in variant_sum_stats (auto-detected)")
    parser.add_argument("--trait_batch", type=int, default=10, help="traits processed at once; lower = less RAM")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    gene_sum_stats = pd.read_parquet(args.gene_sum_stats)
    traits = pd.read_parquet(args.traits)
    variants = pd.read_parquet(args.variants)

    # ---- chromosome for every variant (variant_idx is only unique within a chromosome) ----
    chrom = variants["markerID"].str.split(":").str[0]
    variants["chrom"] = chrom.astype(str).str.replace(r"^chr", "", regex=True)

    # ---- annotations: split "a|b" and give each component its own row ----
    variants["annotation"] = variants["annotation"].str.split("|")
    variants = (variants.explode("annotation")
                        .drop_duplicates(["chrom", "variant_idx", "annotation"]))

    cont_idx = traits.loc[traits["trait_type"] == "continuous", "trait_idx"].tolist()

    lf = pl.scan_parquet(args.variant_sum_stats)
    names = lf.collect_schema().names()
    
    """chrom_col = args.chrom_col or next((c for c in ("chrom", "chromosome", "CHR", "chr") if c in names), None)
    if chrom_col is None:
        raise SystemExit(f"No chromosome column in variant_sum_stats (columns: {names}). "
                         "Pass --chrom_col, or see the note on how to get it.")
                         """
                         
    lf = (lf.with_columns(pl.col("chr").cast(pl.Utf8).str.replace(r"^chr", "").alias("chrom"))
            .filter(pl.col("trait_idx").is_in(cont_idx))
            .filter((pl.col("AC") > 0) & (pl.col("AF") > 0)))

    # ---- pass 1: per-trait constants from ALL variants of the trait (tiny result) ----
    N = (lf.with_columns((pl.col("AC") / (2 * pl.col("AF"))).alias("N_j"))
           .group_by("trait_idx").agg(pl.col("N_j").median().alias("N")).collect())
    
    yty = (lf.join(N.lazy(), on="trait_idx")
             .with_columns((pl.col("AC") * ((pl.col("N") - 1) * pl.col("SE")**2
                                            + pl.col("BETA")**2)).alias("yty_j"))
             .group_by("trait_idx").agg(pl.col("yty_j").median().alias("yty_hat")).collect())

    # ---- pass 2: per mask x chromosome x trait batch ----
    fns = maf_weight_functions()
    trait_batches = [cont_idx[i:i + args.trait_batch] for i in range(0, len(cont_idx), args.trait_batch)]

    all_res = []
    for chrom in sorted(variants["chrom"].unique()):
        vchr = pl.from_pandas(
            variants.loc[variants["chrom"] == chrom, ["variant_idx", "gene", "annotation"]]).lazy()
        for tb in trait_batches:
            df = (lf.filter((pl.col("chrom") == chrom) & pl.col("trait_idx").is_in(tb))
                    .filter((pl.col("AF") < 0.001) | (pl.col("AF") > 0.999))
                    .join(vchr, on="variant_idx", how="inner")      # adds gene + annotation
                    .join(N.lazy(), on="trait_idx")
                    .join(yty.lazy(), on="trait_idx")
                    .collect().to_pandas())
            if df.empty:
                continue
            df["MAF"] = np.minimum(df["AF"], 1 - df["AF"])
            for name, f in fns.items():
                s = burden_stats(df, f(df)).reset_index()
                s["wfn"], s["chrom"] = name, chrom
                all_res.append(s)
            del df
        print(f"chr {chrom} done", flush=True)

    res = pd.concat(all_res, ignore_index=True)
    res.to_parquet(os.path.join(args.outdir, "flexrv_burden_long.parquet"))

    # ---- FlexRV omnibus p-value per mask x trait x gene ----
    P = res.pivot_table(index=["annotation", "trait_idx", "gene"], columns="wfn", values="p")
    P["p_flexrv"] = cct(P[list(fns)])
    P.to_parquet(os.path.join(args.outdir, "flexrv_pvals.parquet"))

    # ---- validation against Genebass, per mask and weight function ----
    gb_masks = gene_sum_stats["mask"].str.lower()
    for ann in sorted(res["annotation"].unique()):
        ref = gene_sum_stats[gb_masks == ann.lower()]
        if ref.empty:
            print(f"[{ann}] no Genebass mask with this label, skipped")
            continue
        for name in fns:
            mine = res[(res["annotation"] == ann) & (res["wfn"] == name)]
            compare_to_genebass(mine, ref, args.gene_col, args.outdir, f"{ann}_{name}")
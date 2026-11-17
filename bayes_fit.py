"""Bayesian fit of Dr. Sinha's Nov 6 longitudinal model, with a real NUTS sampler.

    Y_ij = beta0_j + beta1_j (t_ij - m_j) + beta2_j [t_ij - m_j]^2
           + sum_{k=1..8} zeta_k x_ik
           + Z_0i + Z_1i t_ij + Z_2i [t_ij - a]_+^2 + eps_ij,     a = 175 days

j = 1..4 are EFW occasions (computed from ultrasound); j = 5 is recorded
birthweight at t = birthday. m_j = mean of t at occasion j.

Purpose: settle whether the poor mixing seen earlier (R-hat 1.04-1.09 from a
hand-coded Gibbs sampler) is a property of the model or of that sampler.
  * max R-hat < 1.01 and healthy ESS here  -> it was the sampler; the model is fine
  * R-hat still high, or divergences       -> the model is weakly identified

Reports the two contrasts Dr. Sinha asked about:
    gap    = beta0_4 + beta1_4 (m_5 - m_4) - beta0_5      (g)
    dslope = beta1_5 - beta1_4                            (g/day)

Run:  python bayes_fit.py            (reads data/longitudinal_data_processed.csv)
Writes figures/bayes_summary.csv and figures/bayes_contrasts.csv.

Parameterisation notes (matter only when comparing with other fits):
  * The 8 baseline covariates are centred; wt_before_preg and height are also
    scaled by their SD. beta0_j is the level for a subject at average covariates.
  * Time columns are scaled for conditioning, (t-m_j)/10 and (t-m_j)^2/100, and
    coefficients are converted back to grams and days before reporting.
  * The random-effect design uses centred/scaled t. It spans the same column
    space as raw t, so fitted values and the fixed-effect posterior are the same;
    only the parameterisation of the random-effect covariance differs.
  * Subject effects are non-centred, which is what lets NUTS mix on this model.
"""

import os
import sys
import time

import numpy as np
import pandas as pd
import pymc as pm
import arviz as az

SRC = sys.argv[1] if len(sys.argv) > 1 else "data/longitudinal_data_processed.csv"
OUT = "figures"
A_KNOT = 175.0
COVS = ["wt_before_preg", "height", "NoPrevPreg", "hpb",
        "cardiac", "baseline_diabetes", "renal", "reg_smoke"]
CONTINUOUS = {"wt_before_preg", "height"}
S_LIN, S_QUAD = 10.0, 100.0
SEED = 20261117


def build_long(src):
    """Stack the 4 EFW occasions and the birth record into one 5-occasion panel."""
    df = pd.read_csv(src).sort_values(["id", "time"]).reset_index(drop=True)
    df["j"] = df.groupby("id").cumcount() + 1
    scans = df[["id", "j", "time", "efw"] + COVS].rename(columns={"efw": "weight"})
    first = df.groupby("id").first().reset_index()
    born = first[["id", "birthday", "bw"] + COVS].rename(
        columns={"birthday": "time", "bw": "weight"})
    born["j"] = 5
    long5 = pd.concat([scans, born[["id", "j", "time", "weight"] + COVS]],
                      ignore_index=True)
    return long5.sort_values(["id", "j"]).reset_index(drop=True)


def design(long5):
    t = long5.time.values.astype(float)
    y = long5.weight.values.astype(float)
    j = long5.j.values.astype(int)
    n = len(long5)

    m = {jj: long5.loc[long5.j == jj, "time"].mean() for jj in range(1, 6)}
    d = t - np.array([m[x] for x in j])

    occ = np.zeros((n, 5))
    occ[np.arange(n), j - 1] = 1.0
    lin = occ * (d / S_LIN)[:, None]
    quad = occ * (d ** 2 / S_QUAD)[:, None]

    C = long5[COVS].values.astype(float)
    sd = C.std(0, ddof=1)
    sd[sd == 0] = 1.0
    scale = np.array([sd[k] if c in CONTINUOUS else 1.0 for k, c in enumerate(COVS)])
    Cz = (C - C.mean(0)) / scale

    Z = np.column_stack([np.ones(n),
                         (t - 200.0) / 50.0,
                         np.clip(t - A_KNOT, 0, None) ** 2 / 5000.0])

    uid, idx = np.unique(long5.id.values, return_inverse=True)
    return dict(y=y, occ=occ, lin=lin, quad=quad, Cz=Cz, Z=Z,
                idx=idx, n_sub=len(uid), m=m)


def build_model(D):
    q = D["Z"].shape[1]
    with pm.Model() as model:
        b0 = pm.Normal("beta0", mu=2000.0, sigma=5000.0, shape=5)
        b1 = pm.Normal("beta1_scaled", mu=0.0, sigma=500.0, shape=5)
        b2 = pm.Normal("beta2_scaled", mu=0.0, sigma=500.0, shape=5)
        zeta = pm.Normal("zeta", mu=0.0, sigma=500.0, shape=len(COVS))

        chol, corr, sds = pm.LKJCholeskyCov(
            "chol_u", n=q, eta=2.0, sd_dist=pm.HalfNormal.dist(300.0),
            compute_corr=True)
        pm.Deterministic("re_sd", sds)
        pm.Deterministic("re_corr", corr)
        z_raw = pm.Normal("z_raw", 0.0, 1.0, shape=(D["n_sub"], q))
        u = z_raw @ chol.T

        mu = (pm.math.dot(D["occ"], b0) + pm.math.dot(D["lin"], b1)
              + pm.math.dot(D["quad"], b2) + pm.math.dot(D["Cz"], zeta)
              + pm.math.sum(D["Z"] * u[D["idx"]], axis=1))

        sigma = pm.HalfNormal("sigma", sigma=500.0)
        pm.Normal("y", mu=mu, sigma=sigma, observed=D["y"])

        b1_day = pm.Deterministic("beta1", b1 / S_LIN)
        m = D["m"]
        pm.Deterministic("gap", b0[3] + b1_day[3] * (m[5] - m[4]) - b0[4])
        pm.Deterministic("dslope", b1_day[4] - b1_day[3])
    return model


def sample(model):
    kw = dict(draws=1000, tune=1000, chains=4, random_seed=SEED, progressbar=True)
    try:
        import nutpie  # noqa: F401  fast, and needs no C compiler on Windows
        print("sampler: nutpie")
        return pm.sample(nuts_sampler="nutpie", model=model, **kw)
    except ImportError:
        print("sampler: PyMC default NUTS (pip install nutpie for a faster run)")
        return pm.sample(model=model, target_accept=0.9, **kw)


def main():
    os.makedirs(OUT, exist_ok=True)
    D = design(build_long(SRC))
    print(f"subjects {D['n_sub']}  observations {len(D['y'])}")
    print("m_j:", {k: round(v, 1) for k, v in D["m"].items()})

    t0 = time.time()
    idata = sample(build_model(D))
    print(f"\nsampling time {time.time() - t0:.0f} s")

    keyvars = ["gap", "dslope", "beta0", "beta1", "sigma", "re_sd"]
    s = az.summary(idata, var_names=keyvars, ci_prob=0.95, ci_kind="hdi")  # ArviZ >= 1.0 API
    print("\n" + s.to_string())

    # convergence across EVERY sampled parameter, not just the headline ones
    full = az.summary(idata, var_names=["~z_raw", "~re_corr"], kind="diagnostics")
    zr = az.rhat(idata, var_names=["z_raw"])["z_raw"].values
    n_div = int(idata.sample_stats["diverging"].sum())
    print("\n=== convergence ===")
    print(f"max R-hat, model parameters : {full['r_hat'].max():.4f}")
    print(f"max R-hat, subject effects  : {np.nanmax(zr):.4f}")
    print(f"min bulk ESS                : {full['ess_bulk'].min():.0f}")
    print(f"divergent transitions       : {n_div}")
    ok = full["r_hat"].max() < 1.01 and np.nanmax(zr) < 1.01 and n_div == 0
    print("verdict:", "converged cleanly -> earlier problem was the sampler"
          if ok else "NOT clean -> look at re_sd / re_corr for the weakly identified piece")

    gap = idata.posterior["gap"].values.reshape(-1)
    dsl = idata.posterior["dslope"].values.reshape(-1)
    rows = []
    for name, x, unit in (("gap", gap, "g"), ("dslope", dsl, "g/day")):
        lo, hi = np.percentile(x, [2.5, 97.5])
        print(f"{name:7s} {x.mean():9.2f} {unit:6s} 95% CrI [{lo:.2f}, {hi:.2f}]  "
              f"P(>0)={np.mean(x > 0):.4f}")
        rows.append(dict(quantity=name, unit=unit, mean=x.mean(), lo95=lo, hi95=hi,
                         p_pos=np.mean(x > 0)))

    s.to_csv(f"{OUT}/bayes_summary.csv")
    pd.DataFrame(rows).round(4).to_csv(f"{OUT}/bayes_contrasts.csv", index=False)
    print(f"\nwrote {OUT}/bayes_summary.csv and {OUT}/bayes_contrasts.csv")


if __name__ == "__main__":
    main()

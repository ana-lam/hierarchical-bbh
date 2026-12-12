"""
Default GWTC-5.0 BBH population model
https://arxiv.org/abs/2605.27226
Broken Power Law + 2 Peaks

    MASS
    alpha_1 (pl index of 1st primary-mass pl, U[-4, 12])
    alpha_2 (pl index of 2nd primary-mass pl, U[-4, 12])
    m_break (pl break location, U[20, 50])
    mu_1 (location of first peak, U[5, 20])
    sigma_1 (width of first peak, U[0, 10])
    mu_2 (location of second peak, U[25, 60])
    sigma_2 (width of second peak, U[0, 10])
    m_1low (lower edge of taper function U[3, 10])
    delta_m1 (mass range of low mass tapering U[0, 10])
    lambda_0, lambda_1 mixing fractions b/w pl and peaks Dir(\alpha(1, 1, 1))
    m_high maximum mass for distribution pinned at 300 Msun
    beta_q (pl index of mass-ratio pl, U[-2, 7])
    m_2low (lower edge of taper function in m2 U[3, m_1low])
    delta_m2 (mass range of low-mass tapering in m2 U[0, 10])

    SPIN
    mu_chi (location of the chi distribution U[0, 1])
    sigma_chi (width of the chi distribution U[0.005, 1])
    mu_t (location of the Gaussian component of the tilt distribution U[-1, 1])
    sigma_t (width of the Gaussian component of the tilt distribution U[0.01, 4])
    zeta (fraction in the Gaussian component of the tilt distribution U[0, 1])
    t_min (minimum tilt angle for the distribution U[-1, 1])

    REDSHIFT
    kappa_z (pl index on comoving merger rate evolution U[-10, 10])
"""

import jax
import jax.numpy as jnp
from jax.scipy.special import ndtr # normal cumulative distribution function
from jax.scipy.stats import norm # normal distribution functions
from jax.scipy.special import logsumexp
import numpy as np
import pandas as pd

from hierarchical_bbh.config import DATA_DIR
from hierarchical_bbh.cosmology import z_grid, cubic_volume_per_z

jax.config.update("jax_enable_x64", True)

M_HIGH= 300.0 # maximum mass for distribution pinned at 300 Msun

# primary mass distribution

def log_broken_power_law(m, alpha_1, alpha_2, m_break, m_low, m_high=M_HIGH):
    """ln p_BP, normalized on [m_low, m_high), Eqs. B10-B11."""
    norm_const = m_break * ((1 - (m_low / m_break) ** (1 - alpha_1)) / (1 - alpha_1)
                            + ((m_high / m_break) ** (1 - alpha_2) - 1) / (1 - alpha_2))
    alpha = jnp.where(m < m_break, alpha_1, alpha_2)
    in_range = (m >= m_low) & (m < m_high)
    return jnp.where(in_range, -alpha * jnp.log(m / m_break) - jnp.log(norm_const), -jnp.inf)


def log_taper(m, m_low, delta):
    """ln S(m | m_low, delta), Eqs. B13-B14: 0 below m_low, smooth rise to 1 over delta."""
    mp = m - m_low
    inside = (mp > 0) & (mp < delta)
    # evaluate f only at safe points, so masked-out values can't produce nan gradients
    delta_s = jnp.maximum(delta, 1e-6)
    mp_s = jnp.where(inside, mp, 0.5 * delta_s)
    ln_f = delta_s / mp_s + delta_s / (mp_s - delta_s)
    return jnp.where(inside, -jnp.logaddexp(0.0, ln_f),        # ln[1/(1+f)]
                     jnp.where(mp >= delta, 0.0, -jnp.inf))    # 1 above, 0 below

def log_truncnorm(x, mu, sigma, low, high):
    """ln of a normal(mu, sigma) truncated to [low, high]."""
    log_norm = jnp.log(ndtr((high - mu) / sigma) - ndtr((low - mu) / sigma))
    in_range = (x >= low) & (x <= high)
    return jnp.where(in_range, norm.logpdf(x, mu, sigma) - log_norm, -jnp.inf)

# grid for m1 in logspace
m1_grid = jnp.geomspace(3.0, M_HIGH, 5000)

def log_mass_1_unnormalized(m1, p):
    """
    ln of [lam_0 p_BP + lam_1 N_lt(mu_1) + lam_2 N_lt(mu_2) (+ lam_3 N_lt(mu_3))] * S(m1)
    Only support mlow_1 < m1 <= M_HIGH
    """
    include = (m1 > p["mlow_1"]) & (m1 <= M_HIGH)
    m1_s = jnp.where(include, m1, 100.0)
    lam_2 = 1.0 - p["lam_0"] - p["lam_1"] - p.get("lam_3", 0.0)
    components = [
        jnp.log(p["lam_0"]) + log_broken_power_law(m1_s, p["alpha_1"], p["alpha_2"],
                                                   p["break_mass"], p["mlow_1"]),
        jnp.log(p["lam_1"]) + log_truncnorm(m1_s, p["mpp_1"], p["sigpp_1"], p["mlow_1"], M_HIGH),
        jnp.log(lam_2) + log_truncnorm(m1_s, p["mpp_2"], p["sigpp_2"], p["mlow_1"], M_HIGH),
    ]
    if "lam_3" in p:  # optional third Gaussian peak (model variations)
        components.append(jnp.log(p["lam_3"]) + log_truncnorm(m1_s, p["mpp_3"], p["sigpp_3"],
                                                              p["mlow_1"], M_HIGH))
    value = logsumexp(jnp.stack(components), axis=0) + log_taper(m1_s, p["mlow_1"], p["delta_m_1"])
    return jnp.where(include, value, -jnp.inf)

def log_mass_1(m1, p):
    """
    ln p(m1 | Lambda) normalized on grid"""
    
    norm = jnp.trapezoid(jnp.exp(log_mass_1_unnormalized(m1_grid, p)), m1_grid)
    return log_mass_1_unnormalized(m1, p) - jnp.log(norm)

# hyperparams = pd.read_csv(DATA_DIR / "lvk/default_bbh_hyperposterior.csv")
# grids = np.load(DATA_DIR / "lvk/default_bbh_rates_on_grids.npz")
# m = jnp.asarray(grids["mass_1_positions"])

# # lets take random samples of the hyperparameters and compare our mass_1 distribution to LVK's
# for s in [0, 4000, 8000]:
#     print("checking mass_1 distribution for hyperparameter sample", s)
#     p = {k: float(v) for k, v in hyperparams.iloc[s].items()}
#     mine = np.asarray(jnp.exp(log_mass_1(m, p)))
#     lvk = grids["mass_1_rates"][s] / p["rate"]
#     ok = (lvk > 1e-6 * lvk.max()) & (mine > 0)
#     ratio = mine[ok] / lvk[ok]
#     print(f"sample {s}: integral {np.trapezoid(mine, np.asarray(m)):.5f}, "
#             f"{ok.sum()} points compared, ratio min {ratio.min():.6f} max {ratio.max():.6f}")
#     bad = np.abs(ratio - 1) > 1e-3
#     mm, rel = np.asarray(m)[ok][bad], (lvk[ok] / lvk.max())[bad]
#     if bad.any():
#         print(f"   {bad.sum()} points off by >0.1%: m1 in [{mm.min():.2f}, {mm.max():.2f}], "
#                 f"LVK density there up to {rel.max():.1e} of peak; mlow_1={p['mlow_1']:.2f}, "
#                 f"delta_m_1={p['delta_m_1']:.2f}")

# mass ratio distribution

q_grid = jnp.geomspace(0.005, 1.0, 1000)
m1_norm_grid = jnp.geomspace(3.0, M_HIGH, 300)

def log_mass_ratio_unnormalized(q, m1, p):
    """
    ln [q^beta * S(q m1 | mlow_2, delta_m_2)]"""
    return p['beta'] * jnp.log(q) + log_taper(q*m1, p["mlow_2"], p["delta_m_2"])

def log_mass_ratio(q, m1, p):
    """ln p(q|m1, Lambda) normalized over q for each m1"""
    unnorm = jnp.exp(log_mass_ratio_unnormalized(q_grid[None, :], m1_norm_grid[:, None], p))
    norms = jnp.trapezoid(unnorm, q_grid, axis=1) # one normalization per grid m1
    norm = jnp.interp(m1, m1_norm_grid, norms) # interpolate the norm
    return log_mass_ratio_unnormalized(q, m1, p) - jnp.log(jnp.maximum(norm, 1e-300))

# print("###################")
# q = jnp.asarray(grids["mass_ratio_positions"])
# m1_int = jnp.geomspace(3.0, M_HIGH, 3000)
# for s in [0, 4000, 8000]:
#     print("checking mass ratio distribution for hyperparameter sample", s)
#     p = {k: float(v) for k, v in hyperparams.iloc[s].items()}
#     joint = jnp.exp(log_mass_ratio(q[None, :], m1_int[:, None], p)
#                     + log_mass_1(m1_int, p)[:, None])
#     mine = np.asarray(jnp.trapezoid(joint, m1_int, axis=0))
#     lvk = grids["mass_ratio_rates"][s] / p["rate"]
#     ok = (lvk > 1e-6 * lvk.max()) & (mine > 0)
#     ratio = mine[ok] / lvk[ok]
#     print(f"q sample {s}: {ok.sum()} points, ratio min {ratio.min():.4f} max {ratio.max():.4f}")

# spin distribution
def log_spin_magnitude(a1, a2, p):
    """
    pi(chi_i | mu_chi, sigma_chi) = N_[0,1](chi_1|mu_chi, sigma_chi) * N_[0,1](chi_2|mu_chi, sigma_chi)
    """
    return (log_truncnorm(a1, p["mu_chi"], p["sigma_chi"], 0.0, 1.0) + log_truncnorm(a2, p["mu_chi"], p["sigma_chi"], 0.0, 1.0))

def log_spin_tilt(cos_tilt1, cost_tilt2, p):
    """
    pi(cos_theta_i | mu_cos_tilt, sigma_cos_tilt) = zeta N_[-1,1](cos_theta_1|mu_cos_tilt, sigma_cos_tilt) * N_[-1,1](cos_theta_2|mu_cos_tilt, sigma_cos_tilt) + (1-zeta)/4
    """
    norms = (jnp.log(p["xi_spin"])
             + log_truncnorm(cos_tilt1, p["mu_spin"], p["sigma_spin"], -1.0, 1.0)
             + log_truncnorm(cost_tilt2, p["mu_spin"], p["sigma_spin"], -1.0, 1.0))
    iso = jnp.log(1.0 - p["xi_spin"]) - jnp.log(4.0)
    return jnp.logaddexp(norms, iso)

# print("###################")
# for s in [0, 4000, 8000]:
#     print("checking spin distribution for hyperparameter sample", s)
#     p = {k: float(v) for k, v in hyperparams.iloc[s].items()}
#     for i in [1, 2]:
#         a = jnp.asarray(grids[f"a_{i}_positions"])
#         c = jnp.asarray(grids[f"cos_tilt_{i}_positions"])
#         mine_a = np.asarray(jnp.exp(log_truncnorm(a, p["mu_chi"], p["sigma_chi"], 0.0, 1.0)))
#         mine_t = np.asarray(p["xi_spin"] * jnp.exp(log_truncnorm(c, p["mu_spin"], p["sigma_spin"], -1.0, 1.0))
#                             + (1 - p["xi_spin"]) / 2)
#         for name, mine in [(f"a_{i}", mine_a), (f"cos_tilt_{i}", mine_t)]:
#             lvk = grids[f"{name}_rates"][s] / p["rate"]
#             ok = (lvk > 1e-6 * lvk.max()) & (mine > 0)
#             r = mine[ok] / lvk[ok]
#             print(f"sample {s} {name}: {ok.sum()} points, ratio min {r.min():.4f} max {r.max():.4f}")

# redshift distribution

Z_MAX = 1.9 # max in lvk grids
Z_GRID = jnp.linspace(1e-5, Z_MAX, 2000)

def log_dvc_dz(z):
    """
    ln dV_c/dz"""
    return jnp.log(jnp.interp(z, jnp.asarray(z_grid), jnp.asarray(cubic_volume_per_z)))

def log_redshift(z, p):
    """
    ln p(z| Lambda) = dV_c/dz * (1+z)^(kappa_z - 1 )"""
    def unnorm(zz):
        return log_dvc_dz(zz) + (p["lamb"] - 1) * jnp.log1p(zz)

    norm = jnp.trapezoid(jnp.exp(unnorm(Z_GRID)), Z_GRID)
    return jnp.where( z<=Z_MAX, unnorm(z) - jnp.log(norm), -jnp.inf)

# z = jnp.asarray(grids["redshift_positions"])

# print("###################")
# for s in [0, 4000, 8000]:
#     print("checking redshift distribution for hyperparameter sample", s)
#     p = {k: float(v) for k, v in hyperparams.iloc[s].items()}
#     z = np.asarray(grids["redshift_positions"])
#     lvk = grids["redshift_rates"][s] / p["rate"]
#     mine = (1 + z) ** p["lamb"]
#     r = mine / lvk
#     print(f"z sample {s}: z in [{z.min():.3f}, {z.max():.3f}], ratio min {r.min():.4f} max {r.max():.4f}")

### FINAL POPULATION MODEL

def log_p_pop(samples, p):
    """
    ln p_pop(theta|Lambda): the full population model
    theta = {m1, q, z, a1, a2, cos_tilt1, cos_tilt2}
    """
    m1, q = samples["mass_1_source"], samples["mass_ratio"]
    return (log_mass_1(m1, p)
            + log_mass_ratio(q, m1, p)
            + log_redshift(samples["redshift"], p)
            + log_spin_magnitude(samples["a_1"], samples["a_2"], p)
            + log_spin_tilt(samples["cos_tilt_1"], samples["cos_tilt_2"], p))


if __name__ == "__main__":
    hyperparams = pd.read_csv(DATA_DIR / "lvk/default_bbh_hyperposterior.csv")
    grids = np.load(DATA_DIR / "lvk/default_bbh_rates_on_grids.npz")

    m = jnp.asarray(grids["mass_1_positions"])

    # mass 1 check
    # lets take random samples of the hyperparameters and compare our mass_1 distribution to LVK's
    for s in [0, 4000, 8000]:
        print("checking mass_1 distribution for hyperparameter sample", s)
        p = {k: float(v) for k, v in hyperparams.iloc[s].items()}
        mine = np.asarray(jnp.exp(log_mass_1(m, p)))
        lvk = grids["mass_1_rates"][s] / p["rate"]
        ok = (lvk > 1e-6 * lvk.max()) & (mine > 0)
        ratio = mine[ok] / lvk[ok]
        print(f"sample {s}: integral {np.trapezoid(mine, np.asarray(m)):.5f}, "
                f"{ok.sum()} points compared, ratio min {ratio.min():.6f} max {ratio.max():.6f}")
        bad = np.abs(ratio - 1) > 1e-3
        mm, rel = np.asarray(m)[ok][bad], (lvk[ok] / lvk.max())[bad]
        if bad.any():
            print(f"   {bad.sum()} points off by >0.1%: m1 in [{mm.min():.2f}, {mm.max():.2f}], "
                    f"LVK density there up to {rel.max():.1e} of peak; mlow_1={p['mlow_1']:.2f}, "
                    f"delta_m_1={p['delta_m_1']:.2f}")

    # mass ratio check
    print("###################")
    q = jnp.asarray(grids["mass_ratio_positions"])
    m1_int = jnp.geomspace(3.0, M_HIGH, 3000)
    for s in [0, 4000, 8000]:
        print("checking mass ratio distribution for hyperparameter sample", s)
        p = {k: float(v) for k, v in hyperparams.iloc[s].items()}
        joint = jnp.exp(log_mass_ratio(q[None, :], m1_int[:, None], p)
                        + log_mass_1(m1_int, p)[:, None])
        mine = np.asarray(jnp.trapezoid(joint, m1_int, axis=0))
        lvk = grids["mass_ratio_rates"][s] / p["rate"]
        ok = (lvk > 1e-6 * lvk.max()) & (mine > 0)
        ratio = mine[ok] / lvk[ok]
        print(f"q sample {s}: {ok.sum()} points, ratio min {ratio.min():.4f} max {ratio.max():.4f}")

    # spin distribution check
    print("###################")
    for s in [0, 4000, 8000]:
        print("checking spin distribution for hyperparameter sample", s)
        p = {k: float(v) for k, v in hyperparams.iloc[s].items()}
        for i in [1, 2]:
            a = jnp.asarray(grids[f"a_{i}_positions"])
            c = jnp.asarray(grids[f"cos_tilt_{i}_positions"])
            mine_a = np.asarray(jnp.exp(log_truncnorm(a, p["mu_chi"], p["sigma_chi"], 0.0, 1.0)))
            mine_t = np.asarray(p["xi_spin"] * jnp.exp(log_truncnorm(c, p["mu_spin"], p["sigma_spin"], -1.0, 1.0))
                                + (1 - p["xi_spin"]) / 2)
            for name, mine in [(f"a_{i}", mine_a), (f"cos_tilt_{i}", mine_t)]:
                lvk = grids[f"{name}_rates"][s] / p["rate"]
                ok = (lvk > 1e-6 * lvk.max()) & (mine > 0)
                r = mine[ok] / lvk[ok]
                print(f"sample {s} {name}: {ok.sum()} points, ratio min {r.min():.4f} max {r.max():.4f}")

    # redshift distribution check
    print("###################")
    for s in [0, 4000, 8000]:
        print("checking redshift distribution for hyperparameter sample", s)
        p = {k: float(v) for k, v in hyperparams.iloc[s].items()}
        z = np.asarray(grids["redshift_positions"])
        lvk = grids["redshift_rates"][s] / p["rate"]
        mine = (1 + z) ** p["lamb"]
        r = mine / lvk
        print(f"z sample {s}: z in [{z.min():.3f}, {z.max():.3f}], ratio min {r.min():.4f} max {r.max():.4f}")

    
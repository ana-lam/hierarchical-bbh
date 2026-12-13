"""
Per-BBH merger-rate weights at one merger redshift from a COMPAS output file.

COMPAS has its own sampling weight
Add the cosmic star formation rate and metallicity distribution to get the weight 
of each BBH merging at a given redshift

weights ~ COMPAS_weights * SFR(z_form, i) * p(ln Z_i | z_form, i) / p_draw(ln Z_i)
z = 0.2 from LVK inference

Use two different star-formation histories
neijssel19: Neijssel+19 based on Madau & Dickinson d^2 M_SFR/dt_s dV = a (1+z)^b / (1 + ((1+z)/c)^d) 
a=0.01, b=2.77, c=2.90, d=4.70
https://arxiv.org/abs/1906.08136

tng100: Levina+26 skewed log-normal fit to TNG100-1 simulation 
mu_0=0.0247, mu_z=-0.0521, omega_0=1.1509, omega_z=0.0477, alpha=-1.8801
a=0.0172, b=1.4425, c=4.5299, d=6.2261
https://arxiv.org/abs/2601.20202

This will produce a .npz file with m1, q, weight, metallicity, z_form, and delay time for each BBH merging at z=0.2

uv run scripts/compas_weights.py COMPAS_data/{model}/COMPAS_Output_Weighted.h5 COMPAS_data/{model}_{zdist}.npz
"""
import sys

import h5py
import numpy as np
from astropy.cosmology import Planck15
from scipy.interpolate import interp1d
from scipy.stats import norm

Z_MERGE = 0.2 # redshift of LVK mass distribution
Z_FIRST_SF = 10.0 # no star formation before this redshift


def sfr(z, a=0.01, b=2.77, c=2.90, d=4.70):
    """Madau & Dickinson cosmic star formation rate density (Neijssel+19) in Msun/yr/Mpc^3"""
    return a * (1 + z) ** b / (1 + ((1 + z) / c) ** d)


def dp_dlnz(ln_z, z, mu0=0.035, muz=-0.23, sigma=0.39):
    """Log-normal metallicity distribution per redshift per unit ln Z (Neijssel+19)"""
    mean_z = mu0 * 10 ** (muz * z)
    mu = np.log(mean_z) - 0.5 * sigma**2
    return norm.pdf(ln_z, loc=mu, scale=sigma)

def dp_dlnz_skewed(ln_z, z, mu0=0.0247, muz=-0.0521, omega0=1.1509, omegaz=0.0477, alpha=-1.8801):
    """Skewed log-normal per unit ln Z from Levina+26, TNG100-1 best fit."""
    omega = omega0 * 10 ** (omegaz * z)
    beta = alpha / np.sqrt(1 + alpha**2)
    xi = np.log(mu0 * 10 ** (muz * z) / (2 * norm.cdf(beta * omega))) - omega**2 / 2
    x = (ln_z - xi) / omega
    return 2 / omega * norm.pdf(x) * norm.cdf(alpha * x)


Z_DISTS = {
    "neijssel19": (sfr, dp_dlnz),
    "tng100": (lambda z: sfr(z, a=0.0172, b=1.4425, c=4.5299, d=6.2261), dp_dlnz_skewed),
}

def main(path, out, zdist="neijssel19"):
    sfr_f, met_f = Z_DISTS[zdist]

    with h5py.File(path, "r") as f:
        print("reading DCOs....", flush=True)
        dco = f["BSE_Double_Compact_Objects"]
        seed = dco["SEED"][()]
        bbh = (dco["Stellar_Type(1)"][()] == 14) & (dco["Stellar_Type(2)"][()] == 14)
        bbh &= dco["Merges_Hubble_Time"][()] == 1
        print(f"{bbh.sum()} BBHs selected; reading system parameters...", flush=True)

        # pessimistic CE: drop DCOs that had any optimistic CE (HG donor) and also drop immediate RLOF after CE
        # keep DCOs that never has a CE
        ce = f["BSE_Common_Envelopes"]
        ce_seed = ce["SEED"][()]
        bad_ce = (ce["Optimistic_CE"][()] == 1) | (ce["Immediate_RLOF>CE"][()] == 1)
        bbh &= ~np.isin(seed, ce_seed[bad_ce])

        m_a, m_b = dco["Mass(1)"][()][bbh], dco["Mass(2)"][()][bbh]
        delay = (dco["Time"][()] + dco["Coalescence_Time"][()])[bbh]       # Myr
        w_mix = dco["mixture_weight"][()][bbh]
        bbh_seed = seed[bbh]

        sp = f["BSE_System_Parameters"]
        sys_seed = sp["SEED"][()]
        sys_z = sp["Metallicity@ZAMS(1)"][()]

    # metallicity of each BBH by SEED
    print("matching metallicities by SEED...", flush=True)
    order = np.argsort(sys_seed)
    idx = order[np.searchsorted(sys_seed, bbh_seed, sorter=order)]
    assert np.all(sys_seed[idx] == bbh_seed), "SEED match failed"
    metallicity = sys_z[idx]

    # formation redshift for merging at Z_MERGE
    z_grid = np.linspace(0, Z_FIRST_SF, 20001)
    age_grid = Planck15.age(z_grid).to("Myr").value              # decreasing in z
    t_form = Planck15.age(Z_MERGE).to("Myr").value - delay
    ok = t_form > age_grid[-1]                                    # formed after z = 10
    z_of_age = interp1d(age_grid[::-1], z_grid[::-1])
    z_form = np.full_like(t_form, np.nan)
    z_form[ok] = z_of_age(t_form[ok])
    print("calculating weights...", flush=True)

    # STROOPWAFEL sampling weights
    f_mix = np.where(ok, w_mix, 0.0)
    # SFR at birth
    f_sfr = np.zeros_like(delay); f_sfr[ok] = sfr_f(z_form[ok])
    # metallicity distribution at birth
    f_met = np.zeros_like(delay); f_met[ok] = met_f(np.log(metallicity[ok]), z_form[ok])
    w = f_mix * f_sfr * f_met

    def ess(x):
        """
        Effective sample size, how many independent samples are equivalent to the weighted samples
        """
        x = x[ok]
        return x.sum() ** 2 / (x ** 2).sum()

    print("effective sample size of each factor (out of", ok.sum(), "):")
    print(f"  mixture_weight only        {ess(f_mix):12.0f}")
    print(f"  SFR(z_form) only           {ess(f_sfr):12.0f}")
    print(f"  p(Z | z_form) only         {ess(f_met):12.0f}")
    print(f"  SFR x p(Z)                 {ess(f_sfr * f_met):12.0f}")
    print(f"  all three (final weight)   {ess(w):12.0f}")

    m1, m2 = np.maximum(m_a, m_b), np.minimum(m_a, m_b)
    np.savez(out, m1=m1, q=m2 / m1, w=w, f_mix=f_mix, f_sfr=f_sfr, f_met=f_met,
             metallicity=metallicity, z_form=z_form, delay=delay, z_merge=Z_MERGE, n_bbh=bbh.sum())
    keep = w > 0
    print(f"{bbh.sum()} BBHs after cuts; {keep.sum()} with nonzero weight; "
          f"effective sample size {w.sum()**2 / (w**2).sum():.0f}")
    srt = np.argsort(m1[keep])
    cdf = np.cumsum(w[keep][srt]) / w[keep].sum()
    print("weighted m1 percentiles (5/50/95):", np.interp([0.05, 0.5, 0.95], cdf, m1[keep][srt]).round(1))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "neijssel19")
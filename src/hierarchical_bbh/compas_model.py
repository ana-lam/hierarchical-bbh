"""
A COMPAS mass model
Need a density to evaluate PE samples and injections but COMPAS
gives weighted samples (weight per BBH merging at z=0.2)

First, histogram weighted binaries on a grid (ln m1, q)
Smooth with a binned weighted KDE
Normalize int int p(ln m1, q) d ln m1 dq = 1

"""

import numpy as np
import jax.numpy as jnp
from jax.scipy.special import logsumexp
from scipy.ndimage import gaussian_filter
import jax

jax.config.update("jax_enable_x64", True)

from hierarchical_bbh.config import DATA_DIR, PROJECT_ROOT, COMPAS_DIR
from hierarchical_bbh.population import log_redshift, log_spin_magnitude, log_spin_tilt

M_LOW = 3.0
M_HIGH = 300.0

# create our own binned weighted KDE to make it JAX compatible
# edge
ln_m1_edges = np.linspace(np.log(M_LOW), np.log(M_HIGH), 601)
q_edges = np.linspace(0.0, 1.0, 301)

def weighted_std(x, weights):
    """Compute the weighted standard deviation."""
    average = np.sum(x * weights) / np.sum(weights)
    variance = np.sum(weights * (x - average) ** 2) / np.sum(weights)
    return np.sqrt(variance)

def kde_grid(m1, q, weights, bw_factor=1.0):
    """
    Binned weighted KDE
    """
    keep = (weights > 0) & (m1 >= M_LOW) & (m1 <= M_HIGH) & (q > 0.0) & (q <= 1.0)
    lnm1, q, weights = np.log(m1[keep]), q[keep], weights[keep]

    n_eff = weights.sum() ** 2 / np.sum(weights ** 2)

    h_lnm1 = bw_factor * n_eff ** (-1/6) * weighted_std(lnm1, weights)
    h_q = bw_factor * n_eff ** (-1/6) * weighted_std(q, weights)

    # weighted histogram
    hist, _, _ = np.histogram2d(lnm1, q, bins=[ln_m1_edges, q_edges], weights=weights)

    # Gaussian smoothing
    # ln m1 zero outside of [M_LOW, M_HIGH]
    # q reflect at q=0 and q=1 so no probability outside of [0, 1]
    # truncate=4.0 means we only use 4 sigma of the Gaussian kernel
    d_lnm1, d_q = np.diff(ln_m1_edges)[0], np.diff(q_edges)[0]
    densities = gaussian_filter(hist, sigma=(h_lnm1 / d_lnm1, h_q / d_q),
                                mode=("constant", "reflect"), truncate=4.0)

    # normalize densities in ln m1 and q
    densities /= np.sum(densities) * d_lnm1 * d_q
    info = {
        "n_eff": n_eff,
        "h_lnm1": h_lnm1,
        "h_q": h_q,
        "n_kept": int(keep.sum()),
    }

    return densities, info

# now make bilinear interpoliation of KDE grid, 0 outside of the grid
def make_bilinear(grid, x_edges, y_edges):
    grid = jnp.asarray(grid)
    nx, ny = grid.shape
    # x0 center of first bin
    x0 = x_edges[0] + 0.5 * (x_edges[1] - x_edges[0])
    # dx bin width
    dx = x_edges[1] - x_edges[0]

    y0 = y_edges[0] + 0.5 * (y_edges[1] - y_edges[0])
    dy = y_edges[1] - y_edges[0]

    x_lo = x_edges[0]
    x_hi = x_edges[-1]
    y_lo = y_edges[0]
    y_hi = y_edges[-1]

    def interp(x, y):
        # check if x, y are within the grid
        inside = (x >= x_lo) & (x <= x_hi) & (y >= y_lo) & (y <= y_hi)

        # find the bin indices for x and y
        fx = jnp.clip((x - x0) / dx, 0.0, nx - 1.0) 
        fy = jnp.clip((y - y0) / dy, 0.0, ny - 1.0)

        
        i = jnp.minimum(jnp.floor(fx).astype(jnp.int32), nx - 2)
        j = jnp.minimum(jnp.floor(fy).astype(jnp.int32), ny - 2)

        tx = fx - i
        ty = fy - j

        # bilinear interpolation
        v = ((1-tx) * (1 -ty) * grid[i, j] + tx * (1-ty) * grid[i+1, j]
                + (1-tx)* ty *grid[i, j+1]+ tx * ty * grid[i+1, j+1])

        return jnp.where(inside, v, 0.0)

    return interp

def make_compas_mass_model(name, zdist="tng100", bw_factor=1.0, verbose=True):
    """
    Load COMPAS_data/{name}_{zdist}.npz and make a mass model
    log_p(m1, q): ln p( m1, q) for each Msun, -inf where there are no merging binaries
    """

    compas_data = np.load(COMPAS_DIR / f"{name}_{zdist}.npz")
    densities, info = kde_grid(compas_data["m1"], compas_data["q"], compas_data["w"], bw_factor=bw_factor)
    interp = make_bilinear(densities, ln_m1_edges, q_edges)

    def log_p(m1, q):
        # p(m1, q) = p(ln m1, q)/m1
        lnm1 = jnp.log(m1)
        return jnp.log(interp(lnm1, q)) - lnm1

    info.update(densities = densities, name=name, zdist=zdist, bw_factor=bw_factor)
    if verbose:
        print(f"{name} ({zdist}, bw x{bw_factor}): {info["n_kept"]} BBHs, n_eff={info["n_eff"]:.1f}, "
              f"h_ln m1 = {info['h_lnm1']:.3f} ({100 * np.expm1(info['h_lnm1']):.0f}% in mass), "
              f"h_q = {info['h_q']:.3f}")

    return log_p, info

def marginal_m1(info):
    """
    Compute the marginal distribution of m1 from the COMPAS model
    """
    lnm_c = 0.5 * (ln_m1_edges[1:] + ln_m1_edges[:-1])
    p_lnm = info["densities"].sum(axis=1) * np.diff(q_edges)[0]
    return np.exp(lnm_c), p_lnm/np.exp(lnm_c)


M_MIN_PL = 20.0

# high mass tail component for COMPAS mass models, likely dynamically formed BBHs
# just power law over the whole range of m1
def log_p_high_mass(m1, q, alpha_f, m_min=M_MIN_PL):
    """
    High mass tail component for COMPAS mass models, likely dynamically formed BBHs
    p(m1) ~ m1^-alpha_f for m1 > M_HIGH
    """
    near_1 = jnp.abs(alpha_f - 1.0) < 1e-6
    a = jnp.where(near_1, 2.0, alpha_f)
    log_norm_pl = jnp.log(jnp.abs((M_HIGH ** (1.0 - a) - m_min ** (1.0-a))/ (1-a)))
    log_norm = jnp.where(near_1, jnp.log(jnp.log(M_HIGH / m_min)), log_norm_pl)
    inside = (m1>=m_min) & (m1<=M_HIGH) & (q>0) & (q<=1)

    return jnp.where(inside, -alpha_f * jnp.log(m1)- log_norm, -jnp.inf)

def make_compas_mass_model_with_high_mass(name, zdist="tng100", bw_factor=1.0, m_min=M_MIN_PL):
    """
    Load COMPAS_data/{name}_{zdist}.npz and make a mass model with a high mass tail
    p(m1, q) = (1-eps) p_COMPAS(m1, q) + eps p_high_mass(m1, q | alpha_f)
    """
    log_p_compas, info = make_compas_mass_model(name, zdist=zdist, bw_factor=bw_factor)

    def log_p_pop(samples, p):
        m1, q = samples["mass_1_source"], samples["mass_ratio"]
        log_mass = jnp.logaddexp(jnp.log1p(-p["eps"]) + log_p_compas(m1, q),
                                 jnp.log(p["eps"]) + log_p_high_mass(m1, q, p["alpha_f"], m_min=m_min))
        return (log_mass + log_redshift(samples["redshift"], p) + log_spin_magnitude(samples["a_1"], samples["a_2"], p)
                + log_spin_tilt(samples["cos_tilt_1"], samples["cos_tilt_2"], p))

    info.update(name=name, zdist=zdist, bw_factor=bw_factor, has_high_mass=True)

    return log_p_pop, info
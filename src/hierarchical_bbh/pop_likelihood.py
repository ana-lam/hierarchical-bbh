"""
Let's write the hierarchical population likelihood including selection
effects in JAX!
main reference:https://arxiv.org/abs/1809.02063


Lambda = population hyperparameters
A lot baked in here
L(Lambda) = likelihood of the population hyperparameters given the data

N_det = number of detected events (259)
N_inj = number of injections
N_found = number of found injections
N = expected total number of mergers during observing time
S_i = number of posterior samples per event
i = index over detected events
j = index over posterior samples for each detected event
k = index over found injections
w_k = mixture waits for different runs
p_draw = densities in (m1_source, q, z, a1, a2, cos_tilt_1, cos_tilt_2) space

ln L(Lambda) = sum_i^N_det ln[ (1/S) sum_j ( p_pop(theta_ij | Lambda) / pe_prior(theta_ij) ) ] 
    - [ N_det ln xi(Lambda) ] + const

xi(Lambda) = (1/N_inj) sum_k^N_found w_k *  ( p_pop(theta_k | Lambda) / p_draw(theta_k) )

ln L(Lambda) = sum_i^N_det ln[ (1/S) sum_j ( p_pop(theta_ij | Lambda) / pe_prior(theta_ij) ) ] 
    -  N_det ln [ 1/N_inj sum_k^N_found w_k * (p_pop(theta_k | Lambda) / p_draw(theta_k)) ] + const
"""

# using AI to help me write this code because of JAX
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

from hierarchical_bbh.data import load_pe_data

jax.config.update("jax_enable_x64", True)  # use float64 for better precision

def log_mean_weights(log_weights, mask, n):
    """
    Compute log of the mean of weights, given log_weights and a mask.
    Relevant for 1/N_inj sum_k^N_found w_k * (p_pop(theta_k | Lambda) / p_draw(theta_k))
    and 1/S sum_j ( p_pop(theta_ij | Lambda) / pe_prior(theta_ij) )
    """

    log_weights = jnp.where(mask, log_weights, -jnp.inf)  # set log_weights to -inf where mask is False
    log_n = jnp.log(n)
    log_mean_w = logsumexp(log_weights, axis=-1) - log_n
    log_mean_w2 = logsumexp(2*log_weights, axis=-1) - log_n
    variance = (jnp.exp(log_mean_w2 - 2*log_mean_w) - 1 )/n

    return log_mean_w, variance

pe = load_pe_data()

def hierarchical_log_likelihood(params, log_p_pop, pe, inj):
    """
    ln L(Lambda) = sum_i^N_det ln[ (1/S) sum_j ( p_pop(theta_ij | Lambda) / pe_prior(theta_ij) ) ] 
        -  N_det ln [ 1/N_inj sum_k^N_found w_k * (p_pop(theta_k | Lambda) / p_draw(theta_k)) ] + const
    """

    n_det = pe["log_prior"].shape[0]

    # event term: weights p_pop / pe_prior for every theta_ij
    log_weights_pe = log_p_pop(pe["samples"], params) - pe["log_prior"]  # shape (N_det, S_max)
    n_per_event = pe["mask"].sum(axis=-1) # number of posterior samples per event
    log_L_i, var_i = log_mean_weights(log_weights_pe, pe["mask"], n_per_event) # shape (N_det,)

    # selection term: weights w_k * p_pop / p_draw for every theta_k
    log_weights_inj = log_p_pop(inj["samples"], params) - inj["log_pdraw"] + inj["log_weights"]  # shape (N_found,)
    all_found = jnp.ones_like(log_weights_inj, dtype=bool)  # all saved injections are found
    log_xi, var_xi = log_mean_weights(log_weights_inj, all_found, inj["n_inj"]) # divide by N_inj

    log_L = jnp.sum(log_L_i) - n_det * log_xi
    variance = jnp.sum(var_i) + n_det**2 * var_xi

    return {"log_likelihood": log_L, "log_xi": log_xi,
            "variance": variance, "min_event_neff": jnp.min(1/var_i), # min_event_neff is worst sampled event, how many samples
            "selection_neff": 1/var_xi} # want > 4 * N_det

# function for sampler
def fast_log_likelihood(log_p_pop, pe, inj, max_variance=1.0):
    """
    Returns a fast function to compute ln L for a sampler
    Points with MC variance above max_variance get ln L = -inf
    """
    @jax.jit
    def log_likelihood(params):
        out = hierarchical_log_likelihood(params, log_p_pop, pe, inj)
        bad = ~jnp.isfinite(out["variance"]) | (out["variance"] > max_variance)
        return jnp.where(bad, -jnp.inf, out["log_likelihood"])

    return log_likelihood



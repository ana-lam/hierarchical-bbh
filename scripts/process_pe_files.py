"""
Save posterior samples for each event with likelihood and prior info
"""
import csv
import h5py
import numpy as np
import pandas as pd

from hierarchical_bbh.config import POSTERIORS_DIR, DATA_DIR
from hierarchical_bbh.cosmology import z_max, z_to_dl, ddl_dz, dvc_dz

params = ["mass_1_source", "mass_ratio", "redshift", 
          "a_1", "a_2", "cos_tilt_1", "cos_tilt_2"]

pe_data_summary_path = POSTERIORS_DIR / "pe_data.csv"
pe_data_summary_df = pd.read_csv(pe_data_summary_path).set_index('event')

# open files and return the sample_id (models + data used)
def open_pe_file(event_name):
    row = pe_data_summary_df.loc[event_name]
    return h5py.File(POSTERIORS_DIR / row["key"], "r"), row["sample_id"]

# collect priors used for model

# some events have no analytic priors so fallback on LALInference priors
# default is uniform in component masses unless specified [engine]
LALINF_DISTANCE_FLAGS = ["distance-prior-uniform", "distance-prior-comoving-volume"]
def lalinference_priors(file, model):
    engine = file[model]["config_file"]["engine"]
    flags = [k for k in LALINF_DISTANCE_FLAGS if k in engine]
    if flags:
        raise ValueError(f"non-default LALInference distance prior {flags}; handle by hand")
    return {
        "luminosity_distance": "PowerLaw(alpha=2) [LALInference default]",
        "chirp_mass": "UniformInComponents [LALInference default]",
        "mass_ratio": "UniformInComponents [LALInference default]",
        "model": f"{model} (LALInference engine)",
    }

# ok another issue that I don't really understand but these events are special special
def _get(group, *path):
    """Walk group[path[0]][path[1]]..., returning None if any level is missing."""
    for key in path:
        if not isinstance(group, h5py.Group) or key not in group:
            return None
        group = group[key]
    return group


# waveform runs to prefer when a label stores no prior of its own
PREFERRED = ["IMRPhenomXPHM-SpinTaylor", "IMRPhenomXPHM", "SEOBNRv5PHM", "IMRPhenomXPNR", "SEOBNRv4PHM"]
def ordered_models(file, sample_id):
    """sample_id first (if it exists), then the standard waveform runs, then anything else."""
    groups = [k for k in file if isinstance(file[k], h5py.Group)]
    rank = lambda k: next((i for i, w in enumerate(PREFERRED) if k.split(":")[-1] == w), len(PREFERRED))
    first = [sample_id] if sample_id in file else []
    return first + sorted((k for k in groups if k != sample_id), key=rank)


def collect_priors_for(file, label):
    """Priors for one run: bilby analytic strings, else LALInference config, else None."""
    analytic = _get(file, label, "priors", "analytic")
    if analytic is not None and len(analytic) > 0:
        priors = {k: v[()][0].decode() for k, v in analytic.items()}
        priors["model"] = label
        return priors
    if _get(file, label, "config_file", "engine") is not None:
        return lalinference_priors(file, label)
    return None

def collect_priors(event_name):
    file, sample_id = open_pe_file(event_name)
    with file:
        for label in ordered_models(file, sample_id):
            priors = collect_priors_for(file, label)
            if priors is not None:
                return priors
        labels = {k: list(file[k].keys()) for k in file if isinstance(file[k], h5py.Group)}
    raise KeyError(f"{event_name}: no priors found. Labels: {labels}")

# get the kind of distance prior used for an event
def distance_prior_kind(priors):
    s = priors.get("luminosity_distance", "")
    if "UniformSourceFrame" in s:
        return "source_frame"
    if "UniformComovingVolume" in s:
        return "comoving"
    if "PowerLaw" in s and "alpha=2" in s.replace(" ", ""):
        return "dl2"
    raise ValueError(f"unrecognised distance prior: {s!r}")

def check_mass_prior(priors, event_name):
    mc, q = priors.get("chirp_mass", ""), priors.get("mass_ratio", "")
    if not ("UniformInComponents" in mc and "UniformInComponents" in q):
        print(f"  WARNING {event_name}: mass prior not uniform-in-components:\n  {mc}\n  {q}")

output_path = POSTERIORS_DIR / "pe_samples.h5"

# ln prior forPE in population coordinates (m1_source, q, z, spins)
def log_pe_prior(m1, z, distance_kind):
    # np.log1p(z) = log(1 + z) for numerical stability 
    log_prior = np.log(m1) + 2.0 * np.log1p(z) # uniform in detector m1, m2 means Jacobian factor of m1 * (1 + z)^2 for source frame 
    if distance_kind == "source_frame":
        # uniform in source frame volume
        log_prior += np.log(dvc_dz(z)) - np.log1p(z)
    elif distance_kind == "comoving":
        log_prior += np.log(dvc_dz(z))
    elif distance_kind == "dl2":
        log_prior += 2 * np.log(z_to_dl(z)) + np.log(ddl_dz(z))
    return log_prior


max_samples = 5000 # LVK uses 5000
rng = np.random.default_rng(42) # reproducible random numbers

def run_labels(file):
    """Labels of models runs that have posterior samples."""
    return [k for k in file if isinstance(file[k], h5py.Group) and "posterior_samples" in file[k]]

def _draw(file, label, n):
    """n random samples (without replacement) from one run, as a dict of float arrays."""
    s = file[label]["posterior_samples"]
    idx = np.sort(rng.choice(len(s), size=min(len(s), n), replace=False))
    s = s[()][idx]
    cols = params + ["log_likelihood"]
    return {c: np.asarray(s[c], dtype=float) for c in cols}

def load_event_samples(event_name):
    """Posterior samples for one event, with ln PE prior in population coordinates.

    Uses the run named in pe_data.csv if it exists. Otherwise:
      - if all waveform runs share a distance prior, mix them with equal weight;
      - if they disagree, use the single preferred run (see PREFERRED) with its own prior.
    """
    priors = collect_priors(event_name)  # prior for sample_id (falls back to a sibling run)
    file, sample_id = open_pe_file(event_name)
    with file:
        if sample_id in file:
            runs = [sample_id]
            chunks = [_draw(file, sample_id, max_samples)]
        else:
            runs = run_labels(file)
            run_priors = {r: collect_priors_for(file, r) for r in runs}
            kinds = {r: distance_prior_kind(p) for r, p in run_priors.items() if p is not None}
            if len(set(kinds.values())) == 1:
                # all runs share a prior: build a Mixed posterior with equal weights
                per_run = min(max_samples // len(runs), *(len(file[r]["posterior_samples"]) for r in runs))
                chunks = [_draw(file, r, per_run) for r in runs]
                print(f"  {event_name}: no {sample_id}; mixing {runs} equally ({per_run} each)")
            else:
                # runs disagree on the prior: use the single preferred run, with its own prior
                best = next(r for r in ordered_models(file, sample_id) if r in kinds)
                runs, priors = [best], run_priors[best]
                chunks = [_draw(file, best, max_samples)]
                print(f"  {event_name}: runs disagree on distance prior {kinds}; using {best} only")

    samples = {c: np.concatenate([ch[c] for ch in chunks]) for c in chunks[0]}

    kind = distance_prior_kind(priors)
    check_mass_prior(priors, event_name)
    out = {c: samples[c] for c in params}
    out["log_prior"] = log_pe_prior(out["mass_1_source"], out["redshift"], kind)
    out["log_likelihood"] = samples["log_likelihood"]
    label = runs[0] if len(runs) == 1 else "mixed:" + "+".join(r.split(":")[-1] for r in runs)
    return out, kind, label

# ok now lets run on all events and save 
events = list(pe_data_summary_df.index)
per_event, kinds, models = [], [], []

for event_name in events:
    out, kind, model = load_event_samples(event_name)
    per_event.append(out)
    kinds.append(kind)
    models.append(model)
    print(f"{event_name}: {len(out['mass_1_source'])} samples, distance prior: {kind}, model: {model}")

    keys = per_event[0].keys()
    mask = np.zeros((len(events), max_samples), dtype=bool)
    stacked = {k: np.ones((len(events), max_samples)) for k in keys}

    for i, out in enumerate(per_event):
        n = len(out['mass_1_source'])
        mask[i, :n] = True
        for k in keys:
            stacked[k][i, :n] = out[k]

    with h5py.File(output_path, "w") as f:
        f['events'] = np.array(events, dtype='S')
        f["distance_prior_kind"] = np.array(kinds, dtype='S')
        f["model"] = np.array(models, dtype='S')
        f["mask"] = mask
        for k, v in stacked.items():
            f[k] = v

print(f"Saved {len(events)} events to {output_path};\n"
      f"{int((mask.sum(1) < max_samples).sum())} have < {max_samples} samples")
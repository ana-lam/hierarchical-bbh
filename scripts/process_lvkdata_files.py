"""
Extract the LVK Default-BBH event table and hyperparameter info 
from the GWTC-5.0 popsummary file.
"""
import csv
import h5py
import numpy as np
import os

from hierarchical_bbh.config import LVK_DEFAULT_POPSUMMARY

# path for the LVK popsummary file for the default BBH model
# from https://zenodo.org/records/20292639, unzipped
path = LVK_DEFAULT_POPSUMMARY
with h5py.File(path, "r") as f:
    
    f_dec = lambda a: [x.decode() if isinstance(x, bytes) else str(x) for x in a] # weird byte format, decode
    print("Main keys:", f.keys())
    print("Attributes keys:", f.attrs.keys())


    # events table, sample IDs, and waveforms
    events = f_dec(f.attrs["events"])
    print("Number of events:", len(events)) # should be 267, actually 259 for just BBH
    ids = f_dec(f.attrs["event_sample_IDs"])
    waveforms = f_dec(f.attrs["event_waveforms"])

    # save events, sample IDs, and waveforms to CSV file
    with open("data/bbh_events.csv", "w", newline="") as csvfile:
        w = csv.writer(csvfile, lineterminator="\n")
        w.writerow(["event", "sample_id", "waveform"])
        w.writerows(zip(events, ids, waveforms))
    print(f"{len(events)} events; sample IDs: {sorted(set(ids))}; waveforms: {sorted(set(waveforms))}")
    print("NRSur events:", [e for e, wf in zip(events, waveforms) if wf]) # not default mix waveforms

    # hyperparameters table
    hyperparameters = f_dec(f.attrs["hyperparameters"])
    def samples(group):
        if group in f and "hyperparameter_samples" in f[group]:
            s = np.asarray(f[group]["hyperparameter_samples"][()])
            return s.T if s.shape[0] == len(hyperparameters) else s

    # grab the posterior and prior samples
    post, prior = samples("posterior"), samples("prior")
    print(f"\n{'param':14s} {'median':>9s} {'5%':>9s} {'95%':>9s}   prior range")

    # compute and print median and 5th/95th percentile interval for each hyperparameter
    for i, h in enumerate(hyperparameters):
        # this is the log Bayes factor and variance for each event
        if h.startswith("ln_bf_") or h.startswith("var_"):
            continue
        line = f"{h:14s}"
        if post is not None:
            q = np.nanpercentile(post[:, i], [50, 5, 95])
            line += f" {q[0]:9.3f} {q[1]:9.3f} {q[2]:9.3f}"
        if prior is not None:
            line += f"   [{np.nanmin(prior[:, i]):.3g}, {np.nanmax(prior[:, i]):.3g}]"
        print(line)

    # save posterior samples to CSV file
    os.makedirs("data/lvk", exist_ok=True)
    # skip Bayes factor and variance columns for each event because there are so many
    cols = [i for i, h in enumerate(hyperparameters) if not h.startswith(("ln_bf_", "var_"))]
    with open("data/lvk/default_bbh_hyperposterior.csv", "w", newline="") as csvfile:
        w = csv.writer(csvfile, lineterminator="\n")
        w.writerow([hyperparameters[i] for i in cols])
        w.writerows(post[:, cols])
    print(f"saved {post.shape[0]} samples x {len(cols)} params")

    # save the rates on grids to a npz file
    grids = {}
    for p, g in f["posterior/rates_on_grids"].items():
        grids[f"{p}_positions"] = g["positions"][()].ravel()
        grids[f"{p}_rates"] = g["rates"][()]
    np.savez_compressed("data/lvk/default_bbh_rates_on_grids.npz", **grids)
    print("saved rates_on_grids:", list(f["posterior/rates_on_grids"].keys()))
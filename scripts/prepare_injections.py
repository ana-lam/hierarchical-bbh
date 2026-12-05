"""
Prepare injection data for hierarchical black hole mergers
Take GWTC-5.0 injections and keep found injections and save
probabilty density of injections in the space of the parameters
"""
import numpy as np
import h5py

from hierarchical_bbh.config import INJECTIONS_DIR, INJECTION_FILE, DATA_DIR

FAR_THRESHOLD = 1.0 # injection found if FAR < 1.0 per year
SNR_THRESHOLD = 10.0 # injection found if SNR > 10

with h5py.File(INJECTION_FILE, "r") as f:
    events = f["events"]
    # search pipelines for each run
    search_pipelines = [s.decode() if isinstance(s, bytes) else str(s) for s in f.attrs["searches"]]
    print("search pipelines:", search_pipelines)


    # take the minimum FAR across all search pipelines for each injection
    far = np.min([events[f"{s}_far"][:] for s in search_pipelines], axis=0)
    snr = events["semianalytic_observed_phase_maximized_snr_net"][:] # only relevant for O1 and O2
    found = (snr > SNR_THRESHOLD) | (far < FAR_THRESHOLD)

    found_events_props = lambda k: events[k][found]
    m1 = found_events_props("mass1_source")
    m2 = found_events_props("mass2_source")
    z = found_events_props("redshift")
    a1 = found_events_props("spin1_magnitude")
    a2 = found_events_props("spin2_magnitude")
    theta1 = found_events_props("spin1_polar_angle")
    theta2 = found_events_props("spin2_polar_angle")
    phi1 = found_events_props("spin1_azimuthal_angle")
    phi2 = found_events_props("spin2_azimuthal_angle")

    # grab lnpdraw which is the log probability density of the injections in the space 
    # of (m1, m2, z, a1, a2, theta1, theta2, phi1, phi2) 
    # if lnpdraw is big then the injection is in a region of high probability density
    lnpdraw_tag = ("lnpdraw_mass1_source_mass2_source_redshift_spin1_magnitude_spin1_polar_angle_"
               "spin1_azimuthal_angle_spin2_magnitude_spin2_polar_angle_spin2_azimuthal_angle")
    lnpdraw = found_events_props(lnpdraw_tag)
    ts = found_events_props("time_geocenter")
    weights = found_events_props("weights")
    n_stored = len(found)
    n_found = np.sum(found)

    n_gen = f.attrs["total_generated"]
    total_time = f.attrs["total_analysis_time"] / (60 * 60 * 24 * 365.25) # years
    print(f"total_generated = {n_gen:.4g}   total_analysis_time = {total_time:.3f} yr")
    print(f"Found {n_found} out of {n_stored} injections with FAR < {FAR_THRESHOLD} per year or SNR > {SNR_THRESHOLD}")


    # the LVK results/pop model are in units per (m1, q, z, a1, a2, cos(theta1), cos(theta2))
    # but this file is in units per (m1, m2, z, a1, theta1, phi1, a2, theta2, phi2)
    q = m2 / m1
    cos_theta1 = np.cos(theta1)
    cos_theta2 = np.cos(theta2)

    # compute the log probability density in new units
    logpdraw = lnpdraw + np.log(m1) - np.log(np.sin(theta1)) - np.log(np.sin(theta2)) + 2 * np.log(2*np.pi)

    # save the found injections to a npz file
    # define runs for O3a, O3b, O4a, O4b
    RUNS = {"O3a": (1238166018, 1253977218), "O3b": (1256655618, 1269363618),
        "O4a": (1368975618, 1389456018), "O4b": (1396969218, 1422118818)}
    in_run = np.zeros(len(ts), dtype=bool)
    for name, (t0, t1) in RUNS.items():
        sel = (ts >= t0) & (ts < t1)
        in_run |= sel
        print(f"{name}: {np.sum(sel)} injections found in [{t0}, {t1}]")

    print(f"O1+O2 (semianalytic): {(~in_run).sum()}")

    for name, x in [("m1", m1), ("m2", m2), ("q", q), ("z", z), ("a1", a1), ("a2", a2),
                    ("cos_theta1", cos_theta1), ("cos_theta2", cos_theta2), ("logpdraw", logpdraw), ("weights", weights)]:
        print(f"{name}: min = {np.min(x):.4g}, max = {np.max(x):.4g}, mean = {np.mean(x):.4g}")

    # N_eff is the estimated number of injections given the weights, effective number of injections
    n_eff_uniform = weights.sum() ** 2 / (weights ** 2).sum()
    print(f"effective number of found injections (weights only): {n_eff_uniform:.3g}")

    np.savez_compressed(
        DATA_DIR / "injections_found.npz",
        mass1_source=m1, mass_ratio=q, redshift=z, a1=a1, a2=a2,
        cos_theta1=cos_theta1, cos_theta2=cos_theta2, logpdraw=logpdraw, weights=weights,
        n_found=n_found, n_generated=n_gen, total_analysis_time=total_time
    )

    print("Saved found injections to data/injections_found.npz")










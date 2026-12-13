from pathlib import Path

# paths for easy import
# repo root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# data paths
DATA_DIR = PROJECT_ROOT / "data"
POSTERIORS_DIR = DATA_DIR / "posteriors"
INJECTIONS_DIR = DATA_DIR / "injections"
POPULATION_DIR = DATA_DIR / "population"
COMPAS_DIR = PROJECT_ROOT / "COMPAS_data"

# LVK pop summary path
LVK_DEFAULT_POPSUMMARY = (
    POPULATION_DIR / "popsummary_files"
    / "gwtc5_updated_default_mmax_mass_TwoPeakBrokenPowerLawSmoothedMassDistribution_redshift_"
      "PowerLawRedshift_magnitude_iid_spin_magnitude_gaussian_tilt_iid_spin_orientation_popsummary_result.h5"
)

INJECTION_FILE = (
    INJECTIONS_DIR / "mixture-semi_o1_o2-real_o3_o4a_o4b-polar_spins_20260410130052UTC-clipped.hdf"
)
"""
Cosmology functions
"""
import numpy as np
import astropy.units as u
from astropy.cosmology import Planck15

z_max = 100.0 # maximum redshift for cosmology calculations
z_grid = np.concatenate([[0.0], np.logspace(-6, np.log10(z_max), 5000)])

comoving_distance = Planck15.comoving_distance(z_grid).to_value(u.Mpc)
hubble_distance = Planck15.hubble_distance.to_value(u.Mpc)
luminosity_distance_grid = (1 + z_grid) * comoving_distance
# d(luminosity_distance)/dz = d(comoving_distance)/dz + (1 + z) * d(hubble_distance)/dz
luminosity_distance_per_z = comoving_distance + (1 + z_grid) * hubble_distance / Planck15.efunc(z_grid)
cubic_volume_per_z = 4 * np.pi * Planck15.differential_comoving_volume(z_grid).to_value(u.Gpc**3 / u.sr)

def z_to_dl(z):
    """
    Convert redshift to luminosity distance in Mpc
    """
    return np.interp(z, z_grid, luminosity_distance_grid)

def ddl_dz(z):
    """
    Compute d(luminosity_distance)/dz in Mpc
    """
    return np.interp(z, z_grid, luminosity_distance_per_z)

def dvc_dz(z):
    """
    Compute d(comoving_volume)/dz in Mpc^3
    """
    return np.interp(z, z_grid, cubic_volume_per_z)



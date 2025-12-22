# -*- coding: utf-8 -*-
"""
Transfer Function Framework for Woofer and Mid-Range Drivers

This module handles calculation, storage, and loading of transfer functions
that convert supplier measurements to in-house installed measurements.
Similar to tweeter transfer function (Fernfeld/Messbox).
"""

import numpy as np
import os
import warnings
from scipy.interpolate import interp1d
import pickle


def calculate_transfer_function(output_pressure, input_pressure):
    """
    Calculate the transfer function from input to output sound pressure arrays.
    
    Transfer = output / input
    This converts measurements from one setup (supplier) to another (in-house installed).
    
    Parameters
    ----------
    output_pressure : array_like
        The measured output sound pressure (in-house installed measurement).
    input_pressure : array_like
        The reference/input sound pressure (supplier measurement).
    
    Returns
    -------
    H : np.ndarray
        The transfer function (output/input), same shape as inputs.
        np.nan where input_pressure is zero.
    """
    output_pressure = np.asarray(output_pressure)
    input_pressure = np.asarray(input_pressure)
    
    if output_pressure.shape != input_pressure.shape:
        raise ValueError('Input and output pressures must have the same shape.')
    
    # Calculate transfer function with handling for division by zero
    H = np.full_like(output_pressure, np.nan, dtype=float)
    nonzero_mask = input_pressure != 0
    H[nonzero_mask] = output_pressure[nonzero_mask] / input_pressure[nonzero_mask]
    
    if not np.all(nonzero_mask):
        warnings.warn("Division by zero occurred in calculate_transfer_function.")
    
    return H


def calculate_transfer_function_from_frequency_response(
    in_house_freqs, in_house_amplitude_db,
    supplier_freqs, supplier_amplitude_db,
    target_freqs=None
):
    """
    Calculate transfer function from frequency response data (dB SPL).
    
    Converts dB SPL to linear pressure, calculates transfer function,
    and optionally interpolates to target frequency grid.
    
    Parameters
    ----------
    in_house_freqs : np.ndarray
        Frequency axis for in-house installed measurement (Hz)
    in_house_amplitude_db : np.ndarray
        Amplitude in dB SPL for in-house installed measurement
    supplier_freqs : np.ndarray
        Frequency axis for supplier measurement (Hz)
    supplier_amplitude_db : np.ndarray
        Amplitude in dB SPL for supplier measurement
    target_freqs : np.ndarray, optional
        Target frequency grid for interpolation (Hz). If None, uses common range.
    
    Returns
    -------
    transfer_freqs : np.ndarray
        Frequency axis for transfer function
    transfer_function : np.ndarray
        Transfer function (linear, not dB)
    """
    p0 = 2e-5  # Reference pressure in Pa
    
    # Convert dB to linear pressure
    in_house_pressure = p0 * 10 ** (in_house_amplitude_db / 20)
    supplier_pressure = p0 * 10 ** (supplier_amplitude_db / 20)
    
    # Find common frequency range
    freq_min = max(in_house_freqs.min(), supplier_freqs.min())
    freq_max = min(in_house_freqs.max(), supplier_freqs.max())
    
    if target_freqs is None:
        # Create common frequency grid
        common_freqs = np.logspace(
            np.log10(freq_min), np.log10(freq_max), 
            max(len(in_house_freqs), len(supplier_freqs))
        )
    else:
        common_freqs = target_freqs
    
    # Interpolate both to common frequency grid
    interp_in_house = interp1d(
        in_house_freqs, in_house_pressure,
        kind='linear', bounds_error=False, fill_value='extrapolate'
    )
    interp_supplier = interp1d(
        supplier_freqs, supplier_pressure,
        kind='linear', bounds_error=False, fill_value='extrapolate'
    )
    
    in_house_interp = interp_in_house(common_freqs)
    supplier_interp = interp_supplier(common_freqs)
    
    # Calculate transfer function
    transfer_function = calculate_transfer_function(in_house_interp, supplier_interp)
    
    return common_freqs, transfer_function


def save_transfer_function(freqs, transfer_function, filepath, driver_type='woofer'):
    """
    Save transfer function to file for later use.
    
    Parameters
    ----------
    freqs : np.ndarray
        Frequency axis (Hz)
    transfer_function : np.ndarray
        Transfer function values
    filepath : str
        Path to save file (.pkl or .npz)
    driver_type : str
        Type of driver ('woofer' or 'mid')
    """
    os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
    
    if filepath.endswith('.pkl'):
        data = {
            'frequencies': freqs,
            'transfer_function': transfer_function,
            'driver_type': driver_type
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
    elif filepath.endswith('.npz'):
        np.savez(filepath, frequencies=freqs, transfer_function=transfer_function, driver_type=driver_type)
    else:
        # Default to .pkl
        filepath = filepath + '.pkl' if not filepath.endswith('.pkl') else filepath
        data = {
            'frequencies': freqs,
            'transfer_function': transfer_function,
            'driver_type': driver_type
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
    
    print(f"✅ Saved transfer function to {filepath}")


def load_transfer_function(filepath):
    """
    Load transfer function from file.
    
    Parameters
    ----------
    filepath : str
        Path to transfer function file (.pkl or .npz)
    
    Returns
    -------
    freqs : np.ndarray
        Frequency axis (Hz)
    transfer_function : np.ndarray
        Transfer function values
    driver_type : str
        Type of driver
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Transfer function file not found: {filepath}")
    
    if filepath.endswith('.pkl'):
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        freqs = data['frequencies']
        transfer_function = data['transfer_function']
        driver_type = data.get('driver_type', 'unknown')
    elif filepath.endswith('.npz'):
        data = np.load(filepath)
        freqs = data['frequencies']
        transfer_function = data['transfer_function']
        driver_type = str(data.get('driver_type', 'unknown'))
    else:
        raise ValueError(f"Unsupported file format: {filepath}. Use .pkl or .npz")
    
    print(f"✅ Loaded transfer function from {filepath} (driver: {driver_type})")
    return freqs, transfer_function, driver_type


def interpolate_transfer_function(freqs, transfer_function, target_freqs):
    """
    Interpolate transfer function to target frequency grid.
    
    Parameters
    ----------
    freqs : np.ndarray
        Original frequency axis (Hz)
    transfer_function : np.ndarray
        Transfer function values
    target_freqs : np.ndarray
        Target frequency grid (Hz)
    
    Returns
    -------
    transfer_interp : np.ndarray
        Interpolated transfer function on target_freqs
    """
    # Remove NaN values before interpolation
    valid_mask = ~np.isnan(transfer_function)
    freqs_valid = freqs[valid_mask]
    transfer_valid = transfer_function[valid_mask]
    
    if len(freqs_valid) == 0:
        raise ValueError("No valid transfer function data for interpolation")
    
    # Interpolate (use edge values for extrapolation)
    interp_func = interp1d(
        freqs_valid, transfer_valid,
        kind='linear', bounds_error=False,
        fill_value=(transfer_valid[0], transfer_valid[-1])
    )
    
    transfer_interp = interp_func(target_freqs)
    
    return transfer_interp


def apply_transfer_function(supplier_freqs, supplier_amplitude_db, transfer_freqs, transfer_function):
    """
    Apply transfer function to supplier measurement to get in-house equivalent.
    
    Parameters
    ----------
    supplier_freqs : np.ndarray
        Frequency axis of supplier measurement (Hz)
    supplier_amplitude_db : np.ndarray
        Amplitude in dB SPL of supplier measurement
    transfer_freqs : np.ndarray
        Frequency axis of transfer function (Hz)
    transfer_function : np.ndarray
        Transfer function values (linear)
    
    Returns
    -------
    in_house_freqs : np.ndarray
        Frequency axis of result (Hz)
    in_house_amplitude_db : np.ndarray
        Amplitude in dB SPL of in-house equivalent measurement
    """
    p0 = 2e-5  # Reference pressure
    
    # Convert supplier measurement to linear pressure
    supplier_pressure = p0 * 10 ** (supplier_amplitude_db / 20)
    
    # Interpolate transfer function to supplier frequency grid
    transfer_interp = interpolate_transfer_function(
        transfer_freqs, transfer_function, supplier_freqs
    )
    
    # Apply transfer function: in_house = supplier * transfer
    in_house_pressure = supplier_pressure * transfer_interp
    
    # Convert back to dB SPL
    in_house_amplitude_db = 20 * np.log10(in_house_pressure / p0 + 1e-12)
    
    return supplier_freqs, in_house_amplitude_db


def get_transfer_function_path(driver_type, base_directory=None):
    """
    Get standard path for transfer function file.
    
    Parameters
    ----------
    driver_type : str
        'woofer' or 'mid'
    base_directory : str, optional
        Base directory for transfer functions. If None, uses current directory.
    
    Returns
    -------
    filepath : str
        Standard path to transfer function file
    """
    if base_directory is None:
        base_directory = os.path.join(os.getcwd(), 'transfer_functions')
    
    os.makedirs(base_directory, exist_ok=True)
    
    filename = f'transfer_function_{driver_type}.pkl'
    return os.path.join(base_directory, filename)


# Placeholder functions for when measurements are available
def calculate_woofer_transfer_function(
    in_house_measurement_path,
    supplier_measurement_path,
    output_path=None
):
    """
    Calculate and save woofer transfer function from measurements.
    
    This function will be used when in-house installed measurements are available.
    
    Parameters
    ----------
    in_house_measurement_path : str
        Path to in-house installed measurement file (format TBD)
    supplier_measurement_path : str
        Path to supplier measurement file (Klippel TXT format)
    output_path : str, optional
        Path to save transfer function. If None, uses standard location.
    
    Returns
    -------
    freqs : np.ndarray
        Frequency axis
    transfer_function : np.ndarray
        Transfer function
    """
    # TODO: Implement when measurement format is known
    # This is a placeholder structure
    raise NotImplementedError(
        "This function will be implemented when in-house measurements are available. "
        "Expected: Read in-house measurement, read supplier measurement, "
        "calculate transfer function, save to file."
    )


def calculate_mid_transfer_function(
    in_house_measurement_path,
    supplier_measurement_path,
    output_path=None
):
    """
    Calculate and save mid-range transfer function from measurements.
    
    This function will be used when in-house installed measurements are available.
    
    Parameters
    ----------
    in_house_measurement_path : str
        Path to in-house installed measurement file (format TBD)
    supplier_measurement_path : str
        Path to supplier measurement file (Klippel TXT format)
    output_path : str, optional
        Path to save transfer function. If None, uses standard location.
    
    Returns
    -------
    freqs : np.ndarray
        Frequency axis
    transfer_function : np.ndarray
        Transfer function
    """
    # TODO: Implement when measurement format is known
    # This is a placeholder structure
    raise NotImplementedError(
        "This function will be implemented when in-house measurements are available. "
        "Expected: Read in-house measurement, read supplier measurement, "
        "calculate transfer function, save to file."
    )


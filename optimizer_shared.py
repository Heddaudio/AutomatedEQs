# -*- coding: utf-8 -*-
"""
Shared optimization functions for tweeter, mid-range, and woofer drivers.
Extracted from Optimization_fasterExecution_V4.py for reusability.
"""

import numpy as np
import pandas as pd
import os
from scipy.signal import lfilter, freqz
from scipy.optimize import differential_evolution, minimize
from scipy.interpolate import interp1d
import warnings
from datetime import datetime
try:
    import openpyxl
    from openpyxl import load_workbook, Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    OPENPYXL_AVAILABLE = True
except ImportError:
    OPENPYXL_AVAILABLE = False
    warnings.warn("openpyxl not installed. Excel database functions will not work.")


def smooth_spectrum_db(spectrum_db, freqs, smoothing_fraction=1/3):
    """
    Fast fractional-octave smoothing (vectorized, no quality loss).
    """
    spectrum_db = np.asarray(spectrum_db)
    freqs = np.asarray(freqs)
    N = len(freqs)

    if N != len(spectrum_db):
        raise ValueError("Spectrum and frequency arrays must be the same length.")

    smoothed = np.empty_like(spectrum_db)

    # Precompute log-frequencies for efficient search
    log_freqs = np.log(freqs + 1e-20)  # add epsilon to avoid log(0)
    bandwidth = np.log(2) * smoothing_fraction

    for i, log_fi in enumerate(log_freqs):
        if freqs[i] <= 0:
            smoothed[i] = spectrum_db[i]
            continue

        log_f_low = log_fi - bandwidth / 2
        log_f_high = log_fi + bandwidth / 2

        idx_low = np.searchsorted(log_freqs, log_f_low, side='left')
        idx_high = np.searchsorted(log_freqs, log_f_high, side='right')

        # Calculate mean in this window
        smoothed[i] = np.mean(spectrum_db[idx_low:idx_high]) if idx_high > idx_low else spectrum_db[i]

    return smoothed


def peaking_eq_biquad_constQ(Q, fc, G, fs):
    """
    Calculate biquad filter coefficients for a peaking EQ with constant Q.
    """
    A = 10 ** (G / 40)
    omega0 = 2 * np.pi * fc / fs
    alpha = np.sin(omega0) / (2 * Q) * np.sqrt(A + 1/A)
    b0 = 1 + alpha * A
    b1 = -2 * np.cos(omega0)
    b2 = 1 - alpha * A
    a0 = 1 + alpha / A
    a1 = -2 * np.cos(omega0)
    a2 = 1 - alpha / A
    b = np.array([b0, b1, b2]) / a0
    a = np.array([1.0, a1 / a0, a2 / a0])
    return b, a


def errorFunctionGain(G, measured, target):
    """Error function for gain optimization."""
    return np.linalg.norm((measured + G) - target)


def optimizeGain_short(Amplitude, impulse, freqs, lowerFreq, upperFreq, smoothTarget):
    """
    Optimizes a scalar gain to align InputFunction with a target function over a frequency range.

    Parameters:
        Amplitude (np.ndarray): The measured or simulated SPL (in dB).
        impulse: Impulse response (can be None if not available).
        freqs (np.ndarray): Frequency axis corresponding to InputFunction.
        lowerFreq (float): Lower bound of frequency range for gain optimization.
        upperFreq (float): Upper bound of frequency range.
        smoothTarget (np.ndarray): Smoothed target SPL (in dB), same shape as InputFunction.

    Returns:
        optimizedGain (float): Optimal gain (in dB).
        adjustedFilter (np.ndarray): InputFunction after gain adjustment.
        optimizedImpulse: Adjusted impulse (None if impulse was None).
    """
    # Create frequency mask and filter out NaN values
    freqMask = (freqs >= lowerFreq) & (freqs <= upperFreq)
    validMask = ~(np.isnan(Amplitude) | np.isnan(smoothTarget))
    combinedMask = freqMask & validMask
    
    if not np.any(combinedMask):
        print(f"⚠️  Warning: No valid data points in frequency range {lowerFreq}-{upperFreq} Hz")
        return 0.0, Amplitude, None
    
    measured = Amplitude[combinedMask]
    target = smoothTarget[combinedMask]

    result = minimize(lambda G: errorFunctionGain(G, measured, target), x0=[0], tol=1e-6)
    optimizedGain = result.x[0]
    adjustedFilter = Amplitude + optimizedGain

    if impulse is not None:
        gain_lin = 10 ** (optimizedGain / 20)
        optimizedImpulse = impulse * gain_lin
    else:
        optimizedImpulse = None

    return optimizedGain, adjustedFilter, optimizedImpulse


def optimizeFilterSimple_DE_freqdomain(
        lowerFreq, upperFreq, measured_amplitude_db, smoothTarget, f, fs, p0,
        Q_bounds=(0.01, 3), G_bounds=(-12, 12), maxiter=300):
    """
    Frequency-domain filter optimizer using Differential Evolution.
    Works without impulse response data - directly optimizes frequency response.
    
    Parameters:
        lowerFreq, upperFreq: Frequency band for optimization
        measured_amplitude_db: Current measured amplitude in dB (same length as f)
        smoothTarget: Target amplitude in dB (same length as f)
        f: Frequency axis
        fs: Sampling frequency (for filter design)
        p0: Reference pressure
        Q_bounds: Tuple (Q_min, Q_max) for Q parameter bounds
        G_bounds: Tuple (G_min, G_max) for gain bounds in dB
        maxiter: Maximum iterations for DE
    
    Returns:
        optimizedParams: (Q, fc, G)
        filteredAmp: Filtered amplitude in dB
        smoothFilteredAmp: Smoothed filtered amplitude in dB
    """
    # Only optimize in the specified frequency band
    band_mask = (f >= lowerFreq) & (f <= upperFreq)
    target_band = smoothTarget[band_mask]
    measured_band = measured_amplitude_db[band_mask]
    
    bounds = [
        Q_bounds,                    # Q: typical usable range for parametric EQs
        (lowerFreq, upperFreq),      # Center frequency
        G_bounds                     # Gain in dB
    ]

    def cost(params):
        Q, fc, G = params
        b, a = peaking_eq_biquad_constQ(Q, fc, G, fs)
        
        # Calculate frequency response of filter
        w, h = freqz(b, a, worN=len(f), fs=fs)
        filter_response_db = 20 * np.log10(np.abs(h) + 1e-12)
        
        # Apply filter to measured response (additive in dB domain)
        filtered_response = measured_amplitude_db + filter_response_db
        
        # Calculate error in the band
        error = filtered_response[band_mask] - target_band
        mean_error = np.mean(np.abs(error))
        
        return mean_error

    # Differential Evolution global optimizer
    result = differential_evolution(
        cost, bounds, strategy='best1bin', tol=1e-2, maxiter=maxiter, 
        polish=True, workers=1, popsize=50
    )
    optimizedParams = result.x

    # Get final filtered amplitude
    Q, fc, G = optimizedParams
    b, a = peaking_eq_biquad_constQ(Q, fc, G, fs)
    w, h = freqz(b, a, worN=len(f), fs=fs)
    filter_response_db = 20 * np.log10(np.abs(h) + 1e-12)
    filteredAmp = measured_amplitude_db + filter_response_db
    smoothFilteredAmp = smooth_spectrum_db(filteredAmp, f, 1/3)

    return optimizedParams, filteredAmp, smoothFilteredAmp


def optimizeFilterSimple_DE(
        lowerFreq, upperFreq, Transfer, firstImpulse, smoothTarget, f, fs, p0,
        n_fft=None, maxiter=300):
    """
    Time-domain filter optimizer using Differential Evolution (requires impulse response).
    Returns: filter parameters (Q, fc, G), unsmoothed amplitude, and filtered impulse.
    """
    from scipy.signal import lfilter
    
    if n_fft is None:
        n_fft = len(firstImpulse)

    # Only optimize in the specified frequency band
    band_mask = (f >= lowerFreq) & (f <= upperFreq)
    target_band = smoothTarget[band_mask]
    bounds = [
        (0.01, 3),             # Q: typical usable range for parametric EQs
        (lowerFreq, upperFreq),# Center frequency
        (-12, 12)              # Gain in dB
    ]

    def cost(params):
        Q, fc, G = params
        b, a = peaking_eq_biquad_constQ(Q, fc, G, fs)
        filteredImp = lfilter(b, a, firstImpulse)
        
        # Transform to frequency domain
        spectrum = np.fft.rfft(filteredImp, n=n_fft, norm="forward")
        Amp = np.abs(spectrum)
        AmpFilter = Amp * Transfer
        filteredAmp = 20 * np.log10(AmpFilter / p0 + 1e-12)
        
        # Trim to frequency axis length
        filteredAmp = filteredAmp[:len(f)]
        error = filteredAmp[band_mask] - target_band
        mean_error = np.mean(np.abs(error))
        return mean_error

    # Differential Evolution global optimizer
    result = differential_evolution(
        cost, bounds, strategy='best1bin', tol=1e-2, maxiter=maxiter, 
        polish=True, workers=1, popsize=50
    )
    optimizedParams = result.x

    # Get final filtered impulse and amplitude
    b, a = peaking_eq_biquad_constQ(*optimizedParams, fs)
    filteredImpulse = lfilter(b, a, firstImpulse)
    
    # Transform to frequency domain
    spectrum = np.fft.rfft(filteredImpulse, n=n_fft, norm="forward")
    Amp = np.abs(spectrum)
    AmpFilter = Amp * Transfer
    filteredAmp = 20 * np.log10(AmpFilter / p0 + 1e-12)
    
    smoothedAmp = smooth_spectrum_db(filteredAmp, f, 1/3)
    trimFilteredAmp = filteredAmp[:len(f)]
    trimSmoothedAmp = smoothedAmp[:len(f)]

    return optimizedParams, trimFilteredAmp, trimSmoothedAmp, filteredImpulse.copy()


def read_klippel_frequency_response(filepath):
    """
    Reads a single Klippel frequency response TXT file.
    
    File format:
    - Row 1: Frequency header (频率[Hz]) followed by tab-separated frequency values
    - Row 2: Amplitude header (声压[dB]_...) followed by tab-separated dB values
    - Row 3: Empty
    
    Parameters:
        filepath (str): Full path to the .txt file
    
    Returns:
        freqs (np.ndarray): Frequency values in Hz
        amplitude (np.ndarray): Amplitude values in dB SPL
    """
    try:
        # Read the file with tab separator, UTF-8 encoding
        df = pd.read_csv(filepath, sep='\t', header=None, encoding='utf-8')
        
        # First row: frequencies (skip first column which is header)
        freq_row = df.iloc[0, 1:].dropna().astype(float).values
        
        # Second row: amplitudes in dB (skip first column which is header)
        amp_row = df.iloc[1, 1:].dropna().astype(float).values
        
        # Ensure same length
        min_len = min(len(freq_row), len(amp_row))
        freq_row = freq_row[:min_len]
        amp_row = amp_row[:min_len]
        
        return freq_row, amp_row
        
    except Exception as e:
        raise ValueError(f"Error reading file {filepath}: {e}")


def read_klippel_frequency_response_directory(directory, num_files=None):
    """
    Reads multiple Klippel frequency response files from a directory.
    
    Parameters:
        directory (str): Path to directory containing .txt files
        num_files (int): Number of files to read (None = all files)
    
    Returns:
        freqs_list (list): List of frequency arrays (one per file)
        amplitude_list (list): List of amplitude arrays in dB (one per file)
        filenames (list): List of filenames that were read
    """
    files = sorted([
        f for f in os.listdir(directory)
        if os.path.isfile(os.path.join(directory, f)) and f.lower().endswith('.txt')
    ])
    
    # Limit to num_files if specified
    if num_files is not None:
        files = files[:num_files]
    
    freqs_list = []
    amplitude_list = []
    filenames = []
    
    for filename in files:
        filepath = os.path.join(directory, filename)
        try:
            freqs, amplitude = read_klippel_frequency_response(filepath)
            freqs_list.append(freqs)
            amplitude_list.append(amplitude)
            filenames.append(filename)
            print(f"✅ Read: {filename} ({len(freqs)} frequency points)")
        except Exception as e:
            print(f"❌ Error reading {filename}: {e}")
    
    if len(freqs_list) == 0:
        raise ValueError("No valid frequency response files were read.")
    
    return freqs_list, amplitude_list, filenames


def interpolate_to_high_resolution(freqs_list, amplitude_list, target_freqs):
    """
    Interpolate sparse frequency response data to high-resolution frequency grid.
    
    Parameters:
        freqs_list: List of frequency arrays (one per measurement)
        amplitude_list: List of amplitude arrays (one per measurement)
        target_freqs: Target frequency grid (high resolution)
    
    Returns:
        amplitude_interp_list: List of interpolated amplitude arrays
    """
    amplitude_interp_list = []
    
    for i, (freqs, amplitude) in enumerate(zip(freqs_list, amplitude_list)):
        # Remove any NaN values before interpolation
        valid_mask = ~(np.isnan(freqs) | np.isnan(amplitude))
        freqs_clean = freqs[valid_mask]
        amplitude_clean = amplitude[valid_mask]
        
        if len(freqs_clean) == 0:
            print(f"⚠️  Warning: Measurement {i+1} has no valid data points")
            amplitude_interp = np.full_like(target_freqs, np.nan)
            amplitude_interp_list.append(amplitude_interp)
            continue
        
        # Interpolate to target frequency grid
        # Use edge values for frequencies outside the original range (extrapolation)
        interp_func = interp1d(
            freqs_clean, amplitude_clean, kind='linear', 
            bounds_error=False, 
            fill_value=(amplitude_clean[0], amplitude_clean[-1])
        )
        amplitude_interp = interp_func(target_freqs)
        amplitude_interp_list.append(amplitude_interp)
    
    return amplitude_interp_list


def read_woofer_txt_frequency_response(filepath):
    """
    Reads frequency response measurement for a woofer from a Klippel TXT file.
    
    TXT file format:
    - Row 1: Frequency values (tab-separated, comma as decimal separator)
    - Row 2: SPL values in dB (tab-separated, comma as decimal separator)
    - Row 3: Empty (optional)
    - Frequencies are sorted from lowest to highest
    
    Parameters:
        filepath (str): Full path to the TXT file
    
    Returns:
        freqs (np.ndarray): Frequency values in Hz, sorted from lowest to highest
        amplitude (np.ndarray): Amplitude values in dB SPL, corresponding to sorted frequencies
    """
    try:
        # Read TXT file with tab separator
        # Handle comma as decimal separator (European format)
        df = pd.read_csv(filepath, sep='\t', header=None, decimal=',', encoding='utf-8')
        
        # First row: frequencies
        freqs_raw = df.iloc[0, :].dropna().astype(float).values
        
        # Second row: SPL values
        spl_raw = df.iloc[1, :].dropna().astype(float).values
        
        # Ensure same length
        min_len = min(len(freqs_raw), len(spl_raw))
        freqs = freqs_raw[:min_len]
        spl = spl_raw[:min_len]
        
        if len(freqs) == 0:
            raise ValueError("No valid data points found in TXT file")
        
        # Remove any NaN or invalid values
        valid_mask = ~(np.isnan(freqs) | np.isnan(spl))
        freqs = freqs[valid_mask]
        spl = spl[valid_mask]
        
        if len(freqs) == 0:
            raise ValueError("No valid data points after filtering NaN values")
        
        # Sort by frequency (lowest to highest)
        sort_idx = np.argsort(freqs)
        freqs = freqs[sort_idx]
        spl = spl[sort_idx]
        
        print(f"✅ Read TXT file: {len(freqs)} frequency points, "
              f"{freqs.min():.1f} - {freqs.max():.1f} Hz")
        
        return freqs, spl
        
    except Exception as e:
        raise ValueError(f"Error reading woofer frequency response from {filepath}: {e}")


def read_supplier_excel_spl(filepath, sample_number, sheet_name='SPL', freq_start_col=1):
    """
    Reads SPL (frequency response) data for a specific sample from supplier Excel files.
    
    Excel format (supplier measurement files):
    - Sheet 'SPL' contains frequency response data
    - Row 2 (index 1): Frequency row - "Freq" in column A, frequencies start at column B (40Hz)
    - Row 7 (index 6): First sample row - SN number in column A, SPL values in columns B onwards
    - Frequency range varies by driver type (auto-detected from data)
    
    Parameters:
        filepath (str): Full path to the Excel file
        sample_number (int): Sample number (SN) to extract
        sheet_name (str): Name of the sheet containing SPL data (default: 'SPL')
        freq_start_col (int): Column index where frequencies start (default: 1 for column B)
    
    Returns:
        freqs (np.ndarray): Frequency values in Hz, sorted from lowest to highest
        amplitude (np.ndarray): Amplitude values in dB SPL, corresponding to sorted frequencies
    """
    try:
        # Read Excel file
        df = pd.read_excel(filepath, sheet_name=sheet_name, header=None, engine='openpyxl')
        
        # Row 2 (index 1) contains frequencies starting at column B (index 1)
        freq_row = df.iloc[1, freq_start_col:].values
        
        # Find where frequencies end (first NaN after valid frequencies)
        freq_end_col = None
        valid_freqs = []
        for i, val in enumerate(freq_row):
            if pd.notna(val) and isinstance(val, (int, float)):
                valid_freqs.append((i + freq_start_col, val))
                freq_end_col = i + freq_start_col
            elif len(valid_freqs) > 0:
                # Stop at first NaN after we've found valid frequencies
                break
        
        if len(valid_freqs) == 0:
            raise ValueError("No valid frequency data found in Excel file")
        
        # Extract frequency array
        freq_indices = [idx for idx, _ in valid_freqs]
        freqs_raw = np.array([val for _, val in valid_freqs], dtype=float)
        
        # Find the row with the sample number (starting from row 7, index 6)
        sample_row_idx = None
        for idx in range(6, df.shape[0]):
            val = df.iloc[idx, 0]
            if pd.notna(val):
                try:
                    if int(val) == sample_number:
                        sample_row_idx = idx
                        break
                except (ValueError, TypeError):
                    continue
        
        if sample_row_idx is None:
            raise ValueError(f"Sample {sample_number} not found in Excel file {filepath}")
        
        # Extract SPL data from same columns as frequencies
        amplitude_raw = np.array([df.iloc[sample_row_idx, idx] for idx in freq_indices], dtype=float)
        
        # Remove any NaN values
        valid_mask = ~(np.isnan(freqs_raw) | np.isnan(amplitude_raw))
        freqs = freqs_raw[valid_mask]
        amplitude = amplitude_raw[valid_mask]
        
        if len(freqs) == 0:
            raise ValueError(f"No valid data points found for sample {sample_number}")
        
        # Sort by frequency (lowest to highest)
        sort_idx = np.argsort(freqs)
        freqs = freqs[sort_idx]
        amplitude = amplitude[sort_idx]
        
        print(f"✅ Read sample {sample_number}: {len(freqs)} frequency points, "
              f"{freqs.min():.1f} - {freqs.max():.1f} Hz")
        
        return freqs, amplitude
        
    except Exception as e:
        raise ValueError(f"Error reading supplier Excel SPL data from {filepath}: {e}")


def read_supplier_excel_spl_multiple_samples(filepath, sample_numbers=None, sheet_name='SPL', freq_start_col=1):
    """
    Reads SPL data for multiple samples from supplier Excel files.
    
    Parameters:
        filepath (str): Full path to the Excel file
        sample_numbers (list, optional): List of sample numbers to extract.
            If None, reads all samples found in the file
        sheet_name (str): Name of the sheet containing SPL data (default: 'SPL')
        freq_start_col (int): Column index where frequencies start (default: 1 for column B)
    
    Returns:
        freqs_list (list): List of frequency arrays (one per sample)
        amplitude_list (list): List of amplitude arrays in dB (one per sample)
        sample_numbers_found (list): List of sample numbers that were actually found
    """
    try:
        # Read Excel file
        df = pd.read_excel(filepath, sheet_name=sheet_name, header=None, engine='openpyxl')
        
        # Row 2 (index 1) contains frequencies starting at column B (index 1)
        freq_row = df.iloc[1, freq_start_col:].values
        
        # Find where frequencies end
        valid_freqs = []
        for i, val in enumerate(freq_row):
            if pd.notna(val) and isinstance(val, (int, float)):
                valid_freqs.append((i + freq_start_col, val))
            elif len(valid_freqs) > 0:
                break
        
        if len(valid_freqs) == 0:
            raise ValueError("No valid frequency data found in Excel file")
        
        freq_indices = [idx for idx, _ in valid_freqs]
        freqs_raw = np.array([val for _, val in valid_freqs], dtype=float)
        
        freq_min = freqs_raw.min()
        freq_max = freqs_raw.max()
        print(f"📊 Detected frequency range: {freq_min:.1f} - {freq_max:.1f} Hz ({len(freqs_raw)} points)")
        
        # If no sample numbers specified, find all samples starting from row 7 (index 6)
        if sample_numbers is None:
            sample_numbers = []
            for idx in range(6, df.shape[0]):
                val = df.iloc[idx, 0]
                if pd.notna(val):
                    try:
                        sample_num = int(val)
                        sample_numbers.append(sample_num)
                    except (ValueError, TypeError):
                        pass
            sample_numbers = sorted(sample_numbers)
            if len(sample_numbers) > 10:
                print(f"Found {len(sample_numbers)} samples in file: {sample_numbers[:10]}...")
            else:
                print(f"Found {len(sample_numbers)} samples in file: {sample_numbers}")
        
        freqs_list = []
        amplitude_list = []
        sample_numbers_found = []
        
        for sample_num in sample_numbers:
            try:
                # Find the row with this sample number (starting from row 7, index 6)
                sample_row_idx = None
                for idx in range(6, df.shape[0]):
                    val = df.iloc[idx, 0]
                    if pd.notna(val):
                        try:
                            if int(val) == sample_num:
                                sample_row_idx = idx
                                break
                        except (ValueError, TypeError):
                            continue
                
                if sample_row_idx is None:
                    print(f"⚠️  Sample {sample_num} not found, skipping")
                    continue
                
                # Extract SPL data from same columns as frequencies
                amplitude_raw = np.array([df.iloc[sample_row_idx, idx] for idx in freq_indices], dtype=float)
                
                # Remove NaN values
                valid_mask = ~(np.isnan(freqs_raw) | np.isnan(amplitude_raw))
                freqs_clean = freqs_raw[valid_mask]
                amplitude_clean = amplitude_raw[valid_mask]
                
                if len(freqs_clean) == 0:
                    print(f"⚠️  Sample {sample_num} has no valid data, skipping")
                    continue
                
                # Sort by frequency
                sort_idx = np.argsort(freqs_clean)
                freqs_clean = freqs_clean[sort_idx]
                amplitude_clean = amplitude_clean[sort_idx]
                
                freqs_list.append(freqs_clean)
                amplitude_list.append(amplitude_clean)
                sample_numbers_found.append(sample_num)
                print(f"✅ Read sample {sample_num} ({len(freqs_clean)} frequency points, "
                      f"{freqs_clean.min():.1f}-{freqs_clean.max():.1f} Hz)")
                
            except Exception as e:
                print(f"❌ Error reading sample {sample_num}: {e}")
        
        if len(freqs_list) == 0:
            raise ValueError("No valid samples were read from the Excel file.")
        
        return freqs_list, amplitude_list, sample_numbers_found
        
    except Exception as e:
        raise ValueError(f"Error reading supplier Excel SPL data from {filepath}: {e}")


# ============================================================================
# Unique Serial Number Functions
# ============================================================================

# Part names per driver type
PART_NAME_MAP = {
    "001": "Z-2105-001",
    "002": "Z-2105-002",
    "003": "Z-2105-003",
    "004": "Z-2105-004",
    "Tweeter": "H-AMT001",
}


def build_unique_sn(driver_type: str, batch_serial, po_number=None) -> str:
    """
    Compose unique SN: PartName_PO-Number_BatchSerialNumber.
    
    Parameters:
        driver_type (str): Driver type ('001', '002', '003', '004', or 'Tweeter')
        batch_serial (str|int): Batch serial number (can be old numeric SN)
        po_number (str, optional): PO number. If None, uses PO_NUMBER env var or 'PO-UNKNOWN'
    
    Returns:
        str: Unique SN in format PartName_PO-Number_BatchSerialNumber
    """
    part_name = PART_NAME_MAP.get(str(driver_type), str(driver_type))
    if po_number is None:
        po_number = os.environ.get("PO_NUMBER", "PO-UNKNOWN")
    return f"{part_name}_{po_number}_{batch_serial}"


def extract_batch_serial_from_unique_sn(unique_sn: str) -> str:
    """
    Extract batch serial number from unique SN format.
    If SN is already numeric (old format), returns as-is.
    
    Parameters:
        unique_sn (str): Unique SN or old numeric SN
    
    Returns:
        str: Batch serial number (last component after last underscore)
    """
    if "_" in unique_sn:
        # Unique format: PartName_PO-Number_BatchSerialNumber
        parts = unique_sn.split("_")
        if len(parts) >= 3:
            return parts[-1]  # Last part is batch serial
    # Old numeric format or already just a number
    return str(unique_sn)


# ============================================================================
# Database Functions for Filter Settings
# ============================================================================

def _get_database_sheet_name(driver_type):
    """Get the sheet name for a driver type."""
    if driver_type is None:
        return None
    # Handle tweeter as special case
    if str(driver_type).upper() in ['TWEETER', 'TWEET', 'T']:
        return "Driver_Tweeter"
    return f"Driver_{driver_type}"


def _get_database_columns(has_filters=False):
    """
    Get column names for database based on whether filters are used.
    
    Parameters:
        has_filters (bool): True for tweeter (has filters), 
                           False for woofer/mid-range (gain only)
    
    Returns:
        list: Column names
    """
    if has_filters:
        # Tweeter: up to 3 filters + 2 gain adjustments
        # Note: Tweeter is measured internally and has its own sheet
        return [
            'SN', 'Driver_Type', 'Gain_1', 
            'Filter1_Q', 'Filter1_fc', 'Filter1_G',
            'Filter2_Q', 'Filter2_fc', 'Filter2_G',
            'Filter3_Q', 'Filter3_fc', 'Filter3_G',
            'Gain_2', 'Date_Optimized', 'Notes'
        ]
    else:
        # Woofer/Mid-range: only gain (Drivers 001, 002, 003, 004)
        # Note: Driver 001 (mid-range) behaves like woofer - gain only
        return [
            'SN', 'Driver_Type', 'Gain', 'Date_Optimized', 'Notes'
        ]


def _ensure_database_sheet_exists(database_path, driver_type, has_filters=False):
    """
    Ensure the database file and sheet exist, create if they don't.
    
    Parameters:
        database_path (str): Path to Excel database file
        driver_type (str): Driver type ('001', '002', '003', '004')
        has_filters (bool): Whether this driver type uses filters
    
    Returns:
        pd.DataFrame: Existing data in the sheet (empty DataFrame if new)
    """
    if not OPENPYXL_AVAILABLE:
        raise ImportError("openpyxl is required for database operations. Install with: pip install openpyxl")
    
    sheet_name = _get_database_sheet_name(driver_type)
    columns = _get_database_columns(has_filters)
    
    # Check if file exists
    if os.path.exists(database_path):
        # Load existing workbook
        try:
            df = pd.read_excel(database_path, sheet_name=sheet_name, engine='openpyxl')
            # Ensure all required columns exist
            for col in columns:
                if col not in df.columns:
                    df[col] = None
            # If Driver_Type column exists but is empty, fill with driver_type from sheet name
            if 'Driver_Type' in df.columns:
                df['Driver_Type'] = df['Driver_Type'].fillna(str(driver_type))
                # Convert to string to ensure consistency
                df['Driver_Type'] = df['Driver_Type'].astype(str)
            return df
        except (ValueError, KeyError):
            # Sheet doesn't exist, create it
            pass
    
    # Create new DataFrame with proper columns
    df = pd.DataFrame(columns=columns)
    return df


def save_filter_settings_to_database(
    database_path,
    driver_type,
    sample_number,
    gain,
    filters=None,
    notes=None,
):
    """
    Save optimized filter settings to Excel database.
    
    Parameters:
        database_path (str): Path to Excel database file
        driver_type (str): Driver type ('001', '002', '003', '004', or 'Tweeter')
        sample_number (str|int): Sample number (SN) - accepts unique SN strings
        gain: Gain value(s)
            - For woofer/mid-range (001-004): single float (gain in dB)
            - For tweeter: tuple (gain1, gain2) or list [gain1, gain2]
        filters (list, optional): List of filter dictionaries.
            Each dict should have keys 'Q', 'fc', 'G'.
            Up to 3 filters supported for tweeter only.
            Example: [{'Q': 1.5, 'fc': 1000.0, 'G': 2.0}, ...]
        notes (str, optional): Optional notes string
    
    Returns:
        bool: True if successful
    """
    # #region agent log
    import json; open(r'c:\Users\dmitr\Documents\Projects\.cursor\debug.log', 'a').write(json.dumps({'sessionId':'debug-session','runId':'run1','hypothesisId':'D','location':'optimizer_shared.py:769','message':'save_filter_settings_to_database entry','data':{'gain':float(gain) if isinstance(gain,(int,float)) else str(gain),'gain_type':str(type(gain).__name__),'driver_type':str(driver_type),'sample_number':str(sample_number)},'timestamp':int(__import__('time').time()*1000)})+'\n')
    # #endregion
    if not OPENPYXL_AVAILABLE:
        raise ImportError("openpyxl is required for database operations. Install with: pip install openpyxl")
    
    # Determine if this driver type uses filters
    has_filters = filters is not None and len(filters) > 0
    
    # Normalize SN to string so unique SN strings and numeric SNs both work
    sample_number_str = str(sample_number).strip()

    # Load or create sheet
    df = _ensure_database_sheet_exists(database_path, driver_type, has_filters)
    columns = _get_database_columns(has_filters)
    
    # Prepare new row data
    new_row = {col: None for col in columns}
    new_row['SN'] = sample_number_str
    new_row['Driver_Type'] = driver_type  # Add driver type for easy identification
    new_row['Date_Optimized'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    if notes:
        new_row['Notes'] = notes
    
    # Set gain values
    if has_filters:
        # Tweeter: two gain values
        if isinstance(gain, (tuple, list)) and len(gain) >= 2:
            new_row['Gain_1'] = float(gain[0])
            new_row['Gain_2'] = float(gain[1])
        elif isinstance(gain, (tuple, list)) and len(gain) == 1:
            new_row['Gain_1'] = float(gain[0])
            new_row['Gain_2'] = None
        else:
            # Single value - assume it's Gain_1
            new_row['Gain_1'] = float(gain)
            new_row['Gain_2'] = None
    else:
        # Woofer/Mid-range: single gain value
        # #region agent log
        import json; open(r'c:\Users\dmitr\Documents\Projects\.cursor\debug.log', 'a').write(json.dumps({'sessionId':'debug-session','runId':'run1','hypothesisId':'D','location':'optimizer_shared.py:832','message':'Before setting new_row Gain','data':{'gain':float(gain) if isinstance(gain,(int,float)) else str(gain),'has_filters':bool(has_filters)},'timestamp':int(__import__('time').time()*1000)})+'\n')
        # #endregion
        new_row['Gain'] = float(gain)
        # #region agent log
        import json; open(r'c:\Users\dmitr\Documents\Projects\.cursor\debug.log', 'a').write(json.dumps({'sessionId':'debug-session','runId':'run1','hypothesisId':'D','location':'optimizer_shared.py:832','message':'After setting new_row Gain','data':{'new_row_Gain':float(new_row['Gain'])},'timestamp':int(__import__('time').time()*1000)})+'\n')
        # #endregion
    
    # Set filter values (up to 3 filters)
    if has_filters and filters:
        for i, filter_dict in enumerate(filters[:3], start=1):  # Max 3 filters
            if isinstance(filter_dict, dict):
                new_row[f'Filter{i}_Q'] = float(filter_dict.get('Q', 0))
                new_row[f'Filter{i}_fc'] = float(filter_dict.get('fc', 0))
                new_row[f'Filter{i}_G'] = float(filter_dict.get('G', 0))
            elif isinstance(filter_dict, (tuple, list)) and len(filter_dict) >= 3:
                # Assume format: (Q, fc, G)
                new_row[f'Filter{i}_Q'] = float(filter_dict[0])
                new_row[f'Filter{i}_fc'] = float(filter_dict[1])
                new_row[f'Filter{i}_G'] = float(filter_dict[2])
    
    # Check if SN already exists (string compare to allow mixed types)
    if 'SN' in df.columns:
        existing_idx = df[df['SN'].astype(str) == sample_number_str].index
    else:
        existing_idx = []
    
    if len(existing_idx) > 0:
        # Update existing row
        # #region agent log
        import json; open(r'c:\Users\dmitr\Documents\Projects\.cursor\debug.log', 'a').write(json.dumps({'sessionId':'debug-session','runId':'run1','hypothesisId':'E','location':'optimizer_shared.py:853','message':'Updating existing row','data':{'existing_Gain_before':float(df.at[existing_idx[0],'Gain']) if 'Gain' in df.columns and pd.notna(df.at[existing_idx[0],'Gain']) else None,'new_row_Gain':float(new_row['Gain'])},'timestamp':int(__import__('time').time()*1000)})+'\n')
        # #endregion
        for col, val in new_row.items():
            df.at[existing_idx[0], col] = val
        # #region agent log
        import json; open(r'c:\Users\dmitr\Documents\Projects\.cursor\debug.log', 'a').write(json.dumps({'sessionId':'debug-session','runId':'run1','hypothesisId':'E','location':'optimizer_shared.py:857','message':'After updating existing row','data':{'existing_Gain_after':float(df.at[existing_idx[0],'Gain']) if 'Gain' in df.columns and pd.notna(df.at[existing_idx[0],'Gain']) else None},'timestamp':int(__import__('time').time()*1000)})+'\n')
        # #endregion
        print(f"✅ Updated settings for SN {sample_number} (Driver {driver_type})")
    else:
        # Add new row
        new_df = pd.DataFrame([new_row])
        # Ensure all columns match and have consistent dtypes
        for col in columns:
            if col not in new_df.columns:
                new_df[col] = None
        # Ensure dtypes match to avoid FutureWarning
        if len(df) == 0:
            df = new_df.copy()
        else:
            # Align dtypes before concatenation
            # #region agent log
            import json; open(r'c:\Users\dmitr\Documents\Projects\.cursor\debug.log', 'a').write(json.dumps({'sessionId':'debug-session','runId':'run1','hypothesisId':'E','location':'optimizer_shared.py:869','message':'Before dtype alignment and concat','data':{'new_df_Gain':float(new_df['Gain'].iloc[0]) if 'Gain' in new_df.columns and len(new_df)>0 and pd.notna(new_df['Gain'].iloc[0]) else None,'df_Gain_dtype':str(df['Gain'].dtype) if 'Gain' in df.columns else None},'timestamp':int(__import__('time').time()*1000)})+'\n')
            # #endregion
            for col in columns:
                if col in df.columns and col in new_df.columns:
                    new_df[col] = new_df[col].astype(df[col].dtype, errors='ignore')
            df = pd.concat([df, new_df], ignore_index=True)
            # #region agent log
            import json; open(r'c:\Users\dmitr\Documents\Projects\.cursor\debug.log', 'a').write(json.dumps({'sessionId':'debug-session','runId':'run1','hypothesisId':'E','location':'optimizer_shared.py:873','message':'After concat','data':{'last_row_Gain':float(df['Gain'].iloc[-1]) if 'Gain' in df.columns and len(df)>0 and pd.notna(df['Gain'].iloc[-1]) else None},'timestamp':int(__import__('time').time()*1000)})+'\n')
            # #endregion
        print(f"✅ Saved settings for SN {sample_number} (Driver {driver_type})")
    
    # Ensure Driver_Type is string with leading zeros preserved (e.g., '001' not '1')
    if 'Driver_Type' in df.columns:
        df['Driver_Type'] = df['Driver_Type'].astype(str)
        # Convert numeric strings back to formatted strings with leading zeros
        df['Driver_Type'] = df['Driver_Type'].apply(
            lambda x: f"{int(float(x)):03d}" if str(x).replace('.', '').isdigit() else str(x)
        )
    
    # Save to Excel
    # Use ExcelWriter to handle multiple sheets
    # #region agent log
    import json; open(r'c:\Users\dmitr\Documents\Projects\.cursor\debug.log', 'a').write(json.dumps({'sessionId':'debug-session','runId':'run1','hypothesisId':'E','location':'optimizer_shared.py:886','message':'Before saving to Excel','data':{'df_last_row_Gain':float(df['Gain'].iloc[-1]) if 'Gain' in df.columns and len(df)>0 and pd.notna(df['Gain'].iloc[-1]) else None,'sample_number':str(sample_number)},'timestamp':int(__import__('time').time()*1000)})+'\n')
    # #endregion
    if os.path.exists(database_path):
        # Load existing workbook to preserve other sheets
        with pd.ExcelWriter(database_path, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
            df.to_excel(writer, sheet_name=_get_database_sheet_name(driver_type), index=False)
            # Set Driver_Type column format to text to preserve leading zeros
            if 'Driver_Type' in df.columns:
                worksheet = writer.sheets[_get_database_sheet_name(driver_type)]
                col_idx = df.columns.get_loc('Driver_Type') + 1
                # Format entire column as text
                for row in range(2, len(df) + 2):  # Start from row 2 (row 1 is header)
                    cell = worksheet.cell(row=row, column=col_idx)
                    cell.number_format = '@'  # Text format
                    # Also set the value as string with leading zero
                    val = df.iloc[row-2]['Driver_Type']
                    cell.value = str(val) if pd.notna(val) else None
    else:
        # Create new file
        with pd.ExcelWriter(database_path, engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name=_get_database_sheet_name(driver_type), index=False)
            # Set Driver_Type column format to text to preserve leading zeros
            if 'Driver_Type' in df.columns:
                worksheet = writer.sheets[_get_database_sheet_name(driver_type)]
                col_idx = df.columns.get_loc('Driver_Type') + 1
                # Format entire column as text
                for row in range(2, len(df) + 2):  # Start from row 2 (row 1 is header)
                    cell = worksheet.cell(row=row, column=col_idx)
                    cell.number_format = '@'  # Text format
                    # Also set the value as string with leading zero
                    val = df.iloc[row-2]['Driver_Type']
                    cell.value = str(val) if pd.notna(val) else None
    
    return True


def load_filter_settings_from_database(
    database_path,
    driver_type,
    sample_number
):
    """
    Load filter settings from database for a specific SN and driver type.
    
    Parameters:
        database_path (str): Path to Excel database file
        driver_type (str): Driver type ('001', '002', '003', '004')
        sample_number (int): Sample number (SN)
    
    Returns:
        dict: Dictionary with filter settings, or None if not found
            Format:
            - For woofer/mid-range: {'gain': float, 'notes': str, 'date': str}
            - For tweeter: {'gain_1': float, 'gain_2': float, 
                           'filters': [{'Q': float, 'fc': float, 'G': float}, ...],
                           'notes': str, 'date': str}
    """
    if not OPENPYXL_AVAILABLE:
        raise ImportError("openpyxl is required for database operations. Install with: pip install openpyxl")
    
    if not os.path.exists(database_path):
        return None
    
    sheet_name = _get_database_sheet_name(driver_type)
    
    if sheet_name is None:
        return None
    
    try:
        df = pd.read_excel(database_path, sheet_name=sheet_name, engine='openpyxl')
        
        # Convert Driver_Type back to string with leading zeros if it exists
        if 'Driver_Type' in df.columns:
            df['Driver_Type'] = df['Driver_Type'].astype(str)
            # Convert numeric strings back to formatted strings with leading zeros
            df['Driver_Type'] = df['Driver_Type'].apply(
                lambda x: f"{int(float(x)):03d}" if str(x).replace('.', '').replace('-', '').isdigit() else str(x)
            )
        
        # Find row with matching SN
        matching_rows = df[df['SN'] == sample_number]
        
        if len(matching_rows) == 0:
            return None
        
        row = matching_rows.iloc[0]
        
        # Determine if this is a tweeter (has filters) or woofer/mid-range
        has_filters = 'Filter1_Q' in df.columns
        
        result = {
            'notes': str(row.get('Notes', '')) if pd.notna(row.get('Notes')) else '',
            'date': str(row.get('Date_Optimized', '')) if pd.notna(row.get('Date_Optimized')) else ''
        }
        
        if has_filters:
            # Tweeter format
            result['gain_1'] = float(row['Gain_1']) if pd.notna(row.get('Gain_1')) else None
            result['gain_2'] = float(row['Gain_2']) if pd.notna(row.get('Gain_2')) else None
            
            # Extract filters
            filters = []
            for i in range(1, 4):  # Up to 3 filters
                q = row.get(f'Filter{i}_Q')
                fc = row.get(f'Filter{i}_fc')
                g = row.get(f'Filter{i}_G')
                
                if pd.notna(q) and pd.notna(fc) and pd.notna(g):
                    filters.append({
                        'Q': float(q),
                        'fc': float(fc),
                        'G': float(g)
                    })
            
            result['filters'] = filters
        else:
            # Woofer/Mid-range format
            result['gain'] = float(row['Gain']) if pd.notna(row.get('Gain')) else None
        
        return result
        
    except (ValueError, KeyError):
        # Sheet doesn't exist
        return None


def check_if_settings_exist(
    database_path,
    driver_type,
    sample_number
):
    """
    Check if settings exist in database for a given SN and driver type.
    
    Parameters:
        database_path (str): Path to Excel database file
        driver_type (str): Driver type ('001', '002', '003', '004')
        sample_number (int): Sample number (SN)
    
    Returns:
        bool: True if settings exist, False otherwise
    """
    settings = load_filter_settings_from_database(database_path, driver_type, sample_number)
    return settings is not None


def export_database_to_viewable_excel(
    database_path,
    output_path,
    driver_type=None
):
    """
    Export database to a formatted Excel file for easy viewing.
    
    Parameters:
        database_path (str): Path to source database file
        output_path (str): Path for export file
        driver_type (str, optional): Filter by specific driver type.
            If None, exports all driver types
    
    Returns:
        bool: True if successful
    """
    if not OPENPYXL_AVAILABLE:
        raise ImportError("openpyxl is required for database operations. Install with: pip install openpyxl")
    
    if not os.path.exists(database_path):
        raise FileNotFoundError(f"Database file not found: {database_path}")
    
    # Determine which driver types to export
    if driver_type:
        driver_types = [driver_type]
    else:
        driver_types = ['001', '002', '003', '004', 'Tweeter']
    
    # Create new workbook with formatting
    wb = Workbook()
    wb.remove(wb.active)  # Remove default sheet
    
    for drv_type in driver_types:
        sheet_name = _get_database_sheet_name(drv_type)
        
        try:
            df = pd.read_excel(database_path, sheet_name=sheet_name, engine='openpyxl')
            
            if len(df) == 0:
                continue  # Skip empty sheets
            
            # Create sheet in output workbook
            ws = wb.create_sheet(title=sheet_name)
            
            # Write headers
            headers = list(df.columns)
            for col_idx, header in enumerate(headers, start=1):
                cell = ws.cell(row=1, column=col_idx, value=header)
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
                cell.alignment = Alignment(horizontal="center", vertical="center")
            
            # Write data
            for row_idx, (_, row) in enumerate(df.iterrows(), start=2):
                for col_idx, value in enumerate(row, start=1):
                    cell = ws.cell(row=row_idx, column=col_idx, value=value)
                    if isinstance(value, (int, float)):
                        cell.alignment = Alignment(horizontal="right", vertical="center")
                    else:
                        cell.alignment = Alignment(horizontal="left", vertical="center")
            
            # Auto-adjust column widths
            for col in ws.columns:
                max_length = 0
                col_letter = col[0].column_letter
                for cell in col:
                    try:
                        if len(str(cell.value)) > max_length:
                            max_length = len(str(cell.value))
                    except:
                        pass
                adjusted_width = min(max_length + 2, 50)
                ws.column_dimensions[col_letter].width = adjusted_width
            
        except (ValueError, KeyError):
            # Sheet doesn't exist, skip
            continue
    
    # Save workbook
    wb.save(output_path)
    print(f"✅ Exported database to: {output_path}")
    
    return True


# -*- coding: utf-8 -*-
"""
Calculate transfer function from target impulse response and SN 505 messbox SPL data.
Target: data_h(t) Impulse Response_TargetMessplatzProduktion.txt
Messbox: SN 505 (batch serial) from driver 003 (t07 woofer) Excel file
Unique SN format: Z-2105-003_PO-Number_505
"""

import os
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
import automatisierte_filter_onefile_V4 as auto_filter
import optimizer_shared as opt_shared
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for saving plots
import matplotlib.pyplot as plt
import json

# Debug logging setup
#DEBUG_LOG_PATH = r"\\ds415play\HEDD\Entwicklung\HEDD Analysis Simulation\GitHub\AutomatedEQs\.cursor\debug.log"
DEBUG_LOG_PATH = r"F:\CursorData\debug.log"

# ========== PATH CONFIGURATION ==========
# Configuration: Set to True when working on travel laptop
USE_TRAVEL_LAPTOP_PATHS = True  # Change to True for travel laptop

# Default paths (network/server)
DEFAULT_BASE_PATH = r"\\ds415play\HEDD\Entwicklung\HEDD Measurements\Loudspeaker Measurements\Klippel\Data\ImpulseResponses"
DEFAULT_CLIO_DIR = r"\\ds415play\HEDD\Entwicklung\HEDD Measurements\Loudspeaker Measurements\Klippel\TestMessplatzCarlos\Clio Messungen\16_12_25"
DEFAULT_DATA_DIR = r"\\ds415play\HEDD\Entwicklung\HEDD Analysis Simulation\GitHub\Data"
DEFAULT_SUPPLIER_DIR = r"\\ds415play\HEDD\Entwicklung\HEDD QM\QM nach Supplier\Zvox\MP 202308"

# Travel laptop paths
TRAVEL_BASE_PATH = r"C:\Users\dmitr\Documents\Projects\ImpulseResponses"
TRAVEL_CLIO_DIR = r"C:\Users\dmitr\Documents\Projects\16_12_25"
TRAVEL_DATA_DIR = r"F:\CursorData\Data"
TRAVEL_SUPPLIER_DIR = r"F:\CursorData\MP 202308"

# Select paths based on configuration
BASE_PATH = TRAVEL_BASE_PATH if USE_TRAVEL_LAPTOP_PATHS else DEFAULT_BASE_PATH
CLIO_DIR = TRAVEL_CLIO_DIR if USE_TRAVEL_LAPTOP_PATHS else DEFAULT_CLIO_DIR
DATA_DIR = TRAVEL_DATA_DIR if USE_TRAVEL_LAPTOP_PATHS else DEFAULT_DATA_DIR
SUPPLIER_DIR = TRAVEL_SUPPLIER_DIR if USE_TRAVEL_LAPTOP_PATHS else DEFAULT_SUPPLIER_DIR

def debug_log(location, message, data, hypothesis_id=None, run_id="run1"):
    """Write debug log entry"""
    try:
        # Ensure directory exists
        log_dir = os.path.dirname(DEBUG_LOG_PATH)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)
        
        entry = {
            "sessionId": "debug-session",
            "runId": run_id,
            "hypothesisId": hypothesis_id,
            "location": location,
            "message": message,
            "data": data,
            "timestamp": pd.Timestamp.now().timestamp() * 1000
        }
        with open(DEBUG_LOG_PATH, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry) + '\n')
    except Exception as e:
        # Log to stderr so we can see if logging itself fails
        import sys
        print(f"DEBUG LOG ERROR: {e}", file=sys.stderr)

# Additional debug logging for plot generation
import time
def log_debug(location, message, data, hypothesis_id=None, run_id="run1"):
    """Write debug log entry for plot debugging"""
    try:
        log_dir = os.path.dirname(DEBUG_LOG_PATH)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)
        entry = {
            "sessionId": "debug-session",
            "runId": run_id,
            "hypothesisId": hypothesis_id,
            "location": location,
            "message": message,
            "data": data,
            "timestamp": int(time.time() * 1000)
        }
        with open(DEBUG_LOG_PATH, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry) + '\n')
        # Also print to stderr for immediate visibility
        import sys
        print(f"[DEBUG {hypothesis_id}] {location}: {message}", file=sys.stderr)
    except Exception as e:
        import sys
        print(f"LOG_DEBUG ERROR: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)

def read_clio_frequency_response(filepath):
    """
    Read Clio measurement file with Freq, Real, Imag columns.
    Handles scientific notation (E+...) properly.
    
    Parameters
    ----------
    filepath : str
        Path to the Clio measurement file
        
    Returns
    -------
    df : pd.DataFrame
        DataFrame with columns: freq, real, Imag
    """
    print(f"Reading Clio file: {os.path.basename(filepath)}")
    
    # Read file - pandas can handle scientific notation automatically
    df = pd.read_csv(
        filepath,
        sep='\s+',  # Use regex for whitespace separator
        skiprows=1,  # Skip the header row
        names=["freq", "real", "Imag"]  # Use simple column names
    )
    
    # Convert to float (pandas handles E+ notation automatically)
    df['freq'] = pd.to_numeric(df['freq'], errors='coerce')
    df['real'] = pd.to_numeric(df['real'], errors='coerce')
    df['Imag'] = pd.to_numeric(df['Imag'], errors='coerce')
    
    # Remove any rows with NaN values
    df = df.dropna().reset_index(drop=True)
    
    print(f"   ✅ Read {len(df)} frequency points")
    print(f"   Frequency range: {df['freq'].min():.2f} - {df['freq'].max():.2f} Hz")
    
    return df

def read_clio_impulse_response(filepath, p0=2e-5):
    """
    Read Clio impulse response file with Time[s], Real[Pa], Imag[Pa] columns.
    Similar to readHEDDInkImpulse in automatisierte_filter_onefile_V4.py
    
    Parameters
    ----------
    filepath : str
        Path to the Clio impulse response file
    p0 : float
        Reference pressure in Pa (default: 2e-5)
        
    Returns
    -------
    time : np.ndarray
        Time values in seconds
    impulse : np.ndarray
        Impulse response magnitude in Pa (|Real + j*Imag|)
    complex_signal : np.ndarray
        Complex signal (Real + j*Imag) for potential phase use
    """
    print(f"Reading Clio impulse response file: {os.path.basename(filepath)}")
    
    try:
        # Read with whitespace splitting and header skipping
        data = pd.read_csv(
            filepath,
            sep='\s+',  # Use regex for whitespace separator (replaces deprecated delim_whitespace)
            skiprows=1,
            names=["Time[s]", "Real[Pa]", "Imag[Pa]"]
        )
        
        # Extract time values
        time = data["Time[s]"].values
        
        # Create complex signal: K = Real + j*Imag
        K = data["Real[Pa]"].values + 1j * data["Imag[Pa]"].values
        
        # Extract magnitude (impulse response in Pa)
        impulse = np.abs(K)
        
        print(f"   ✅ Read {len(time)} time points")
        print(f"   Time range: {time.min():.6f} - {time.max():.6f} s")
        print(f"   Impulse range: {impulse.min():.6f} - {impulse.max():.6f} Pa")
        
        return time, impulse, K
        
    except Exception as e:
        raise ValueError(f"Failed to read Clio impulse response file: {e}")

def calculate_frequency_response_from_real_imag(df, p0=2e-5):
    """
    Calculate frequency response from real and imag parts.
    Uses the same approach as in automatisierte_filter_onefile_V4.py
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with columns: freq, real, Imag
    p0 : float
        Reference pressure in Pa (default: 2e-5)
        
    Returns
    -------
    freqs : np.ndarray
        Frequency array
    amplitude_db : np.ndarray
        Amplitude in dB SPL
    pressure : np.ndarray
        Pressure magnitude in Pa
    """
    # Create complex spectrum from real and imag parts
    K = df['real'].values + 1j * df['Imag'].values
    
    # Calculate magnitude (pressure)
    A = np.abs(K)
    
    # Convert to dB SPL
    amplitude_db = 20 * np.log10(A / p0 + 1e-12)
    
    return df['freq'].values, amplitude_db, A

def calculate_transfer_function_for_driver(driver_type, config):
    """
    Calculate transfer function for a specific driver type.
    
    Parameters
    ----------
    driver_type : str
        Driver type: 'woofer' or 'tweeter'
    config : dict
        Configuration dictionary containing paths and settings
        
    Returns
    -------
    dict
        Dictionary containing transfer function data and metadata
    """
    print(f"\n{'='*80}")
    print(f"Processing {driver_type.upper()} driver")
    print(f"{'='*80}")
    
    results = {
        'driver_type': driver_type,
        'transfer_function': None,
        'transfer_freqs': None,
        'target_freqs': None,
        'target_spl': None,
        'target_pressure': None,
        'input_freqs': None,
        'input_spl': None,
        'input_pressure': None,
        'output_freqs': None,
        'output_spl': None,
        'output_pressure': None,
        'freq_min': None,
        'freq_max': None
    }
    
    if driver_type == 'woofer':
        # Woofer: Use Clio measurements
        # Target: Produktionsreferenz
        # Input: Supplier Excel (original measurement)
        # Output: Transfer Messbogen (test rig measurement)
        
        target_path = os.path.join(config['clio_dir'], config['woofer_target_file'])
        transfer_messbogen_path = os.path.join(config['clio_dir'], config['woofer_transfer_messbogen_file'])
        
        # Read target (Produktionsreferenz)
        print(f"   Reading woofer target: {config['woofer_target_file']}")
        df_target = read_clio_frequency_response(target_path)
        target_freqs, target_spl, target_pressure = calculate_frequency_response_from_real_imag(df_target, config['p0'])
        
        # Read transfer messbogen (test rig measurement)
        print(f"   Reading woofer transfer messbogen: {config['woofer_transfer_messbogen_file']}")
        df_transfer = read_clio_frequency_response(transfer_messbogen_path)
        freqs_transfer_messbogen, spl_transfer_messbogen, transfer_messbogen_pressure = calculate_frequency_response_from_real_imag(df_transfer, config['p0'])
        
        # Read supplier Excel (original measurement)
        print(f"   Reading supplier Excel for SN {config['sn_505']}")
        try:
            freqs_supplier_excel, spl_supplier_excel = opt_shared.read_supplier_excel_spl(config['supplier_path'], config['sn_505'])
            print(f"   ✅ Read supplier measurement successfully")
        except Exception as e:
            raise ValueError(f"Failed to read SN {config['sn_505']} from supplier Excel file: {e}")
        
        # Apply 1/3 octave smoothing
        print(f"   Applying 1/3 octave smoothing")
        target_spl_smooth = opt_shared.smooth_spectrum_db(target_spl, target_freqs, 1/3)
        spl_transfer_messbogen_smooth = opt_shared.smooth_spectrum_db(spl_transfer_messbogen, freqs_transfer_messbogen, 1/3)
        spl_supplier_excel_smooth = opt_shared.smooth_spectrum_db(spl_supplier_excel, freqs_supplier_excel, 1/3)
        
        # Convert smoothed SPL back to pressure
        target_pressure = config['p0'] * 10 ** (target_spl_smooth / 20)
        transfer_messbogen_pressure = config['p0'] * 10 ** (spl_transfer_messbogen_smooth / 20)
        supplier_pressure_excel = config['p0'] * 10 ** (spl_supplier_excel_smooth / 20)
        
        # Store smoothed SPL
        target_spl = target_spl_smooth
        spl_transfer_messbogen = spl_transfer_messbogen_smooth
        spl_supplier_excel = spl_supplier_excel_smooth
        
        # For transfer function: Transfer Messbogen (test rig) / Supplier Excel (original)
        # Find common frequency range
        freq_min = max(freqs_transfer_messbogen.min(), freqs_supplier_excel.min())
        freq_max = min(freqs_transfer_messbogen.max(), freqs_supplier_excel.max())
        
        # Ensure freq_min is not zero
        if freq_min <= 0:
            transfer_messbogen_freqs_nonzero = freqs_transfer_messbogen[freqs_transfer_messbogen > 0]
            supplier_excel_freqs_nonzero = freqs_supplier_excel[freqs_supplier_excel > 0]
            if len(transfer_messbogen_freqs_nonzero) > 0 and len(supplier_excel_freqs_nonzero) > 0:
                min_nonzero = min(transfer_messbogen_freqs_nonzero.min(), supplier_excel_freqs_nonzero.min())
                freq_min = max(min_nonzero, 1.0)
            else:
                freq_min = 1.0
        
        # Interpolate to common frequency grid
        num_points = max(len(freqs_transfer_messbogen), len(freqs_supplier_excel))
        common_freqs = np.logspace(np.log10(freq_min), np.log10(freq_max), num_points)
        
        transfer_messbogen_interp = interp1d(
            freqs_transfer_messbogen, transfer_messbogen_pressure,
            kind='linear', bounds_error=False, fill_value=np.nan
        )
        transfer_messbogen_pressure_interp = transfer_messbogen_interp(common_freqs)
        
        supplier_excel_interp = interp1d(
            freqs_supplier_excel, supplier_pressure_excel,
            kind='linear', bounds_error=False, fill_value=np.nan
        )
        supplier_excel_pressure_interp = supplier_excel_interp(common_freqs)
        
        # Remove NaN values
        valid_mask = ~(np.isnan(transfer_messbogen_pressure_interp) | np.isnan(supplier_excel_pressure_interp))
        transfer_freqs = common_freqs[valid_mask]
        transfer_messbogen_pressure_clean = transfer_messbogen_pressure_interp[valid_mask]
        supplier_excel_pressure_clean = supplier_excel_pressure_interp[valid_mask]
        
        # Also interpolate target for plotting
        target_interp = interp1d(
            target_freqs, target_pressure,
            kind='linear', bounds_error=False, fill_value=np.nan
        )
        target_pressure_interp = target_interp(common_freqs)
        target_pressure_clean = target_pressure_interp[valid_mask]
        
        # Calculate transfer function: Transfer Messbogen / Supplier Excel
        transfer_function = auto_filter.calculateTransferFunction(
            transfer_messbogen_pressure_clean, 
            supplier_excel_pressure_clean
        )
        
        # Store results
        results['transfer_function'] = transfer_function
        results['transfer_freqs'] = transfer_freqs
        results['target_freqs'] = target_freqs
        results['target_spl'] = target_spl
        results['target_pressure'] = target_pressure_clean
        results['input_freqs'] = freqs_supplier_excel
        results['input_spl'] = spl_supplier_excel
        results['input_pressure'] = supplier_excel_pressure_clean
        results['output_freqs'] = freqs_transfer_messbogen
        results['output_spl'] = spl_transfer_messbogen
        results['output_pressure'] = transfer_messbogen_pressure_clean
        results['freq_min'] = freq_min
        results['freq_max'] = freq_max
        
        print(f"   ✅ Woofer transfer function calculated: {len(transfer_freqs)} points")
        print(f"   Frequency range: {freq_min:.1f} - {freq_max:.1f} Hz")
        
    elif driver_type == 'tweeter':
        # Tweeter: Use both impulse responses (messbox IR + Messplatz IR)
        # Input: Messbox IR (impulse response)
        # Output: Messplatz IR (impulse response)
        # Transfer function: Messplatz / Messbox (complex, preserving phase)
        
        messbox_ir_path = os.path.join(config['base_path'], config['tweeter_messbox_ir_file'])
        messplatz_ir_path = os.path.join(config['clio_dir'], config['tweeter_messplatz_ir_file'])
        
        # Debug: Print paths to verify they're correct
        print(f"   DEBUG: base_path = {config['base_path']}")
        print(f"   DEBUG: clio_dir = {config['clio_dir']}")
        print(f"   DEBUG: messbox_ir_path = {messbox_ir_path}")
        print(f"   DEBUG: messplatz_ir_path = {messplatz_ir_path}")
        
        # Read messbox impulse response (tab-separated format)
        print(f"   Reading messbox impulse response: {config['tweeter_messbox_ir_file']}")
        time_messbox, impulse_messbox_df = auto_filter.read_impulse_response_txt_with_time(messbox_ir_path)
        time_values_messbox = time_messbox[0, 1:].astype(float)
        impulse_values_messbox = impulse_messbox_df.iloc[0, 1:].values.astype(float)
        
        # Convert messbox time from milliseconds to seconds
        time_values_messbox = time_values_messbox / 1000.0
        
        print(f"   ✅ Read messbox IR: {len(impulse_values_messbox)} points")
        print(f"   Time range: {time_values_messbox.min():.6f} - {time_values_messbox.max():.6f} s")
        print(f"   Impulse range: {impulse_values_messbox.min():.2f} - {impulse_values_messbox.max():.2f}")
        
        # Read Messplatz impulse response (Clio format with Time[s], Real[Pa], Imag[Pa])
        print(f"   Reading Messplatz impulse response: {config['tweeter_messplatz_ir_file']}")
        try:
            # Try Clio format first
            time_values_messplatz, impulse_values_messplatz, _ = read_clio_impulse_response(messplatz_ir_path, config['p0'])
        except (ValueError, Exception) as e:
            # Fall back to tab-separated format if Clio format fails
            print(f"   ⚠️  Clio format failed, trying tab-separated format: {e}")
            time_messplatz, impulse_messplatz_df = auto_filter.read_impulse_response_txt_with_time(messplatz_ir_path)
            time_values_messplatz = time_messplatz[0, 1:].astype(float)
            impulse_values_messplatz = impulse_messplatz_df.iloc[0, 1:].values.astype(float)
        
        # Pad both impulse responses to same length (before alignment)
        print(f"   Padding both IRs to same length")
        max_len = max(len(impulse_values_messbox), len(impulse_values_messplatz))
        
        if len(impulse_values_messbox) < max_len:
            pad_length = max_len - len(impulse_values_messbox)
            impulse_values_messbox = np.pad(impulse_values_messbox, (0, pad_length), mode='constant')
            # Extend time array proportionally
            if len(time_values_messbox) > 1:
                dt_messbox = (time_values_messbox[-1] - time_values_messbox[0]) / (len(time_values_messbox) - 1)
                time_values_messbox = np.concatenate([time_values_messbox, 
                                                     time_values_messbox[-1] + dt_messbox * np.arange(1, pad_length + 1)])
            else:
                # Fallback if only one time point
                time_values_messbox = np.pad(time_values_messbox, (0, pad_length), mode='edge')
        
        if len(impulse_values_messplatz) < max_len:
            pad_length = max_len - len(impulse_values_messplatz)
            impulse_values_messplatz = np.pad(impulse_values_messplatz, (0, pad_length), mode='constant')
            # Extend time array proportionally
            if len(time_values_messplatz) > 1:
                dt_messplatz = (time_values_messplatz[-1] - time_values_messplatz[0]) / (len(time_values_messplatz) - 1)
                time_values_messplatz = np.concatenate([time_values_messplatz,
                                                        time_values_messplatz[-1] + dt_messplatz * np.arange(1, pad_length + 1)])
            else:
                # Fallback if only one time point
                time_values_messplatz = np.pad(time_values_messplatz, (0, pad_length), mode='edge')
        
        print(f"   ✅ Both IRs padded to {max_len} points")
        
        # Calculate actual sampling rates from time arrays
        if len(time_values_messbox) > 1:
            fs_messbox = (len(time_values_messbox) - 1) / (time_values_messbox[-1] - time_values_messbox[0])
        else:
            fs_messbox = config['fs']  # Fallback to config value
        
        if len(time_values_messplatz) > 1:
            fs_messplatz = (len(time_values_messplatz) - 1) / (time_values_messplatz[-1] - time_values_messplatz[0])
        else:
            fs_messplatz = config['fs']  # Fallback to config value
        
        print(f"   Calculated sampling rates: Messbox={fs_messbox:.1f} Hz, Messplatz={fs_messplatz:.1f} Hz")
        
        # Align both impulse responses by peak (following automatisierte_filter_onefile_V4.py)
        print(f"   Aligning impulse responses by peak")
        impulse_messbox_aligned, impulse_messplatz_aligned = auto_filter.align_signals_by_peak(
            impulse_values_messbox, impulse_values_messplatz
        )
        
        # After alignment, both should have the same length (already padded)
        # Update time arrays to match aligned signals
        if len(time_values_messbox) != len(impulse_messbox_aligned):
            # Time array might need adjustment after alignment
            if len(time_values_messbox) > len(impulse_messbox_aligned):
                time_values_messbox = time_values_messbox[:len(impulse_messbox_aligned)]
            else:
                # Extend time array if needed (shouldn't happen after padding, but just in case)
                dt = (time_values_messbox[-1] - time_values_messbox[0]) / (len(time_values_messbox) - 1) if len(time_values_messbox) > 1 else 1/fs_messbox
                pad_len = len(impulse_messbox_aligned) - len(time_values_messbox)
                time_values_messbox = np.concatenate([time_values_messbox, 
                                                     time_values_messbox[-1] + dt * np.arange(1, pad_len + 1)])
        
        if len(time_values_messplatz) != len(impulse_messplatz_aligned):
            if len(time_values_messplatz) > len(impulse_messplatz_aligned):
                time_values_messplatz = time_values_messplatz[:len(impulse_messplatz_aligned)]
            else:
                dt = (time_values_messplatz[-1] - time_values_messplatz[0]) / (len(time_values_messplatz) - 1) if len(time_values_messplatz) > 1 else 1/fs_messplatz
                pad_len = len(impulse_messplatz_aligned) - len(time_values_messplatz)
                time_values_messplatz = np.concatenate([time_values_messplatz,
                                                       time_values_messplatz[-1] + dt * np.arange(1, pad_len + 1)])
        
        # Convert both impulse responses to frequency domain
        print(f"   Converting both IRs to frequency domain")
        # Use next power of 2 for FFT length (following automatisierte_filter_onefile_V4.py line 702)
        N = len(impulse_messbox_aligned)
        n_fft = 2 ** int(np.ceil(np.log2(N)))  # zero-pad to next power of two for better freq resolution
        
        # FFT of messbox IR (input) - normalize by signal length (following line 706)
        spectrum_messbox = np.fft.rfft(impulse_messbox_aligned, n=n_fft) / N
        freqs_messbox = np.fft.rfftfreq(n_fft, 1/fs_messbox)  # Use calculated sampling rate
        
        # FFT of Messplatz IR (output) - normalize by signal length
        spectrum_messplatz = np.fft.rfft(impulse_messplatz_aligned, n=n_fft) / N
        freqs_messplatz = np.fft.rfftfreq(n_fft, 1/fs_messplatz)  # Use calculated sampling rate
        
        # Calculate complex transfer function: H(f) = Messplatz / Messbox
        # This preserves phase information
        print(f"   Calculating complex transfer function (preserving phase)")
        # Avoid division by zero
        epsilon = 1e-12
        transfer_function_complex = np.full_like(spectrum_messplatz, np.nan, dtype=complex)
        nonzero_mask = np.abs(spectrum_messbox) > epsilon
        transfer_function_complex[nonzero_mask] = spectrum_messplatz[nonzero_mask] / spectrum_messbox[nonzero_mask]
        
        # Get magnitude (amplitude) and phase
        transfer_function_magnitude = np.abs(transfer_function_complex)
        transfer_function_phase = np.angle(transfer_function_complex)
        
        # Convert to pressure magnitude for smoothing
        pressure_messbox = np.abs(spectrum_messbox)
        pressure_messplatz = np.abs(spectrum_messplatz)
        
        # Convert to SPL for smoothing
        spl_messbox = 20 * np.log10(pressure_messbox / config['p0'] + 1e-12)
        spl_messplatz = 20 * np.log10(pressure_messplatz / config['p0'] + 1e-12)
        
        # Apply 1/3 octave smoothing to amplitude responses
        print(f"   Applying 1/3 octave smoothing to amplitude responses")
        spl_messbox_smooth = opt_shared.smooth_spectrum_db(spl_messbox, freqs_messbox, 1/3)
        spl_messplatz_smooth = opt_shared.smooth_spectrum_db(spl_messplatz, freqs_messplatz, 1/3)
        
        # Convert smoothed SPL back to pressure
        pressure_messbox_smooth = config['p0'] * 10 ** (spl_messbox_smooth / 20)
        pressure_messplatz_smooth = config['p0'] * 10 ** (spl_messplatz_smooth / 20)
        
        # Smooth the transfer function magnitude using the smoothed pressures
        # This gives us a smoothed magnitude while preserving the phase from the complex TF
        transfer_function_magnitude_smooth = pressure_messplatz_smooth / (pressure_messbox_smooth + epsilon)
        
        # Find common frequency range
        freq_min = max(freqs_messbox.min(), freqs_messplatz.min())
        freq_max = min(freqs_messbox.max(), freqs_messplatz.max())
        
        # Ensure freq_min is not zero
        if freq_min <= 0:
            messbox_freqs_nonzero = freqs_messbox[freqs_messbox > 0]
            messplatz_freqs_nonzero = freqs_messplatz[freqs_messplatz > 0]
            if len(messbox_freqs_nonzero) > 0 and len(messplatz_freqs_nonzero) > 0:
                min_nonzero = min(messbox_freqs_nonzero.min(), messplatz_freqs_nonzero.min())
                freq_min = max(min_nonzero, 1.0)
            else:
                freq_min = 1.0
        
        # Interpolate to common frequency grid
        num_points = max(len(freqs_messbox), len(freqs_messplatz))
        common_freqs = np.logspace(np.log10(freq_min), np.log10(freq_max), num_points)
        
        # Interpolate smoothed pressures
        messbox_interp = interp1d(
            freqs_messbox, pressure_messbox_smooth,
            kind='linear', bounds_error=False, fill_value=np.nan
        )
        pressure_messbox_interp = messbox_interp(common_freqs)
        
        messplatz_interp = interp1d(
            freqs_messplatz, pressure_messplatz_smooth,
            kind='linear', bounds_error=False, fill_value=np.nan
        )
        pressure_messplatz_interp = messplatz_interp(common_freqs)
        
        # Interpolate transfer function magnitude and phase
        tf_mag_interp = interp1d(
            freqs_messbox, transfer_function_magnitude_smooth,
            kind='linear', bounds_error=False, fill_value=np.nan
        )
        transfer_function_magnitude_interp = tf_mag_interp(common_freqs)
        
        tf_phase_interp = interp1d(
            freqs_messbox, transfer_function_phase,
            kind='linear', bounds_error=False, fill_value=np.nan
        )
        transfer_function_phase_interp = tf_phase_interp(common_freqs)
        
        # Remove NaN values
        valid_mask = ~(np.isnan(pressure_messbox_interp) | np.isnan(pressure_messplatz_interp) | 
                      np.isnan(transfer_function_magnitude_interp) | np.isnan(transfer_function_phase_interp))
        transfer_freqs = common_freqs[valid_mask]
        pressure_messbox_clean = pressure_messbox_interp[valid_mask]
        pressure_messplatz_clean = pressure_messplatz_interp[valid_mask]
        transfer_function_magnitude_clean = transfer_function_magnitude_interp[valid_mask]
        transfer_function_phase_clean = transfer_function_phase_interp[valid_mask]
        
        # Reconstruct complex transfer function from smoothed magnitude and original phase
        transfer_function = transfer_function_magnitude_clean * np.exp(1j * transfer_function_phase_clean)
        
        # For plotting and saving, use magnitude (real transfer function)
        transfer_function_magnitude_final = np.abs(transfer_function)
        
        # Convert to SPL for results
        spl_messbox_clean = 20 * np.log10(pressure_messbox_clean / config['p0'] + 1e-12)
        spl_messplatz_clean = 20 * np.log10(pressure_messplatz_clean / config['p0'] + 1e-12)
        
        # Store results (using magnitude for compatibility with existing code)
        results['transfer_function'] = transfer_function_magnitude_final
        results['transfer_freqs'] = transfer_freqs
        results['target_freqs'] = None  # No target for tweeter in Phase 1
        results['target_spl'] = None
        results['target_pressure'] = None
        results['input_freqs'] = freqs_messbox
        results['input_spl'] = spl_messbox_smooth
        results['input_pressure'] = pressure_messbox_clean
        results['output_freqs'] = freqs_messplatz
        results['output_spl'] = spl_messplatz_smooth
        results['output_pressure'] = pressure_messplatz_clean
        results['freq_min'] = freq_min
        results['freq_max'] = freq_max
        
        print(f"   ✅ Tweeter transfer function calculated from both IRs: {len(transfer_freqs)} points")
        print(f"   Frequency range: {freq_min:.1f} - {freq_max:.1f} Hz")
        print(f"   Transfer function preserves phase information")
        
        # Store impulse response data for plotting (already aligned and cropped)
        results['time_messbox'] = time_values_messbox
        results['impulse_messbox'] = impulse_messbox_aligned
        results['time_messplatz'] = time_values_messplatz
        results['impulse_messplatz'] = impulse_messplatz_aligned
    
    else:
        raise ValueError(f"Unknown driver type: {driver_type}")
    
    return results

# Configuration
fs = 48000  # Same sampling rate as older transfer functions
p0 = 2e-5  # Reference pressure in Pa

# ========== SPEAKER CONFIGURATION ==========
# Choose speaker configuration: '2-way' or '3-way'
SPEAKER_CONFIG = '2-way'  # Options: '2-way' (woofer + tweeter) or '3-way' (woofer + midrange + tweeter)

# ========== INPUT SOURCE CONFIGURATION ==========
# Choose input source: 'impulse_response' or 'clio_measurements'
INPUT_SOURCE = 'clio_measurements'  # Change to 'impulse_response' for old method

# ========== GAIN OPTIMIZATION CONFIGURATION ==========
# Set to True to run gain optimization after transfer function calculation
RUN_GAIN_OPTIMIZATION = False  # Set to False to skip gain optimization (Phase 1: Transfer functions only)
GAIN_OPTIMIZATION_LOWER_FREQ = 100  # Lower frequency bound for gain optimization (Hz)
GAIN_OPTIMIZATION_UPPER_FREQ = 200  # Upper frequency bound for gain optimization (Hz)

# Paths for impulse response method (using configured paths)
base_path = BASE_PATH
target_file = "data_h(t) Impulse Response_TargetMessplatzProduktion.txt"
target_path = os.path.join(base_path, target_file)

# Paths for Clio measurements method (using configured paths)
clio_dir = CLIO_DIR

# Driver-specific file paths
# Woofer files
woofer_target_file = "Woofer only 128k Produktionsreferenz 100mV.txt"
woofer_transfer_messbogen_file = "Woofer 505 only 128k RunTest STD Einstellungen 100mV.txt"

# Tweeter files
tweeter_messplatz_file = "Tweeter Transfer Ref only 128k RunTest STD Einstellungen 100mV.txt"
tweeter_target_file = "Tweeter only 128k Produktionsreferenz 100mV.txt"
tweeter_messbox_ir_file = "data_Results_ImpulseResponse_Messbox.txt"  # Located in base_path
tweeter_messplatz_ir_file = "Impulse Tweeter Transfer Ref only 128k RunTest STD Einstellungen 100mV.txt"  # Located in clio_dir

# Backward compatibility (for single-driver mode)
messreferenz_file = woofer_target_file
transfer_messbogen_file = woofer_transfer_messbogen_file

# Supplier Excel path for driver 003 (t07 woofer) - used for impulse response method
supplier_path = os.path.join(SUPPLIER_DIR, r"Z-2105-003 MP measurement template -120~513# 20231031.xlsx")
# Batch serial number 505 (used for reading from supplier Excel which contains numeric SNs)
batch_serial_505 = 505
# Unique SN format: Z-2105-003_PO-Number_505 (for database/reference use)
driver_type_003 = "003"
unique_sn_505 = opt_shared.build_unique_sn(driver_type_003, batch_serial_505)
# Keep numeric SN for Excel reading compatibility
sn_505 = batch_serial_505

print("=" * 80)
print(f"Calculating Transfer Functions for {SPEAKER_CONFIG} Speaker Configuration")
if INPUT_SOURCE == 'clio_measurements':
    print("Using Clio Measurements")
else:
    print("Using Impulse Response Method")
print("=" * 80)
print(f"DEBUG: USE_TRAVEL_LAPTOP_PATHS = {USE_TRAVEL_LAPTOP_PATHS}")
print(f"DEBUG: BASE_PATH = {BASE_PATH}")
print(f"DEBUG: CLIO_DIR = {CLIO_DIR}")
print(f"DEBUG: DATA_DIR = {DATA_DIR}")
print(f"DEBUG: base_path = {base_path}")
print(f"DEBUG: clio_dir = {clio_dir}")
print("=" * 80)

# Determine driver list based on configuration
if SPEAKER_CONFIG == '2-way':
    drivers = ['woofer', 'tweeter']
elif SPEAKER_CONFIG == '3-way':
    drivers = ['woofer', 'midrange', 'tweeter']
else:
    raise ValueError(f"Unknown speaker configuration: {SPEAKER_CONFIG}")

# Configuration dictionary for driver processing
config = {
    'clio_dir': clio_dir,
    'base_path': base_path,
    'p0': p0,
    'fs': fs,
    'sn_505': sn_505,
    'supplier_path': supplier_path,
    'woofer_target_file': woofer_target_file,
    'woofer_transfer_messbogen_file': woofer_transfer_messbogen_file,
    'tweeter_messplatz_file': tweeter_messplatz_file,
    'tweeter_target_file': tweeter_target_file,
    'tweeter_messbox_ir_file': tweeter_messbox_ir_file,
    'tweeter_messplatz_ir_file': tweeter_messplatz_ir_file
}

# Store transfer function results for all drivers
transfer_functions = {}

# #region agent log
# Simple test log to verify logging works
try:
    test_log_path = os.path.join(os.path.dirname(__file__), "test_debug.log")
    with open(test_log_path, 'w') as f:
        f.write(f"Script started at {time.time()}\n")
        f.write(f"SPEAKER_CONFIG={SPEAKER_CONFIG}\n")
        f.write(f"INPUT_SOURCE={INPUT_SOURCE}\n")
        f.write(f"RUN_GAIN_OPTIMIZATION={RUN_GAIN_OPTIMIZATION}\n")
except Exception as e:
    print(f"WARNING: Could not write test log: {e}")

log_debug("calculate_transfer_sn505.py:142", "SCRIPT START", {
    "speaker_config": SPEAKER_CONFIG,
    "input_source": INPUT_SOURCE,
    "run_gain_optimization": RUN_GAIN_OPTIMIZATION,
    "drivers": drivers
}, "A", "run1")
# #endregion

# ========== MAIN EXECUTION: Process each driver ==========
print(f"\n{'='*80}")
print(f"Processing {len(drivers)} driver(s): {', '.join(drivers)}")
print(f"{'='*80}")

for driver in drivers:
    print(f"\n{'='*80}")
    print(f"Processing {driver.upper()} driver")
    print(f"{'='*80}")
    
    try:
        # Calculate transfer function for this driver
        result = calculate_transfer_function_for_driver(driver, config)
        transfer_functions[driver] = result
        print(f"✅ {driver.capitalize()} transfer function calculated successfully")
    except Exception as e:
        print(f"❌ Error processing {driver}: {e}")
        import traceback
        traceback.print_exc()
        raise

print(f"\n{'='*80}")
print(f"All transfer functions calculated successfully")
print(f"{'='*80}")

# ========== OLD CODE BELOW - TO BE REMOVED/REFACTORED ==========
# The following code is kept for backward compatibility but will be replaced
# with multi-driver plotting and saving logic

# ========== STEP 1: Read target measurement (OLD - DEPRECATED) ==========
if INPUT_SOURCE == 'clio_measurements':
    # Read Clio measurements
    print(f"\n1. Reading Clio measurements")
    messreferenz_path = os.path.join(clio_dir, messreferenz_file)
    transfer_path = os.path.join(clio_dir, transfer_messbogen_file)
    
    # Read messreferenz (target)
    df_messreferenz = read_clio_frequency_response(messreferenz_path)
    target_freqs, target_spl, target_pressure = calculate_frequency_response_from_real_imag(df_messreferenz, p0)
    
    # #region agent log
    debug_log("calculate_transfer_sn505.py:205", "After reading messreferenz", {
        "target_freqs_len": len(target_freqs),
        "target_spl_len": len(target_spl),
        "target_pressure_len": len(target_pressure),
        "target_freqs_range": [float(target_freqs.min()), float(target_freqs.max())] if len(target_freqs) > 0 else [0, 0],
        "target_pressure_sample": str(target_pressure[:5]) if len(target_pressure) > 0 else "EMPTY"
    }, "A", "run1")
    # #endregion
    
    # Read transfer messbogen (SN 505) - measured in user's test rig
    df_transfer = read_clio_frequency_response(transfer_path)
    freqs_transfer_messbogen, spl_transfer_messbogen, transfer_messbogen_pressure = calculate_frequency_response_from_real_imag(df_transfer, p0)
    
    # #region agent log
    debug_log("calculate_transfer_sn505.py:219", "After reading transfer messbogen", {
        "freqs_transfer_messbogen_len": len(freqs_transfer_messbogen),
        "spl_transfer_messbogen_len": len(spl_transfer_messbogen),
        "transfer_messbogen_pressure_len": len(transfer_messbogen_pressure),
        "freqs_transfer_messbogen_range": [float(freqs_transfer_messbogen.min()), float(freqs_transfer_messbogen.max())] if len(freqs_transfer_messbogen) > 0 else [0, 0],
        "transfer_messbogen_pressure_sample": str(transfer_messbogen_pressure[:5]) if len(transfer_messbogen_pressure) > 0 else "EMPTY"
    }, "A", "run1")
    # #endregion
    
    # Read supplier measurement of SN505 from Excel (original supplier measurement)
    print(f"   Reading supplier measurement of SN {sn_505} from Excel")
    try:
        freqs_supplier_excel, spl_supplier_excel = opt_shared.read_supplier_excel_spl(supplier_path, sn_505)
        print(f"   ✅ Read supplier measurement of SN {sn_505} successfully")
    except Exception as e:
        raise ValueError(f"Failed to read SN {sn_505} from supplier Excel file: {e}")
    
    # #region agent log
    debug_log("calculate_transfer_sn505.py:232", "After reading supplier Excel", {
        "freqs_supplier_excel_len": len(freqs_supplier_excel),
        "spl_supplier_excel_len": len(spl_supplier_excel),
        "freqs_supplier_excel_range": [float(freqs_supplier_excel.min()), float(freqs_supplier_excel.max())] if len(freqs_supplier_excel) > 0 else [0, 0]
    }, "A", "run1")
    # #endregion
    
    # Apply 1/3 octave smoothing to frequency responses
    print(f"   Applying 1/3 octave smoothing to frequency responses")
    target_spl_smooth = opt_shared.smooth_spectrum_db(target_spl, target_freqs, 1/3)
    spl_transfer_messbogen_smooth = opt_shared.smooth_spectrum_db(spl_transfer_messbogen, freqs_transfer_messbogen, 1/3)
    spl_supplier_excel_smooth = opt_shared.smooth_spectrum_db(spl_supplier_excel, freqs_supplier_excel, 1/3)
    
    # Convert smoothed SPL back to pressure for transfer function calculation
    target_pressure = p0 * 10 ** (target_spl_smooth / 20)
    transfer_messbogen_pressure = p0 * 10 ** (spl_transfer_messbogen_smooth / 20)
    supplier_pressure_excel = p0 * 10 ** (spl_supplier_excel_smooth / 20)
    
    # Store smoothed SPL for later use in gain optimization and plotting
    target_spl = target_spl_smooth
    spl_transfer_messbogen = spl_transfer_messbogen_smooth
    spl_supplier_excel = spl_supplier_excel_smooth
    
    # For backward compatibility, also set supplier variables (used in later steps)
    freqs_supplier = freqs_transfer_messbogen
    spl_supplier = spl_transfer_messbogen
    # Note: supplier_pressure is not set here for Clio measurements - use supplier_pressure_excel instead
    supplier_pressure = transfer_messbogen_pressure  # For backward compatibility
    
    print(f"   ✅ Clio measurements read and smoothed successfully")
    print(f"   Messreferenz: {len(target_freqs)} points, SPL range: {target_spl.min():.1f} - {target_spl.max():.1f} dB")
    print(f"   Transfer Messbogen (test rig): {len(freqs_transfer_messbogen)} points, SPL range: {spl_transfer_messbogen.min():.1f} - {spl_transfer_messbogen.max():.1f} dB")
    print(f"   Supplier Excel (SN {sn_505}): {len(freqs_supplier_excel)} points, SPL range: {spl_supplier_excel.min():.1f} - {spl_supplier_excel.max():.1f} dB")
    
    # Skip to interpolation step (Step 5)
    skip_to_interpolation = True
    
else:
    # Original impulse response method
    skip_to_interpolation = False
    print(f"\n1. Reading target impulse response: {target_file}")
    # #region agent log
    debug_log("calculate_transfer_sn505.py:34", "Starting target file read", {"target_path": target_path}, "A", "run1")
    # #endregion
    try:
        time_target, impulse_target_df = auto_filter.read_impulse_response_txt_with_time(target_path)
        print(f"   ✅ Read target file successfully")
        # #region agent log
        debug_log("calculate_transfer_sn505.py:37", "Target file read success", {"time_shape": str(time_target.shape), "impulse_shape": str(impulse_target_df.shape)}, "A", "run1")
        # #endregion
        
        # Extract time values (skip descriptor at index 0)
        # #region agent log
        debug_log("calculate_transfer_sn505.py:40", "Before time extraction", {"time_target_shape": str(time_target.shape), "time_target_sample": str(time_target[0, :5])}, "B", "run1")
        # #endregion
        time_values = time_target[0, 1:].astype(float)
        # #region agent log
        debug_log("calculate_transfer_sn505.py:40", "After time extraction", {"time_values_len": len(time_values), "time_min": float(time_values.min()), "time_max": float(time_values.max())}, "B", "run1")
        # #endregion
        
        # Extract impulse response data
        # Skip first column (header text), extract numeric data from columns 1+
        # #region agent log
        debug_log("calculate_transfer_sn505.py:44", "Starting IR extraction", {"impulse_df_rows": impulse_target_df.shape[0], "impulse_df_cols": impulse_target_df.shape[1]}, "C", "run1")
        # #endregion
        
        # Extract from first row, skip column 0 (header), get columns 1 onwards
        if impulse_target_df.shape[0] == 0:
            raise ValueError("No impulse response data found in target file")
        
        # Get first row, skip first column (index 0), extract from column 1 onwards
        row_data = impulse_target_df.iloc[0, 1:].values  # Skip column 0, get columns 1+
        # #region agent log
        debug_log("calculate_transfer_sn505.py:50", "Extracting IR from row 0, columns 1+", {"row_data_len": len(row_data), "row_sample": str(row_data[:5])}, "C", "run1")
        # #endregion
        
        try:
            target_ir = row_data.astype(float)
            # #region agent log
            debug_log("calculate_transfer_sn505.py:54", "Successfully extracted numeric IR", {"ir_length": len(target_ir), "ir_sample": str(target_ir[:5])}, "C", "run1")
            # #endregion
        except (ValueError, TypeError) as e:
            # #region agent log
            debug_log("calculate_transfer_sn505.py:56", "Failed to convert IR to float", {"error": str(e)[:100]}, "C", "run1")
            # #endregion
            raise ValueError(f"Could not convert impulse response data to numeric: {e}")
        
        print(f"   Time range: {time_values.min():.6f} - {time_values.max():.6f} s")
        print(f"   Impulse length: {len(target_ir)} samples")
        
    except Exception as e:
        # #region agent log
        debug_log("calculate_transfer_sn505.py:61", "Target file read failed", {"error": str(e)}, "A", "run1")
        # #endregion
        raise ValueError(f"Failed to read target file: {e}")

    # ========== STEP 2: Convert target impulse to frequency domain ==========
    print(f"\n2. Converting target impulse to frequency domain (fs={fs} Hz)")
    # #region agent log
    debug_log("calculate_transfer_sn505.py:64", "Before FFT conversion", {"target_ir_len": len(target_ir), "fs": fs}, "D", "run1")
    # #endregion
    n_fft = len(target_ir)
    # Use next power of 2 for better FFT resolution
    n_fft_padded = 2 ** int(np.ceil(np.log2(n_fft)))
    # #region agent log
    debug_log("calculate_transfer_sn505.py:67", "FFT parameters", {"n_fft": n_fft, "n_fft_padded": n_fft_padded}, "D", "run1")
    # #endregion

    # FFT with proper normalization
    # Use norm="forward" which divides by n_fft_padded (FFT length), matching Optimization_fasterExecution_V4.py line 272
    # This is equivalent to: target_fft = np.fft.rfft(target_ir, n=n_fft_padded) / n_fft_padded
    target_fft = np.fft.rfft(target_ir, n=n_fft_padded, norm="forward")
    target_freqs = np.fft.rfftfreq(n_fft_padded, 1/fs)
    target_pressure = np.abs(target_fft)  # Magnitude in Pa
    # #region agent log
    debug_log("calculate_transfer_sn505.py:71", "After FFT conversion", {"target_freqs_len": len(target_freqs), "freq_min": float(target_freqs.min()), "freq_max": float(target_freqs.max()), "pressure_min": float(target_pressure.min()), "pressure_max": float(target_pressure.max())}, "D", "run1")
    # #endregion

    # Calculate SPL for verification
    target_spl = 20 * np.log10(target_pressure / p0 + 1e-12)
    
    # Apply 1/3 octave smoothing to target frequency response
    print(f"   Applying 1/3 octave smoothing to target frequency response")
    target_spl = opt_shared.smooth_spectrum_db(target_spl, target_freqs, 1/3)
    
    # Convert smoothed SPL back to pressure for transfer function calculation
    target_pressure = p0 * 10 ** (target_spl / 20)
    
    print(f"   Frequency range: {target_freqs.min():.1f} - {target_freqs.max():.1f} Hz")
    print(f"   Frequency points: {len(target_freqs)}")
    print(f"   Target SPL range (smoothed): {target_spl.min():.1f} - {target_spl.max():.1f} dB")

    # Step 3: Read messbox SPL data for SN 505
    print(f"\n3. Reading messbox SPL data for SN {sn_505} from driver 003")
    try:
        freqs_supplier, spl_supplier = opt_shared.read_supplier_excel_spl(supplier_path, sn_505)
        print(f"   ✅ Read SN {sn_505} successfully")
    except Exception as e:
        raise ValueError(f"Failed to read SN {sn_505} from supplier file: {e}")

    # Step 4: Convert supplier SPL to pressure and apply smoothing
    print(f"\n4. Converting supplier SPL to pressure and applying 1/3 octave smoothing")
    # Apply 1/3 octave smoothing to supplier frequency response
    spl_supplier = opt_shared.smooth_spectrum_db(spl_supplier, freqs_supplier, 1/3)
    # Convert smoothed SPL to pressure
    supplier_pressure = p0 * 10 ** (spl_supplier / 20)

# ========== STEP 5: Find common frequency range and interpolate ==========
print(f"\n5. Interpolating to common frequency grid")
# #region agent log
if INPUT_SOURCE == 'clio_measurements':
    debug_log("calculate_transfer_sn505.py:89", "Before interpolation (Clio)", {
        "transfer_messbogen_freq_range": [float(freqs_transfer_messbogen.min()), float(freqs_transfer_messbogen.max())],
        "supplier_excel_freq_range": [float(freqs_supplier_excel.min()), float(freqs_supplier_excel.max())]
    }, "E", "run1")
else:
    debug_log("calculate_transfer_sn505.py:89", "Before interpolation (Impulse)", {"target_freq_range": [float(target_freqs.min()), float(target_freqs.max())], "supplier_freq_range": [float(freqs_supplier.min()), float(freqs_supplier.max())]}, "E", "run1")
# #endregion

if INPUT_SOURCE == 'clio_measurements':
    # For transfer function: use Transfer Messbogen and Supplier Excel
    freq_min = max(freqs_transfer_messbogen.min(), freqs_supplier_excel.min())
    freq_max = min(freqs_transfer_messbogen.max(), freqs_supplier_excel.max())
else:
    # For impulse response method: use target and supplier
    freq_min = max(target_freqs.min(), freqs_supplier.min())
    freq_max = min(target_freqs.max(), freqs_supplier.max())

# Fix: Ensure freq_min is never 0 for logspace (log10(0) = -inf)
# Use minimum non-zero frequency or 1 Hz, whichever is larger
if freq_min <= 0:
    # Find minimum non-zero frequency from both arrays
    if INPUT_SOURCE == 'clio_measurements':
        transfer_messbogen_freqs_nonzero = freqs_transfer_messbogen[freqs_transfer_messbogen > 0]
        supplier_excel_freqs_nonzero = freqs_supplier_excel[freqs_supplier_excel > 0]
        if len(transfer_messbogen_freqs_nonzero) > 0 and len(supplier_excel_freqs_nonzero) > 0:
            min_nonzero = min(transfer_messbogen_freqs_nonzero.min(), supplier_excel_freqs_nonzero.min())
            freq_min = max(min_nonzero, 1.0)  # At least 1 Hz
        else:
            freq_min = 1.0  # Fallback to 1 Hz
    else:
        target_freqs_nonzero = target_freqs[target_freqs > 0]
        supplier_freqs_nonzero = freqs_supplier[freqs_supplier > 0]
        if len(target_freqs_nonzero) > 0 and len(supplier_freqs_nonzero) > 0:
            min_nonzero = min(target_freqs_nonzero.min(), supplier_freqs_nonzero.min())
            freq_min = max(min_nonzero, 1.0)  # At least 1 Hz
        else:
            freq_min = 1.0  # Fallback to 1 Hz

# #region agent log
debug_log("calculate_transfer_sn505.py:92", "Common freq range calculated", {"freq_min": float(freq_min), "freq_max": float(freq_max)}, "E", "run1")
# #endregion

print(f"   Common range: {freq_min:.1f} - {freq_max:.1f} Hz")

# Create high-resolution frequency grid (logarithmic)
if INPUT_SOURCE == 'clio_measurements':
    num_points = max(len(freqs_transfer_messbogen), len(freqs_supplier_excel))
else:
    num_points = max(len(target_freqs), len(freqs_supplier))
common_freqs = np.logspace(np.log10(freq_min), np.log10(freq_max), num_points)

if INPUT_SOURCE == 'clio_measurements':
    # For transfer function: interpolate Transfer Messbogen and Supplier Excel
    transfer_messbogen_interp = interp1d(
        freqs_transfer_messbogen, transfer_messbogen_pressure,
        kind='linear', bounds_error=False, fill_value=np.nan
    )
    transfer_messbogen_pressure_interp = transfer_messbogen_interp(common_freqs)
    
    supplier_excel_interp = interp1d(
        freqs_supplier_excel, supplier_pressure_excel,
        kind='linear', bounds_error=False, fill_value=np.nan
    )
    supplier_excel_pressure_interp = supplier_excel_interp(common_freqs)
    
    # Remove NaN values
    valid_mask = ~(np.isnan(transfer_messbogen_pressure_interp) | np.isnan(supplier_excel_pressure_interp))
    transfer_freqs = common_freqs[valid_mask]
    transfer_messbogen_pressure_clean = transfer_messbogen_pressure_interp[valid_mask]
    supplier_excel_pressure_clean = supplier_excel_pressure_interp[valid_mask]
    
    # For backward compatibility and plotting, also interpolate Messreferenz
    target_interp = interp1d(
        target_freqs, target_pressure,
        kind='linear', bounds_error=False, fill_value=np.nan
    )
    target_pressure_interp = target_interp(common_freqs)
    target_pressure_clean = target_pressure_interp[valid_mask]
    
    # Set supplier_pressure_clean for transfer function calculation
    supplier_pressure_clean = supplier_excel_pressure_clean
else:
    # For impulse response method: use target and supplier
    target_interp = interp1d(
        target_freqs, target_pressure,
        kind='linear', bounds_error=False, fill_value=np.nan
    )
    target_pressure_interp = target_interp(common_freqs)
    
    supplier_interp = interp1d(
        freqs_supplier, supplier_pressure,
        kind='linear', bounds_error=False, fill_value=np.nan
    )
    supplier_pressure_interp = supplier_interp(common_freqs)
    
    # Remove NaN values
    valid_mask = ~(np.isnan(target_pressure_interp) | np.isnan(supplier_pressure_interp))
    transfer_freqs = common_freqs[valid_mask]
    target_pressure_clean = target_pressure_interp[valid_mask]
    supplier_pressure_clean = supplier_pressure_interp[valid_mask]

# #region agent log
if INPUT_SOURCE == 'clio_measurements':
    debug_log("calculate_transfer_sn505.py:352", "After interpolation and cleaning (Clio)", {
        "common_freqs_len": len(common_freqs),
        "transfer_messbogen_pressure_interp_len": len(transfer_messbogen_pressure_interp),
        "supplier_excel_pressure_interp_len": len(supplier_excel_pressure_interp),
        "target_pressure_interp_len": len(target_pressure_interp),
        "transfer_messbogen_nan_count": int(np.sum(np.isnan(transfer_messbogen_pressure_interp))),
        "supplier_excel_nan_count": int(np.sum(np.isnan(supplier_excel_pressure_interp))),
        "valid_mask_count": int(np.sum(valid_mask)),
        "transfer_freqs_len": len(transfer_freqs),
        "transfer_messbogen_pressure_clean_len": len(transfer_messbogen_pressure_clean),
        "supplier_excel_pressure_clean_len": len(supplier_excel_pressure_clean)
    }, "E", "run1")
else:
    debug_log("calculate_transfer_sn505.py:352", "After interpolation and cleaning (Impulse)", {
        "common_freqs_len": len(common_freqs),
        "target_pressure_interp_len": len(target_pressure_interp),
        "supplier_pressure_interp_len": len(supplier_pressure_interp),
        "target_nan_count": int(np.sum(np.isnan(target_pressure_interp))),
        "supplier_nan_count": int(np.sum(np.isnan(supplier_pressure_interp))),
        "valid_mask_count": int(np.sum(valid_mask)),
        "transfer_freqs_len": len(transfer_freqs),
        "target_pressure_clean_len": len(target_pressure_clean),
        "supplier_pressure_clean_len": len(supplier_pressure_clean)
    }, "E", "run1")
# #endregion

print(f"   Valid frequency points: {len(transfer_freqs)}")

# ========== STEP 6: Calculate transfer function ==========
print(f"\n6. Calculating transfer function")
if INPUT_SOURCE == 'clio_measurements':
    print(f"   Transfer Function = Transfer Messbogen (test rig) / Supplier Excel (original)")
    # #region agent log
    debug_log("calculate_transfer_sn505.py:122", "Before TF calculation (Clio)", {
        "transfer_messbogen_pressure_len": len(transfer_messbogen_pressure_clean),
        "supplier_excel_pressure_len": len(supplier_excel_pressure_clean),
        "transfer_messbogen_pressure_sample": str(transfer_messbogen_pressure_clean[:3]),
        "supplier_excel_pressure_sample": str(supplier_excel_pressure_clean[:3])
    }, "F", "run1")
    # #endregion
    # Transfer function = Transfer Messbogen (user's test rig) / Supplier Excel (original)
    transfer_function = auto_filter.calculateTransferFunction(
        transfer_messbogen_pressure_clean,  # output (user's test rig measurement)
        supplier_excel_pressure_clean  # input (supplier's original measurement)
    )
else:
    print(f"   Transfer Function = Target / Supplier (impulse response method)")
    # #region agent log
    debug_log("calculate_transfer_sn505.py:122", "Before TF calculation (Impulse)", {
        "target_pressure_len": len(target_pressure_clean),
        "supplier_pressure_len": len(supplier_pressure_clean),
        "target_pressure_sample": str(target_pressure_clean[:3]),
        "supplier_pressure_sample": str(supplier_pressure_clean[:3])
    }, "F", "run1")
    # #endregion
    # For impulse response method: use target and supplier
    transfer_function = auto_filter.calculateTransferFunction(
        target_pressure_clean,  # output (target)
        supplier_pressure_clean  # input (messbox)
    )
# #region agent log
debug_log("calculate_transfer_sn505.py:126", "After TF calculation", {"transfer_function_len": len(transfer_function), "nan_count": int(np.sum(np.isnan(transfer_function))), "tf_sample": str(transfer_function[:3])}, "F", "run1")
# #endregion

# Remove NaN values from transfer function
valid_tf_mask = ~np.isnan(transfer_function)
transfer_freqs_final = transfer_freqs[valid_tf_mask]
transfer_function_final = transfer_function[valid_tf_mask]
# #region agent log
debug_log("calculate_transfer_sn505.py:131", "After NaN removal", {"final_freqs_len": len(transfer_freqs_final), "final_tf_len": len(transfer_function_final), "tf_min": float(transfer_function_final.min()), "tf_max": float(transfer_function_final.max())}, "F", "run1")
# #endregion

print(f"   ✅ Transfer function calculated")
print(f"   Frequency range: {transfer_freqs_final.min():.1f} - {transfer_freqs_final.max():.1f} Hz")
print(f"   Transfer function range: {transfer_function_final.min():.4f} - {transfer_function_final.max():.4f}")

# ========== STEP 7: Save transfer functions for all drivers ==========
print(f"\n7. Saving transfer functions for all drivers")
output_dir = DATA_DIR
os.makedirs(output_dir, exist_ok=True)

# Save transfer function for each driver
for driver in drivers:
    if driver not in transfer_functions:
        print(f"   ⚠️ Skipping {driver} - no transfer function calculated")
        continue
    
    result = transfer_functions[driver]
    output_file = os.path.join(output_dir, f"transfer_function_{driver}.npz")
    
    # Prepare metadata
    metadata = {
        'driver_type': driver,
        'speaker_config': SPEAKER_CONFIG,
        'sample_number': sn_505,
        'sampling_rate': fs,
        'input_source': INPUT_SOURCE
    }
    
    if driver == 'woofer':
        metadata.update({
            'source': 'Clio Measurements',
            'target_file': woofer_target_file,
            'supplier_file': os.path.basename(supplier_path),
            'transfer_messbogen_file': woofer_transfer_messbogen_file,
            'driver_code': '003'
        })
    elif driver == 'tweeter':
        metadata.update({
            'source': 'Messbox IR + Clio Messplatz',
            'messbox_ir_file': tweeter_messbox_ir_file,
            'messplatz_file': tweeter_messplatz_file
        })
    
    # Save transfer function data
    save_dict = {
        'frequencies': result['transfer_freqs'],
        'transfer_function': result['transfer_function'],
        'input_freqs': result['input_freqs'],
        'input_spl': result['input_spl'],
        'input_pressure': result['input_pressure'],
        'output_freqs': result['output_freqs'],
        'output_spl': result['output_spl'],
        'output_pressure': result['output_pressure'],
        'metadata': metadata
    }
    
    # Add target data if available (woofer has it, tweeter doesn't in Phase 1)
    if result['target_freqs'] is not None:
        save_dict['target_freqs'] = result['target_freqs']
        save_dict['target_spl'] = result['target_spl']
        save_dict['target_pressure'] = result['target_pressure']
    
    np.savez(output_file, **save_dict)
    print(f"   ✅ Saved {driver} transfer function to: {output_file}")

# Backward compatibility: Also save as transfer_function_sn505.npz (woofer only)
if 'woofer' in transfer_functions:
    result = transfer_functions['woofer']
    output_file = os.path.join(output_dir, "transfer_function_sn505.npz")
    
    save_dict = {
        'frequencies': result['transfer_freqs'],
        'transfer_function': result['transfer_function'],
        'target_freqs': result['target_freqs'],
        'target_pressure': result['target_pressure'],
        'input_freqs': result['input_freqs'],
        'input_spl': result['input_spl'],
        'input_pressure': result['input_pressure'],
        'output_freqs': result['output_freqs'],
        'output_spl': result['output_spl'],
        'output_pressure': result['output_pressure'],
        'metadata': {
            'source': 'Clio Measurements',
            'target_file': woofer_target_file,
            'supplier_file': os.path.basename(supplier_path),
            'transfer_messbogen_file': woofer_transfer_messbogen_file,
            'sample_number': sn_505,
            'driver': '003',
            'sampling_rate': fs,
            'input_source': INPUT_SOURCE
        }
    }
    np.savez(output_file, **save_dict)
    print(f"   ✅ Saved backward compatibility file: {output_file}")

# #region agent log
log_debug("calculate_transfer_sn505.py:394", "STEP 7 COMPLETE - Before Step 8", {
    "output_file_saved": os.path.exists(output_file) if 'output_file' in locals() else False,
    "output_dir": output_dir,
    "output_dir_exists": os.path.exists(output_dir),
    "output_dir_writable": os.access(output_dir, os.W_OK) if os.path.exists(output_dir) else False
}, "A", "run1")
# #endregion

# ========== STEP 8: Generate combined plots for all drivers ==========
print(f"\n8. Generating combined plots for all drivers")

# Determine plot layout based on number of drivers
num_drivers = len(drivers)
subplots_per_driver = 6  # 6 subplots per driver
total_subplots = num_drivers * subplots_per_driver

# Create figure with appropriate size
fig_height = 6 * num_drivers  # 6 inches per driver row
fig = plt.figure(figsize=(18, fig_height))

# Plot each driver
for driver_idx, driver in enumerate(drivers):
    if driver not in transfer_functions:
        continue
    
    result = transfer_functions[driver]
    freq_min = result['freq_min']
    freq_max = result['freq_max']
    
    # Calculate subplot positions (each driver gets 6 subplots in a row)
    base_subplot = driver_idx * subplots_per_driver + 1
    
    # Plot 1: Frequency Response Comparison
    ax1 = plt.subplot(num_drivers, 6, base_subplot)
    if driver == 'woofer' and result['target_freqs'] is not None:
        ax1.semilogx(result['target_freqs'], result['target_spl'], 
                   label='Messreferenz (Target)', linewidth=2, color='blue', alpha=0.8, linestyle='--')
    ax1.semilogx(result['output_freqs'], result['output_spl'], 
               label='Output (Test Rig)', linewidth=2, color='red', alpha=0.8)
    ax1.semilogx(result['input_freqs'], result['input_spl'], 
               label='Input (Supplier/Original)', linewidth=2, color='green', alpha=0.8)
    ax1.set_xlabel('Frequency [Hz]', fontsize=10)
    ax1.set_ylabel('SPL [dB]', fontsize=10)
    ax1.set_title(f'{driver.capitalize()}: Frequency Response Comparison', fontsize=11, fontweight='bold')
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(True, which='both', linestyle=':', alpha=0.5)
    ax1.set_xlim([freq_min, freq_max])
    
    # Plot 2: Transfer Function (Linear)
    ax2 = plt.subplot(num_drivers, 6, base_subplot + 1)
    ax2.semilogx(result['transfer_freqs'], result['transfer_function'], 
                linewidth=2, color='green', alpha=0.8)
    ax2.set_xlabel('Frequency [Hz]', fontsize=10)
    ax2.set_ylabel('Transfer Function (linear)', fontsize=10)
    ax2.set_title(f'{driver.capitalize()}: Transfer Function (Linear)', fontsize=11, fontweight='bold')
    ax2.grid(True, which='both', linestyle=':', alpha=0.5)
    ax2.set_xlim([freq_min, freq_max])
    
    # Plot 3: Transfer Function (dB)
    ax3 = plt.subplot(num_drivers, 6, base_subplot + 2)
    transfer_db = 20 * np.log10(result['transfer_function'] + 1e-12)
    ax3.semilogx(result['transfer_freqs'], transfer_db, 
                linewidth=2, color='purple', alpha=0.8)
    ax3.set_xlabel('Frequency [Hz]', fontsize=10)
    ax3.set_ylabel('Transfer Function [dB]', fontsize=10)
    ax3.set_title(f'{driver.capitalize()}: Transfer Function (dB)', fontsize=11, fontweight='bold')
    ax3.grid(True, which='both', linestyle=':', alpha=0.5)
    ax3.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax3.set_xlim([freq_min, freq_max])
    
    # Plot 4: Target Frequency Response (if available)
    ax4 = plt.subplot(num_drivers, 6, base_subplot + 3)
    if result['target_freqs'] is not None:
        ax4.semilogx(result['target_freqs'], result['target_spl'], 
                    linewidth=2, color='blue', alpha=0.8)
        ax4.set_title(f'{driver.capitalize()}: Target Frequency Response', fontsize=11, fontweight='bold')
    else:
        ax4.text(0.5, 0.5, 'No target data\n(Phase 1)', ha='center', va='center', transform=ax4.transAxes)
        ax4.set_title(f'{driver.capitalize()}: Target (N/A)', fontsize=11, fontweight='bold')
    ax4.set_xlabel('Frequency [Hz]', fontsize=10)
    ax4.set_ylabel('SPL [dB]', fontsize=10)
    ax4.grid(True, which='both', linestyle=':', alpha=0.5)
    if result['target_freqs'] is not None:
        ax4.set_xlim([freq_min, freq_max])
    
    # Plot 5: Input Frequency Response
    ax5 = plt.subplot(num_drivers, 6, base_subplot + 4)
    ax5.semilogx(result['input_freqs'], result['input_spl'], 
                linewidth=2, color='green', alpha=0.8)
    ax5.set_xlabel('Frequency [Hz]', fontsize=10)
    ax5.set_ylabel('SPL [dB]', fontsize=10)
    if driver == 'woofer':
        ax5.set_title(f'{driver.capitalize()}: Supplier Excel Frequency Response', fontsize=11, fontweight='bold')
    else:
        ax5.set_title(f'{driver.capitalize()}: Messbox Frequency Response', fontsize=11, fontweight='bold')
    ax5.grid(True, which='both', linestyle=':', alpha=0.5)
    ax5.set_xlim([freq_min, freq_max])
    
    # Plot 6: Simulated Response
    ax6 = plt.subplot(num_drivers, 6, base_subplot + 5)
    simulated_pressure = result['input_pressure'] * result['transfer_function']
    simulated_spl = 20 * np.log10(simulated_pressure / p0 + 1e-12)
    ax6.semilogx(result['transfer_freqs'], simulated_spl, 
                label='Simulated (Input × TF)', linewidth=2, color='orange', alpha=0.8)
    output_spl_clean = 20 * np.log10(result['output_pressure'] / p0 + 1e-12)
    ax6.semilogx(result['transfer_freqs'], output_spl_clean,
                label='Actual Output', linewidth=2, color='red', linestyle=':', alpha=0.8)
    ax6.set_xlabel('Frequency [Hz]', fontsize=10)
    ax6.set_ylabel('SPL [dB]', fontsize=10)
    ax6.set_title(f'{driver.capitalize()}: Simulated Response', fontsize=11, fontweight='bold')
    ax6.legend(loc='best', fontsize=9)
    ax6.grid(True, which='both', linestyle=':', alpha=0.5)
    ax6.set_xlim([freq_min, freq_max])

# Set main title
plt.suptitle(f'Transfer Function Analysis: {SPEAKER_CONFIG} Speaker Configuration - SN {sn_505}', 
             fontsize=16, fontweight='bold', y=0.998)
plt.tight_layout(rect=[0, 0, 1, 0.995])
plot_file = os.path.join(output_dir, "transfer_function_all_drivers_plot.png")

# Save plot
try:
    plt.savefig(plot_file, dpi=150, bbox_inches='tight')
    print(f"   ✅ Saved plot to: {plot_file}")
    if os.path.exists(plot_file):
        file_size = os.path.getsize(plot_file)
        print(f"   Plot file size: {file_size / 1024:.1f} KB")
except Exception as e:
    print(f"   ❌ Error saving plot: {e}")
    import traceback
    traceback.print_exc()

# ========== STEP 8.5: Plot tweeter impulse responses for verification ==========
if 'tweeter' in transfer_functions:
    print(f"\n8.5. Generating tweeter impulse response verification plot")
    tweeter_result = transfer_functions['tweeter']
    
    if 'time_messbox' in tweeter_result and 'impulse_messbox' in tweeter_result:
        fig_ir = plt.figure(figsize=(16, 10))
        
        time_messbox = tweeter_result['time_messbox']
        impulse_messbox = tweeter_result['impulse_messbox']
        time_messplatz = tweeter_result['time_messplatz']
        impulse_messplatz = tweeter_result['impulse_messplatz']
        
        # Ensure arrays have the same length before plotting
        min_len_messbox = min(len(time_messbox), len(impulse_messbox))
        min_len_messplatz = min(len(time_messplatz), len(impulse_messplatz))
        
        time_messbox = time_messbox[:min_len_messbox]
        impulse_messbox = impulse_messbox[:min_len_messbox]
        time_messplatz = time_messplatz[:min_len_messplatz]
        impulse_messplatz = impulse_messplatz[:min_len_messplatz]
        
        # Convert time to milliseconds for better readability
        time_messbox_ms = time_messbox * 1000
        time_messplatz_ms = time_messplatz * 1000
        
        # Plot 1: Messbox IR - Full view
        ax1 = plt.subplot(2, 2, 1)
        ax1.plot(time_messbox_ms, impulse_messbox, 
                linewidth=2, color='blue', alpha=0.8)
        ax1.set_xlabel('Time [ms]', fontsize=12)
        ax1.set_ylabel('Amplitude [Pa]', fontsize=12)
        ax1.set_title('Messbox IR (Supplier/Original): Full View', fontsize=13, fontweight='bold')
        ax1.grid(True, which='both', linestyle=':', alpha=0.5)
        if len(time_messbox_ms) > 0:
            max_time_messbox = min(time_messbox_ms.max(), 20)
            ax1.set_xlim([0, max_time_messbox])
        # Add scale info
        if len(impulse_messbox) > 0:
            ax1.text(0.02, 0.98, f'Max: {impulse_messbox.max():.2f} Pa\nMin: {impulse_messbox.min():.2f} Pa', 
                    transform=ax1.transAxes, fontsize=10, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # Plot 2: Messplatz IR - Full view
        ax2 = plt.subplot(2, 2, 2)
        ax2.plot(time_messplatz_ms, impulse_messplatz, 
                linewidth=2, color='red', alpha=0.8)
        ax2.set_xlabel('Time [ms]', fontsize=12)
        ax2.set_ylabel('Amplitude [Pa]', fontsize=12)
        ax2.set_title('Messplatz IR (Test Rig): Full View', fontsize=13, fontweight='bold')
        ax2.grid(True, which='both', linestyle=':', alpha=0.5)
        if len(time_messplatz_ms) > 0:
            max_time_messplatz = min(time_messplatz_ms.max(), 20)
            ax2.set_xlim([0, max_time_messplatz])
        # Add scale info
        if len(impulse_messplatz) > 0:
            ax2.text(0.02, 0.98, f'Max: {impulse_messplatz.max():.2f} Pa\nMin: {impulse_messplatz.min():.2f} Pa', 
                    transform=ax2.transAxes, fontsize=10, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # Plot 3: Messbox IR - Zoomed view (0-5 ms)
        ax3 = plt.subplot(2, 2, 3)
        ax3.plot(time_messbox_ms, impulse_messbox, 
                linewidth=2, color='blue', alpha=0.8)
        ax3.set_xlabel('Time [ms]', fontsize=12)
        ax3.set_ylabel('Amplitude [Pa]', fontsize=12)
        ax3.set_title('Messbox IR: Zoomed View (0-5 ms)', fontsize=13, fontweight='bold')
        ax3.grid(True, which='both', linestyle=':', alpha=0.5)
        ax3.set_xlim([0, 5])
        
        # Plot 4: Messplatz IR - Zoomed view (0-5 ms)
        ax4 = plt.subplot(2, 2, 4)
        ax4.plot(time_messplatz_ms, impulse_messplatz, 
                linewidth=2, color='red', alpha=0.8)
        ax4.set_xlabel('Time [ms]', fontsize=12)
        ax4.set_ylabel('Amplitude [Pa]', fontsize=12)
        ax4.set_title('Messplatz IR: Zoomed View (0-5 ms)', fontsize=13, fontweight='bold')
        ax4.grid(True, which='both', linestyle=':', alpha=0.5)
        ax4.set_xlim([0, 5])
        
        plt.suptitle('Tweeter Impulse Response Verification: Messbox (Supplier) vs Messplatz (Test Rig)', 
                     fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout(rect=[0, 0, 1, 0.99])
        
        ir_plot_file = os.path.join(output_dir, "tweeter_impulse_responses_verification.png")
        try:
            plt.savefig(ir_plot_file, dpi=150, bbox_inches='tight')
            print(f"   ✅ Saved tweeter IR verification plot to: {ir_plot_file}")
            if os.path.exists(ir_plot_file):
                file_size = os.path.getsize(ir_plot_file)
                print(f"   Plot file size: {file_size / 1024:.1f} KB")
        except Exception as e:
            print(f"   ❌ Error saving tweeter IR plot: {e}")
            import traceback
            traceback.print_exc()
        plt.close(fig_ir)

print(f"\n{'='*80}")
print(f"Transfer function calculation complete!")
print(f"{'='*80}")
print(f"Processed {len(transfer_functions)} driver(s): {', '.join(transfer_functions.keys())}")
print(f"Saved transfer functions to: {output_dir}")
print(f"Saved plot to: {plot_file}")

# ========== STEP 9: Gain Optimization (Optional) - DEPRECATED ==========
# Note: Gain optimization code is kept for future use but is currently disabled
# (RUN_GAIN_OPTIMIZATION = False)
if RUN_GAIN_OPTIMIZATION:
    print(f"\n9. Gain Optimization")
    print(f"   Optimizing gain to match {'Messreferenz Produktion' if INPUT_SOURCE == 'clio_measurements' else 'Target'} target")
    
    # Import optimizer_shared for gain optimization
    import optimizer_shared as opt_shared
    
    # Prepare data for gain optimization
    # Use the same frequency grid as transfer function for consistency
    freqs_high_res = transfer_freqs_final
    
    # Interpolate input measurement SPL to high-res grid
    if INPUT_SOURCE == 'clio_measurements':
        # For Clio measurements, we already have the SPL data
        interp_input_spl = interp1d(
            freqs_supplier, spl_supplier,
            kind='linear', bounds_error=False, fill_value=np.nan
        )
        input_spl_high_res = interp_input_spl(freqs_high_res)
        
        # Interpolate target SPL to high-res grid
        interp_target_spl = interp1d(
            target_freqs, target_spl,
            kind='linear', bounds_error=False, fill_value=np.nan
        )
        target_spl_high_res = interp_target_spl(freqs_high_res)
    else:
        # For impulse response method
        interp_input_spl = interp1d(
            freqs_supplier, spl_supplier,
            kind='linear', bounds_error=False, fill_value=np.nan
        )
        input_spl_high_res = interp_input_spl(freqs_high_res)
        
        # Interpolate target SPL to high-res grid
        # Use already-smoothed target_spl instead of recalculating from pressure
        # (target_spl was smoothed at line 337, and target_pressure was derived from it)
        interp_target_spl = interp1d(
            target_freqs, target_spl,
            kind='linear', bounds_error=False, fill_value=np.nan
        )
        target_spl_high_res = interp_target_spl(freqs_high_res)
    
    # Remove NaN values
    valid_spl_mask = ~(np.isnan(input_spl_high_res) | np.isnan(target_spl_high_res))
    freqs_opt = freqs_high_res[valid_spl_mask]
    input_spl_opt = input_spl_high_res[valid_spl_mask]
    target_spl_opt = target_spl_high_res[valid_spl_mask]
    
    print(f"   Frequency grid for optimization: {len(freqs_opt)} points")
    print(f"   Frequency range: {freqs_opt.min():.1f} - {freqs_opt.max():.1f} Hz")
    
    # Target is already smoothed from earlier steps (1/3 octave), no need to smooth again
    print(f"   Using pre-smoothed target spectrum (1/3 octave)")
    smooth_target = target_spl_opt
    
    # Run gain optimization
    print(f"   Optimization range: {GAIN_OPTIMIZATION_LOWER_FREQ} - {GAIN_OPTIMIZATION_UPPER_FREQ} Hz")
    optimized_gain, adjusted_amplitude, _ = opt_shared.optimizeGain_short(
        input_spl_opt,  # Measured/input amplitude
        None,  # No impulse response needed for gain-only optimization
        freqs_opt,  # Frequency axis
        GAIN_OPTIMIZATION_LOWER_FREQ,  # Lower frequency bound
        GAIN_OPTIMIZATION_UPPER_FREQ,  # Upper frequency bound
        smooth_target  # Target (smoothed)
    )
    
    print(f"   ✅ Gain optimization complete")
    print(f"   Optimized gain: {optimized_gain:.2f} dB")
    
    # Calculate results
    adjusted_spl = input_spl_opt + optimized_gain
    difference = adjusted_spl - target_spl_opt
    smooth_adjusted = opt_shared.smooth_spectrum_db(adjusted_amplitude, freqs_opt, 1/3)
    
    print(f"   Mean difference (adjusted vs target): {np.nanmean(difference):.2f} dB")
    print(f"   RMS difference: {np.sqrt(np.nanmean(difference**2)):.2f} dB")
    
    # Update the saved data to include gain optimization results
    print(f"\n   Updating saved data with gain optimization results...")
    # Reload the saved data and add gain optimization results
    saved_data = np.load(output_file, allow_pickle=True)
    updated_metadata = dict(saved_data['metadata'].item()) if 'metadata' in saved_data else {}
    updated_metadata.update({
        'gain_optimization': True,
        'optimized_gain_db': float(optimized_gain),
        'gain_optimization_range': f'{GAIN_OPTIMIZATION_LOWER_FREQ}-{GAIN_OPTIMIZATION_UPPER_FREQ} Hz'
    })
    
    # Save updated data
    np.savez(
        output_file,
        frequencies=transfer_freqs_final,
        transfer_function=transfer_function_final,
        target_freqs=target_freqs if INPUT_SOURCE == 'clio_measurements' else saved_data['target_freqs'],
        target_pressure=target_pressure if INPUT_SOURCE == 'clio_measurements' else saved_data['target_pressure'],
        supplier_freqs=freqs_supplier,
        supplier_pressure=supplier_pressure,
        optimized_gain=optimized_gain,
        freqs_optimization=freqs_opt,
        adjusted_amplitude=adjusted_amplitude,
        smooth_target=smooth_target,
        metadata=updated_metadata
    )
    
    # Update the plot to include gain optimization results
    print(f"   Updating plot with gain optimization results...")
    
    # Create comprehensive plots with gain optimization
    fig = plt.figure(figsize=(16, 12))
    
    # Plot 1: Frequency Response Comparison (Top Left)
    ax1 = plt.subplot(2, 3, 1)
    if INPUT_SOURCE == 'clio_measurements':
        ax1.semilogx(target_freqs, target_spl, 
                   label='Messreferenz (Target)', linewidth=2, color='blue', alpha=0.8)
        ax1.semilogx(freqs_supplier, spl_supplier, 
                   label=f'Transfer Messbogen (SN {sn_505})', linewidth=2, color='red', alpha=0.8)
    else:
        target_spl_plot = 20 * np.log10(target_pressure / p0 + 1e-12)
        ax1.semilogx(target_freqs, target_spl_plot, 
                   label='Target (from IR)', linewidth=2, color='blue', alpha=0.8)
        ax1.semilogx(freqs_supplier, spl_supplier, 
                   label=f'SN {sn_505} Messbox', linewidth=2, color='red', alpha=0.8)
    ax1.set_xlabel('Frequency [Hz]', fontsize=11)
    ax1.set_ylabel('SPL [dB]', fontsize=11)
    ax1.set_title('Frequency Response Comparison', fontsize=12, fontweight='bold')
    ax1.legend(loc='best', fontsize=10)
    ax1.grid(True, which='both', linestyle=':', alpha=0.5)
    ax1.set_xlim([freq_min, freq_max])
    
    # Plot 2: Transfer Function (Linear) - Top Middle
    ax2 = plt.subplot(2, 3, 2)
    ax2.semilogx(transfer_freqs_final, transfer_function_final, 
                linewidth=2, color='green', alpha=0.8)
    ax2.set_xlabel('Frequency [Hz]', fontsize=11)
    ax2.set_ylabel('Transfer Function (linear)', fontsize=11)
    if INPUT_SOURCE == 'clio_measurements':
        ax2.set_title('Transfer Function: Test Rig / Supplier (Linear)', fontsize=12, fontweight='bold')
    else:
        ax2.set_title('Transfer Function (Linear)', fontsize=12, fontweight='bold')
    ax2.grid(True, which='both', linestyle=':', alpha=0.5)
    ax2.set_xlim([freq_min, freq_max])
    
    # Plot 3: Transfer Function (dB) - Top Right
    ax3 = plt.subplot(2, 3, 3)
    transfer_db = 20 * np.log10(transfer_function_final + 1e-12)
    ax3.semilogx(transfer_freqs_final, transfer_db, 
                linewidth=2, color='purple', alpha=0.8)
    ax3.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax3.set_xlabel('Frequency [Hz]', fontsize=11)
    ax3.set_ylabel('Transfer Function [dB]', fontsize=11)
    if INPUT_SOURCE == 'clio_measurements':
        ax3.set_title('Transfer Function: Test Rig / Supplier (dB)', fontsize=12, fontweight='bold')
    else:
        ax3.set_title('Transfer Function (dB)', fontsize=12, fontweight='bold')
    ax3.grid(True, which='both', linestyle=':', alpha=0.5)
    ax3.set_xlim([freq_min, freq_max])
    
    # Plot 4: Gain Optimization Result - Bottom Left
    ax4 = plt.subplot(2, 3, 4)
    ax4.semilogx(freqs_opt, target_spl_opt, 
                label='Target', linewidth=2, color='blue', alpha=0.8)
    ax4.semilogx(freqs_opt, input_spl_opt, 
                label='Input (Original)', linewidth=2, color='red', alpha=0.7, linestyle='--')
    ax4.semilogx(freqs_opt, adjusted_amplitude, 
                label=f'Input + {optimized_gain:.2f} dB', linewidth=2, color='orange', alpha=0.8)
    ax4.set_xlabel('Frequency [Hz]', fontsize=11)
    ax4.set_ylabel('SPL [dB]', fontsize=11)
    ax4.set_title('Gain Optimization Result', fontsize=12, fontweight='bold')
    ax4.legend(loc='best', fontsize=10)
    ax4.grid(True, which='both', linestyle=':', alpha=0.5)
    ax4.set_xlim([freq_min, freq_max])
    
    # Plot 5: Smoothed Comparison - Bottom Middle
    ax5 = plt.subplot(2, 3, 5)
    ax5.semilogx(freqs_opt, smooth_target, 
                label='Target (Smoothed)', linewidth=2, color='blue', alpha=0.8)
    ax5.semilogx(freqs_opt, smooth_adjusted, 
                label='Adjusted (Smoothed)', linewidth=2, color='orange', alpha=0.8)
    ax5.set_xlabel('Frequency [Hz]', fontsize=11)
    ax5.set_ylabel('SPL [dB]', fontsize=11)
    ax5.set_title('Smoothed Comparison (1/3 Octave)', fontsize=12, fontweight='bold')
    ax5.legend(loc='best', fontsize=10)
    ax5.grid(True, which='both', linestyle=':', alpha=0.5)
    ax5.set_xlim([freq_min, freq_max])
    
    # Plot 6: Difference - Bottom Right
    ax6 = plt.subplot(2, 3, 6)
    ax6.semilogx(freqs_opt, difference, 
                linewidth=2, color='purple', alpha=0.8)
    ax6.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax6.set_xlabel('Frequency [Hz]', fontsize=11)
    ax6.set_ylabel('Difference [dB]', fontsize=11)
    ax6.set_title(f'Difference: Adjusted - Target (Gain: {optimized_gain:.2f} dB)', fontsize=12, fontweight='bold')
    ax6.grid(True, which='both', linestyle=':', alpha=0.5)
    ax6.set_xlim([freq_min, freq_max])
    
    if INPUT_SOURCE == 'clio_measurements':
        plt.suptitle(f'Transfer Function & Gain Optimization: SN {sn_505} vs Messreferenz Produktion', 
                     fontsize=14, fontweight='bold', y=0.995)
    else:
        plt.suptitle(f'Transfer Function & Gain Optimization: Target vs SN {sn_505} Messbox', 
                     fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    
    # #region agent log
    log_debug("calculate_transfer_sn505.py:829", "STEP 9 - Before saving gain optimization plot", {
        "plot_file_defined": "plot_file" in locals() or "plot_file" in globals(),
        "plot_file": plot_file if ("plot_file" in locals() or "plot_file" in globals()) else "NOT DEFINED",
        "output_dir": output_dir if "output_dir" in locals() or "output_dir" in globals() else "NOT DEFINED",
        "figure_exists": "fig" in locals() or "fig" in globals()
    }, "F", "run1")
    # #endregion
    
    # Note: Gain optimization would save to transfer_function_all_drivers_plot.png
    # Currently disabled - using the main multi-driver plot instead
    plot_file = os.path.join(output_dir, "transfer_function_all_drivers_plot.png")
    
    # Save plot with error handling
    try:
        # #region agent log
        log_debug("calculate_transfer_sn505.py:843", "Calling plt.savefig in Step 9", {
            "plot_file": plot_file,
            "output_dir_exists": os.path.exists(output_dir) if "output_dir" in locals() or "output_dir" in globals() else False
        }, "F", "run1")
        # #endregion
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        # #region agent log
        log_debug("calculate_transfer_sn505.py:848", "plt.savefig completed in Step 9", {
            "no_exception": True,
            "file_exists_immediately": os.path.exists(plot_file)
        }, "F", "run1")
        # #endregion
        
        # Verify plot was saved
        if os.path.exists(plot_file):
            file_size = os.path.getsize(plot_file)
            print(f"   ✅ Updated plot saved to: {plot_file}")
            print(f"   ✅ Plot file size: {file_size:,} bytes ({file_size / 1024:.2f} KB)")
            if INPUT_SOURCE == 'clio_measurements':
                print(f"   ✅ Plot with gain optimization generated for Clio measurements: SN {sn_505} vs Messreferenz Produktion")
            else:
                print(f"   ✅ Plot with gain optimization generated for impulse response method: Target vs SN {sn_505} Messbox")
        else:
            # #region agent log
            log_debug("calculate_transfer_sn505.py:850", "Plot file DOES NOT EXIST after Step 9 savefig", {
                "plot_file": plot_file,
                "output_dir_exists": os.path.exists(output_dir),
                "output_dir_writable": os.access(output_dir, os.W_OK) if os.path.exists(output_dir) else False,
                "output_dir_listing": str(os.listdir(output_dir)[:10]) if os.path.exists(output_dir) else "N/A"
            }, "F", "run1")
            # #endregion
            print(f"   ⚠️  Warning: Plot file was not created at {plot_file}")
            print(f"   ⚠️  Check if output directory exists and is writable: {output_dir}")
    except Exception as e:
        # #region agent log
        log_debug("calculate_transfer_sn505.py:860", "EXCEPTION in Step 9 plt.savefig", {
            "error_type": type(e).__name__,
            "error_message": str(e),
            "plot_file": plot_file if "plot_file" in locals() or "plot_file" in globals() else "NOT DEFINED"
        }, "F", "run1")
        # #endregion
        print(f"   ❌ Error saving plot: {e}")
        print(f"   ⚠️  Plot file may not have been created")
        import traceback
        traceback.print_exc()
    
    plt.show(block=False)
    
    # #region agent log
    log_debug("calculate_transfer_sn505.py:872", "STEP 9 COMPLETE - After plot save attempt", {
        "plot_file_exists": os.path.exists(plot_file) if ("plot_file" in locals() or "plot_file" in globals()) else False,
        "plot_file": plot_file if ("plot_file" in locals() or "plot_file" in globals()) else "NOT DEFINED"
    }, "F", "run1")
    # #endregion

print(f"\n{'='*80}")
print("✅ Transfer function calculation complete!")
if RUN_GAIN_OPTIMIZATION:
    print(f"✅ Gain optimization complete!")
    print(f"   Optimized gain: {optimized_gain:.2f} dB")
print(f"{'='*80}")


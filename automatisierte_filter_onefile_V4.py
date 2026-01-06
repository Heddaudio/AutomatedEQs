# -*- coding: utf-8 -*-
"""
Created on Tue Jun 10 13:37:53 2025

@author: Yosip Hylla
"""



import numpy as np
import pandas as pd
import os
import warnings
from scipy.signal import decimate
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import sys
sys.path.append(r'\\your\\path\\to\\folder')
import globals_shared
from scipy.linalg import toeplitz



def smooth_spectrum_db(spectrum_db, freqs, smoothing_fraction=1/3):
    """
    Smooths a dB spectrum over fractional octave bands.

    Parameters:
        spectrum_db (np.ndarray): Input spectrum in dB.
        freqs (np.ndarray): Corresponding frequency axis (same length).
        smoothing_fraction (float): Smoothing bandwidth in octaves. E.g. 1/3 for 1/3 octave smoothing.

    Returns:
        np.ndarray: Smoothed spectrum (same length).
    """
    spectrum_db = np.asarray(spectrum_db)
    freqs = np.asarray(freqs)

    if len(spectrum_db) != len(freqs):
        raise ValueError("Spectrum and frequency arrays must be the same length.")

    smoothed = np.zeros_like(spectrum_db)

    for i in range(len(freqs)):
        f_i = freqs[i]
        if f_i <= 0:
            smoothed[i] = spectrum_db[i]
            continue

        # Calculate smoothing bandwidth (fractional octave)
        factor_low = 2 ** (-smoothing_fraction / 2)
        factor_high = 2 ** (smoothing_fraction / 2)
        f_low = f_i * factor_low
        f_high = f_i * factor_high

        # Select indices in band
        in_band = (freqs >= f_low) & (freqs <= f_high)

        # Apply average (linear, or switch to weighted if desired)
        if np.any(in_band):
            smoothed[i] = np.mean(spectrum_db[in_band])
        else:
            smoothed[i] = spectrum_db[i]  # fallback

    return smoothed

def calculateTransferFunction(output_pressure, input_pressure):
    """
    Calculate the (real) transfer function from input and output sound pressure arrays.

    Parameters
    ----------
    output_pressure : array_like
        The measured output sound pressure (e.g., Fernfeld, FiveEQ).
    input_pressure : array_like
        The reference/input sound pressure (e.g., Messbox, Baffle).

    Returns
    -------
    H : np.ndarray
        The real transfer function (output/input), same shape as inputs.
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
        warnings.warn("Division by zero occurred in calculateTransferFunction.")

    return H

def calcTransferwithInput(BaffleCell, H):
    if not isinstance(BaffleCell, list):
        raise TypeError('BaffleCell must be a list.')

    prufCell = []
    for i in range(len(BaffleCell)):
        Baffle = np.array(BaffleCell[i], dtype=complex)
        if len(Baffle) != len(H):
            raise ValueError(f'Baffle measurement {i} and H must have the same length.')

        pruf = Baffle * H
        prufCell.append(pruf)

    return prufCell

def readHEDDInkImpulse(directory, fs):
    
    p0 = 2e-5  # Reference pressure in Pa
    files = sorted([
        f for f in os.listdir(directory)
        if os.path.isfile(os.path.join(directory, f)) and f.lower().endswith('.txt')
    ])

    ImpulseSchalldruck = []
    ImpulseAmplitude = []
    ImpulseComplex = []
    PhaseList = []
    s = None

    for filename in files:
        filepath = os.path.join(directory, filename)
        try:
            # Read with whitespace splitting and header skipping
            data = pd.read_csv(
                filepath,
                delim_whitespace=True,
                skiprows=1,
                names=["Time[s]", "Real[Pa]", "Imag[Pa]"]
            )

            s = data["Time[s]"].values
            K = data["Real[Pa]"].values + 1j * data["Imag[Pa]"].values

            A = np.abs(K)
            a = 20 * np.log10(A / p0 + 1e-12)  # dB SPL, with floor to avoid log(0)
            phase = np.angle(K)

            ImpulseSchalldruck.append(A)
            ImpulseAmplitude.append(a)
            ImpulseComplex.append(K)
            PhaseList.append(phase)

            print(f"✅ Read: {filename}")

        except Exception as e:
            print(f"❌ Error reading {filename}: {e}")

    if s is None:
        raise ValueError("No valid impulse files were read. 's' is undefined.")

    return ImpulseSchalldruck, ImpulseAmplitude, s, files, ImpulseComplex, PhaseList


def read_impulse_response_txt_with_time(network_path):
    """
    Reads a tab-separated impulse response .txt file and extracts both
    the time vector and the response data.

    Parameters:
    - network_path: str, full UNC path to the .txt file

    Returns:
    - time: np.ndarray, 1D array with descriptor at index 0 and time values as floats
    - df: pd.DataFrame, the impulse response data
    """
    with open(network_path, 'r') as f:
        first_line = f.readline()

    tokens = first_line.strip().split('\t')
    
    # Join the non-time descriptor fields into a single string
    time_descriptor = '\t'.join(tokens[:1])  # left, center, right
    
    # Convert numeric values to float
    time_values = [float(t) for t in tokens[1:]]
    
    # Combine descriptor and time values into 1 row
    time = np.array([[time_descriptor] + time_values], dtype=object)

    # Read the rest of the file (impulse response data)
    df = pd.read_csv(network_path, sep='\t', skiprows=1, header=None)

    return time, df

def load_ir_from_two_row_txt(filepath, fs):
    """
    Loads a two-row IR file:
    - Line 1: time values (ms), numeric only
    - Line 2: label + impulse response values (float)
    
    Returns:
        dict with:
            'fs': sampling rate,
            'time_ms': time axis in milliseconds (numpy array),
            'ir': impulse response (numpy array)
    """
    with open(filepath, 'r') as f:
        lines = f.readlines()

    if len(lines) < 2:
        raise ValueError("File must have at least two lines (time and IR).")

    # --- Line 1: Time values ---
    time_ms = []
    for token in lines[0].strip().split():
        try:
            time_ms.append(float(token))
        except ValueError:
            continue  # skip anything that's not a float

    # --- Line 2: Impulse response values ---
    tokens = lines[1].strip().split()

    # Skip the first token (it's a label), convert the rest
    try:
        ir_values = [float(tok) for tok in tokens[1:]]
    except ValueError:
        raise ValueError("Impulse response line contains non-numeric data.")

    if len(time_ms) != len(ir_values):
        raise ValueError(f"Mismatch: {len(time_ms)} time points vs {len(ir_values)} IR samples.")

    return {
        "fs": fs,
        "time_ms": np.array(time_ms),
        "ir": np.array(ir_values)
    }

def readHEDDtxt(directory, fs):
    p0 = 2e-5
    files = sorted([
        f for f in os.listdir(directory)
        if os.path.isfile(os.path.join(directory, f)) and f.lower().endswith('.txt')
    ])

    amplitude = []
    Phase = []
    f = []
    data = []
    Complex = []
    Schalldruck = []

    for filename in files:
        filepath = os.path.join(directory, filename)

        try:
            df = pd.read_csv(filepath, delimiter='\t', header=None)

            # === Format 4: Multi-row graph format ===
            if df.shape[0] >= 4 and df.shape[0] % 2 == 0:
                print(f"✅ {filename}: Detected format: multi-row [freq, amp, freq, amp, ...]")
                for i in range(0, df.shape[0], 2):
                    freqs = df.iloc[i].iloc[1:].dropna().astype(float).values
                    amps = df.iloc[i+1].iloc[1:].dropna().astype(float).values
                    if len(freqs) != len(amps):
                        raise ValueError(f"Mismatched freq/amp length in {filename} rows {i+1}-{i+2}")
                    freq = pd.Series(freqs)
                    a = pd.Series(amps)
                    A = p0 * 10 ** (a / 20)
                    K = A * np.exp(1j * 0)
                    phase = np.zeros_like(A)

                    f.append(freq)
                    amplitude.append(a)
                    Phase.append(phase)
                    Complex.append(K)
                    Schalldruck.append(A)
                    data.append(pd.DataFrame({'Freq': freq, 'dB': a}))

            # === Format 2: Alternating freq, amp row ===
            elif df.shape[0] == 1 and df.shape[1] % 2 == 0:
                print(f"✅ {filename}: Detected format: alternating Freq/Amplitude row")
                values = df.iloc[0].dropna().astype(float).values
                freq = pd.Series(values[::2])
                a = pd.Series(values[1::2])
                A = p0 * 10 ** (a / 20)
                K = A * np.exp(1j * 0)
                phase = np.zeros_like(A)

                f.append(freq)
                amplitude.append(a)
                Phase.append(phase)
                Complex.append(K)
                Schalldruck.append(A)
                data.append(pd.DataFrame({'Freq': freq, 'dB': a}))

            # === Format 3: 2-row [freqs, amps] ===
            elif df.shape[0] == 2 and df.shape[1] > 10:
                print(f"✅ {filename}: Detected format: 2-row Freq/Amplitude")
                freqs = df.iloc[0].dropna().astype(float).values
                amps = df.iloc[1].dropna().astype(float).values
                freq = pd.Series(freqs)
                a = pd.Series(amps)
                A = p0 * 10 ** (a / 20)
                K = A * np.exp(1j * 0)
                phase = np.zeros_like(A)

                f.append(freq)
                amplitude.append(a)
                Phase.append(phase)
                Complex.append(K)
                Schalldruck.append(A)
                data.append(pd.DataFrame({'Freq': freq, 'dB': a}))

            # === Format 1: Standard tabular with column names ===
            else:
                df = pd.read_csv(filepath, delimiter='\t')
                df.columns = df.columns.str.strip().str.replace(r'\s+', '', regex=True)
                data.append(df)

                if {'Freq', 'Real', 'Imag'}.issubset(df.columns):
                    freq = df['Freq']
                    K = df['Real'] + 1j * df['Imag']
                    A = np.abs(K)
                    a = 20 * np.log10(A / p0)
                    phase = np.angle(K)
                    fmt = "Freq + Real + Imag"

                elif 'Freq' in df.columns and 'dB' in df.columns:
                    freq = df['Freq']
                    a = df['dB']
                    A = p0 * 10 ** (a / 20)
                    K = A * np.exp(1j * 0)
                    phase = df['Phase'] if 'Phase' in df.columns else np.zeros_like(a)
                    fmt = "Freq + dB [+ Phase]"

                elif 'Freq' in df.columns and 'Amplitude' in df.columns:
                    freq = df['Freq']
                    a = df['Amplitude']
                    A = p0 * 10 ** (a / 20)
                    K = A * np.exp(1j * 0)
                    phase = df['Phase'] if 'Phase' in df.columns else np.zeros_like(a)
                    fmt = "Freq + Amplitude [+ Phase]"

                else:
                    raise ValueError(f"Unrecognized format in {filename}. Columns: {df.columns.tolist()}")

                f.append(freq)
                amplitude.append(a)
                Phase.append(phase)
                Complex.append(K)
                Schalldruck.append(A)
                print(f"✅ {filename}: Detected format: {fmt}")

        except Exception as e:
            print(f"❌ Error reading {filename}: {e}")

    return Schalldruck, amplitude, Phase, f, files, Complex


def readHEDDtxt_with_phase2(filepath, fs, phase_in_degrees=True):
    p0 = 2e-5

    df = pd.read_csv(filepath, delimiter='\t', header=None)
    if df.shape[0] != 8:
        raise ValueError("Expected exactly 8 rows based on file description.")

    # Extract frequency only once (assume first row is freq, all other freq rows are duplicates)
    freqs = df.iloc[0, 1:].dropna().astype(float).values
    f = pd.Series(freqs)

    # Extract data from the remaining rows
    amp_freifeld = df.iloc[1, 1:].astype(float).values
    phase_freifeld = df.iloc[3, 1:].astype(float).values
    amp_messbox = df.iloc[5, 1:].astype(float).values
    phase_messbox = df.iloc[7, 1:].astype(float).values

    # Convert to linear pressure
    A_freifeld = p0 * 10 ** (amp_freifeld / 20)
    A_messbox = p0 * 10 ** (amp_messbox / 20)

    # Convert phase to radians if it's in degrees
    if phase_in_degrees:
        phi_freifeld = np.deg2rad(phase_freifeld)
        phi_messbox = np.deg2rad(phase_messbox)
    else:
        phi_freifeld = phase_freifeld
        phi_messbox = phase_messbox

    # Construct complex spectra
    K_freifeld = A_freifeld * np.exp(1j * phi_freifeld)
    K_messbox = A_messbox * np.exp(1j * phi_messbox)

    return {
        "freq": f,
        "freifeld": {
            "amplitude_db": amp_freifeld,
            "phase_deg": phase_freifeld if phase_in_degrees else np.rad2deg(phase_freifeld),
            "complex": K_freifeld
        },
        "messbox": {
            "amplitude_db": amp_messbox,
            "phase_deg": phase_messbox if phase_in_degrees else np.rad2deg(phase_messbox),
            "complex": K_messbox
        }
    }


def readHEDDtxt_with_phase1(filepath, fs, phase_in_degrees=True):
    import pandas as pd
    import numpy as np

    p0 = 2e-5  # Reference pressure

    df = pd.read_csv(filepath, delimiter='\t', header=None)

    if df.shape[0] < 3 or df.shape[0] % 2 == 0:
        raise ValueError("Expected: Row 0 = Frequencies, then alternating Amplitude + Phase rows.")

    # Extract frequency once (skip first column label)
    freqs = df.iloc[0, 1:].dropna().astype(float).values
    f = pd.Series(freqs)

    measurements = []

    # Process amplitude+phase in row pairs starting at row 1
    for i in range(1, df.shape[0] - 1, 2):
        amp = df.iloc[i, 1:].dropna().astype(float).values
        phase = df.iloc[i + 1, 1:].dropna().astype(float).values

        if len(amp) != len(freqs) or len(phase) != len(freqs):
            raise ValueError(f"Row {i+1}/{i+2} length mismatch with frequency row.")

        # Convert amplitude to pressure
        A = p0 * 10 ** (amp / 20)

        # Convert phase
        phi = np.deg2rad(phase) if phase_in_degrees else phase

        # Complex signal
        K = A * np.exp(1j * phi)

        measurements.append({
            "amplitude_db": amp,
            "phase_deg": phase if phase_in_degrees else np.rad2deg(phase),
            "complex": K
        })

    return {
        "freq": f,
        "measurements": measurements  # List of dicts
    }

def align_signals_by_peak(sig1, sig2):
    idx1 = np.argmax(np.abs(sig1))
    idx2 = np.argmax(np.abs(sig2))
    shift = idx1 - idx2

    if shift > 0:
        sig2_aligned = np.pad(sig2, (shift, 0), mode='constant')[:len(sig2)]
        sig1_aligned = sig1
    else:
        sig1_aligned = np.pad(sig1, (-shift, 0), mode='constant')[:len(sig1)]
        sig2_aligned = sig2

    return sig1_aligned, sig2_aligned


def deconvolve_signals(messbox, fernfeld, epsilon=1e-10):
    # FFT
    F_messbox = np.fft.fft(messbox)
    F_fernfeld = np.fft.fft(fernfeld)

    # Avoid division by zero
    F_messbox_safe = F_messbox + epsilon

    # Calculate transfer function
    H = F_fernfeld / F_messbox_safe

    # Inverse FFT to get h(t)
    h = np.fft.ifft(H)

    # Return real part
    return np.real(h)

def reconstruction_error(original, reconstructed):
    """
    Calculate error metrics between original and reconstructed signals.

    Parameters:
    - original: np.ndarray, original signal
    - reconstructed: np.ndarray, reconstructed signal

    Returns:
    - errors: dict with keys 'MSE', 'RMSE', 'NMSE', 'MAE'
    """
    original = np.asarray(original)
    reconstructed = np.asarray(reconstructed)
    
    # Ensure same length
    length = min(len(original), len(reconstructed))
    original = original[:length]
    reconstructed = reconstructed[:length]
    
    mse = np.mean((original - reconstructed)**2)
    rmse = np.sqrt(mse)
    nmse = mse / np.mean(original**2)
    mae = np.mean(np.abs(original - reconstructed))
    
    return {
        'MSE': mse,
        'RMSE': rmse,
        'NMSE': nmse,
        'MAE': mae
    }


def deconvolve_time_domain(x, y, h_length=None):
    """
    Solve y = x * h for h in the time domain by least squares.

    Parameters:
    - x: np.ndarray, input signal (Messbox)
    - y: np.ndarray, output signal (Fernfeld)
    - h_length: int, length of impulse response h to solve for.
                If None, use length = len(y) - len(x) + 1.

    Returns:
    - h: np.ndarray, estimated impulse response
    """

    N = len(x)
    M = len(y)

    if h_length is None:
        h_length = M - N + 1
        if h_length <= 0:
            raise ValueError("Length of h must be positive. Make sure len(y) >= len(x).")

    # Build Toeplitz matrix X of size M x h_length
    col = np.concatenate([x, np.zeros(h_length - 1)])
    row = np.zeros(h_length)
    X = toeplitz(col, row)[:M, :]

    # Solve least squares problem
    h, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return h




# ==== Main Script Logic ====
# Note: Plotting code has been commented out to prevent plots from appearing when imported
# Data processing still runs to support setup_shared_variables() function

# ========== PATH CONFIGURATION ==========
# Configuration: Set to True when working on travel laptop
USE_TRAVEL_LAPTOP_PATHS = True  # Change to True for travel laptop

# Default paths (network/server)
DEFAULT_BASE_PATH = r"\\ds415play\HEDD\Entwicklung\HEDD Measurements\Loudspeaker Measurements\Klippel\Data\ImpulseResponses"

# Travel laptop paths
TRAVEL_BASE_PATH = r"C:\Users\dmitr\Documents\Projects\ImpulseResponses"

# Select paths based on configuration
BASE_PATH = TRAVEL_BASE_PATH if USE_TRAVEL_LAPTOP_PATHS else DEFAULT_BASE_PATH

fs_new = 192000  # Target sample rate



fs = 48000
p0 = 2e-5

base_path = BASE_PATH

# Define file names
files = {
        "Messbox": "data_h(t)_Impulse_Response_Sample04Messbox.txt",
        "Fernfeld": "data_h(t)_Impulse_Response_Sample04Fernfeld.txt",
        "17Messungen": "data_Impulsantwort_17Messsungen.txt",
        "long_Impulsantwort":"data_Results_ImpulseResponse.txt",
        "Fernfeld.wdh":"22_07_Sample04.txt",
        "Fernfeld.Filtered":"Ergebnisse_24_07.txt",
        "long_Messbox":"data_Results_ImpulseResponse_Messbox.txt",
        "long_Fernfeld":"data_Results_ImpulseResponse_Fernfeld.txt",
        "targetREF" :"target_ImpulseResponse.txt",
        "targetRAR" :"data_Results_Target_RAR_T05_linearisierte_Messreferenz.txt",
        "targetRAR02" :"22_07_Target.txt"
}

# Read files using your function
time_17long, impulse_17long = read_impulse_response_txt_with_time(f"{base_path}\\{files['long_Impulsantwort']}")
time_messbox_long, impulse_messbox_long = read_impulse_response_txt_with_time(f"{base_path}\\{files['long_Messbox']}")
time_fernfeld_long, impulse_fernfeld_long = read_impulse_response_txt_with_time(f"{base_path}\\{files['Fernfeld.wdh']}")
time_fernfeldFiltered_long, impulse_fernfeldFiltered_long = read_impulse_response_txt_with_time(f"{base_path}\\{files['Fernfeld.Filtered']}")
time_target, impulse_target = read_impulse_response_txt_with_time(f"{base_path}\\{files['targetRAR02']}")
# Extract numeric time vectors (skip descriptor at index 0)
time_messbox_long_values = time_messbox_long[0, :].astype(float)
time_fernfeld_long_values = time_fernfeld_long[0,1:].astype(float)
time_fernfeldFiltered_long_values = time_fernfeldFiltered_long[0,1:].astype(float)  # Make sure 17 rows!
time_17long_values = time_17long[0,:].astype(float)
time_target_values = time_target[0,1:].astype(float)


# Extract impulse response data (skip metadata columns, assuming first 3 columns are metadata)
messbox_long = impulse_messbox_long.iloc[0,1:].values.astype(float)
fernfeld_long = impulse_fernfeld_long.iloc[0,1:].values.astype(float)
fernfeldFiltered_long = impulse_fernfeldFiltered_long.iloc[0:,1:].values.astype(float)
Messbox_17Messungen_long = impulse_17long.iloc[0:17,1:].values.astype(float)
target = impulse_target.iloc[0,1:].values.astype(float)










messbox_long_aligned, fernfeld_long_aligned = align_signals_by_peak(messbox_long, fernfeld_long)

messbox_long_aligned2, target_aligned = align_signals_by_peak(messbox_long_aligned, target)

#messbox_long_aligned3, fernfeldFiltered_long_aligned = align_signals_by_peak(messbox_long, fernfeldFiltered_long)


fernfeldFiltered_long_aligned = np.zeros_like(fernfeldFiltered_long)
for i in range(fernfeldFiltered_long.shape[0]):
    _, fernfeldFiltered_long_aligned[i, :] = align_signals_by_peak(messbox_long, fernfeldFiltered_long[i, :])




# Prepare an array to hold aligned impulses with the same shape
impulse_17_aligned_long = np.zeros_like(Messbox_17Messungen_long)







N = len(messbox_long_aligned) 
n_fft_new = 2 ** int(np.ceil(np.log2(N * (fs_new / fs))))  # Adjusted FFT size (if you want more points)
freqs_192k = np.fft.rfftfreq(n_fft_new, 1/fs_new)



# Plotting disabled - not needed when imported as module
# plt.figure(figsize=(12, 6))
# plt.plot(time_messbox_long_values, messbox_long_aligned, label='Messbox Long Aligned')
# plt.plot(time_fernfeld_long_values, fernfeld_long_aligned, label='Fernfeld Long Aligned', alpha=0.7)
# plt.plot(time_fernfeldFiltered_long_values, fernfeldFiltered_long_aligned[0,:], label='FernfeldFiltered', alpha=0.7)
# plt.plot(time_target_values, target_aligned, label='target Aligned', alpha=0.7)
# plt.plot(time_target_values, messbox_long_aligned2, label='messbox2 Aligned', alpha=0.7)
# plt.title('Long Impulse Responses: Messbox vs Fernfeld (Aligned)')
# plt.xlabel('Time (ms)')
# plt.ylabel('Amplitude (V/V)')
# plt.legend()
# plt.xlim(3, 10)  
# plt.grid(True)
# plt.tight_layout()
# plt.show(block=False)



# Peak-align each of the 17 long Messungen to the Messbox long aligned
impulse_17_aligned_long = np.zeros_like(Messbox_17Messungen_long)

for i in range(Messbox_17Messungen_long.shape[0]):
    _, aligned_impulse = align_signals_by_peak(messbox_long_aligned, Messbox_17Messungen_long[i, :])
    impulse_17_aligned_long[i, :] = aligned_impulse



# Now impulses_17_aligned contains all 17 peak-aligned impulses to Messbox

# Optional: plot the first few aligned impulses to verify
# Plotting disabled - not needed when imported as module
# import matplotlib.pyplot as plt
time_axis_17 = np.arange(impulse_17_aligned_long.shape[1]) / fs * 1000  # ms

# plt.figure(figsize=(12, 6))
# plt.plot(time_axis_17, impulse_17_aligned_long[0], label='17Messungen #1')
# plt.plot(time_axis_17, impulse_17_aligned_long[1], label='17Messungen #2')
# plt.plot(time_axis_17, impulse_17_aligned_long[2], label='17Messungen #3', linestyle='--', linewidth=2)
# plt.title('First 2 Peak-Aligned 17Messungen Impulses vs Messbox')
# plt.xlabel('Time (ms)')
# plt.ylabel('Amplitude (V/V)')
# plt.legend()
# plt.grid(True)
# plt.show(block=False)




len_messbox_long = len(messbox_long_aligned)

fernfeld_long_aligned_cropped = fernfeld_long_aligned[:len_messbox_long]
fernfeldFiltered_long_aligned_cropped = fernfeldFiltered_long_aligned[:,:len_messbox_long]

h_length = 4032  # Choose a reasonable length for the impulse response filter




N = len(messbox_long_aligned)
n_fft = 2**int(np.ceil(np.log2(N)))  # zero-pad to next power of two for better freq resolution
freqs = np.fft.rfftfreq(n_fft, 1/fs)  # positive frequencies only

# FFT and magnitude spectra with normalization
fft_messbox = np.fft.rfft(messbox_long_aligned, n=n_fft) / N
real_messbox = np.abs(fft_messbox)
mag_messbox = 20 * np.log10(real_messbox / p0 + 1e-20)

fft_fernfeld = np.fft.rfft(fernfeld_long_aligned_cropped, n=n_fft) / N
real_fernfeld = np.abs(fft_fernfeld)
mag_fernfeld = 20 * np.log10(real_fernfeld / p0 + 1e-20)



fft_fernfeldFiltered = np.fft.rfft(fernfeldFiltered_long_aligned_cropped, n=n_fft) / N
real_fernfeldFiltered = np.abs(fft_fernfeldFiltered)
mag_fernfeldFiltered = 20 * np.log10(real_fernfeldFiltered / p0 + 1e-20)


fft_target = np.fft.rfft(target_aligned, n=n_fft) / N
real_target = np.abs(fft_target)
mag_target = 20 * np.log10(real_target / p0 + 1e-20)


# Plotting disabled - not needed when imported as module
# # Plot magnitude spectra
# plt.figure(figsize=(12, 6))
# plt.semilogx(freqs, mag_messbox, label='Messbox Long Aligned')
# plt.semilogx(freqs, mag_fernfeld, label='Fernfeld Long Aligned Cropped', alpha=0.7)
# plt.semilogx(freqs, mag_target, label='mag Target', alpha=0.7)
# plt.title('Magnitude Spectrum of Long Impulse Responses')
# plt.xlabel('Frequency (Hz)')
# plt.ylabel('Magnitude (dB SPL)')
# plt.xlim(20, 20000)
# plt.grid(True, which='both', linestyle=':')
# plt.legend()
# plt.tight_layout()
# plt.show(block=False)

# # Plot magnitude spectra
# plt.figure(figsize=(12, 6))
# plt.semilogx(freqs, real_messbox, label='Messbox Sound Pressure')
# plt.semilogx(freqs, real_fernfeld, label='Fernfeld Sound Pressure', alpha=0.7)
# plt.semilogx(freqs, real_target, label='target', alpha=0.7)
# plt.title('Sound Pressure Spectrum of Long Impulse Responses')
# plt.xlabel('Frequency (Hz)')
# plt.ylabel('Magnitude (dB SPL)')
# plt.xlim(20, 20000)
# plt.grid(True, which='both', linestyle=':')
# plt.legend()
# plt.tight_layout()
# plt.show(block=False)

valid = freqs <= 24000











interp_messbox = interp1d(freqs[valid], real_messbox[valid], kind='linear', bounds_error=False, fill_value="extrapolate")
interp_fernfeld = interp1d(freqs[valid], real_fernfeld[valid], kind='linear', bounds_error=False, fill_value="extrapolate")


#Einschub test#
interp_magFernfeld = interp1d(freqs[valid], mag_fernfeld[valid], kind='linear', bounds_error=False, fill_value="extrapolate")
interp_magTarget = interp1d(freqs[valid], mag_target[valid], kind='linear', bounds_error=False, fill_value="extrapolate")

fernfeld_192k = interp_magFernfeld(freqs_192k)
target_192k = interp_magTarget(freqs_192k)



real_messbox_192k = interp_messbox(freqs_192k)
real_fernfeld_192k = interp_fernfeld(freqs_192k)



Transfer = calculateTransferFunction(real_fernfeld,real_messbox)
Transfer_192k = calculateTransferFunction(real_fernfeld_192k,real_messbox_192k)




# Plotting disabled - not needed when imported as module
# # Plot magnitude spectra
# plt.figure(figsize=(12, 6))
# plt.semilogx(freqs_192k, fernfeld_192k, label='Fernfeld')
# plt.semilogx(freqs_192k, target_192k, label='target')
# plt.title('Magnitude Spectrum of Long Impulse Responses')
# plt.xlabel('Frequency (Hz)')
# plt.ylabel('Magnitude (dB SPL)')
# plt.xlim(20, 20000)
# plt.ylim(40,100)
# plt.grid(True, which='both', linestyle=':')
# plt.legend()
# plt.tight_layout()
# plt.show(block=False)

# # Plot magnitude spectra
# plt.figure(figsize=(12, 6))
# plt.semilogx(freqs, Transfer, label='Transfer Funktion')
# plt.semilogx(freqs_192k, Transfer_192k, label='Transfer Funktion_192k')
# plt.title('Magnitude Spectrum of Long Impulse Responses')
# plt.xlabel('Frequency (Hz)')
# plt.ylabel('Magnitude (dB SPL)')
# plt.xlim(20, 40000)
# plt.ylim(0,2)
# plt.grid(True, which='both', linestyle=':')
# plt.legend()
# plt.tight_layout()
# plt.show(block=False)


Messbox_transfered = real_messbox * Transfer

Amp = 20 * np.log10(np.abs(Messbox_transfered) / p0 + 1e-20)

# Plotting disabled - not needed when imported as module
# plt.figure(figsize=(12, 6))
# plt.semilogx(freqs, Amp, label='Reconstructed')
# plt.semilogx(freqs, mag_fernfeld, label='Fernfeld' )
# plt.title('Magnitude Spectrum of Long Impulse Responses')
# plt.xlabel('Frequency (Hz)')
# plt.ylabel('Magnitude (dB SPL)')
# plt.xlim(100, 20000)
# plt.ylim(0,90)
# plt.grid(True, which='both', linestyle=':')
# plt.legend()
# plt.tight_layout()
# plt.show(block=False)










#Transferring the long impulse Response of all 17 measurements into Frequency response via fft

num_measurements = impulse_17_aligned_long.shape[0]
signal_length = impulse_17_aligned_long.shape[1]

# FFT length (next power of two for efficiency)
n_fft = 2 ** int(np.ceil(np.log2(signal_length)))
freqs = np.fft.rfftfreq(n_fft, 1/fs)  # Positive frequency bins

# Containers
spectra_spl = np.zeros((num_measurements, len(freqs)))       # magnitude in dB SPL
spectra_pressure = np.zeros((num_measurements, len(freqs)))  # magnitude in linear sound pressure (Pa)

for i in range(num_measurements):
    fft_vals = np.fft.rfft(impulse_17_aligned_long[i], n=n_fft)/signal_length
    pressure_magnitude = np.abs(fft_vals)
    
    # Save raw sound pressure magnitude (Pa)
    spectra_pressure[i, :] = pressure_magnitude
    
    # Convert to SPL (dB), avoid log(0) by small offset
    spectra_spl[i, :] = 20 * np.log10(pressure_magnitude / p0 + 1e-20)

# Plotting disabled - not needed when imported as module
# # Plot SPL spectra
# plt.figure(figsize=(12, 6))
# for i in range(num_measurements):
#     plt.semilogx(freqs, spectra_spl[i], label=f'Measurement #{i+1}', linewidth=1)
# 
# plt.title('Magnitude Spectra of 17 Peak-Aligned Long Measurements (SPL)')
# plt.xlabel('Frequency (Hz)')
# plt.ylabel('Magnitude (dB SPL)')
# plt.xlim(20, 20000)
# plt.grid(True, which='both', linestyle=':')
# plt.legend(loc='upper right', fontsize='small', ncol=2)
# plt.tight_layout()
# plt.show(block=False)











spectra_pressure_transferred = np.zeros_like(spectra_pressure)

for i in range(num_measurements):
    spectra_pressure_transferred[i, :] = spectra_pressure[i, :] * Transfer

# To convert to dB SPL:
spectra_spl_transferred = 20 * np.log10(spectra_pressure_transferred / p0 + 1e-20)


# Plotting disabled - not needed when imported as module
# plt.figure(figsize=(12, 6))
# plt.semilogx(freqs, spectra_spl_transferred[0], label='measurement1')
# plt.semilogx(freqs, spectra_spl_transferred[1], label='measurement2')
# plt.semilogx(freqs, spectra_spl_transferred[2], label='measurement3')
# plt.semilogx(freqs, spectra_spl_transferred[3], label='measurement4')
# plt.title('Magnitude Spectrum of Long Impulse Responses')
# plt.xlabel('Frequency (Hz)')
# plt.ylabel('Magnitude (dB SPL)')
# plt.xlim(20, 20000)
# plt.grid(True, which='both', linestyle=':')
# plt.legend()
# plt.tight_layout()
# plt.show(block=False)







# # Read all filtered impulses and prepare storage arrays

# # Prepare arrays to store results
# num_measurements = fernfeldFiltered_long.shape[0]
# len_messbox_long = len(messbox_long_aligned)
# fft_length = n_fft  # Already defined above
# filtered_spl = np.zeros((num_measurements, len(freqs)))         # SPL spectra, in dB
# filtered_spl_smoothed = np.zeros_like(filtered_spl)             # Smoothed SPL

# for num in range(num_measurements):
#     # 1. Peak align to reference (messbox_long)
#     _, aligned_impulse = align_signals_by_peak(messbox_long, fernfeldFiltered_long[num])
    
#     # 2. Crop to reference length
#     aligned_cropped = aligned_impulse[:len_messbox_long]
    
#     # 3. FFT, normalize
#     fft_vals = np.fft.rfft(aligned_cropped, n=fft_length) / len_messbox_long
#     pressure_magnitude = np.abs(fft_vals)
    
#     # 4. Convert to dB SPL
#     mag_fernfeldFiltered = 20 * np.log10(pressure_magnitude / p0 + 1e-20)
#     filtered_spl[num, :] = mag_fernfeldFiltered
    
#     # 5. Smooth (1/3 octave)
#     filtered_spl_smoothed[num, :] = smooth_spectrum_db(mag_fernfeldFiltered, freqs, 1/3)

# # (Optional) Save results to CSV for later comparison
# import pandas as pd
# df_filtered_spl = pd.DataFrame(filtered_spl_smoothed, columns=freqs)
# df_filtered_spl.to_csv("Fernfeld_Filtered_17Measurements.csv", index=False)
# print("Fernfeld.Filtered results for all 17 measurements saved to Fernfeld_Filtered_17Measurements.csv.")




smooth_mag_target = smooth_spectrum_db(mag_target, freqs, 1/3)


# fernfeldFiltered_long: shape (n_measurements, n_freqs)
# smooth_mag_target: shape (n_freqs,)

n_measurements = mag_fernfeldFiltered.shape[0]
diffMeasured_all = []  # or np.zeros_like(fernfeldFiltered_long) if you want an array
smooth_mag_fernfeldFiltered_list = []

for i in range(n_measurements):
    smooth_mag_fernfeldFiltered = smooth_spectrum_db(mag_fernfeldFiltered[i,:], freqs, 1/3)
    # Make sure both are 1D arrays of same length
    diffMeasured = smooth_mag_fernfeldFiltered - smooth_mag_target
    
    smooth_mag_fernfeldFiltered_list.append(smooth_mag_fernfeldFiltered)    
    diffMeasured_all.append(diffMeasured)
    
        

# plt.figure(figsize=(12, 6))
# plt.semilogx(freqs, diff, label='Fernfeld.Filtered - Target')
# plt.axhline(0, color='k', linestyle='--', linewidth=1)
# plt.xlabel('Frequency (Hz)')
# plt.ylabel('Difference (dB)')
# plt.title('Difference Between Fernfeld.Filtered and Target (Magnitude Spectrum)')
# plt.grid(True, which='both', linestyle=':')
# plt.xlim(1000, 20000)
# plt.ylim(-5, 5)
# plt.legend()
# plt.tight_layout()
# plt.show()





# Plotting disabled - not needed when imported as module
# plt.figure(figsize=(12, 6))
# plt.semilogx(freqs, smooth_mag_target, label=f'smooth Target', color='black', linestyle='--')
# plt.semilogx(freqs, smooth_mag_fernfeldFiltered_list[0], label=f'FernfeldFiltered Sample04')
# plt.semilogx(freqs, smooth_mag_fernfeldFiltered_list[1], label=f'FernfeldFiltered Sample05')
# plt.semilogx(freqs, smooth_mag_fernfeldFiltered_list[2], label=f'FernfeldFiltered Sample06')
# plt.axhline(0, color='k', linestyle='--', linewidth=1)
# plt.xlabel('Frequency (Hz)')
# plt.ylabel('Difference (dB)')
# plt.title('Difference Between Fernfeld.Filtered and Target (Magnitude Spectrum)')
# plt.grid(True, which='both', linestyle=':')
# plt.xlim(3000, 20000)
# plt.ylim(70, 80)
# plt.legend()
# plt.tight_layout()
# plt.show(block=False)

# plt.figure(figsize=(12, 6))
# for i in range(3):    
#     plt.semilogx(freqs, diffMeasured_all[i], label=f'Differenz gemessen {i+1}')
#     #plt.semilogx(f_192k, diffCalculated_all[i], label=f'Different Berechnet{i+1}')
# plt.axhline(0, color='k', linestyle='--', linewidth=1)
# plt.xlabel('Frequency (Hz)')
# plt.ylabel('Difference (dB)')
# plt.title('Difference Between Fernfeld.Filtered and Target (Magnitude Spectrum)')
# plt.grid(True, which='both', linestyle=':')
# plt.xlim(3000, 20000)
# plt.ylim(-1, 1)
# plt.legend()
# plt.tight_layout()
# plt.show(block=False)





def setup_shared_variables():
    import globals_shared

    # your existing code to compute f and AmplitudeTarget
    globals_shared.f = freqs
    globals_shared.f_192k = freqs_192k
    globals_shared.Transfer = Transfer_192k
    globals_shared.diffMeasured_all = diffMeasured_all
    globals_shared.AmplitudeTarget = mag_target
    globals_shared.AmplitudeFernfeld = mag_fernfeld
    globals_shared.AmplitudeFernfeldFiltered = mag_fernfeldFiltered
    globals_shared.fernfeld_long_aligned_cropped = fernfeld_long_aligned_cropped
    globals_shared.target_192k = target_192k
    globals_shared.simulated_spl_all = spectra_spl_transferred
    globals_shared.impulseResponse = impulse_17_aligned_long
    
    # Plotting disabled - not needed when imported as module
    # plt.show()
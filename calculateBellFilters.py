import numpy as np
import pandas as pd
import os
import warnings
import matplotlib.ticker as ticker
from scipy.signal import decimate, lfilter, freqz
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution, minimize
import matplotlib.ticker as ticker
from scipy.interpolate import interp1d
import globals_shared
#import automatisierte_filter_onefile_V4  # this runs nothing yet
import matplotlib.cm as cm
from scipy.signal import resample



# -*- coding: utf-8 -*-
"""
Created on Tue Jun 10 13:37:53 2025

@author: Yosip Hylla
"""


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

def read_frequency_response_txt_with_amplitude(network_path):
    """
    Reads a tab-separated frequency response .txt file and extracts both
    the frequency vector and the amplitude data.

    Parameters:
    - network_path: str, full UNC path to the .txt file

    Returns:
    - frequency: np.ndarray, 1D array with descriptor at index 0 and frequency values as floats
    - df: pd.DataFrame, the amplitude response data
    """
    with open(network_path, 'r') as f:
        first_line = f.readline()

    tokens = first_line.strip().split('\t')
    
    # Join the non-frequency descriptor fields into a single string
    freq_descriptor = '\t'.join(tokens[:1])  # typically just one descriptor column
    
    # Convert numeric values to float
    freq_values = [float(t) for t in tokens[1:]]
    
    # Combine descriptor and frequency values into 1 row
    frequency = np.array([[freq_descriptor] + freq_values], dtype=object)

    # Read the rest of the file (amplitude data)
    df = pd.read_csv(network_path, sep='\t', skiprows=1, header=None)

    return frequency, df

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




def fast_smooth(arr, window_len=7):
    window = np.ones(window_len) / window_len
    return np.convolve(arr, window, mode='same')



def readHEDDInk(directory, fs):
    p0 = 2e-5
    files = sorted([
        f for f in os.listdir(directory)
        if os.path.isfile(os.path.join(directory, f)) and f.lower().endswith(('.xls', '.xlsx'))
    ])

    Schalldruck = []
    amplitude = []
    Complex = []
    Phase = []
    f = None  # So we can return it if at least one file succeeds

    for filename in files:
        filepath = os.path.join(directory, filename)
        try:
            data = pd.read_excel(filepath)

            # Sanitize column headers (like MATLAB's auto-renaming)
            data.columns = (
                data.columns
                .str.strip()
                .str.replace(r'\s+', '', regex=True)
                .str.replace(r'[^\w]', '', regex=True)
            )

            # Define flexible column name mapping
            col_map = {
                'Freq_Hz_': ['Freq_Hz_', 'FreqHz', 'Frequency', 'Freq'],
                'Real_Pa_': ['Real_Pa_', 'RealPa', 'Real', 'Re'],
                'Imag_Pa_': ['Imag_Pa_', 'ImagPa', 'Imag', 'Im']
            }

            resolved = {}
            for key, options in col_map.items():
                found = next(
                    (col for col in options if col in data.columns), None)
                if not found:
                    print(f"⚠️ {filename} is missing column for '{
                          key}'. Found: {list(data.columns)}")
                    raise KeyError("Missing required columns.")
                resolved[key] = found

            f = data[resolved['Freq_Hz_']]
            K = data[resolved['Real_Pa_']] + 1j * data[resolved['Imag_Pa_']]

            A = np.abs(K)
            a = 20 * np.log10(A / p0)
            phase = np.angle(K)

            # Optional smoothing (not used here)
            _ = smooth_spectrum_db(A, f, 1/3)

            Schalldruck.append(A)
            amplitude.append(a)
            Complex.append(K)
            Phase.append(phase)

            print(f"Measurement {filename[:-4]} read.")

        except Exception as e:
            print(f"Error reading {filename}: {e}")

    if f is None:
        raise ValueError("No valid files were read. 'f' is undefined.")

    return Schalldruck, amplitude, Phase, f, files, Complex



def transformImptoAmp(ImpulseResponse, p0=2e-5, n_fft=None):
    """
    Full FFT-based transformation (like MATLAB fft).
    Returns frequency response in dB and phase from full spectrum.
    """
    if n_fft is None:
        n_fft = len(ImpulseResponse)

    spectrum = np.fft.rfft(ImpulseResponse, n=n_fft, norm="forward")
    Amp = np.abs(spectrum)
    FrequencyResponse = 20 * np.log10(Amp / p0 + 1e-12)  # dB scale
    return FrequencyResponse


def transformImptoAmpwithFilter(ImpulseResponse, Transfer, p0=2e-5, n_fft=None):
    """
    Full FFT-based transformation (like MATLAB fft).
    Returns frequency response in dB and phase from full spectrum.
    """
    if n_fft is None:
        n_fft = len(ImpulseResponse)

    spectrum = np.fft.rfft(ImpulseResponse, n=n_fft, norm="forward")
    Amp = np.abs(spectrum)
    AmpFilter = Amp*Transfer
    FrequencyResponse = 20 * np.log10(AmpFilter / p0 + 1e-12)  # dB scale
    return FrequencyResponse


def transformAmptoImp(FrequencyResponse, phase, p0=2e-5, n_fft=None):
    """
    Inverse of transformImptoAmp using full IFFT (like MATLAB ifft(..., 'symmetric')).
    Returns real-valued impulse response.
    """
    Amp = p0 * 10 ** (FrequencyResponse / 20)
    spectrum = Amp * np.exp(1j * phase)

    if n_fft is None:
        n_fft = len(spectrum)

    # Perform full IFFT and ensure real-valued output (like MATLAB 'symmetric')
    impulse = np.fft.ifft(spectrum, n=n_fft).real
    return impulse





def test_filter_Q_accuracy(optimizedResults, fs=192000, tolerance_frac=0.1, min_effective_gain=0.5):
    """
    Tests Q of each filter by measuring bandwidth at half the peak gain/cut.
    - If the filter's gain/cut is less than 0.5dB, it skips the check (not meaningful).
    """
    
    print("Testing filter Q accuracy at half-maximum points:")
    for idx, result in enumerate(optimizedResults):
        Q_design, fc, G = result['params']
        b, a = butterworth_bell_biquad_blT(Q_design, fc, G, fs)
        w, h = freqz(b, a, worN=16384, fs=fs)
        magnitude = 20 * np.log10(np.abs(h))
        center_idx = np.argmin(np.abs(w - fc))
        center_db = magnitude[center_idx]
        # Estimate "flat" region away from the center frequency
        side_idxs = ((w < fc * 0.7) | (w > fc * 1.3))
        baseline_db = np.median(magnitude[side_idxs])
        # Effective gain (boost or cut)
        effective_gain = center_db - baseline_db
        if abs(effective_gain) < min_effective_gain:
            print(f"  Filter {idx+1}: Gain too small ({effective_gain:.2f} dB), skipping.")
            continue
        # Use half the effective gain as the reference bandwidth point
        half_gain_db = baseline_db + effective_gain / 2
        if effective_gain > 0:  # Boost
            crossing = np.where(magnitude <= half_gain_db)[0]
        else:  # Cut
            crossing = np.where(magnitude >= half_gain_db)[0]
        # Find left and right crossings around the center frequency
        lower = crossing[crossing < center_idx]
        upper = crossing[crossing > center_idx]
        if len(lower) == 0 or len(upper) == 0:
            print(f"  Filter {idx+1}: Cannot find half-gain bandwidth for fc={fc:.0f}Hz, G={G:.2f}dB")
            continue
        f_lo = w[lower[-1]]
        f_hi = w[upper[0]]
        bw_hz = f_hi - f_lo
        Q_measured = fc / bw_hz
        Q_error = abs(Q_measured - Q_design) / Q_design
        print(f"  Filter {idx+1}: fc={fc:.0f}Hz, Q_designed={Q_design:.2f}, Q_measured={Q_measured:.2f}, rel error={Q_error:.2%}")
        if Q_error > tolerance_frac:
            print(f"    ⚠️  Q mismatch: Measured Q differs by more than {tolerance_frac*100:.1f}%")


def peaking_eq_coeffs_const_bandwidth(Q, fc, G, fs):
    """
    Calculate IIR peaking EQ coefficients so the -3dB bandwidth stays constant regardless of gain.

    Args:
        Q:  The "constant-Q" at -3 dB points (center frequency)
        fc: Center frequency (Hz)
        G:  Gain in dB (positive=boost, negative=cut)
        fs: Sample rate (Hz)

    Returns:
        b: Numerator coefficients (length 3)
        a: Denominator coefficients (length 3)
    """
    A = 10 ** (G / 40)
    omega0 = 2 * np.pi * fc / fs
    # This formula for alpha keeps the -3dB bandwidth fixed (per Orban, Reaper, Voxengo, etc.)
    alpha = np.sin(omega0) / (2 * Q) * np.sqrt((A + 1/A))
    b0 = 1 + alpha * A
    b1 = -2 * np.cos(omega0)
    b2 = 1 - alpha * A
    a0 = 1 + alpha / A
    a1 = -2 * np.cos(omega0)
    a2 = 1 - alpha / A
    b = np.array([b0, b1, b2]) / a0
    a = np.array([1.0, a1 / a0, a2 / a0])  # Normalize a0 to 1 for most filter implementations
    return b, a


from scipy.signal import bilinear

def butterworth_bell_biquad_blT(Q, fc, G, fs):
    """
    Analog-matched Butterworth bell (peaking EQ) biquad coefficients.
    Q  = quality factor
    fc = center frequency (Hz)
    G  = gain in dB
    fs = sampling frequency (Hz)
    Returns b, a arrays for scipy.signal.lfilter.
    """
    A = 10**(G/40)
    # Prewarp frequency for bilinear transform
    w0 = 2 * np.pi * fc
    T = 1 / fs
    wp = 2 * fs * np.tan(w0 * T / 2)
    # Analog (s-domain) bell filter: H(s) = (s^2 + (w0/Q)*A*s + w0^2) / (s^2 + (w0/Q)/A*s + w0^2)
    b = [1, (wp / Q) * A, wp**2]
    a = [1, (wp / Q) / A, wp**2]
    # Bilinear transform to digital
    bz, az = bilinear(b, a, fs)
    return bz, az


def butterworth_bell_biquad(Q, fc, G, fs):
    """
    Analog-matched Butterworth bell (peaking EQ) biquad coefficients.
    Q  = quality factor
    fc = center frequency (Hz)
    G  = gain in dB
    fs = sampling frequency (Hz)
    Returns b, a arrays for scipy.signal.lfilter.
    """
    A = 10**(G/40)
    w0 = 2 * np.pi * fc
    T = 1 / fs
    # Prewarp for bilinear transform
    wd = 2 * fs * np.tan(w0 * T / 2)
    # Analog coefficients
    alpha = wd / (2 * Q)
    b0a = 1 + alpha * A
    b1a = -2 * np.cos(w0 * T)
    b2a = 1 - alpha * A
    a0a = 1 + alpha / A
    a1a = -2 * np.cos(w0 * T)
    a2a = 1 - alpha / A
    # Bilinear transform (analog to digital)
    b = np.array([b0a, b1a, b2a]) / a0a
    a = np.array([1.0, a1a / a0a, a2a / a0a])
    return b, a


def calculateIIRCoefficients(Q, fc, G, fs):
    omega0 = 2 * np.pi * fc / fs
    alpha = np.sin(omega0) / (2 * Q)
    A = 10 ** (G / 40)
    b0 = 1 + alpha * A
    b1 = -2 * np.cos(omega0)
    b2 = 1 - alpha * A
    a0 = 1 + alpha / A
    a1 = -2 * np.cos(omega0)
    a2 = 1 - alpha / A
    b = np.array([b0, b1, b2]) / a0
    a = np.array([1.0, a1 / a0, a2 / a0])  # Standard: a[0] == 1.0
    return b, a

def peaking_eq_biquad_constQ(Q, fc, G, fs):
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


def orfanidis_peaking_biquad(Q, fc, GdB, fs):
    """
    Calculates IIR filter coefficients for a peaking EQ biquad using the Orfanidis formula.
    
    Parameters:
        fc   : Center frequency [Hz]
        Q    : Quality factor
        GdB  : Gain at fc [dB]
        fs   : Sampling frequency [Hz]
        
    Returns:
        b, a : numerator and denominator arrays for scipy.signal.lfilter
    """
    G = 10 ** (GdB / 20)   # Linear gain at center frequency
    G0 = 1.0               # DC gain for peaking EQ is unity
    omega0 = 2 * np.pi * fc / fs

    # Compute beta (Orfanidis definition for peaking EQ)
    tan_val = np.tan(omega0 / (2 * Q))
    beta = (1 - tan_val) / (1 + tan_val)

    # Numerator (b) coefficients
    b0 = (G0 + G * beta) / (1 + beta)
    b1 = -2 * G0 * np.cos(omega0) / (1 + beta)
    b2 = (G0 - G * beta) / (1 + beta)

    # Denominator (a) coefficients
    a0 = 1.0
    a1 = -2 * np.cos(omega0) / (1 + beta)
    a2 = (1 - beta) / (1 + beta)

    b = np.array([b0, b1, b2])
    a = np.array([a0, a1, a2])
    return b, a



def errorFunctionGain(G, measured, target):
    return np.linalg.norm((measured + G) - target)


def optimizeGain_short(Amplitude, impulse, freqs, lowerFreq, upperFreq, smoothTarget):
    """
    Optimizes a scalar gain to align InputFunction with a target function over a frequency range.

    Parameters:
        InputFunction (np.ndarray): The measured or simulated SPL (in dB).
        freqs (np.ndarray): Frequency axis corresponding to InputFunction.
        lowerFreq (float): Lower bound of frequency range for gain optimization.
        upperFreq (float): Upper bound of frequency range.
        smoothTarget (np.ndarray): Smoothed target SPL (in dB), same shape as InputFunction.

    Returns:
        optimizedGain (float): Optimal gain (in dB).
        adjustedFilter (np.ndarray): InputFunction after gain adjustment.
    """
    freqMask = (freqs >= lowerFreq) & (freqs <= upperFreq)
    measured = Amplitude[freqMask]
    target = smoothTarget[freqMask]

    result = minimize(lambda G: errorFunctionGain(
        G, measured, target), x0=[0], tol=1e-6)
    optimizedGain = result.x[0]
    adjustedFilter = Amplitude + optimizedGain

    gain_lin = 10 ** (optimizedGain / 20)
    optimizedImpulse = impulse * gain_lin

    return optimizedGain, adjustedFilter, optimizedImpulse


def optimizeFilterSimple_DE(
        lowerFreq, upperFreq, Transfer, firstImpulse, smoothTarget, f, fs, p0,
        n_fft=None, maxiter=200):
    """
    Simple filter optimizer for external DSP usage using Differential Evolution only.
    Returns: filter parameters (Q, fc, G), unsmoothed amplitude, and filtered impulse.
    """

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
        b, a = butterworth_bell_biquad_blT(Q, fc, G, fs)
        filteredImp = lfilter(b, a, firstImpulse)
        filteredAmp = transformImptoAmp(filteredImp, p0, n_fft=n_fft)
        error = filteredAmp[band_mask] - target_band
        mean_error = np.mean(np.abs(error))
        #print(f"Q={Q:.4f}, fc={fc:.2f} Hz, G={G:.2f} dB -> error={mean_error:.4f}")
        return mean_error

    # Differential Evolution global optimizer
    result = differential_evolution(
        cost, bounds, strategy='best1bin', tol=1e-1, maxiter=maxiter, polish=True, workers=1, popsize=30
    )
    optimizedParams = result.x

    # Get final filtered impulse and amplitude
    b, a = butterworth_bell_biquad_blT(*optimizedParams, fs)
    filteredImpulse = lfilter(b, a, firstImpulse)
    filteredAmp = transformImptoAmp(filteredImpulse, p0, n_fft=n_fft)
    smoothedAmp = smooth_spectrum_db(filteredAmp, f, 1/3)
    trimFilteredAmp = filteredAmp[:len(f)]
    trimSmoothedAmp = smoothedAmp[:len(f)]

    return optimizedParams, trimFilteredAmp, trimSmoothedAmp, filteredImpulse.copy()





### ======== MAIN PROCESS ========= ###
fs_new = 192000  # Target sample rate

fs_old = 48000


p0 = 2e-5  # Reference pressure (Pa)

base_path = r"\\ds415play\HEDD\Entwicklung\HEDD Measurements\Loudspeaker Measurements\Klippel\Data\testingBEINDSP_Filter"

files = {
    "Original": "data_Results_Filter no Filter.txt",
    "Filter1": "data_Results_Filter 2kHz 2dB Q=3.txt",
    "Filter2": "data_Results_Filter 8kHz 3dB Q=2.txt",
    "Filter3": "data_Results_Filter 15kHz 1.5dB Q=3.txt",
}

amplitudes = {}

# Only extract frequency vector ONCE, from the first file
freq_vec, amp_df = read_frequency_response_txt_with_amplitude(f"{base_path}\\{files['Original']}")
f = freq_vec.flatten()[1:].astype(float)

# Now process all files for amplitude
for key, filename in files.items():
    _, amp_df = read_frequency_response_txt_with_amplitude(f"{base_path}\\{filename}")
    amplitudes[key] = amp_df.iloc[0, 1:].values.astype(float)  # First data row, skip descriptor

# Calculate differences (Filter - Original)
diff_Filter1_Original = amplitudes['Filter1'] - amplitudes['Original']
diff_Filter2_Original = amplitudes['Filter2'] - amplitudes['Original']
diff_Filter3_Original = amplitudes['Filter3'] - amplitudes['Original']


fs=192000
Q, fc, G = 3, 15000, 1.5
b, a = peaking_eq_biquad_constQ(Q, fc, G, fs)
w3, h3 = freqz(b, a, worN=f, fs=fs)


Q, fc, G = 2, 8000, 3
b, a = peaking_eq_biquad_constQ(Q, fc, G, fs)
w2, h2 = freqz(b, a, worN=f, fs=fs)

Q, fc, G = 3, 2000, 2
b, a = peaking_eq_biquad_constQ(Q, fc, G, fs)
w1, h1 = freqz(b, a, worN=f, fs=fs)

Q, fc, G = 1.61, 11960, 1.01
b, a = peaking_eq_biquad_constQ(Q, fc, G, fs)
w4, h4 = freqz(b, a, worN=f, fs=fs)




freq_ticks = [1000, 2000, 5000, 10000, 15000, 20000]
# Plot differences
plt.figure(figsize=(10, 6))
plt.semilogx(f, diff_Filter1_Original, label='Filter1 - Original')
plt.semilogx(f, diff_Filter2_Original, label='Filter2 - Original')
plt.semilogx(f, diff_Filter3_Original, label='Filter3 - Original')
plt.semilogx(w1, 20 * np.log10(np.abs(h1)))
plt.semilogx(w2, 20 * np.log10(np.abs(h2)))
plt.semilogx(w3, 20 * np.log10(np.abs(h3)))
plt.semilogx(w4, 20 * np.log10(np.abs(h4)))
plt.xticks(freq_ticks, [f'{int(x/1000)}k' if x>=1000 else str(x) for x in freq_ticks])
plt.xlabel('Frequency (Hz)')
plt.ylabel('Amplitude Difference')
plt.title('Filter Amplitude Differences vs. Original')
plt.ylim(0,5)
plt.xlim(1000,20000)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

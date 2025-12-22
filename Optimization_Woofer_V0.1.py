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
import automatisierte_filter_onefile_V4  # this runs nothing yet
import matplotlib.cm as cm
from scipy.signal import resample

automatisierte_filter_onefile_V4.setup_shared_variables()


# === Utility Functions ===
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
            # dB SPL, with floor to avoid log(0)
            a = 20 * np.log10(A / p0 + 1e-12)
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


def fast_smooth(arr, window_len=7):
    window = np.ones(window_len) / window_len
    return np.convolve(arr, window, mode='same')


def smooth_spectrum_db(spectrum_db, freqs, smoothing_fraction=1/3):
    """
    Fast fractional-octave smoothing (vectorized, no quality loss).
    """
    spectrum_db = np.asarray(spectrum_db)
    freqs = np.asarray(freqs)
    N = len(freqs)

    if N != len(spectrum_db):
        raise ValueError(
            "Spectrum and frequency arrays must be the same length.")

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
        smoothed[i] = np.mean(spectrum_db[idx_low:idx_high]
                              ) if idx_high > idx_low else spectrum_db[i]

    return smoothed

def smooth_spectrum_db_fast(spectrum_db, freqs, smoothing_fraction=1/3):
    """
    Fast fractional-octave smoothing using vectorized index windows.
    """
    spectrum_db = np.asarray(spectrum_db)
    freqs = np.asarray(freqs)
    N = len(freqs)

    if N != len(spectrum_db):
        raise ValueError("Spectrum and frequency arrays must be the same length.")

    log_freqs = np.log(freqs + 1e-20)
    bandwidth = np.log(2) * smoothing_fraction

    # Precompute all window bounds
    log_f_lows  = log_freqs - bandwidth / 2
    log_f_highs = log_freqs + bandwidth / 2

    # Find left/right bounds for all at once (vectorized)
    idx_lows  = np.searchsorted(log_freqs, log_f_lows,  side='left')
    idx_highs = np.searchsorted(log_freqs, log_f_highs, side='right')

    smoothed = np.empty_like(spectrum_db)

    # Vectorized for speed (still 1 Python loop, but the search is vectorized)
    for i in range(N):
        # For negative or zero frequencies, keep original value
        if freqs[i] <= 0:
            smoothed[i] = spectrum_db[i]
        else:
            idx0 = idx_lows[i]
            idx1 = idx_highs[i]
            if idx1 > idx0:
                smoothed[i] = np.mean(spectrum_db[idx0:idx1])
            else:
                smoothed[i] = spectrum_db[i]

    return smoothed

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
    from scipy.signal import freqz
    print("Testing filter Q accuracy at half-maximum points:")
    for idx, result in enumerate(optimizedResults):
        Q_design, fc, G = result['params']
        b, a = peaking_eq_biquad_constQ(Q_design, fc, G, fs)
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




def errorFunctionGain(G, measured, target):
    return np.linalg.norm((measured + G) - target)


def optimizeGain_short(Amplitude, impulse, freqs, lowerFreq, upperFreq, smoothTarget):
    """
    Optimizes a scalar gain to align InputFunction with a target function over a frequency range.

    Parameters:
        Amplitude (np.ndarray): The measured or simulated SPL (in dB).
        impulse: Impulse response (can be None if not available - not used for frequency response data).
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

    result = minimize(lambda G: errorFunctionGain(
        G, measured, target), x0=[0], tol=1e-6)
    optimizedGain = result.x[0]
    adjustedFilter = Amplitude + optimizedGain

    if impulse is not None:
        gain_lin = 10 ** (optimizedGain / 20)
        optimizedImpulse = impulse * gain_lin
    else:
        optimizedImpulse = None

    return optimizedGain, adjustedFilter, optimizedImpulse


def read_klippel_frequency_response(directory, num_files=10):
    """
    Reads Klippel frequency response files from a directory.
    
    File format:
    - Row 1: Frequency header (频率[Hz]) followed by frequency values
    - Row 2: Amplitude header (声压[dB]) followed by dB values
    
    Parameters:
        directory (str): Path to directory containing .txt files
        num_files (int): Number of files to read (default: 10)
    
    Returns:
        freqs_list (list): List of frequency arrays (one per file)
        amplitude_list (list): List of amplitude arrays in dB (one per file)
        filenames (list): List of filenames that were read
    """
    files = sorted([
        f for f in os.listdir(directory)
        if os.path.isfile(os.path.join(directory, f)) and f.lower().endswith('.txt')
    ])
    
    # Limit to num_files
    files = files[:num_files]
    
    freqs_list = []
    amplitude_list = []
    filenames = []
    
    for filename in files:
        filepath = os.path.join(directory, filename)
        try:
            # Read the file with tab separator
            df = pd.read_csv(filepath, sep='\t', header=None, encoding='utf-8')
            
            # First row: frequencies (skip first column which is header)
            freq_row = df.iloc[0, 1:].dropna().astype(float).values
            
            # Second row: amplitudes in dB (skip first column which is header)
            amp_row = df.iloc[1, 1:].dropna().astype(float).values
            
            # Ensure same length
            min_len = min(len(freq_row), len(amp_row))
            freq_row = freq_row[:min_len]
            amp_row = amp_row[:min_len]
            
            freqs_list.append(freq_row)
            amplitude_list.append(amp_row)
            filenames.append(filename)
            
            print(f"✅ Read: {filename} ({len(freq_row)} frequency points)")
            
        except Exception as e:
            print(f"❌ Error reading {filename}: {e}")
    
    if len(freqs_list) == 0:
        raise ValueError("No valid frequency response files were read.")
    
    return freqs_list, amplitude_list, filenames


def optimizeFilterSimple_DE(
        lowerFreq, upperFreq, Transfer, firstImpulse, smoothTarget, f, fs, p0,
        n_fft=None, maxiter=300):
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
        b, a = peaking_eq_biquad_constQ(Q, fc, G, fs)
        filteredImp = lfilter(b, a, firstImpulse)
        filteredAmp = transformImptoAmpwithFilter(filteredImp, Transfer, p0, n_fft=n_fft)
        error = filteredAmp[band_mask] - target_band
        mean_error = np.mean(np.abs(error))
        #print(f"Q={Q:.4f}, fc={fc:.2f} Hz, G={G:.2f} dB -> error={mean_error:.4f}")
        return mean_error

    # Differential Evolution global optimizer
    result = differential_evolution(
        cost, bounds, strategy='best1bin', tol=1e-2, maxiter=maxiter, polish=True, workers=1, popsize=50
    )
    optimizedParams = result.x

    # Get final filtered impulse and amplitude
    b, a = peaking_eq_biquad_constQ(*optimizedParams, fs)
    filteredImpulse = lfilter(b, a, firstImpulse)
    filteredAmp = transformImptoAmpwithFilter(filteredImpulse, Transfer, p0, n_fft=n_fft)
    smoothedAmp = smooth_spectrum_db(filteredAmp, f, 1/3)
    trimFilteredAmp = filteredAmp[:len(f)]
    trimSmoothedAmp = smoothedAmp[:len(f)]

    return optimizedParams, trimFilteredAmp, trimSmoothedAmp, filteredImpulse.copy()






### ======== MAIN PROCESS ========= ###
fs_new = 192000  # Target sample rate

fs_old = 48000

# [1] ───── Initialization ─────
fs = 192000                          # Sampling frequency (Hz) - not used for frequency response data
p0 = 2e-5                           # Reference pressure (Pa)

# [2] ───── Read Woofer Frequency Response Files ─────
woofer_directory = r"\\ds415play\HEDD\Entwicklung\HEDD Measurements\Klippel Extract Folder\Z-VOX Woofer Klippel Data\ZVox Klippel TxtDateien"

print("=" * 60)
print("Reading 10 Woofer Frequency Response Files")
print("=" * 60)

freqs_list, amplitude_list, filenames = read_klippel_frequency_response(woofer_directory, num_files=10)

print(f"\n✅ Successfully read {len(freqs_list)} files\n")

# [3] ───── Interpolate to Common Frequency Grid ─────
# Find the common frequency range across all measurements
all_freqs_min = max([freqs.min() for freqs in freqs_list])
all_freqs_max = min([freqs.max() for freqs in freqs_list])

print(f"Common frequency range: {all_freqs_min:.2f} Hz - {all_freqs_max:.2f} Hz")

# Create a common frequency grid (logarithmic spacing for audio)
common_freqs = np.logspace(np.log10(all_freqs_min), np.log10(all_freqs_max), 1000)

# Interpolate all measurements to common frequency grid
amplitude_interp_list = []
for i, (freqs, amplitude) in enumerate(zip(freqs_list, amplitude_list)):
    # Remove any NaN values before interpolation
    valid_mask = ~(np.isnan(freqs) | np.isnan(amplitude))
    freqs_clean = freqs[valid_mask]
    amplitude_clean = amplitude[valid_mask]
    
    if len(freqs_clean) == 0:
        print(f"⚠️  Warning: Measurement {i+1} has no valid data points")
        amplitude_interp = np.full_like(common_freqs, np.nan)
        amplitude_interp_list.append(amplitude_interp)
        continue
    
    # Interpolate to common frequency grid
    # Use edge values for frequencies outside the original range (extrapolation)
    interp_func = interp1d(freqs_clean, amplitude_clean, kind='linear', 
                          bounds_error=False, 
                          fill_value=(amplitude_clean[0], amplitude_clean[-1]))
    amplitude_interp = interp_func(common_freqs)
    amplitude_interp_list.append(amplitude_interp)
    
    # Count valid points (within original frequency range)
    in_range = (common_freqs >= freqs_clean.min()) & (common_freqs <= freqs_clean.max())
    valid_points = np.sum(in_range)
    print(f"Interpolated measurement {i+1}: {len(freqs_clean)} points -> {valid_points} points in original range")

# [4] ───── Target Function (Placeholder - to be defined later) ─────
# NOTE: Target function does not exist yet. This is a placeholder.
# TODO: Replace this with actual target function when available
# For now, using a flat target at 70 dB SPL
target_function = np.full_like(common_freqs, 70.0)
smooth_target = smooth_spectrum_db(target_function, common_freqs, 1/3)

print(f"\n⚠️  NOTE: Using placeholder target function (flat 70 dB SPL)")
print(f"   Target function will be replaced when available.")

print("\n" + "=" * 60)
print("Applying Gain Optimization")
print("=" * 60)

# [5] ───── Apply Gain Optimization to Each Measurement ─────
optimized_results = []
lowerFreq = 100  # Lower frequency bound for optimization (Hz)
upperFreq = 10000  # Upper frequency bound for optimization (Hz)

print(f"\nOptimization frequency range: {lowerFreq} - {upperFreq} Hz")
print(f"Number of measurements to optimize: {len(amplitude_interp_list)}\n")

for i, (amplitude_interp, filename) in enumerate(zip(amplitude_interp_list, filenames)):
    # Optimize gain (no impulse available - frequency response data only)
    # Impulse is not available for these measurements, so pass None
    optimizedGain, adjustedFilter, optimizedImpulse = optimizeGain_short(
        amplitude_interp, 
        None,  # No impulse available - frequency response data only
        common_freqs, 
        lowerFreq, 
        upperFreq, 
        smooth_target
    )
    
    optimized_results.append({
        'filename': filename,
        'original_amplitude': amplitude_interp,
        'optimized_gain': optimizedGain,
        'adjusted_amplitude': adjustedFilter,
        'frequencies': common_freqs
    })
    
    print(f"Measurement {i+1} ({filename}):")
    print(f"  Optimized Gain: {optimizedGain:.2f} dB")
    print(f"  Frequency Range: {lowerFreq} - {upperFreq} Hz")

print(f"\n✅ Successfully optimized {len(optimized_results)} measurements")

# [6] ───── Plot Results ─────
plt.figure(figsize=(14, 8))

# Plot original measurements
plt.subplot(2, 1, 1)
for i, result in enumerate(optimized_results):
    plt.semilogx(result['frequencies'], result['original_amplitude'], 
                alpha=0.5, linewidth=1, label=f"Original {i+1}")

plt.semilogx(common_freqs, smooth_target, 'k--', linewidth=2, label='Target (smoothed)')
plt.xlabel('Frequency (Hz)')
plt.ylabel('Amplitude (dB SPL)')
plt.title('Original Woofer Measurements')
plt.xlim(20, 20000)
plt.grid(True, which='both', linestyle=':')
plt.legend(loc='best', fontsize='small', ncol=2)

# Plot adjusted measurements
plt.subplot(2, 1, 2)
for i, result in enumerate(optimized_results):
    plt.semilogx(result['frequencies'], result['adjusted_amplitude'], 
                alpha=0.7, linewidth=1.5, label=f"Adjusted {i+1} (G={result['optimized_gain']:.2f}dB)")

plt.semilogx(common_freqs, smooth_target, 'k--', linewidth=2, label='Target (smoothed)')
plt.xlabel('Frequency (Hz)')
plt.ylabel('Amplitude (dB SPL)')
plt.title('Gain-Optimized Woofer Measurements')
plt.xlim(20, 20000)
plt.grid(True, which='both', linestyle=':')
plt.legend(loc='best', fontsize='small', ncol=2)

plt.tight_layout()
plt.show(block=False)

print("\n" + "=" * 60)
print("Processing Complete!")
print("=" * 60)



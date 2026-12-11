"""Vibration metrics, spectra, and bearing defect frequencies.

Course: AAI/CPE/EE 551 - Bearing Fault Detection and Diagnosis
Author: Amir Khan

A local bearing defect produces a short impact each time a rolling element passes it. The impacts excite a structural resonance (a few kHz) and repeat at a characteristic defect frequency (about 100-160 Hz here). This module measures that behaviour in three ways:

* time-domain metrics (RMS, crest factor, Pearson kurtosis, ...);
* the amplitude spectrum (FFT) and relative energy in frequency bands;
* the envelope spectrum: band-pass around the resonance, take the Hilbert envelope, and look for peaks at the expected defect frequencies.
"""

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.stats import kurtosis, skew

from errors import InvalidSettingError, InvalidSignalError


# CWRU drive-end bearing (SKF 6205-2RS JEM) defect frequencies expressed as multiples of the shaft frequency, from the CWRU "Bearing Information" page.
DEFECT_MULTIPLIERS = {
    "BPFI": 5.4152,   # ball pass frequency, inner race
    "BPFO": 3.5848,   # ball pass frequency, outer race
    "BSF": 2.3357,    # ball spin frequency
    "FTF": 0.39828,   # fundamental train (cage) frequency
}

# Which defect frequency each fault type is expected to excite.
FAULT_FREQUENCY = {"inner_race": "BPFI", "outer_race": "BPFO", "ball": "BSF"}

METRIC_NAMES = ("rms", "peak", "peak_to_peak", "crest_factor", "kurtosis",
                "skewness", "shape_factor", "impulse_factor")
ENERGY_BANDS = ((0, 1000), (1000, 2000), (2000, 3000), (3000, 4000),
                (4000, 6000))
ENVELOPE_BAND = (2000, 5000)          # Hz, around the drive-end resonance
FREQUENCY_TOLERANCE = 0.03            # +/-3 % search band for defect peaks


def calculate_metrics(window):
    """Return time-domain vibration metrics for one window.

    Kurtosis uses Pearson's definition (a Gaussian signal gives 3), so impulsive fault signals stand out with values well above 3.
    """
    window = np.asarray(window, dtype=float)
    if window.ndim != 1 or window.size < 4:
        raise InvalidSignalError("A window needs at least four samples")

    centred = window - window.mean()
    rms = np.sqrt(np.mean(centred ** 2))
    if rms == 0:
        raise InvalidSignalError("Constant window: metrics are undefined")

    peak = np.max(np.abs(centred))
    mean_abs = np.mean(np.abs(centred))
    values = (
        rms,
        peak,
        np.ptp(centred),
        peak / rms,
        kurtosis(centred, fisher=False),
        skew(centred),
        rms / mean_abs,
        peak / mean_abs,
    )
    # zip() pairs each metric name with its value in a feature dictionary.
    return {name: float(value) for name, value in zip(METRIC_NAMES, values)}


def amplitude_spectrum(signal, sampling_rate):
    """Return ``(frequencies, amplitudes)`` of the single-sided spectrum.

    A Hann window reduces leakage; amplitudes are scaled so a sine of amplitude A appears with height close to A.
    """
    signal = np.asarray(signal, dtype=float)
    if signal.ndim != 1 or signal.size < 2:
        raise InvalidSignalError("Spectrum needs a 1-D signal")
    if sampling_rate <= 0:
        raise InvalidSettingError("sampling_rate must be positive")

    taper = np.hanning(signal.size)
    spectrum = np.fft.rfft((signal - signal.mean()) * taper)
    amplitudes = 2.0 * np.abs(spectrum) / taper.sum()
    frequencies = np.fft.rfftfreq(signal.size, d=1.0 / sampling_rate)
    return frequencies, amplitudes


def make_bandpass_filter(low_hz, high_hz, sampling_rate, order=4):
    """Return a zero-phase band-pass filter function (a closure).

    The filter coefficients are designed once; the returned function keeps them in its enclosing scope and can be applied to many windows.
    """
    nyquist = sampling_rate / 2.0
    if not 0 < low_hz < high_hz < nyquist:
        raise InvalidSettingError(
            f"Band must satisfy 0 < low < high < {nyquist:g} Hz, "
            f"got ({low_hz}, {high_hz})")
    sos = butter(order, [low_hz, high_hz], btype="bandpass",
                 fs=sampling_rate, output="sos")

    def apply_filter(signal):
        """Filter ``signal`` forwards and backwards (no phase shift)."""
        return sosfiltfilt(sos, np.asarray(signal, dtype=float))

    apply_filter.band = (low_hz, high_hz)
    return apply_filter


def envelope_spectrum(signal, sampling_rate, band=ENVELOPE_BAND,
                      bandpass=None):
    """Return the amplitude spectrum of the band-passed Hilbert envelope.

    Pass a ready-made ``bandpass`` closure to avoid redesigning the filter for every window.
    """
    if bandpass is None:
        bandpass = make_bandpass_filter(band[0], band[1], sampling_rate)
    envelope = np.abs(hilbert(bandpass(signal)))
    return amplitude_spectrum(envelope, sampling_rate)


def defect_frequencies(shaft_rpm):
    """Return the expected defect frequencies (Hz) for a shaft speed."""
    if shaft_rpm <= 0:
        raise InvalidSettingError("shaft_rpm must be positive")
    shaft_hz = shaft_rpm / 60.0
    return {name: multiplier * shaft_hz
            for name, multiplier in DEFECT_MULTIPLIERS.items()}


def peak_near(frequencies, amplitudes, target_hz,
              tolerance=FREQUENCY_TOLERANCE):
    """Return the largest amplitude within +/-``tolerance`` of a target."""
    in_band = np.abs(frequencies - target_hz) <= tolerance * target_hz
    if not in_band.any():
        # The band is narrower than one bin: use the closest bin instead.
        return float(amplitudes[np.argmin(np.abs(frequencies - target_hz))])
    return float(amplitudes[in_band].max())


def envelope_features(frequencies, amplitudes, shaft_rpm):
    """Return defect-peak strengths from an envelope spectrum.

    Each value is the sum of the first two harmonics of a defect frequency divided by the median envelope level from 10 to 500 Hz, so it is a dimensionless signal-to-background ratio that does not depend on the overall vibration level.
    """
    background_band = (frequencies >= 10) & (frequencies <= 500)
    background = float(np.median(amplitudes[background_band])) + 1e-12

    features = {}
    for name, frequency in defect_frequencies(shaft_rpm).items():
        if name == "FTF":
            continue  # the cage frequency is too low to resolve per window
        harmonics = [peak_near(frequencies, amplitudes, k * frequency)
                     for k in (1, 2)]
        features[f"env_{name}"] = sum(harmonics) / background
    return features


def band_energy_features(frequencies, amplitudes, bands=ENERGY_BANDS):
    """Return the fraction of spectral energy that falls in each band."""
    energy = amplitudes ** 2
    total = energy.sum() + 1e-12
    return {
        f"energy_{low // 1000}_{high // 1000}khz":
            float(energy[(frequencies >= low) & (frequencies < high)].sum() / total)
        for low, high in bands
    }


def extract_features(window, sampling_rate, shaft_rpm, bandpass=None):
    """Return every numerical feature for one window as a dictionary."""
    features = calculate_metrics(window)
    frequencies, amplitudes = amplitude_spectrum(window, sampling_rate)
    features.update(band_energy_features(frequencies, amplitudes))
    env_freqs, env_amps = envelope_spectrum(window, sampling_rate,
                                            bandpass=bandpass)
    features.update(envelope_features(env_freqs, env_amps, shaft_rpm))
    return features


if __name__ == "__main__":
    # Self-check with a synthetic outer-race fault: 3 kHz bursts at BPFO.
    rate, rpm = 12000, 1797.0
    time = np.arange(rate) / rate
    bpfo = defect_frequencies(rpm)["BPFO"]
    impacts = (np.sin(2 * np.pi * bpfo * time) > 0.995).astype(float)
    burst = np.sin(2 * np.pi * 3000 * time[:60]) * np.exp(-time[:60] * 800)
    test_signal = np.convolve(impacts, burst, mode="same")
    test_signal += 0.05 * np.random.default_rng(0).normal(size=rate)
    for key, value in extract_features(test_signal, rate, rpm).items():
        print(f"{key:>18}: {value:.3f}")

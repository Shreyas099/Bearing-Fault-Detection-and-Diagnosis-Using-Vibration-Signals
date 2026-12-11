"""Tests for vibration metrics, spectra, and defect frequencies.

Author: Amir Khan
"""

import numpy as np
import pytest

from errors import InvalidSettingError, InvalidSignalError
from signal_analysis import (amplitude_spectrum, calculate_metrics,
                             defect_frequencies, envelope_spectrum,
                             extract_features, make_bandpass_filter, peak_near)

RATE = 12000
TIME = np.arange(RATE) / RATE  # one second


def test_rms_and_crest_factor_of_a_sine():
    """A sine of amplitude A has RMS A/sqrt(2) and crest factor sqrt(2)."""
    metrics = calculate_metrics(2.0 * np.sin(2 * np.pi * 50 * TIME))
    assert metrics["rms"] == pytest.approx(2.0 / np.sqrt(2), rel=1e-3)
    assert metrics["crest_factor"] == pytest.approx(np.sqrt(2), rel=1e-3)
    assert metrics["peak_to_peak"] == pytest.approx(4.0, rel=1e-3)


def test_pearson_kurtosis_of_gaussian_noise_is_three():
    """Pearson kurtosis of Gaussian noise is close to 3."""
    noise = np.random.default_rng(1).normal(size=200_000)
    assert calculate_metrics(noise)["kurtosis"] == pytest.approx(3.0, abs=0.05)


def test_invalid_windows_raise():
    """Too-short and constant windows cannot be measured."""
    with pytest.raises(InvalidSignalError, match="four samples"):
        calculate_metrics([1.0, 2.0])
    with pytest.raises(InvalidSignalError, match="Constant"):
        calculate_metrics(np.ones(100))


def test_spectrum_peak_at_known_frequency():
    """The FFT of a 1 kHz tone peaks at 1 kHz with the right amplitude."""
    frequencies, amplitudes = amplitude_spectrum(0.5 * np.sin(2 * np.pi * 1000 * TIME), RATE)
    assert frequencies[np.argmax(amplitudes)] == pytest.approx(1000, abs=1)
    assert amplitudes.max() == pytest.approx(0.5, rel=0.02)


def test_envelope_spectrum_recovers_modulation_frequency():
    """A 3 kHz carrier modulated at 107 Hz shows a 107 Hz envelope peak."""
    signal = (1 + np.sin(2 * np.pi * 107 * TIME)) * np.sin(2 * np.pi * 3000 * TIME)
    frequencies, amplitudes = envelope_spectrum(signal, RATE)
    band = (frequencies > 20) & (frequencies < 500)
    assert frequencies[band][np.argmax(amplitudes[band])] == pytest.approx(107, abs=1)


def test_defect_frequencies_match_cwru_multipliers():
    """At 1797 rpm BPFI and BPFO match the CWRU published values."""
    expected = defect_frequencies(1797)
    assert expected["BPFI"] == pytest.approx(162.19, abs=0.05)
    assert expected["BPFO"] == pytest.approx(107.36, abs=0.05)
    with pytest.raises(InvalidSettingError):
        defect_frequencies(0)


def test_bandpass_closure_validates_and_filters():
    """The closure keeps its band and removes out-of-band content."""
    with pytest.raises(InvalidSettingError, match="Band must satisfy"):
        make_bandpass_filter(5000, 2000, RATE)
    bandpass = make_bandpass_filter(2000, 5000, RATE)
    assert bandpass.band == (2000, 5000)
    low_tone = np.sin(2 * np.pi * 100 * TIME)
    assert np.std(bandpass(low_tone)) < 0.01


def test_peak_near_uses_relative_tolerance():
    """peak_near only searches inside the tolerance band."""
    frequencies = np.arange(0, 200, 1.0)
    amplitudes = np.zeros_like(frequencies)
    amplitudes[100], amplitudes[150] = 1.0, 5.0
    assert peak_near(frequencies, amplitudes, 101) == 1.0


def test_extract_features_has_all_groups():
    """The feature dictionary combines metrics, energies, and envelopes."""
    signal = np.random.default_rng(2).normal(size=4096)
    features = extract_features(signal, RATE, 1797)
    assert {"rms", "kurtosis", "energy_0_1khz", "env_BPFO"} <= set(features)
    energy = sum(v for k, v in features.items() if k.startswith("energy_"))
    # Only the single Nyquist bin (6 kHz) lies outside the bands.
    assert 0.99 < energy <= 1.0

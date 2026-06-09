import h5py
import numpy as np
from scipy.signal import spectrogram

###############################################################################
# CONFIG
###############################################################################

H5_FILE = "test_iq.h5"

###############################################################################
# LOAD HDF5 FILE
###############################################################################

print("=" * 80)
print("OPENING FILE")
print("=" * 80)

with h5py.File(H5_FILE, "r") as f:

    print("\nFILE STRUCTURE:")

    def print_structure(name, obj):
        print(name)

    f.visititems(print_structure)

    frame = f[
        "sessions/session_0/group_0/entry_0/result/frame"
    ][:]

###############################################################################
# CONVERT TO COMPLEX IQ
###############################################################################

iq = frame["real"] + 1j * frame["imag"]

frames, sweeps, range_bins = iq.shape

print("\n" + "=" * 80)
print("IQ DATA")
print("=" * 80)

print("Shape:", iq.shape)

print("\nFrames:", frames)
print("Sweeps per Frame:", sweeps)
print("Range Bins:", range_bins)

print("\nFirst 10 IQ samples:")
print(iq[0, 0, :10])

###############################################################################
# MAGNITUDE
###############################################################################

magnitude = np.abs(iq)

print("\n" + "=" * 80)
print("MAGNITUDE / AMPLITUDE")
print("=" * 80)

print("Shape:", magnitude.shape)

print("\nFirst 10 Magnitude Values:")
print(magnitude[0, 0, :10])

print("\nMagnitude Statistics")

print("Mean:", np.mean(magnitude))
print("Std:", np.std(magnitude))
print("Min:", np.min(magnitude))
print("Max:", np.max(magnitude))

###############################################################################
# PHASE
###############################################################################

phase = np.angle(iq)

print("\n" + "=" * 80)
print("PHASE")
print("=" * 80)

print("Shape:", phase.shape)

print("\nFirst 10 Phase Values:")
print(phase[0, 0, :10])

print("\nPhase Statistics")

print("Mean:", np.mean(phase))
print("Std:", np.std(phase))
print("Min:", np.min(phase))
print("Max:", np.max(phase))

###############################################################################
# RANGE PROFILE
###############################################################################

range_profile = np.mean(
    magnitude,
    axis=1
)

print("\n" + "=" * 80)
print("RANGE PROFILE")
print("=" * 80)

print("Shape:", range_profile.shape)

print("\nFirst Frame Range Profile:")
print(range_profile[0])

print("\nStrongest Range Bin (Frame 0):")
print(np.argmax(range_profile[0]))

###############################################################################
# RANGE BIN ENERGY
###############################################################################

range_energy = np.mean(
    magnitude,
    axis=(0, 1)
)

target_bin = np.argmax(range_energy)

print("\n" + "=" * 80)
print("STRONGEST RANGE BIN")
print("=" * 80)

print("Strongest Bin:", target_bin)

print("\nEnergy Per Bin:")
print(range_energy)

###############################################################################
# RANGE DOPPLER MAP
###############################################################################

doppler = np.fft.fftshift(
    np.fft.fft(
        iq[0],
        axis=0
    ),
    axes=0
)

doppler_power = np.abs(doppler)

print("\n" + "=" * 80)
print("RANGE DOPPLER MAP")
print("=" * 80)

print("Shape:", doppler_power.shape)

print("\nTop Left 5x5 Block:")

print(
    np.round(
        doppler_power[:5, :5],
        2
    )
)

###############################################################################
# DOPPLER ENERGY
###############################################################################

doppler_energy = np.sum(
    doppler_power,
    axis=1
)

peak_doppler_bin = np.argmax(
    doppler_energy
)

print("\n" + "=" * 80)
print("DOPPLER")
print("=" * 80)

print("Peak Doppler Bin:", peak_doppler_bin)

print("\nDoppler Energy:")

print(
    np.round(
        doppler_energy,
        2
    )
)

###############################################################################
# SIMPLE VELOCITY INDICATOR
###############################################################################

center_bin = sweeps // 2

relative_velocity = (
    peak_doppler_bin -
    center_bin
)

print("\n" + "=" * 80)
print("VELOCITY INDICATOR")
print("=" * 80)

print("Center Doppler Bin:", center_bin)

print("Relative Velocity Index:")
print(relative_velocity)

if relative_velocity > 0:
    print("Moving Away")

elif relative_velocity < 0:
    print("Moving Towards")

else:
    print("Stationary")

###############################################################################
# MICRO DOPPLER SIGNAL
###############################################################################

signal = iq[:, :, target_bin]

signal = signal.reshape(-1)

print("\n" + "=" * 80)
print("MICRO DOPPLER SIGNAL")
print("=" * 80)

print("Shape:", signal.shape)

print("\nFirst 20 Samples:")

print(signal[:20])

###############################################################################
# SPECTROGRAM
###############################################################################

f, t, Sxx = spectrogram(
    np.real(signal),
    fs=100,
    nperseg=128,
    noverlap=64
)

print("\n" + "=" * 80)
print("SPECTROGRAM")
print("=" * 80)

print("Frequency Bins:", len(f))
print("Time Bins:", len(t))
print("Shape:", Sxx.shape)

print("\nFirst 10 Frequencies:")
print(f[:10])

print("\nFirst 10 Time Values:")
print(t[:10])

print("\nTop Left 5x5 Spectrogram Block:")

print(
    np.round(
        Sxx[:5, :5],
        6
    )
)

###############################################################################
# FEATURES
###############################################################################

print("\n" + "=" * 80)
print("FEATURE SUMMARY")
print("=" * 80)

print("IQ Mean:", np.mean(iq))
print("IQ Std:", np.std(iq))

print("Magnitude Mean:", np.mean(magnitude))
print("Magnitude Std:", np.std(magnitude))

print("Phase Mean:", np.mean(phase))
print("Phase Std:", np.std(phase))

print("Range Bin Target:", target_bin)

print("Peak Doppler Bin:", peak_doppler_bin)

print("Relative Velocity Index:", relative_velocity)

###############################################################################
# END
###############################################################################

print("\n" + "=" * 80)
print("DONE")
print("=" * 80)
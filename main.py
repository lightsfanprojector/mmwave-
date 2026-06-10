import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import spectrogram
from scipy.stats import skew, kurtosis

##############################################################################
# CONFIG
##############################################################################

H5_FILE = "data/test.h5"

OUTPUT_FEATURES = "parsed/features.csv"

SAVE_RANGE_TIME = True
SAVE_RD_MAPS = True
SAVE_SPECTROGRAMS = True

SAVE_TRUE_MICRO_DOPPLER = True


##############################################################################
# LOAD A121 FILE
##############################################################################

def load_a121_h5(filename):

    with h5py.File(filename, "r") as f:

        frame = f[
            "sessions/session_0/group_0/entry_0/result/frame"
        ][:]

    iq = frame["real"] + 1j * frame["imag"]

    return iq


##############################################################################
# CLUTTER REMOVAL
##############################################################################

def clutter_removal(iq):

    background = np.mean(iq, axis=0)

    iq_clean = iq - background

    return iq_clean


##############################################################################
# RANGE PROFILE
##############################################################################

def compute_range_profile(iq):

    return np.mean(np.abs(iq), axis=1)


##############################################################################
# RANGE DOPPLER MAP
##############################################################################

def range_doppler(frame):

    doppler = np.fft.fftshift(
        np.fft.fft(frame, axis=0),
        axes=0
    )

    rd_map = np.abs(doppler)

    return rd_map


##############################################################################
# MICRO DOPPLER
##############################################################################

def strongest_range_bin(iq):

    energy = np.mean(
        np.abs(iq),
        axis=(0, 1)
    )

    return np.argmax(energy)


def build_micro_doppler_signal(iq):

    target_bin = strongest_range_bin(iq)

    signal = iq[:, :, target_bin]

    return signal.reshape(-1)


##############################################################################
# FEATURES
##############################################################################

def doppler_features(frame):

    rd = range_doppler(frame)

    power = rd.flatten()

    return [

        np.mean(power),
        np.std(power),
        np.max(power),

        skew(power),
        kurtosis(power)

    ]


def spectral_features(signal):

    spectrum = np.abs(
        np.fft.rfft(np.real(signal))
    )

    freqs = np.fft.rfftfreq(
        len(signal)
    )

    if np.sum(spectrum) == 0:
        return [0, 0, 0]

    centroid = np.sum(
        freqs * spectrum
    ) / np.sum(spectrum)

    bandwidth = np.sqrt(
        np.sum(
            ((freqs - centroid) ** 2)
            * spectrum
        )
        /
        np.sum(spectrum)
    )

    p = spectrum / np.sum(spectrum)

    entropy = -np.sum(
        p * np.log2(p + 1e-12)
    )

    return [
        centroid,
        bandwidth,
        entropy
    ]


##############################################################################
# PLOTS
##############################################################################
def save_true_micro_doppler(iq):

    sweep_rate = 1000.0
    sweeps_per_frame = 32

    PRF = sweep_rate
    N = sweeps_per_frame

    wavelength = 3e8 / 60e9
    doppler_to_velocity = wavelength / 2

    # ----------------------------
    # 1. Find strongest range bin
    # ----------------------------
    energy = np.mean(np.abs(iq), axis=(0, 1))
    target_range_bin = np.argmax(energy)

    # ----------------------------
    # 2. Build slow-time signal
    # ----------------------------
    signal = iq[:, :, target_range_bin]
    signal = signal.reshape(signal.shape[0] * signal.shape[1])

    # ----------------------------
    # 3. STFT (micro-doppler core)
    # ----------------------------
    from scipy.signal import spectrogram

    f, t, Sxx = spectrogram(
        signal,
        fs=PRF,
        nperseg=64,
        noverlap=32
    )

    # ----------------------------
    # 4. Convert frequency → velocity
    # ----------------------------
    velocity_axis = f * doppler_to_velocity

    # ----------------------------
    # 5. Plot
    # ----------------------------
    plt.figure(figsize=(10, 6))

    plt.pcolormesh(
        t,
        velocity_axis,
        10 * np.log10(Sxx + 1e-12),
        shading="gouraud"
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Velocity (m/s)")
    plt.title("TRUE Micro-Doppler Spectrogram")

    plt.colorbar(label="Power (dB)")

    plt.tight_layout()

    plt.savefig(
        "images/micro_doppler_true.png",
        dpi=300
    )

    plt.close()


def save_range_time_plot(range_profile):

    plt.figure(figsize=(10, 6))

    plt.imshow(
        range_profile.T,
        aspect="auto",
        origin="lower"
    )

    plt.xlabel("Frame")
    plt.ylabel("Range Bin")
    plt.title("Range-Time Intensity")

    plt.colorbar()

    plt.tight_layout()

    plt.savefig(
        "images/range_time.png",
        dpi=300
    )

    plt.close()


def save_rd_map(frame, index):

    rd = range_doppler(frame)

    plt.figure(figsize=(8, 6))

    plt.imshow(
        rd,
        aspect="auto",
        origin="lower"
    )

    plt.xlabel("Range Bin")
    plt.ylabel("Doppler Bin")
    plt.title(
        f"Range-Doppler Map {index}"
    )

    plt.colorbar()

    plt.tight_layout()

    plt.savefig(
        f"images/rd_map_{index}.png",
        dpi=300
    )

    plt.close()


def save_spectrogram(signal):

    f, t, Sxx = spectrogram(
        np.real(signal),
        fs=100,
        nperseg=128,
        noverlap=64
    )

    plt.figure(figsize=(10, 6))

    plt.pcolormesh(
        t,
        f,
        10*np.log10(Sxx + 1e-12),
        shading="gouraud"
    )

    plt.ylabel("Frequency")
    plt.xlabel("Time")

    plt.title(
        "Micro-Doppler Spectrogram"
    )

    plt.colorbar()

    plt.tight_layout()

    plt.savefig(
        "images/micro_doppler.png",
        dpi=300
    )

    plt.close()


##############################################################################
# RANGE DOPPLER DATASET
##############################################################################

def build_rd_dataset(iq):

    rd_maps = []

    for frame in iq:

        rd = range_doppler(frame)

        rd_maps.append(rd)

    return np.array(rd_maps)


##############################################################################
# FEATURE DATASET
##############################################################################

def build_feature_dataset(iq):

    feature_rows = []

    for frame in iq:

        doppler_feats = doppler_features(frame)

        strongest_bin = np.argmax(
            np.mean(
                np.abs(frame),
                axis=0
            )
        )

        signal = frame[:, strongest_bin]

        spectral_feats = spectral_features(
            signal
        )

        feature_rows.append(
            doppler_feats +
            spectral_feats
        )

    columns = [

        "mean_power",
        "std_power",
        "max_power",

        "skewness",
        "kurtosis",

        "spectral_centroid",
        "bandwidth",
        "entropy"

    ]

    return pd.DataFrame(
        feature_rows,
        columns=columns
    )


##############################################################################
# MAIN
##############################################################################

def main():

    print("Loading data...")

    iq = load_a121_h5(H5_FILE)

    print("Shape:", iq.shape)

    print("Removing clutter...")

    iq = clutter_removal(iq)

    ##########################################################################
    # RANGE PROFILE
    ##########################################################################

    range_profile = compute_range_profile(
        iq
    )

    if SAVE_RANGE_TIME:

        print(
            "Saving range-time plot..."
        )

        save_range_time_plot(
            range_profile
        )

    ##########################################################################
    # RANGE-DOPPLER MAPS
    ##########################################################################

    print(
        "Generating range-doppler maps..."
    )

    rd_maps = build_rd_dataset(iq)

    print(
        "RD dataset shape:",
        rd_maps.shape
    )

    np.save(
        "parsed/rd_maps.npy",
        rd_maps
    )

    if SAVE_RD_MAPS:

        for i in range(
            min(10, len(iq))
        ):

            save_rd_map(
                iq[i],
                i
            )

    ##########################################################################
    # MICRO-DOPPLER
    ##########################################################################

    print(
        "Generating micro-doppler..."
    )

    micro_signal = (
        build_micro_doppler_signal(
            iq
        )
    )

    if SAVE_SPECTROGRAMS:

        save_spectrogram(
            micro_signal
        )

        ##########################################################################
    # TRUE MICRO-DOPPLER
    ##########################################################################

    if SAVE_TRUE_MICRO_DOPPLER:

        print("Saving TRUE micro-doppler spectrogram...")

        save_true_micro_doppler(iq)

    ##########################################################################
    # FEATURES
    ##########################################################################

    print(
        "Extracting ML features..."
    )

    features = (
        build_feature_dataset(
            iq
        )
    )

    features.to_csv(
        OUTPUT_FEATURES,
        index=False
    )

    print(
        "Feature shape:",
        features.shape
    )

    print(
        "Saved:",
        OUTPUT_FEATURES
    )

    print("Done")


if __name__ == "__main__":

    main()
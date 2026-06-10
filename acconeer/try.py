import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from modules.radar import A121Radar

##############################################################################
# CONFIG
##############################################################################

NUM_POINTS = 40
SWEEPS_PER_FRAME = 32

# Number of history columns to display on screen (Time axis)
HISTORY_LENGTH = 200

# Doppler resolution (Length of the sliding window FFT)
# 64 or 128 gives much sharper velocity tracks than 32
N_FFT = 64  

##############################################################################
# RADAR
##############################################################################

radar = A121Radar(
    serial_port="COM5",
    num_points=NUM_POINTS,
    sweeps_per_frame=SWEEPS_PER_FRAME,
    start_point=10,         # Starts at 2.5 cm
    step_length=6,          # Divisor of 24 (1.5 cm steps -> ~62.5 cm max range)
    profile=4,              # Stronger pulse energy
    hwaas=32                # Hardware averaging to clean up background noise
)

radar.start()
print("Radar Session Started Successfully")

##############################################################################
# CONTINUOUS RAW HISTORY BUFFER & DISPLAY MATRIX
##############################################################################

# Allocate a 1D continuous buffer for raw complex IQ signals over time
IQ_BUFFER_SIZE = HISTORY_LENGTH * SWEEPS_PER_FRAME
iq_history = np.zeros((IQ_BUFFER_SIZE,), dtype=complex)

# Create the 2D display matrix (Rows = Doppler bins, Columns = Time history)
doppler_plot_data = np.zeros((N_FFT, HISTORY_LENGTH))

##############################################################################
# PLOT SETUP
##############################################################################

fig, ax = plt.subplots(figsize=(12, 6))

# We use a Decibel (dB) scale. vmin/vmax represent dB values above floor
img = ax.imshow(
    doppler_plot_data,
    aspect="auto",
    origin="lower",
    vmin=10,
    vmax=50,
    cmap="viridis"
)

ax.set_title("Live Optimized Micro-Doppler Spectrogram")
ax.set_xlabel("Time (History)")
ax.set_ylabel("Velocity / Doppler Bin (Centered at 0)")

cbar = plt.colorbar(img, ax=ax)
cbar.set_label("Relative Intensity (dB)")

# Apply a Hanning window to prevent spectral leakage blurring the graph
window = np.hanning(N_FFT)

##############################################################################
# UPDATE PROCESSOR
##############################################################################

def update(_):
    global iq_history, doppler_plot_data

    frame = radar.get_frame()
    if frame is None:
        return [img]

    iq = frame["iq"]         # Shape: (SWEEPS_PER_FRAME, NUM_POINTS)
    mag = frame["magnitude"]

    # 1. Isolate the range bin containing the strongest reflection (the target)
    strongest_bin = np.argmax(np.mean(mag, axis=0))
    signal_segment = iq[:, strongest_bin] 

    # 2. Append raw complex sweeps into the continuous time-series buffer
    iq_history = np.roll(iq_history, -SWEEPS_PER_FRAME)
    iq_history[-SWEEPS_PER_FRAME:] = signal_segment

    # 3. Shift the visual columns on the display matrix to the left
    doppler_plot_data[:, :-1] = doppler_plot_data[:, 1:]

    # 4. Extract the most recent chunk of time data
    latest_iq_window = iq_history[-N_FFT:].copy()

    # --- CLUTTER FILTER (Crucial for Micro-Doppler) ---
    # Subtract the mean of the signal window. This removes the "Zero-Doppler" 
    # blinding line caused by non-moving physical objects (walls, tables, floors)
    latest_iq_window -= np.mean(latest_iq_window)

    # 5. Apply the smoothing window and compute the continuous FFT
    fft_res = np.fft.fftshift(
        np.fft.fft(latest_iq_window * window)
    )

    # 6. Convert to Decibels (dB) log scale so light movements stand out clearly
    doppler_db = 20 * np.log10(np.abs(fft_res) + 1e-5)

    # 7. Update the newest column in the visual matrix
    doppler_plot_data[:, -1] = doppler_db

    # 8. Push data to plot image
    img.set_data(doppler_plot_data)

    # OPTIONAL: Uncomment the line below if you want the colors to auto-scale automatically
    # img.set_clim(vmin=np.min(doppler_plot_data), vmax=np.max(doppler_plot_data))

    return [img]

##############################################################################
# RUN
##############################################################################

try:
    plt.show()
finally:
    radar.stop()
    print("Radar Session Terminated Safely")
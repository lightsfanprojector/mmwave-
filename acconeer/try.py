import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from modules.radar import A121Radar

##############################################################################
# CONFIG
##############################################################################

NUM_POINTS = 40
SWEEPS_PER_FRAME = 32
HISTORY_LENGTH = 200

C = 3e8
FC = 60e9
LAMBDA = C / FC

##############################################################################
# RADAR
##############################################################################

radar = A121Radar(
    serial_port="COM5",
    num_points=NUM_POINTS,
    sweeps_per_frame=SWEEPS_PER_FRAME,
)

radar.start()

##############################################################################
# CORRECT TIME BASE
##############################################################################

FRAME_RATE = radar.sensor_config.frame_rate or 10.0
SWEEP_RATE = FRAME_RATE * SWEEPS_PER_FRAME

##############################################################################
# DOPPLER AXIS (VELOCITY)
##############################################################################

fd = np.fft.fftshift(
    np.fft.fftfreq(SWEEPS_PER_FRAME, d=1 / SWEEP_RATE)
)

velocity_axis = fd * LAMBDA / 2

##############################################################################
# HISTORY BUFFER
##############################################################################

doppler_history = np.zeros((HISTORY_LENGTH, SWEEPS_PER_FRAME))

##############################################################################
# PLOT
##############################################################################

fig, ax = plt.subplots(figsize=(12, 6))

img = ax.imshow(
    doppler_history.T,
    aspect="auto",
    origin="lower",
    extent=[
        0,
        HISTORY_LENGTH,
        velocity_axis[0],
        velocity_axis[-1]
    ]
)

ax.set_title("FFT Doppler Velocity–Time Spectrogram")
ax.set_xlabel("Time")
ax.set_ylabel("Velocity (m/s)")

cbar = plt.colorbar(img)
cbar.set_label("Magnitude")

##############################################################################
# UPDATE
##############################################################################

def update(_):

    global doppler_history

    frame = radar.get_frame()
    if frame is None:
        return [img]

    iq = frame["iq"]  # shape: (range, sweeps)

    # ------------------------------------------------------------
    # 1. Pick strongest range bin (target isolation)
    # ------------------------------------------------------------
    energy = np.mean(np.abs(iq), axis=1)
    target_bin = np.argmax(energy)

    signal = iq[target_bin, :]  # (sweeps,)

    # ------------------------------------------------------------
    # 2. Remove DC clutter
    # ------------------------------------------------------------
    signal = signal - np.mean(signal)

    # optional windowing (improves FFT quality)
    window = np.hanning(len(signal))
    signal = signal * window

    # ------------------------------------------------------------
    # 3. Doppler FFT
    # ------------------------------------------------------------
    doppler = np.abs(
        np.fft.fftshift(
            np.fft.fft(signal)
        )
    )

    # ------------------------------------------------------------
    # 4. Update history
    # ------------------------------------------------------------
    doppler_history = np.roll(doppler_history, -1, axis=0)
    doppler_history[-1] = doppler

    img.set_data(doppler_history.T)

    img.set_clim(
        vmin=np.min(doppler_history),
        vmax=np.max(doppler_history) + 1e-6
    )

    return [img]

##############################################################################
# RUN
##############################################################################

ani = animation.FuncAnimation(
    fig,
    update,
    interval=100,
    blit=False,
    cache_frame_data=False
)

try:
    plt.show()
finally:
    radar.stop()
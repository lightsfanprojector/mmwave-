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

##############################################################################
# RADAR
##############################################################################

radar = A121Radar(
    serial_port="COM5",
    num_points=NUM_POINTS,
    sweeps_per_frame=SWEEPS_PER_FRAME,
)

radar.start()
print("HERE")
print(radar.sensor_config)

##############################################################################
# HISTORY BUFFER
##############################################################################

doppler_history = np.zeros(
    (
        HISTORY_LENGTH,
        SWEEPS_PER_FRAME
    )
)

##############################################################################
# PLOT
##############################################################################

fig, ax = plt.subplots(
    figsize=(12, 6)
)

img = ax.imshow(
    doppler_history.T,
    aspect="auto",
    origin="lower"
)

ax.set_title(
    "Live Micro-Doppler Spectrogram"
)

ax.set_xlabel(
    "Time"
)

ax.set_ylabel(
    "Doppler Bin"
)

cbar = plt.colorbar(
    img,
    ax=ax
)

cbar.set_label(
    "Magnitude"
)

##############################################################################
# UPDATE
##############################################################################

def update(_):

    global doppler_history

    frame = radar.get_frame()

    if frame is None:
        return [img]

    iq = frame["iq"]

    mag = frame["magnitude"]

    strongest_bin = np.argmax(
        np.mean(
            mag,
            axis=0
        )
    )

    signal = iq[:, strongest_bin]

    doppler = np.abs(
        np.fft.fftshift(
            np.fft.fft(signal)
        )
    )

    doppler_history = np.roll(
        doppler_history,
        -1,
        axis=0
    )

    doppler_history[-1] = doppler

    img.set_data(
        doppler_history.T
    )

    img.set_clim(
        vmin=np.min(doppler_history),
        vmax=np.max(doppler_history) + 1e-6
    )

    return [img]

##############################################################################
# ANIMATION
##############################################################################

ani = animation.FuncAnimation(
    fig,
    update,
    interval=100,
    blit=False,
    cache_frame_data=False
)

##############################################################################
# RUN
##############################################################################
try:

    plt.show()

finally:

    radar.stop()
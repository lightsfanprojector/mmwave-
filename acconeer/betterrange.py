import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from modules.radar import A121Radar

##############################################################################
# CONFIG (Matched to the optimized low-noise Profile 4 settings)
##############################################################################

# Sweeps per frame increased to 64 to match the optimized noise-filtering setup
SWEEPS_PER_FRAME = 64
HISTORY_LENGTH = 200

# Range settings mapping directly to what we configured in your class
START_M = 0.4
END_M = 0.7
STEP_LENGTH = 2
HWAAS = 64

##############################################################################
# RADAR
##############################################################################

radar = A121Radar(
    serial_port="COM8",      # Kept your active port
    start_m=START_M,
    end_m=END_M,
    step_length=STEP_LENGTH,
    sweeps_per_frame=SWEEPS_PER_FRAME,
    hwaas=HWAAS,
)

radar.start()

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
    origin="lower",
    vmin=0,
    vmax=5000  # Note: With HWAAS=64 and Profile 4, you might need to adjust 
               # this vmax up or down depending on your target's signal strength!
)

ax.set_title(
    "Live Micro-Doppler Spectrogram (Profile 4 - Low Noise)"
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

    # This dynamically finds the strongest reflection point across your new 0.4m - 4.0m range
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
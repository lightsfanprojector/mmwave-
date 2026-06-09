import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np

from modules.radar import A121Radar

##############################################################################
# Radar
##############################################################################

radar = A121Radar(
    serial_port="COM4",
    num_points=40,
    sweeps_per_frame=32,
)

radar.start()

##############################################################################
# Initial Image
##############################################################################

initial = np.zeros(
    (
        32,
        40
    )
)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

img = ax.imshow(
    initial,
    aspect="auto",
    origin="lower"
)

ax.set_title(
    "Live Range-Doppler Map"
)

ax.set_xlabel(
    "Range Bin"
)

ax.set_ylabel(
    "Doppler Bin"
)

plt.colorbar(
    img,
    ax=ax
)

##############################################################################
# Update
##############################################################################

def update(_):

    rd = radar.get_rd_map()

    if rd is None:

        return [img]

    img.set_data(rd)

    img.set_clim(
        vmin=rd.min(),
        vmax=rd.max()
    )

    return [img]

##############################################################################
# Animation
##############################################################################

ani = animation.FuncAnimation(
    fig,
    update,
    interval=100,
    blit=False,
    cache_frame_data=False
)

##############################################################################
# Run
##############################################################################

try:

    plt.show()

except KeyboardInterrupt:

    pass

finally:

    radar.stop()
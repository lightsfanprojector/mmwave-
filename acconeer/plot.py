import matplotlib.pyplot as plt
import matplotlib.animation as animation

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
# Plot
##############################################################################

fig, ax = plt.subplots(
    figsize=(10, 5)
)

line, = ax.plot(
    [],
    [],
    lw=2
)

ax.set_title(
    "A121 Live Range Profile"
)

ax.set_xlabel(
    "Range Bin"
)

ax.set_ylabel(
    "Amplitude"
)

ax.set_xlim(
    0,
    40
)

ax.set_ylim(
    0,
    5000
)

##############################################################################
# Update
##############################################################################

def update(_):

    profile = radar.get_range_profile()

    if profile is None:

        return [line]

    x = list(
        range(
            len(profile)
        )
    )

    line.set_data(
        x,
        profile
    )

    max_val = profile.max()

    if max_val > 0:

        ax.set_ylim(
            0,
            max_val * 1.2
        )

    return [line]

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
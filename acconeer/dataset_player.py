import os
import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

##############################################################################
# CONFIG
##############################################################################

DATASET_DIR = "dataset"

CLASSES = [
    "drone",
    "noise",
    "human"
]

FPS = 10

##############################################################################
# LOAD DATASET
##############################################################################

samples = []

for label in CLASSES:

    folder = os.path.join(
        DATASET_DIR,
        label
    )

    if not os.path.exists(folder):
        continue

    for file in os.listdir(folder):

        if file.endswith(".npy"):

            samples.append(
                (
                    label,
                    os.path.join(folder, file)
                )
            )

if len(samples) == 0:

    raise RuntimeError(
        "No dataset samples found."
    )

random.shuffle(samples)

##############################################################################
# PLAYER STATE
##############################################################################

current_sample_idx = 0
current_frame_idx = 0

sample = None
label = None

##############################################################################
# FIGURE
##############################################################################

fig, ax = plt.subplots(
    figsize=(12, 6)
)

display_buffer = np.zeros(
    (
        64,
        64
    )
)

img = ax.imshow(
    display_buffer,
    aspect="auto",
    origin="lower"
)

cbar = plt.colorbar(
    img,
    ax=ax
)

cbar.set_label(
    "Magnitude"
)

##############################################################################
# LOAD SAMPLE
##############################################################################

def load_sample(index):

    global sample
    global label

    label, filepath = samples[index]

    sample = np.load(filepath)

    print(
        f"\nPlaying "
        f"{index+1}/{len(samples)} "
        f"| {label} "
        f"| {os.path.basename(filepath)}"
    )

    ax.set_title(
        f"{label.upper()} | "
        f"{os.path.basename(filepath)}"
    )

    return sample

load_sample(
    current_sample_idx
)

##############################################################################
# UPDATE
##############################################################################

def update(_):

    global current_frame_idx
    global current_sample_idx
    global display_buffer
    global sample

    if sample is None:
        return [img]

    column = sample[current_frame_idx]

    display_buffer = np.roll(
        display_buffer,
        -1,
        axis=1
    )

    display_buffer[:, -1] = column

    img.set_data(
        display_buffer
    )

    img.set_clim(
        vmin=np.min(sample),
        vmax=np.max(sample) + 1e-6
    )

    current_frame_idx += 1

    ##########################################################################
    # NEXT SAMPLE
    ##########################################################################

    if current_frame_idx >= sample.shape[0]:

        current_frame_idx = 0

        current_sample_idx += 1

        if current_sample_idx >= len(samples):

            current_sample_idx = 0

            random.shuffle(samples)

        load_sample(
            current_sample_idx
        )

        display_buffer[:] = 0

    return [img]

##############################################################################
# ANIMATION
##############################################################################

ani = animation.FuncAnimation(
    fig,
    update,
    interval=int(
        1000 / FPS
    ),
    blit=False,
    cache_frame_data=False
)

plt.show()
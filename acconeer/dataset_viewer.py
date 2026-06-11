import os
import random
import numpy as np
import matplotlib.pyplot as plt

##############################################################################
# CONFIG
##############################################################################

DATASET_DIR = "dataset"

CLASSES = [

    "human"
]

##############################################################################
# LOAD FILES
##############################################################################

samples = []

for label in CLASSES:

    folder = os.path.join(
        DATASET_DIR,
        label
    )

    if not os.path.exists(folder):

        print(f"Missing folder: {folder}")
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

    print("No dataset files found.")
    quit()

##############################################################################
# RANDOMIZE
##############################################################################

random.shuffle(samples)

##############################################################################
# VIEWER
##############################################################################

for index, (label, filepath) in enumerate(samples):

    sample = np.load(filepath)

    print("\n" + "=" * 60)
    print(f"Sample {index + 1}/{len(samples)}")
    print(f"Class      : {label}")
    print(f"File       : {os.path.basename(filepath)}")
    print(f"Shape      : {sample.shape}")
    print(f"Min Value  : {sample.min():.2f}")
    print(f"Max Value  : {sample.max():.2f}")
    print("=" * 60)

    plt.figure(figsize=(10, 6))

    plt.imshow(
        sample.T,
        aspect="auto",
        origin="lower"
    )

    plt.title(
        f"{label.upper()} | {os.path.basename(filepath)}"
    )

    plt.xlabel("Time Frame")

    plt.ylabel("Doppler Bin")

    cbar = plt.colorbar()

    cbar.set_label("Magnitude")

    plt.tight_layout()

    plt.show()

    choice = input(
        "\n[N] Next  |  [Q] Quit : "
    ).strip().lower()

    if choice == "q":

        break

print("\nViewer closed.")
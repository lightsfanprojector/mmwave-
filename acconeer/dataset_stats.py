import os

DATASET_DIR = "dataset"

for cls in os.listdir(DATASET_DIR):

    folder = os.path.join(
        DATASET_DIR,
        cls
    )

    if not os.path.isdir(folder):
        continue

    count = len([
        f for f in os.listdir(folder)
        if f.endswith(".npy")
    ])

    print(
        f"{cls:10s}: {count}"
    )
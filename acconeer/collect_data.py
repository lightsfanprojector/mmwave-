import os
import time
import numpy as np

from modules.radar import A121Radar

##############################################################################
# DATASET CONFIG
##############################################################################

LABEL = "noise"

SAVE_DIR = os.path.join(
    "dataset",
    LABEL
)

os.makedirs(
    SAVE_DIR,
    exist_ok=True
)

##############################################################################
# RADAR CONFIG
##############################################################################

START_M = 0.4
END_M = 0.7
STEP_LENGTH = 2

SWEEPS_PER_FRAME = 64
HWAAS = 64

WINDOW_SIZE = 64

##############################################################################
# RADAR
##############################################################################

radar = A121Radar(
    serial_port="COM8",
    start_m=START_M,
    end_m=END_M,
    step_length=STEP_LENGTH,
    sweeps_per_frame=SWEEPS_PER_FRAME,
    hwaas=HWAAS,
)

radar.start()

print("\nCollecting samples")
print(f"Class: {LABEL}")
print(f"Saving to: {SAVE_DIR}")
print("Press CTRL+C to stop\n")

##############################################################################
# BUFFER
##############################################################################

history = []

sample_count = 0

##############################################################################
# LOOP
##############################################################################

try:

    while True:

        frame = radar.get_frame()

        if frame is None:
            continue

        iq = frame["iq"]
        mag = frame["magnitude"]

        ######################################################################
        # SAME TARGET SELECTION AS BETTERRANGE.PY
        ######################################################################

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

        ######################################################################
        # BUILD SPECTROGRAM WINDOW
        ######################################################################

        history.append(
            doppler.astype(np.float32)
        )

        if len(history) > WINDOW_SIZE:
            history.pop(0)

        ######################################################################
        # SAVE SAMPLE
        ######################################################################

        if len(history) == WINDOW_SIZE:

            sample = np.array(
                history,
                dtype=np.float32
            )

            filename = os.path.join(
                SAVE_DIR,
                f"{LABEL}_{int(time.time()*1000)}.npy"
            )

            np.save(
                filename,
                sample
            )

            sample_count += 1

            print(
                f"Saved sample "
                f"{sample_count:05d} | "
                f"Bin {strongest_bin}"
            )

            ##################################################################
            # OVERLAPPING WINDOWS
            ##################################################################

            history = history[16:]

except KeyboardInterrupt:

    print(
        f"\nStopped. "
        f"Collected {sample_count} samples."
    )

finally:

    radar.stop()
import numpy as np
import torch
import torch.nn as nn

from modules.radar import A121Radar

##############################################################################
# CONFIG
##############################################################################

CLASSES = [
    "human",
    "noise"
]

WINDOW_SIZE = 64

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

##############################################################################
# MODEL
##############################################################################

class DroneCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(
                1,
                32,
                3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(
                32,
                64,
                3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(
                64,
                128,
                3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                128 * 8 * 8,
                256
            ),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(
                256,
                len(CLASSES)
            )
        )

    def forward(
        self,
        x
    ):

        x = self.features(x)

        return self.classifier(x)

##############################################################################

model = DroneCNN().to(
    DEVICE
)

model.load_state_dict(
    torch.load(
        "models/drone_classifier.pth",
        map_location=DEVICE
    )
)

model.eval()

##############################################################################
# RADAR
##############################################################################

radar = A121Radar(
    serial_port="COM8",
    start_m=0.4,
    end_m=0.7,
    step_length=2,
    sweeps_per_frame=64,
    hwaas=64
)

radar.start()

history = []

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

        history.append(
            doppler
        )

        if len(history) > WINDOW_SIZE:
            history.pop(0)

        if len(history) < WINDOW_SIZE:
            continue

        sample = np.array(
            history,
            dtype=np.float32
        )

        sample /= (
            np.max(sample) + 1e-6
        )

        sample = torch.tensor(
            sample
        ).unsqueeze(0).unsqueeze(0)

        sample = sample.to(
            DEVICE
        )

        with torch.no_grad():

            output = model(
                sample
            )

            probs = torch.softmax(
                output,
                dim=1
            )[0]

            confidence = (
                probs.max().item()
            )

            pred_idx = (
                probs.argmax().item()
            )

        label = (
            CLASSES[pred_idx]
            if confidence > 0.70
            else "unknown"
        )

        print(
            f"\rPrediction: "
            f"{label:10s} "
            f"| Confidence: "
            f"{confidence*100:6.2f}% ",
            end=""
        )

except KeyboardInterrupt:

    pass

finally:

    radar.stop()
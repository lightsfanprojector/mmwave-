from acconeer.exptool import a121
from acconeer.exptool._core.communication.message_stream import MessageStreamError

import numpy as np
import threading
import time

class A121Radar:

    def __init__(
        self,
        serial_port="COM6",
        num_points=40,
        sweeps_per_frame=32,
        hwaas=32,
        frame_rate=10,
        start_point=10,    
        step_length=6,     
        profile=4,         
    ):

        self.client = a121.Client.open(
            serial_port=serial_port
        )

        self.sensor_config = a121.SensorConfig()

        # Global frame configurations
        self.sensor_config.sweeps_per_frame = sweeps_per_frame
        self.sensor_config.frame_rate = frame_rate
        
        # In the A121 API, range parameters belong to the subsweep
        self.sensor_config.subsweep.num_points = num_points
        self.sensor_config.subsweep.start_point = start_point
        self.sensor_config.subsweep.step_length = step_length
        self.sensor_config.subsweep.hwaas = hwaas
        
        # Set profile on the subsweep
        if profile == 3:
            self.sensor_config.subsweep.profile = a121.Profile.PROFILE_3
        elif profile == 4:
            self.sensor_config.subsweep.profile = a121.Profile.PROFILE_4

        self.client.setup_session(
            self.sensor_config
        )

        self.latest_frame = None
        self.running = False
        self.thread = None


    ##########################################################################
    # Acquisition Thread
    ##########################################################################

    def acquisition_loop(self):

        print("Acquisition thread started")

        while self.running:

            try:

                result = self.client.get_next()

                iq = result.frame

                self.latest_frame = {
                    "iq": iq,
                    "magnitude": np.abs(iq),
                    "phase": np.angle(iq),
                    "timestamp": time.time(),
                }

            except MessageStreamError:
                continue

            except Exception as e:
                print("Acquisition Error:", e)

        print("Acquisition thread stopped")

    ##########################################################################
    # Start
    ##########################################################################

    def start(self):

        self.client.start_session()

        self.running = True

        self.thread = threading.Thread(
            target=self.acquisition_loop,
            daemon=True
        )

        self.thread.start()

    ##########################################################################
    # Stop
    ##########################################################################

    def stop(self):

        self.running = False

        if self.thread is not None:

            self.thread.join(timeout=2)

        try:
            self.client.stop_session()
        except Exception:
            pass

        try:
            self.client.close()
        except Exception:
            pass

    ##########################################################################
    # Latest Frame
    ##########################################################################

    def get_frame(self):

        return self.latest_frame

    ##########################################################################
    # Range Profile
    ##########################################################################

    def get_range_profile(self):

        if self.latest_frame is None:
            return None

        return np.mean(
            self.latest_frame["magnitude"],
            axis=0
        )

    ##########################################################################
    # Range Doppler Map
    ##########################################################################

    def get_rd_map(self):

        if self.latest_frame is None:
            return None

        iq = self.latest_frame["iq"]

        rd = np.abs(
            np.fft.fftshift(
                np.fft.fft(
                    iq,
                    axis=0
                ),
                axes=0
            )
        )

        return rd

    ##########################################################################
    # Strongest Bin
    ##########################################################################

    def get_strongest_bin(self):

        if self.latest_frame is None:
            return None

        mag = self.latest_frame["magnitude"]

        return np.argmax(
            np.mean(
                mag,
                axis=0
            )
        )

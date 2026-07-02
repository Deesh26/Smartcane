# import numpy as np

# from piper.voice import PiperVoice

# ###
# # Steps to get TTS working
# # 1) Follow this guide: https://noerguerra.com/how-to-read-text-aloud-with-piper-and-python/
# # NOTE: make a venv before doing piper install
# # 2) Download a voice (onxx and JSON)
# # 3) change the code to call the functions a little since the function names have been updated
# ###


# class TTS():
    
#     def __init__(self,model_path):
#         # We import sounddevice within TTS in the init, as otherwise it was failing with MultiProcessing
#         # See Github issue thread for ideas on resolving this: NOTE: https://github.com/spatialaudio/python-sounddevice/issues/147
#         import sounddevice as sd #
#         self.sd = sd
        
#         self.model = model_path
#         self.voice = PiperVoice.load(self.model)

#     def start_stream(self):
#         self.stream = self.sd.OutputStream(samplerate=self.voice.config.sample_rate, channels=1, dtype='int16')
#         self.stream.start()
        
#     def stop_stream(self):
#         self.stream.stop()
#         self.stream.close()
        
#     def process_text(self,text):
#         for audio_chunk in self.voice.synthesize(text):
#             audio_bytes = audio_chunk.audio_int16_bytes
#             int_data = np.frombuffer(audio_bytes, dtype=np.int16)
#             self.stream.write(int_data)

# def testing_TTS():
    
#     tts_obj = TTS("/home/smartcane/Documents/tts_trials/voices/en_US-ryan-medium.onnx")
#     tts_obj.start_stream()
#     tts_obj.process_text("Its pronounced ooph")
#     tts_obj.stop_stream()

# if __name__ == "__main__":
#     testing_TTS()




import subprocess
import shutil


class TTS:
    def __init__(
        self,
        model_path=None,
        voice="en-us",
        speed=135,
        pitch=45,
        amplitude=120
    ):
        """
        espeak-ng based TTS class.

        This replaces the old Piper-based TTS class while keeping the same
        function names used by your main smart cane pipeline:

            start_stream()
            process_text(text)
            stop_stream()

        model_path is kept only for compatibility because your main code still
        calls:

            TTS(json_data['tts_model_path'])

        espeak-ng does not need a model path.
        """

        self.voice = voice
        self.speed = speed
        self.pitch = pitch
        self.amplitude = amplitude

        self.espeak_path = shutil.which("espeak-ng")

        if self.espeak_path is None:
            raise RuntimeError(
                "espeak-ng is not installed.\n"
                "Install it using:\n"
                "sudo apt update && sudo apt install -y espeak-ng"
            )

    def start_stream(self):
        """
        Kept so the main pipeline does not need to change.
        Piper needed a stream, but espeak-ng does not.
        """
        pass

    def process_text(self, text):
        """
        Speak text using espeak-ng.

        This function is blocking until the sentence finishes speaking.
        Since your TTS already runs in a separate process, your object detection
        process can continue running separately.
        """

        if text is None:
            return

        text = str(text).strip()

        if text == "":
            return

        try:
            subprocess.run(
                [
                    self.espeak_path,
                    "-v", self.voice,
                    "-s", str(self.speed),
                    "-p", str(self.pitch),
                    "-a", str(self.amplitude),
                    text
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False
            )

        except Exception as e:
            print(f"TTS error: {e}", flush=True)

    def stop_stream(self):
        """
        Kept so the main pipeline does not need to change.
        """
        pass
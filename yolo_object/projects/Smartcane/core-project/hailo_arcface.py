import numpy as np
import cv2

from hailo_platform import (
    HEF,
    VDevice,
    ConfigureParams,
    HailoStreamInterface,
    InferVStreams,
    InputVStreamParams,
    OutputVStreamParams,
    FormatType,
)


class HailoArcFace:
    def __init__(self, hef_path):
        self.hef_path = hef_path
        self.hef = HEF(hef_path)

        self.input_info = self.hef.get_input_vstream_infos()[0]
        self.output_info = self.hef.get_output_vstream_infos()[0]

        print("[ArcFace] Input:", self.input_info.name, self.input_info.shape)
        print("[ArcFace] Output:", self.output_info.name, self.output_info.shape)

        self.vdevice = VDevice()

        configure_params = ConfigureParams.create_from_hef(
            self.hef,
            interface=HailoStreamInterface.PCIe
        )

        self.network_group = self.vdevice.configure(self.hef, configure_params)[0]
        self.network_group_params = self.network_group.create_params()

        self.input_vstreams_params = InputVStreamParams.make_from_network_group(
            self.network_group,
            quantized=True,
            format_type=FormatType.UINT8
        )

        # Ask HailoRT to return dequantized float output if supported.
        # This is better for cosine similarity than raw uint8.
        self.output_vstreams_params = OutputVStreamParams.make_from_network_group(
            self.network_group,
            quantized=False,
            format_type=FormatType.FLOAT32
        )

        self.infer_pipeline = InferVStreams(
            self.network_group,
            self.input_vstreams_params,
            self.output_vstreams_params
        )

        self.infer_pipeline.__enter__()
        self.activation = self.network_group.activate(self.network_group_params)
        self.activation.__enter__()

    def preprocess(self, face_bgr):
        face = cv2.resize(face_bgr, (112, 112))
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = face.astype(np.uint8)
        face = np.expand_dims(face, axis=0)
        return face

    def get_embedding(self, face_bgr):
        input_tensor = self.preprocess(face_bgr)

        input_data = {
            self.input_info.name: input_tensor
        }

        output_data = self.infer_pipeline.infer(input_data)

        embedding = output_data[self.output_info.name][0]
        embedding = embedding.astype(np.float32).flatten()

        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        return embedding

    def close(self):
        self.activation.__exit__(None, None, None)
        self.infer_pipeline.__exit__(None, None, None)
        self.vdevice.release()
import cv2
import numpy as np
import ArducamDepthCamera as ac
# MAX_DISTANCE value modifiable  is 2000 or 4000
MAX_DISTANCE=4000

def getPreviewRGB(preview: np.ndarray, confidence: np.ndarray) -> np.ndarray:
    preview = np.nan_to_num(preview)
    preview[confidence < confidence_value] = (0, 0, 0)
    return preview

class DepthCameraSystem:

    def __init__(self,cfg_path=None):
        print("Arducam Depth Camera Instantiation")
        print("  SDK version:", ac.__version__)

        self.cam = ac.ArducamCamera()
        self.cfg_path = None
        # cfg_path = "file.cfg"

        black_color = (0, 0, 0)
        white_color = (255, 255, 255)

        ret = 0
        if self.cfg_path is not None:
            ret = self.cam.openWithFile(cfg_path, 8)
        else:
            ret = self.cam.open(ac.Connection.CSI, 8)
        if ret != 0:
            print("Failed to open camera. Error code:", ret)
            return

        ret = self.cam.start(ac.FrameType.DEPTH)
        if ret != 0:
            print("Failed to start camera. Error code:", ret)
            self.cam.close()
            return

        self.cam.setControl(ac.Control.RANGE, MAX_DISTANCE)

        self.r = self.cam.getControl(ac.Control.RANGE) #Set range parameter

        info = self.cam.getCameraInfo()
        print(f"Camera resolution: {info.width}x{info.height}")

        #cv2.namedWindow("Depth Camera View", cv2.WINDOW_AUTOSIZE)
        #cv2.setMouseCallback("preview", on_mouse)

        #if info.device_type == ac.DeviceType.VGA:
            # Only VGA support confidence
        #    cv2.createTrackbar(
        #        "confidence", "preview", confidence_value, 255, on_confidence_changed
        #    )

    def capture_and_release_frame(self):

        frame = self.cam.requestFrame(2000)
        if frame is not None and isinstance(frame, ac.DepthData):
            depth_buf = frame.depth_data
            #confidence_buf = frame.confidence_data

            result_image = (depth_buf * (255.0 / self.r)).astype(np.uint8)
            result_image = cv2.applyColorMap(result_image, cv2.COLORMAP_RAINBOW)
            #result_image = getPreviewRGB(result_image, confidence_buf)

            #cv2.normalize(confidence_buf, confidence_buf, 1, 0, cv2.NORM_MINMAX)

            #cv2.imshow("preview_confidence", confidence_buf)

            #cv2.rectangle(result_image, followRect.rect, white_color, 1)
            #if not selectRect.empty:
            #    cv2.rectangle(result_image, selectRect.rect, black_color, 2)
            #    print("select Rect distance:", np.mean(depth_buf[selectRect.slice]))

            #cv2.imshow("preview", result_image)
            key = cv2.waitKey(1)
            self.cam.releaseFrame(frame)

            return depth_buf.copy()

    def stop_camera(self):
        self.cam.stop()
        self.cam.close()
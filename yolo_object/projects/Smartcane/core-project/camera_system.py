from picamera2 import MappedArray, Picamera2, Preview
from picamera2.devices import Hailo

from libcamera import controls

from picamera2.encoders import Encoder
from picamera2.encoders import H264Encoder, Quality

from datetime import datetime
import time

#VidGear for Video Stabilization
from vidgear.gears import PiGear
from vidgear.gears.stabilizer import Stabilizer
import cv2
import numpy as np

class CameraSystem:
    
    def __init__(self,
                 camera_name="camera_module_3_wide",
                 sensor_mode=0,
                 camera_config_purpose="video",
                 encoder="H264",
                 desired_objdet_framerate=30,
                 input_image_shape=(0,0),
                 buffer_count=12,
                 show_preview=True,
                 max_recordings=3,
                 max_recording_duration=5,
                 max_interval_between_recordings=5,
                 recording_dir="/home/smartcane/Documents/results/recordings/",
                 record_filename="out_",
                 record_framerate=30,
                 frame_stabilization=True):
        
        assert camera_config_purpose in ["video","still"]
        
        #0) Save all the camera system specified parameters
        self.camera_name=camera_name 
        self.sensor_mode=sensor_mode #0,1,2 for Camera Module 3 Wide; 0,1 for IMX500 (AI Camera).
        self.camera_config_purpose=camera_config_purpose
        self.encoder=encoder
        self.desired_objdet_framerate=desired_objdet_framerate
        self.input_image_shape=input_image_shape #(H,W) = (#rows,#columns); usually square for NN input shape per channel
        self.buffer_count=buffer_count
        self.show_preview=show_preview
        self.max_recordings=max_recordings
        self.max_recording_duration=max_recording_duration
        self.max_interval_between_recordings=max_interval_between_recordings
        self.recording_dir=recording_dir
        self.record_filename=record_filename
        self.record_framerate=record_framerate
        self.frame_stabilization=frame_stabilization
        
        #Some recording internal settings
        self.num_recordings = 0 #Number of recordings saved
        if self.max_recordings == 0:
            self.record = False
        else:
            self.record = True
        
        #1) Select Camera Module
        if camera_name=="camera_module_3_wide":
            self.camera_choice = 0
        elif camera_name=="imx500": #AI Camera
            raise NotImplementedError #Implement the AI Camera at a future date, if need be.
        else:
            raise NotImplementedError
        self.picam2 = Picamera2(self.camera_choice)

        ###Initialize a Vidgear Stabilizer
        self.stabilizer = Stabilizer(
            smoothing_radius=50,
            border_size=40,
            crop_n_zoom=True,
            border_type='black',
            logging=False
        )
        ###

        #2) Select Camera Mode
        sensor_sel = self._get_sensor()
        
        #3) Select encoder (for video recording) if recording is enabled
        if camera_config_purpose == "video":
        
            main = {'size': self.input_image_shape, 'format': 'XRGB8888'}
            lores = {'size': self.input_image_shape, 'format': 'XRGB8888'}
            
            self.config = self.picam2.create_video_configuration(main,lores=lores,controls={"FrameRate": desired_objdet_framerate}, buffer_count=buffer_count, sensor=sensor_sel,
                                                                 display='lores',encode='main') #Here we encode 'main' (no bounding box), but show 'lores' in Preview window.
            self.picam2.configure(self.config)
        
        elif camera_config_purpose == "still":
            main = {'size': sensor_sel['output_size']}
            print("main: ",main)
            self.config = self.picam2.create_still_configuration(main,sensor=sensor_sel)
            #self.picam2.configure(self.config)
    
    ### VIDEO CONFIGURATION FUNCTIONS ###
    def assign_pre_callback(self,callback_fn):
        '''
        Assigns a pre_callback function to the picam2 object (where the function is applied to every frame
        "where the processing happens before the images are supplied to applications, before they are
        passed to any video encoders, and before they are passed to any preview windows"
        '''
        self.pre_callback = callback_fn
        self.picam2.pre_callback = callback_fn
        
    #def capture_frame(self):
        #return self.picam2.capture_array('main')

    def capture_request(self):
        req = self.picam2.capture_request() #Return a request
        arr = req.make_array('main')
        arr = arr[..., :3] #Drop alpha channel
        arr = np.ascontiguousarray(arr)
        metadata = req.get_metadata()
        req.release()  #MUST RELEASE AFTER CAPTURE TO PREVENT RUNNING OUT OF FRAMES!
        
        #Stabilize Frame
        if self.frame_stabilization:
            #arr_bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            arr_bgr = arr
            stabilized_bgr = self.stabilizer.stabilize(arr_bgr) #Stabilize frame from camera
            if stabilized_bgr is None:
                print("OH THE STABILIZATION HAS AN ISSUE")
                arr_bgr = arr_bgr.astype(np.uint8)
                return arr,metadata,np.hstack([arr_bgr, arr_bgr])
            else:
                print("Type of Stabilized:",type(stabilized_bgr))
                #stabilized_rgb = cv2.cvtColor(stabilized_bgr, cv2.COLOR_BGR2RGB)
                stabilized_rgb = stabilized_bgr
                print("arr shape:",arr.shape)
                print("stabilized_rgb shape:",stabilized_rgb.shape)
                stabilized_bgr = stabilized_bgr.astype(np.uint8)
                comparison_bgr = np.hstack([stabilized_bgr, arr_bgr])
                return stabilized_rgb,metadata,comparison_bgr

        else:
            arr = arr.astype(np.uint8)
            return arr,metadata,np.hstack([arr, arr])

    def set_autofocus_cts(self):
        self.picam2.set_controls({"AfMode": controls.AfModeEnum.Continuous})

    def set_autofocus_manual(self,lens_pos):
        self.picam2.set_controls({"AfMode": controls.AfModeEnum.Manual, "LensPosition": lens_pos}) #Units are dioptres, ie. 1/(meters). 1 meter focal distance means 
                                                                                         #1/2->inf. will be acceptably sharp)
    
    def change_sensor_mode(self,new_mode):
        self.sensor_mode = new_mode
        sensor_sel = self._get_sensor()
        main = {'size': (640, 640), 'format': 'XRGB8888'} # 640,640 originally
        lores = {'size': (640, 640), 'format': 'XRGB8888'}# 640 and 640 originally
        
        self.config = self.picam2.create_video_configuration(main,lores=lores,controls={"FrameRate": self.desired_objdet_framerate}, buffer_count=self.buffer_count, sensor=sensor_sel,
                                                             display='lores',encode='main')
        self.picam2.configure(self.config)        
    
    def start_camera(self,cam_start_time):
        self.cam_start_time = cam_start_time #Used to baseline camera (not recording) start time
        self.time_since_toggle = cam_start_time #Start the toggle time for the first time (resets when starting/stopping recording)
        self._start_camera()
        
    def _start_camera(self):        
        if self.camera_config_purpose == "video":
            if self.record:
                if self.encoder == "H264":
                    self.encoder_obj = H264Encoder() #NULL: record frames directly without encoding/compression
                else:
                    raise NotImplementedError
                #Set the encoder frame rate (if record frame rate differs from camera frame rate)
                self.encoder_obj.frame_skip_count = max(int(self.desired_objdet_framerate/self.record_framerate),1)
                
                # Get the current local datetime object
                current_datetime = datetime.now()
                # Convert the datetime object to a timestamp (float representing seconds since epoch)
                unique_file_suffix = str(current_datetime.timestamp())
                self.outfile = self.recording_dir + self.record_filename + unique_file_suffix + "_" + str(self.num_recordings + 1) + ".h264"    
                self.picam2.start_encoder(self.encoder_obj,self.outfile,quality=Quality.HIGH) #Start the encoder
            
            #Start preview and camera
            self.picam2.start(self.config, show_preview=self.show_preview)
            
        elif self.camera_config_purpose == "still":
            #self.picam2.start_preview(Preview.QTGL)
            self.picam2.start(show_preview=self.show_preview)
        
    def get_program_duration(self,curr_time):
        return (curr_time-self.cam_start_time)
    
    def stop_camera(self):
        self._stop_camera()
    
    def _stop_camera(self):
        self.picam2.stop() #Stop Preview and Camera
        self.picam2.stop_preview()

        ###"Clean" state for stabilizer
        self.stabilizer.clean()
        ###

        #Stop recording if video-config was selected, and recording was enabled
        if self.camera_config_purpose == "video":
            if self.record:
                self.picam2.stop_encoder()
                
    def _toggle_recording(self,curr_time):
        self._stop_camera() #Stop the camera
        self.record = not self.record #Change the flag (record -> not record, not record -> record)
        self._start_camera() #Re-start the camera
        self.time_since_toggle = curr_time
    
    def _get_duration_since_toggle(self,curr_time):
        return (curr_time-self.time_since_toggle)
        
    def manage_recording(self,curr_time):
        #print("managing recording")
        #print("Elapsed Time since Toggle: ",self._get_duration_since_toggle(curr_time))
        if self.record:
            if self._get_duration_since_toggle(curr_time) > self.max_recording_duration:
                print("TOGGLING OFF RECORDING")
                self._toggle_recording(curr_time) #Turn OFF recording
                self.num_recordings += 1 #Only increment recordings once a recording is completed
            #else: recording needs to continue so do nothing
        else:
            if self._get_duration_since_toggle(curr_time) > self.max_interval_between_recordings:
                if self.num_recordings < self.max_recordings:
                    print("TOGGLING ON RECORDING")
                    self._toggle_recording(curr_time) #Turn ON recording
            
    ### STILL CAPTURE MODE FUNCTIONS ###
    def capture_still_image(self,savefile=None,user_control=False):
        time.sleep(1) #Some default time for camera to start up
        if user_control:
            inp = input("Hit any key and (Enter) to capture, once you are satisfied with the preview: ")
        if savefile == None:
            array = self.picam2.capture_array()
            return array
        else:
            self.picam2.switch_mode_and_capture_file(self.config,savefile)
            
    ### PRIVATE FUNCTIONS ###
    def _get_sensor(self):
        sensor_mode = self.picam2.sensor_modes[self.sensor_mode]
        sensor_sel = {'output_size':sensor_mode['size'], 'bit_depth':sensor_mode['bit_depth']}
        print("Selecting Sensor with Parameters: ",sensor_mode)
        return sensor_sel

# def test_basic_camera_system():
#     #cam = Camera_System(camera_choice="imx50")
#     cam = CameraSystem(camera_name="camera_module_3_wide",
#                      sensor_mode=0,
#                      encoder="H264",
#                      desired_objdet_framerate=30,
#                      buffer_count=30,
#                      show_preview=True,
#                      max_recordings=0,
#                      recording_dir="/home/smartcane/Documents/results/recordings/",
#                      record_filename="out_",
#                      record_framerate=30)

#     cam.start_camera(time.time())

#     # How threading works, given in an example: https://stackoverflow.com/questions/31768865/how-to-use-threading-to-get-user-input-realtime-while-main-still-running-in-pyth

#     while True:
#         if input() == "quit":
#             break
#         else:
#             print("type 'quit' to exit recording preview")
            
#     cam.stop_camera()
    
# if __name__ == "__main__":
#     test_basic_camera_system()


# Source: Picamera 2 datasheet: https://datasheets.raspberrypi.com/camera/picamera2-manual.pdf

# Section 2.3 Eg. Capture an image 2 seconds after preview
'''
from picamera2 import Picamera2, Preview
import time
picam2 = Picamera2()
camera_config = picam2.create_preview_configuration()
picam2.configure(camera_config)
picam2.start_preview(Preview.QTGL)
picam2.start()
time.sleep(2)
picam2.capture_file("test.jpg")
'''

# Section 2.4: High Level API for capturing images and videos
'''
from picamera2 import Picamera2
picam2 = Picamera2()
picam2.start_and_capture_file("test.jpg")

from picamera2 import Picamera2
picam2 = Picamera2()
picam2.start_and_record_video("test.mp4", duration=5)
'''

# Section 3.1: Preview windows
# NOTE: transforms, etc. here only affect images rendered as pictures
# on screen, not actual images received from the camera!
'''
from picamera2 import Picamera2, Preview
from libcamera import Transform
picam2 = Picamera2()
picam2.start_preview(Preview.QT, x=800, y=800, width=800, height=600,
transform=Transform(hflip=1)) #Call this before calling picam2.start()
picam2.start()
picam2.capture_file("test2.jpg")
'''

# Section 3.2 Preview Window Types
# QTGL: uses Qt GUI toolkit and GLES hardware acceleation (efficient)
# QT: software rendering as opposed to 3D hardware accleration and is
#  costly.
# NULL: default configuration. Rationale: NULL runs (and displays nothing)
# and actually just passes camera images to the application,
# and empty buffers back to libcamera once user no longer needs them.
# this is why camera preview windows must be specified before picam2.start()
# NOTE: if you stop a preview, please restart another to avoid stalling
# the libcamera module.
'''
from picamera2 import Picamera2, Preview
picam2 = Picamera2()
picam2.start_preview(Preview.NULL) 
picam2.start()
'''

# Section 3.5: Setting the preview title bar
# Can set metadata accompanying the image in the camera Title bar
'''
from picamera2 import Picamera2
picam2 = Picamera2()
picam2.start(show_preview=True)
picam2.title_fields = ["ExposureTime", "AnalogueGain"]
'''

# Section 4.1: Camera Configurations
# (1) preview_configuration: config suitable for displaying camera
# preview images/prior to capturing a still image.
# (2) still_configuration: config suitable for capturing high-res
# still image.
# (3) video_configuration: config suitable for recording video files.
# NOTE: these methods aren't largely different from each other, but
# just supply slightly different defaults
'''
from picamera2 import Picamera2
picam2 = Picamera2()
config = picam2.create_preview_configuration() #Configs are dictionaries! Easy to inspect!
picam2.configure(config)
picam2.start_preview()
picam2.start()
'''

# Section 4.2: has a nice diagram that shows how camera HW on the Pi works.
# Important config params:
# (1) transform: h/v flips
# (2) colour_space: colour space of output image. Main and lores
# streams must share these!
# (3) buffer_count: number of sets of buffers allocated for camera sys.
# there is one per stream that has been requested! Allocating more buffers
# means that camera runs more smoothly (fewer frames dropped) but
# can cost a lot of memory at higher resolutoins!
# (4) queue: whether sys. is allowed to queue up frame ready for capture request.
# By default: picam2 holds last frame received from camera, and when a capture
# request is made, this frame is returned to the user.
# The returned frame can come from a period of time (up to a "frame period")
# slightly before the capture request. If this behavior is not wanted,
# queue param should be set to False !
# (5) sensor: params allowing app to select mode of application for sensor
# (6) display: which (if any of streams) should be shown to preview window?
# Can display lower res images in display window.

'''
from picamera2 import Picamera2, Preview
picam2 = Picamera2()
config = picam2.create_still_configuration(lores={"size": (64, 64)}, display="lores")
picam2.configure(config)
picam2.start_preview(Preview.QTGL)
picam2.start()
'''

# (7) encode: which streams should be encoded if video recording starts?

# Section 4.2.2: Stream config params
# All 3 streams can be requested from config generating methods using 'main',
# 'lores' and 'raw' keyword parameters. NOTE: 'main' will always be defined.
# 'lores' isn't normally delivered to apps unless requested.
# to request a stream specify a dict with up to 2 keys: 'size' giving w/h of
# image and 'format' defining one of libcamera's allowable image formats.
'''
from picamera2 import Picamera2
picam2 = Picamera2()
config = picam2.create_preview_configuration(lores={})
'''
# OpenCV likes RGB888 (not BGR888, for BGR format).
# Note, you can operate camera sensors in different SENSOR MODES, which may allow
# for eg. lower res capture at a higher frame rate!
# Print out with picam2.sensor_modes !
# You can get the following params: bit_depth, crop_limits, exposure_limits,
# format, fps, size, unpacked.
# To specify a sensor mode, specify the 'size' and 'bit depth' of that sensor
# mode!
'''
mode = picam2.sensor_modes[0]
config = picam2.create_preview_configuration(sensor={'output_size': mode['size'], 'bit_depth':
mode['bit_depth']})
picam2.configure(config)
'''
# 4.2.3: Runtime Camera Controls
# Not really camera configs, but applied at runtime. Eg. Video recording.
'''
from picamera2 import Picamera2
picam2 = Picamera2()
config = picam2.create_video_configuration(controls={"FrameDurationLimits": (40000, 40000)})
# Above: creates video config at 25 FPS.
'''

# 4.3: Can create camera configs using OOP (by setting object member var values).

### Chapter 5: Camera Controls and Properties

# 5.1: Camera Controls
# These are parameters that camera exposes, which can be altered to change
# nature of images output. Example Controls:
# Exposure Time
# Gain
# White Balance
# Colour Saturation
# Sharpness
# See appendix for full list of controls! Some are READ-ONLY!
# Some controls like exposure_time (requested) may be associated with config
# (eg. camera frame rate).
'''
from picamera2 import Picamera2
picam2 = Picamera2()
picam2.camera_controls #How to access camera controls as a dicytionary
'''
# 3 times to set camera controls:
# (1) Into the camera config will be re-applied whenever config is requested)
# (2) After config but before camera start. Thus they will take into effect
# before camera starts, but not re-applied again automatically.
# (3) After camera starts: camera system will apply controls ASAP but there
# will be some delay (in terms of frames) for when it can be applied.

# 5.2: Autofocus Controls
# 3 modes for Autofocus that can be set:
# (1) Manual: "LensPosition" control can be used to move the lens "manually".
# Value can be monitored in Metadata and will indicate when lens has reached
# requested position.
# (2) Auto: "AfTrigger" control can be used to start Autofocus cycle. "AfState"
# metadata received with images can be inspected to see how the cycle is
# proceeding. Lens will never move spontaneously unless cycle is triggered by app.
# (3) Continuous: autofocus alg. runs continuously between modes as required.

# 5.3: Camera Properties
# These can never be changed by the application but may change based on other
# calibratable configs.
'''
from picamera2 import Picamera2
picam2 = Picamera2()
picam2.camera_properties #How to inspect!
'''

### Chapter 6: Capturing Images and Requests
# Once camera has been configured and started, Picamera2 automatically starts submitting
# requests to camera system. Each request is completed and returned to Picamera2 once
# camera sys fills image buffer for each configured stream. Transparent processes:
# Request submission/returns, sending images for display, forwarding them to video
# encoder, etc. User can ask Picamera2 to deliver: single image from stream, or entire
# request (all of the images and metadata).

# 6.1: Capturing images
# Camera images are represented as Numpy arrays (makes it easy for numpy, picam2 and
# opencv to work well tgt.
# Capture function nomenclature used by Picamera2 functions:
# 1) arrays: 2D arrays convenient for image manip (often 3-D arrays for colour)
# 2) images: Python Image library (PIL) images useful when other modules expect this format.
# 3) buffers: entire block of memory where image stored as 1-DIM numpy array.

# There are functions for: capturing an array, capturing PIL images, and
# capturing straight to files/file-like-obj.

# Also, Picam2 supports switching to high-res capture mode to capture best quality images
# before automaticallly switching to a mode with fast frame-rate to display in
# preview window!

# Pi 5 onwards supports Temporal Denoising.

# 6.2: Capturing metadata
# Every image output by camera sys comes with metadata (conditions of image capture), and
# and can easily be captured. Metadata is returned as a Python dict.

# NOTE: if you want to sync an application with actual camera frames, capture_metadata
# is a good way of doing this!
'''
from picamera2 import Picamera2
picam2 = Picamera2()
picam2.start()
for i in range(30):
  metadata = picam2.capture_metadata()
  print("Frame", i, "has arrived")
'''

# 6.3: Capturing Multiple images at once
# function analogs exist that allow capturing of images from multiple streams at once!

# 6.4: Capturing requests
# Capturing a request: include image from every configured stream and the metadata,
# so that they can be used tgt!

# NOTE: when images/arrays are captured, the data is copied over so the camera system
# can hold onto memory buffers it was using and carry on ...
# When we capture a REQUEST, it borrows the entire buffer. So we must "release" the
# requested buffer back to the camera system. Otherwise, camera system will run out
# of buffers and stall completely!

# Other things we can do:
# - we can capture an image after some event has occured.
# - it maybe beneficial to move processing out of camera thread to minimize frame dropping.
# - multiple cameras can be synchronized together to capture still images (using software).

# 6.5: Asynchronous Capture
# capture an image asynchronously (ie. not block your thread when it happens).

# 6.6: High-level Capture API
# exists if you don't want in-depth understanding of how picamera2 works.

### Chapter 7: Capturing Videos
# In Picamera2, process of capturing and encoding video is automatic.
# App only needs to define what encoder it wants to use to compress image data
# and how it wants to output compressed data stream.
# Transparency: mechanics related to taking camera imgaes that arrive, forwarding
# them to encder, sending results directly requested output.
# NOTE: encoding and output happens in separate thread from camera handling to min
# risk of frame drops.

# create_video_configuration sets a larger buffer_count to minimize risks of dropping
# frames.

# start_recording and stop_recording start and stop the encoder and camera together.
# this can be separated into camera.start_encoder and camera.start to allow camera
# to run for longer time than recording.

# 7.1 Encoders
# Video encoders can be constructed with params that determine output quality.
# Encoder by default runs at same fps as camera, but this can be reduced.
# Audio can be encoded and added to video recording.
# Encoders: H264, JPEG, MJPEG, NULL (no encoding).

# 7.2 Outputs
# Output objects receive encoded video frames from encoder and forward them to files/
# network sockets.

# 7.3 Capturing synchronized videos from multiple cameras
# Videos from diff cameras can be synced frame by frame.

# 7.4 High-level video recording API
# there exists high level API for those who don't want to deal with encoders and
# output objects, etc.

### Chapter 8: Advanced Topics

# 8.1 Display Overlays
# Preview windows support overlays: ie. bitmap with alpha channel can be super-imposed
# over live camera image.

# 8.2 The Event Loop
# Sometimes, it is useful to apply some camera processing within camera event loop
# that applies unconditionally to ALL camera frames! Eg. monitor metadata,
# annotate image data, etc. This can be done without writing explicit loop in application
# code.
# CONSTRAINT:
# - make sure processing code doesn't take too long to avoid frame dropping.
# - functions making asynchronous requests to picam2 must be avoided as they would
# likely lead to DEADLOCKS, eg. requesting images/metadata!

# 2 places where user processing may be inserted into event loop:
# - pre_callback: where processing happens before imgaes are supplied to apps,
#   before they are passed to video encoders, before they are passed to preview windows
# - post_callback: where processing happens before images passed to video encoder,
#   before they are passed to preview windows, but AFTER they have been supplied to apps
# NOTE: the exact same processing must be done to frames being recorded as those being
# displayed, as these processes occur in parallel! However, can get around this,
# by displaying "main stream" while encoding "lores stream" to simulate this.

'''
import cv2
from picamera2 import Picamera2, Preview
from picamera2 import MappedArray
import time

from libcamera import Transform
picam2 = Picamera2()

colour = (0, 255, 0)
origin = (0, 30)
font = cv2.FONT_HERSHEY_SIMPLEX
scale = 1
thickness = 2
def apply_timestamp(request):
    timestamp = time.strftime("%Y-%m-%d %X")
    with MappedArray(request, "main") as m:
        cv2.putText(m.array, timestamp, origin, font, scale, colour, thickness)

picam2.start_preview(Preview.QT, x=0, y=0, width=800, height=600,
transform=Transform(hflip=1)) #Call this before calling picam2.start()
picam2.start()
picam2.capture_file("test2.jpg")
'''

'''
from picamera2 import Picamera2, MappedArray, Preview
import cv2
import time

colour = (0, 255, 0)
origin = (0, 30)
font = cv2.FONT_HERSHEY_SIMPLEX
scale = 1
thickness = 2
def apply_timestamp(request):
    timestamp = time.strftime("%Y-%m-%d %X")
    with MappedArray(request, "main") as m:
        cv2.putText(m.array, timestamp, origin, font, scale, colour, thickness)
        
picam2 = Picamera2()
picam2.pre_callback = apply_timestamp
#picam2.start(show_preview=True)
picam2.start_preview(Preview.QT, x=800, y=800, width=800, height=600)
picam2.start()
'''

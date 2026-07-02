#!/usr/bin/env python3

"""Example module for Hailo Detection."""

import argparse

import cv2
import numpy as np

from picamera2 import MappedArray, Picamera2, Preview
from picamera2.devices import Hailo

from time import perf_counter #https://www.geeksforgeeks.org/python/time-perf_counter-function-in-python/
import random

### CLASSES
# Need class that maintains 1:1 mapping between obj_classes and color_codes
class Bidir_Map_ObjClass_ColourCode:
    
    ### PUBLIC FUNCTIONS ###
    def __init__(self):
        self.oc_to_cc = {} #object class to colour code dictionary
        self.cc_to_oc = {} #colour code to object class dictionary
    
    def get_colour_code(self,objclass):
        
        if objclass in self.oc_to_cc.keys():
            return self._get_colour_code(objclass)
        else:
            self._add_objclass(objclass)
            return self._get_colour_code(objclass)
    
    ###
    
    ### PRIVATE FUNCTIONS (denoted by '_') ###
    def _add_objclass(self, objclass):
        
        #Add object class if it's not already present in the dictionaries
        if objclass not in self.oc_to_cc.keys():
            
            colourcode = tuple([random.randint(0,255) for i in range(3)]) #Make a BGR colourcode randomly
            while colourcode in self.cc_to_oc.keys():
                colourcode = tuple([random.randint(0,255) for i in range(3)]) #Make a BGR colourcode randomly. Keep trying in case of
                                                                              # collisions.
            self.oc_to_cc[objclass] = colourcode
            self.cc_to_oc[colourcode] = objclass

    def _get_colour_code(self, objclass):
        return self.oc_to_cc[objclass]

    ###

###


def extract_detections(hailo_output, w, h, class_names, threshold=0.5):
    """Extract detections from the HailoRT-postprocess output."""
    results = []
    for class_id, detections in enumerate(hailo_output):
        for detection in detections:
            score = detection[4]
            if score >= threshold:
                y0, x0, y1, x1 = detection[:4]
                bbox = (int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))
                results.append([class_names[class_id], bbox, score])
    return results


def draw_objects(request):
    current_detections = detections
    if current_detections:
        with MappedArray(request, "main") as m:
            for class_name, bbox, score in current_detections:
                x0, y0, x1, y1 = bbox
                label = f"{class_name} %{int(score * 100)}"
                cv2.rectangle(m.array, (x0, y0), (x1, y1), (0, 255, 0, 0), 2)
                cv2.putText(m.array, label, (x0 + 5, y0 + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0, 0), 1, cv2.LINE_AA)
                
def draw_objects_on_frame(frame,detections,avg_fps,scaling):
    #Load Image
    #print("Frame Shape:",frame.shape)
    #print("Detections Length: ",len(detections))
    #print("Avg FPS:",avg_fps)
    #annotated_image = frame.astype(np.uint8)
    
    #Draw every bounding box, class name and confidence on frame
    if detections:
        for class_name, bbox, score in detections:
            x0, y0, x1, y1 = bbox
            x0 = int(x0*scaling)
            y0 = int(y0*scaling)
            x1 = int(x1*scaling)
            y1 = int(y1*scaling)
            label = f"{class_name} %{int(score * 100)}"
            colour_code = OBJ_TO_COLOR_MAP.get_colour_code(class_name)
            cv2.rectangle(frame, (x0, y0), (x1, y1), colour_code, 2)
            cv2.putText(frame, label, (x0 + 5, y0 + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour_code, 1, cv2.LINE_AA)
    
    #Draw average FPS on frame
    text = f'FPS: {avg_fps:.1f}'

    # Define font and position
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_size = cv2.getTextSize(text, font, 1, 2)[0]
    text_x = frame.shape[1] - text_size[0] - 10  # 10 pixels from the right
    text_y = text_size[1] + 10  # 10 pixels from the top

    # Draw the text on the annotated frame
    cv2.putText(frame, text, (text_x, text_y), font, 1, (255, 255, 255), 2, cv2.LINE_AA)
    return frame

### GLOBALS
OBJ_TO_COLOR_MAP = Bidir_Map_ObjClass_ColourCode()


###


if __name__ == "__main__":
    # Parse command-line arguments.
    parser = argparse.ArgumentParser(description="Detection Example")
    parser.add_argument("-m", "--model", help="Path for the HEF model.",
                        default="/home/smartcane/Documents/hailo-rpi5-examples/resources/models/hailo8/yolov8m.hef")
    parser.add_argument("-l", "--labels", default="coco.txt",
                        help="Path to a text file containing labels.")
    parser.add_argument("-s", "--score_thresh", type=float, default=0.5,
                        help="Score threshold, must be a float between 0 and 1.")
    args = parser.parse_args()
    
    record = True
    
    video_in_shape = 1280
    video_out_shape = 640
    video_in_fps = 30
    video_out_fps = 2.0
    
    if record:
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter('output.avi', fourcc, video_out_fps, (video_out_shape, video_out_shape))

    # Get the Hailo model, the input size it wants, and the size of our preview stream.
    with Hailo(args.model) as hailo:
        model_h, model_w, _ = hailo.get_input_shape()
        print("model_h:",model_h) #640
        print("model_w:",model_w) #640
        scaling = model_h/video_in_shape
        video_w, video_h = video_in_shape, video_in_shape

        # Load class names from the labels file
        with open(args.labels, 'r', encoding="utf-8") as f:
            class_names = f.read().splitlines()

        # The list of detected objects to draw.
        detections = None

        # Configure and start Picamera2.
        with Picamera2() as picam2:
            main = {'size': (video_w, video_h), 'format': 'XRGB8888'}
            lores = {'size': (model_w, model_h), 'format': 'RGB888'}
            controls = {'FrameRate': video_in_fps}
            config = picam2.create_preview_configuration(main, lores=lores, controls=controls)
            picam2.configure(config)

            #picam2.start_preview(Preview.QTGL, x=0, y=0, width=video_w, height=video_h)
            picam2.start()
            picam2.pre_callback = draw_objects
            
            #print("HERE!")
            
            inference_time_list = []

            # Process each low resolution camera frame.
            while True:
                start = perf_counter()
                #print("Here!!!!")
                frame = picam2.capture_array('lores')
                #print(type(frame))
                #print(frame.shape)
                #assert False

                # Run inference on the preprocessed frame
                results = hailo.run(frame)
                #print("Got results")
                #print("Type(results):",type(results))

                # Extract detections from the inference results
                detections = extract_detections(results, video_w, video_h, class_names, args.score_thresh)
                #print("got detections")
                        
                #print(type(detections))
                #print(len(detections))
                #print(detections[0])
                #assert False
                
                end = perf_counter()
                
                inference_time_list.append((end-start))
                
                if len(inference_time_list) > 10:
                    inference_time_list.pop(0) #Keep only last 10 times
                #print("Length of Inference Time List:",len(inference_time_list))
                avg_frame_rate = sum([1/time for time in inference_time_list])/len(inference_time_list)
                
                annotated_frame = draw_objects_on_frame(frame,detections,avg_frame_rate,scaling)
                
                if record:
                    out.write(annotated_frame)
                
                # Display the resulting frame
                cv2.imshow("Camera", annotated_frame)
                #cv2.imshow("out",frame)

                # Exit the program if q is pressed
                if cv2.waitKey(1) == ord("q"):
                    break
                
            # Close all windows
            if record:
                out.release()

            cv2.destroyAllWindows()

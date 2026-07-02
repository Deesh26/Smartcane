import cv2
from picamera2 import Picamera2
from ultralytics import YOLO

def setup_picam():
    # Set up the camera with Picam
    picam2 = Picamera2()
    picam2.preview_configuration.main.size = (1280, 1280)
    picam2.preview_configuration.main.format = "RGB888"
    picam2.preview_configuration.align()
    picam2.configure("preview")
    picam2.start()
    return picam2

def capture_data(picam2, record=False):
    
    if record:
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter('output.avi', fourcc, 2.0, (640, 640))

    while True:
        # Capture a frame from the camera
        frame = picam2.capture_array()
        
        if record:
            #print(frame.shape)
            frame_width = (frame.shape)[0]
            frame_height = (frame.shape)[1]
        
        # Run YOLO model on the captured frame and store the results
        results = model(frame)
        #print(type(results))
        #print((results[0]))
        #assert False        
        
        # Output the visual detection data, we will draw this on our camera preview window
        annotated_frame = results[0].plot()
        
        # Get inference time
        inference_time = results[0].speed['inference']
        fps = 1000 / inference_time  # Convert to milliseconds
        text = f'FPS: {fps:.1f}'

        # Define font and position
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_size = cv2.getTextSize(text, font, 1, 2)[0]
        text_x = annotated_frame.shape[1] - text_size[0] - 10  # 10 pixels from the right
        text_y = text_size[1] + 10  # 10 pixels from the top

        # Draw the text on the annotated frame
        cv2.putText(annotated_frame, text, (text_x, text_y), font, 1, (255, 255, 255), 2, cv2.LINE_AA)

        if record:
            out.write(annotated_frame)
        
        # Display the resulting frame
        cv2.imshow("Camera", annotated_frame)

        # Exit the program if q is pressed
        if cv2.waitKey(1) == ord("q"):
            break

    # Close all windows
    if record:
        out.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":

    #Start picam
    picam2 = setup_picam()

    # Load YOLOv8
    #model = YOLO("yolov8m.pt")
    #model = YOLO("yolov9t.pt")
    model = YOLO("yolov8m_ncnn_model")
    
    #Capture Data
    capture_data(picam2,record=False)
    
    

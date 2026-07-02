##############################
def detect_objects(json_data,q):
    
    global DETECTIONS, MODEL_W, MODEL_H, AVG_FRAME_RATE, OBJ_TO_DETECT, OBJ_DET_FILTERING
    
    # nanodet_repvgg_a12.hef
    model_path = json_data['obj_det_model_path']
    #model_name = "yolov8m.hef"
    #model_name = "yolov10n.hef"
    #model_name = "yolov10s.hef"
    #model_name = "yolov10b.hef"
    #model_name = "yolov10x.hef"
    
    ###M3 Task 1 Models###
    #model_name = "efficientdet_lite1.hef" #Issue: Detects Vase and Sink ...
    #model_name = "centernet_resnet_v1_50_postprocess.hef" #Detection pipeline failing; error: String index out of range
    #model_name = "damoyolo_tinynasL35_M.hef" #Detection pipeline failing; error: String index out of range
    #model_name = "detr_resnet_v1_50.hef" #Detection pipeline failing; error: String index out of range
    #model_name = "nanodet_repvgg_a1_640.hef" #GOOD *
    #model_name = "ssd_mobilenet_v2.hef" #Issue: Detects Vase, Sink and Knife ...
    #model_name = "tiny_yolov4.hef" #Detection pipeline failing; error: String index out of range
    #model_name = "yolox_s_wide_leaky.hef" #GOOD *
    #model_name = "yolov11n.hef" #GOOD 
    #model_name = "yolov8m.hef" #GOOD
    #model_name = "yolov7e6.hef" #GOOD ***
    #model_name = "yolov10x.hef" #GOOD ***
    ###
    
    ###M3 Task 2 Models###
    #model_name = "yolov11x.hef" #n,s,m,l,x
    #model_name = "yolov8x.hef" #n,s,m,l,x
    
    ###M3 Task 3 Models###
    #model_name = "nanodet_repvgg_a1_640.hef"
    #model_name = "yolov10b.hef"
    #model_name = "yolov10x.hef"
    #model_name = "yolov5m.hef"
    #model_name = "yolov5m6_6.1.hef"
    #model_name = "yolov5m_6.1.hef"
    #model_name = "yolov5m_wo_spp.hef"
    #model_name = "yolov5s_c3tr.hef"
    #model_name = "yolov7.hef"
    #model_name = "yolov9c.hef"
    #model_name = "yolox_l_leaky.hef"
    #model_name = "yolox_s_wide_leaky.hef"
    
    ###M3 Task 4 Models###
    #model_name = "yolov8l.hef"
    #model_name = "yolov9c.hef"
# Import necessary libraries
import cv2
import mediapipe as mp
import numpy as np
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# Video feed from Webcam
cap = cv2.VideoCapture(0)

# Curl  Counter variables
counter = 0
stage = None

# To calculate the angle of a joint
def calculate_angle(a, b, c):
    a = np.array(a) # First point
    b = np.array(b) # Mid point
    c = np.array(c) # End point
    
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    
    if angle > 180.0:
        angle = 360 - angle
        
    return angle

with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        
        # Recolor image to RGB
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        
        # Make detection
        results = pose.process(image)
        
        # Recolor back to BGR
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Extract landmarks
        try:
            landmarks = results.pose_landmarks.landmark
            #print(landmarks)
            
            # Get coordinates
            shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, 
                        landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]

            elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x, 
                    landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]

            wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x, 
                    landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
            
            # Calculate angle
            angle_lElbow = calculate_angle(shoulder, elbow, wrist)
            # print(angle_lElbow)
            
            # Visualize angle
            # 640, 480 are the dimensions of the webcam feed. They are multplies by elbow coordinates to normalize them to the image size in the code "np.multiply(elbow, [640, 480])"
            cv2.putText(image, str(angle_lElbow),
                        tuple(np.multiply(elbow, [640, 480]).astype(int)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA
                                )
            
            # Get coordinates
            shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, 
                        landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]

            elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x, 
                    landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]

            hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x, 
                    landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
            
            # Calculate angle
            angle_lShoulder = calculate_angle(elbow, shoulder, hip)
            # print(angle_lShoulder)
            
            # Visualize angle
            # 640, 480 are the dimensions of the webcam feed. They are multplies by elbow coordinates to normalize them to the image size in the code "np.multiply(elbow, [640, 480])"
            cv2.putText(image, str(angle_lShoulder),
                        tuple(np.multiply(shoulder, [640, 480]).astype(int)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2, cv2.LINE_AA
                                )
            
            # Curl counter logic
            if angle_lElbow > 160:
                stage = "down"
                
            if angle_lElbow < 30 and stage == 'down':
                stage = "up"
                counter +=1
                print(counter)
                # cv2.putText(image, str(counter),
                #             (50,100), 
                #             cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 0, 0), 2, cv2.LINE_AA
                #                     )
                
        except:
            pass
        
        # Display Curl Counter and Stage
        cv2.rectangle(image, (0,0), (400,70), (245,117,168), -1)
        cv2.putText(image, 'REPS:', 
                    (15,50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
        cv2.putText(image, str(counter),
                    (100,50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0,0,0), 2, cv2.LINE_AA)
        cv2.putText(image, 'STAGE:', 
                    (170,50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
        cv2.putText(image, stage if stage != None else '',
                    (240,50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 2, cv2.LINE_AA)  
        
        # Connecting mediapipe landmarks
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                                 mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2),
                                 mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)
                                 )
        
        cv2.imshow('Webcam Feed', image)
        
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

# mp_drawing.DrawingSpec()

# for lndmark in mp_pose.PoseLandmark:
#     print(lndmark)

## refer to mediapipe_points.png for pose landmark names and their corresponding numbers

# print(landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value])

# landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
# landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value]
# landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value]
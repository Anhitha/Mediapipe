import mediapipe as mp
import cv2
import numpy as np
import uuid
import os

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# Create directory to save images
# os.mkdir('OutputImages')

# Webcam feed
cap = cv2.VideoCapture(0)

# 2D Angle Calculation
def calculate_angle_2D(a, b, c):
    a = np.array(a) # First point
    b = np.array(b) # Mid point
    c = np.array(c) # End point
    
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    
    if angle > 180.0:
        angle = 360 - angle
        
    return angle

# 3D Angle Calculation
def calculate_angle_3D(a, b, c):
    a = np.array(a) # First point (e.g., MCP)
    b = np.array(b) # Mid point (e.g., PIP)
    c = np.array(c) # End point (e.g., DIP)
    
    # Create vectors
    ba = a - b
    bc = c - b
    
    # Calculate cosine of the angle using dot product and norms
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    
    # Clip value to stay within -1 to 1 to avoid math errors
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
    
    # Convert to degrees
    angle = np.degrees(np.arccos(cosine_angle))
        
    return angle

# Setup mediapipe instance
with mp_hands.Hands(min_detection_confidence=0.8, min_tracking_confidence=0.5) as hands:
    while cap.isOpened():
        ret, frame = cap.read()
        
        # Detection
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) # Recolor to RGB
        image.flags.writeable = False
        
        results = hands.process(image) # Make detection
        
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) # Recolor back to BGR
        
        # print(results.multi_hand_landmarks)
        
        if results.multi_hand_landmarks:
            for num, hand in enumerate(results.multi_hand_landmarks):
                mp_drawing.draw_landmarks(image, hand, mp_hands.HAND_CONNECTIONS,
                                        mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=4),
                                        mp_drawing.DrawingSpec(color=(250, 44, 250), thickness=2, circle_radius=2),
                                         )
        
        # Save images to directory
        # cv2.imwrite(os.path.join('OutputImages', '{}.jpg'.format(uuid.uuid1())), image)
        
        # Finding angles
        landmarks = results.multi_hand_landmarks
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Get coordinates
                thumb_tip = [hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP].x,
                         hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP].y,
                         hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP].z]
                
                thumb_ip = [hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_IP].x,
                              hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_IP].y,
                              hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_IP].z]

                thumb_mcp = [hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_MCP].x,
                              hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_MCP].y,
                              hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_MCP].z]
                
                
                
                # Calculate angle
                angle_thumb_3D = calculate_angle_3D(thumb_tip, thumb_ip, thumb_mcp)
                # print(angle_thumb)
        
                cv2.putText(image, f'3D: {str(int(angle_thumb_3D))}',
                                    tuple(np.multiply(thumb_mcp[:2], [640, 480]).astype(int)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2, cv2.LINE_AA
                                            )
                
                # Calculate angle
                angle_thumb_2D = calculate_angle_2D(thumb_tip, thumb_ip, thumb_mcp)
                # print(angle_thumb)
        
                cv2.putText(image, '2D: ' + str(int(angle_thumb_2D)),
                                    tuple(np.multiply(thumb_mcp[:2], [640, 480]).astype(int)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 225, 0), 2, cv2.LINE_AA
                                            )
        
        cv2.imshow("Hand Tracking", image)
        
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
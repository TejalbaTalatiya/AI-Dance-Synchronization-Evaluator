import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe Pose tracking solutions
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)

def extract_kinematic_points(video_path):
    cap = cv2.VideoCapture(video_path)
    frame_data = []

    print(f"[Processing System] Initializing computer vision tracking for: {video_path}")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Convert the BGR image to RGB for MediaPipe processing
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)
        
        if results.pose_landmarks:
            # Extract specific key joints: Left Shoulder (11), Right Shoulder (12), Left Hip (23), Right Hip (24)
            landmarks = results.pose_landmarks.landmark
            current_frame_joints = [
                [landmarks[11].x, landmarks[11].y, landmarks[11].z],
                [landmarks[12].x, landmarks[12].y, landmarks[12].z],
                [landmarks[23].x, landmarks[23].y, landmarks[23].z],
                [landmarks[24].x, landmarks[24].y, landmarks[24].z]
            ]
            frame_data.append(current_frame_joints)
            
            # Draw spatial skeleton overlay on the frame for visualization
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            
        cv2.imshow('AI Kinematic Dance Tracking Feed', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    return np.array(frame_data)

def calculate_synchronicity(performer_a_matrix, performer_b_matrix):
    """
    Evaluates variance between two kinematic matrices using Euclidean distance.
    Mimics aerospace signal drift analysis.
    """
    # Truncate arrays to match size if video lengths slightly differ
    min_length = min(len(performer_a_matrix), len(performer_b_matrix))
    a_trimmed = performer_a_matrix[:min_length]
    b_trimmed = performer_b_matrix[:min_length]
    
    # Calculate global Euclidean variance across joint spatial vectors
    spatial_variance = np.linalg.norm(a_trimmed - b_trimmed, axis=2)
    mean_synchronization_score = np.mean(spatial_variance)
    
    # Normalize score to a percentage scale (100% being absolute perfect sync)
    final_sync_percentage = max(0, 100 - (mean_synchronization_score * 100))
    return final_sync_percentage

if __name__ == "__main__":
    # Example Usage for your portfolio video demo
    # video_1 = "bts_member_jungkook.mp4"
    # video_2 = "bts_member_jimin.mp4"
    # data_a = extract_kinematic_points(video_1)
    # data_b = extract_kinematic_points(video_2)
    # score = calculate_synchronicity(data_a, data_b)
    # print(f"[Analysis Complete] Choreographic Synchronicity Index: {score:.2f}%")
    pass

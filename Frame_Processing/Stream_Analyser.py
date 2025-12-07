"""
Frame Processing with Privacy Preservation and Distress Detection

Implements:
1. YOLOv8-Pose for person detection + pose estimation
2. Face blurring for privacy
3. Local pre-filtering (edge-based distress detection)
4. Temporal feature extraction
5. Smart cloud decision logic
"""

import cv2
import numpy as np
from collections import deque
from time import time
from datetime import datetime
from ultralytics import YOLO
import json


class TemporalFeatureExtractor:
    """
    Extracts motion and temporal features from keypoint history
    """
    
    def __init__(self, history_size=90):  # 3 seconds at 30fps
        self.history_size = history_size
        self.keypoints_history = deque(maxlen=history_size)
        self.timestamps = deque(maxlen=history_size)
    
    def add_frame(self, keypoints, timestamp):
        """Add new keypoints to history"""
        self.keypoints_history.append(keypoints)
        self.timestamps.append(timestamp)
    
    def compute_velocity(self):
        """Calculate velocity of keypoints between frames"""
        if len(self.keypoints_history) < 2:
            return 0.0
        
        prev = np.array(self.keypoints_history[-2])
        curr = np.array(self.keypoints_history[-1])
        
        # Calculate displacement
        displacement = np.linalg.norm(curr - prev, axis=1)
        return np.mean(displacement)
    
    def compute_acceleration(self):
        """Calculate acceleration from velocity changes"""
        if len(self.keypoints_history) < 3:
            return 0.0
        
        # Get last 3 frames
        frames = [np.array(self.keypoints_history[i]) for i in range(-3, 0)]
        
        # Calculate velocities
        v1 = np.linalg.norm(frames[1] - frames[0], axis=1)
        v2 = np.linalg.norm(frames[2] - frames[1], axis=1)
        
        # Acceleration = change in velocity
        accel = np.mean(np.abs(v2 - v1))
        return accel
    
    def compute_pose_stability(self):
        """Calculate how stable the pose is over time"""
        if len(self.keypoints_history) < 30:
            return 1.0  # Default to stable
        
        # Get last 30 frames (1 second)
        recent_poses = np.array(list(self.keypoints_history)[-30:])
        
        # Calculate variance across all keypoints
        variance = np.var(recent_poses, axis=0)
        stability = 1.0 / (1.0 + np.mean(variance))
        
        return stability
    
    def get_hip_center(self, keypoints):
        """Get center point of hips (keypoints 11 and 12 in COCO format)"""
        left_hip = keypoints[11][:2]
        right_hip = keypoints[12][:2]
        return (left_hip + right_hip) / 2
    
    def get_shoulder_center(self, keypoints):
        """Get center point of shoulders (keypoints 5 and 6)"""
        left_shoulder = keypoints[5][:2]
        right_shoulder = keypoints[6][:2]
        return (left_shoulder + right_shoulder) / 2


class LocalDistressDetector:
    """
    Edge-based distress detection using heuristics and pose analysis
    Determines when to send data to cloud VLM
    """
    
    def __init__(self):
        self.temporal_extractor = TemporalFeatureExtractor()
        
        # Thresholds (tune these based on your environment)
        self.FALL_ANGLE_THRESHOLD = 60  # degrees from vertical
        self.FALL_VELOCITY_THRESHOLD = 0.15  # normalized frame units
        self.HIP_HEIGHT_THRESHOLD = 0.35  # bottom 35% of frame
        self.IMMOBILITY_THRESHOLD = 300  # 5 minutes
        self.IMMOBILITY_MOVEMENT = 0.02  # minimal movement threshold
        self.HIGH_VELOCITY_THRESHOLD = 0.20  # rapid motion
        self.LOW_STABILITY_THRESHOLD = 0.3  # unstable pose
        
        self.alert_history = []
    
    def detect_fall(self, keypoints, confidence):
        """
        TIER 1: Critical emergency - Fall detection
        """
        if len(keypoints) != 17:  # COCO format has 17 keypoints
            return None
        
        # Check confidence - need reliable keypoints
        avg_confidence = np.mean(confidence)
        if avg_confidence < 0.5:
            return None
        
        # Get key body points (COCO format indices)
        left_hip = keypoints[11]
        right_hip = keypoints[12]
        left_shoulder = keypoints[5]
        right_shoulder = keypoints[6]
        
        # Calculate hip and shoulder centers
        hip_center = (left_hip[:2] + right_hip[:2]) / 2
        shoulder_center = (left_shoulder[:2] + right_shoulder[:2]) / 2
        
        # Rule 1: Torso angle (horizontal = potential fall)
        torso_vector = shoulder_center - hip_center
        torso_angle = np.abs(np.degrees(np.arctan2(torso_vector[1], torso_vector[0])))
        
        fall_score = 0.0
        
        if torso_angle > self.FALL_ANGLE_THRESHOLD:
            fall_score = 0.7
        
        # Rule 2: Hip height (low to ground)
        hip_height = hip_center[1]  # Y coordinate (normalized 0-1)
        
        if hip_height > (1 - self.HIP_HEIGHT_THRESHOLD):  # Remember: Y increases downward
            fall_score = max(fall_score, 0.6)
        
        # Rule 3: Rapid vertical velocity (if we have history)
        velocity = self.temporal_extractor.compute_velocity()
        if velocity > self.FALL_VELOCITY_THRESHOLD:
            fall_score = max(fall_score, 0.8)
        
        # Combined decision
        if fall_score > 0.6:
            return {
                'alert_type': 'FALL_DETECTED',
                'tier': 1,
                'confidence': fall_score,
                'action': 'SEND_TO_CLOUD_IMMEDIATELY',
                'local_action': 'ALERT_CAREGIVER',
                'details': {
                    'torso_angle': torso_angle,
                    'hip_height': hip_height,
                    'velocity': velocity
                }
            }
        
        return None
    
    def detect_rapid_motion(self):
        """
        TIER 1: Detect rapid, potentially dangerous motion
        """
        if len(self.temporal_extractor.keypoints_history) < 10:
            return None
        
        velocity = self.temporal_extractor.compute_velocity()
        acceleration = self.temporal_extractor.compute_acceleration()
        
        if velocity > self.HIGH_VELOCITY_THRESHOLD:
            return {
                'alert_type': 'RAPID_MOTION',
                'tier': 2,
                'confidence': 0.65,
                'action': 'SEND_TO_CLOUD',
                'reason': 'Assess if panic, agitation, or normal activity',
                'details': {
                    'velocity': velocity,
                    'acceleration': acceleration
                }
            }
        
        return None
    
    def detect_immobility(self):
        """
        TIER 1: Prolonged immobility detection
        """
        if len(self.temporal_extractor.keypoints_history) < 30:
            return None
        
        # Calculate total movement over available history
        total_movement = 0.0
        history = list(self.temporal_extractor.keypoints_history)
        
        for i in range(1, len(history)):
            prev = np.array(history[i-1])
            curr = np.array(history[i])
            movement = np.mean(np.linalg.norm(curr - prev, axis=1))
            total_movement += movement
        
        avg_movement = total_movement / len(history)
        time_elapsed = len(history) / 30.0  # Assuming 30 fps
        
        if avg_movement < self.IMMOBILITY_MOVEMENT and time_elapsed > 60:  # 1 minute
            confidence = min(0.95, 0.5 + (time_elapsed / 300))  # Increases with time
            
            return {
                'alert_type': 'PROLONGED_IMMOBILITY',
                'tier': 1,
                'confidence': confidence,
                'action': 'SEND_TO_CLOUD',
                'reason': 'Verify consciousness and breathing',
                'details': {
                    'duration_seconds': time_elapsed,
                    'avg_movement': avg_movement
                }
            }
        
        return None
    
    def detect_unstable_pose(self):
        """
        TIER 2: Detect unstable or unusual postures
        """
        stability = self.temporal_extractor.compute_pose_stability()
        
        if stability < self.LOW_STABILITY_THRESHOLD:
            return {
                'alert_type': 'UNSTABLE_POSE',
                'tier': 2,
                'confidence': 0.60,
                'action': 'SEND_TO_CLOUD',
                'reason': 'Assess balance issues or agitation',
                'details': {
                    'stability_score': stability
                }
            }
        
        return None
    
    def should_send_to_cloud(self, keypoints, confidence, timestamp):
        """
        Main decision function: Determine if frame needs cloud VLM analysis
        """
        # Add to temporal history
        self.temporal_extractor.add_frame(keypoints, timestamp)
        
        # Run all detection checks (ordered by priority)
        checks = [
            self.detect_fall(keypoints, confidence),
            self.detect_immobility(),
            self.detect_rapid_motion(),
            self.detect_unstable_pose(),
        ]
        
        # Return first triggered alert
        for alert in checks:
            if alert is not None:
                self.alert_history.append(alert)
                return alert
        
        # No alerts triggered
        return {
            'alert_type': 'NORMAL',
            'action': 'LOCAL_ONLY',
            'confidence': 0.0
        }


class PrivacyPreservingVideoProcessor:
    """
    Main processor combining YOLOv8-Pose, privacy filters, and distress detection
    """
    
    def __init__(self, model_size='n'):
        # Load YOLOv8-Pose model
        self.model = YOLO(f'yolov8{model_size}-pose.pt')
        
        # Load face detection for privacy
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        # Initialize distress detector
        self.distress_detector = LocalDistressDetector()
        
        # Statistics
        self.frame_count = 0
        self.frames_sent_to_cloud = 0
        self.local_only_frames = 0
        
        # Configuration
        self.apply_face_blur = True
        self.apply_background_removal = False  # Optional
        
    def apply_privacy_filters(self, frame):
        """
        Apply privacy-preserving transformations to frame
        """
        if self.apply_face_blur:
            frame = self.blur_faces(frame)
        
        if self.apply_background_removal:
            frame = self.remove_background(frame)
        
        return frame
    
    def blur_faces(self, frame):
        """
        Detect and blur faces for privacy
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(30, 30)
        )
        
        for (x, y, w, h) in faces:
            face_region = frame[y:y+h, x:x+w]
            blurred_face = cv2.GaussianBlur(face_region, (99, 99), 30)
            frame[y:y+h, x:x+w] = blurred_face
        
        return frame
    
    def remove_background(self, frame):
        """
        Optional: Remove background, keep only person silhouette
        """
        # Placeholder - would use segmentation model
        return frame
    
    def normalize_keypoints(self, keypoints, frame_shape):
        """
        Normalize keypoints to 0-1 range based on frame dimensions
        """
        h, w = frame_shape[:2]
        normalized = keypoints.copy()
        normalized[:, 0] /= w  # X coordinates
        normalized[:, 1] /= h  # Y coordinates
        return normalized
    
    def process_frame(self, frame, apply_privacy=True):
        """
        Main processing pipeline for each frame
        
        Returns:
            dict: Processing results including decision to send to cloud
        """
        self.frame_count += 1
        timestamp = time()
        
        # Step 1: Apply privacy filters (optional, for display only)
        if apply_privacy:
            display_frame = self.apply_privacy_filters(frame.copy())
        else:
            display_frame = frame.copy()
        
        # Step 2: Run YOLOv8-Pose (on original frame for accuracy)
        results = self.model(frame, verbose=False)
        
        # Step 3: Process results
        frame_results = []
        
        for result in results:
            if result.keypoints is None or len(result.keypoints) == 0:
                continue
            
            for idx in range(len(result.keypoints)):
                # Extract data
                keypoints_xy = result.keypoints.xy[idx].cpu().numpy()
                keypoints_conf = result.keypoints.conf[idx].cpu().numpy()
                bbox = result.boxes.xyxy[idx].cpu().numpy() if result.boxes is not None else None
                
                # Normalize keypoints
                normalized_kp = self.normalize_keypoints(keypoints_xy, frame.shape)
                
                # Step 4: Local distress detection
                decision = self.distress_detector.should_send_to_cloud(
                    normalized_kp,
                    keypoints_conf,
                    timestamp
                )
                
                # Step 5: Prepare payload
                person_data = {
                    'frame_id': self.frame_count,
                    'timestamp': timestamp,
                    'keypoints': normalized_kp.tolist(),
                    'confidence': keypoints_conf.tolist(),
                    'bbox': bbox.tolist() if bbox is not None else None,
                    'decision': decision,
                    'temporal_features': {
                        'velocity': self.distress_detector.temporal_extractor.compute_velocity(),
                        'acceleration': self.distress_detector.temporal_extractor.compute_acceleration(),
                        'stability': self.distress_detector.temporal_extractor.compute_pose_stability()
                    }
                }
                
                frame_results.append(person_data)
                
                # Update statistics
                if decision['action'] in ['SEND_TO_CLOUD', 'SEND_TO_CLOUD_IMMEDIATELY']:
                    self.frames_sent_to_cloud += 1
                else:
                    self.local_only_frames += 1
                
                # Visualize keypoints on display frame
                self.draw_skeleton(display_frame, keypoints_xy, keypoints_conf)
                
                # Draw alert indicator
                if decision['alert_type'] != 'NORMAL':
                    color = (0, 0, 255) if decision['tier'] == 1 else (0, 165, 255)
                    cv2.putText(
                        display_frame,
                        f"ALERT: {decision['alert_type']}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        color,
                        2
                    )
        
        return {
            'display_frame': display_frame,
            'persons': frame_results,
            'stats': {
                'total_frames': self.frame_count,
                'cloud_frames': self.frames_sent_to_cloud,
                'local_frames': self.local_only_frames,
                'cloud_percentage': (self.frames_sent_to_cloud / self.frame_count * 100) if self.frame_count > 0 else 0
            }
        }
    
    def draw_skeleton(self, frame, keypoints, confidence, conf_threshold=0.5):
        """
        Draw skeleton on frame for visualization
        """
        # COCO skeleton connections
        skeleton = [
            [16, 14], [14, 12], [17, 15], [15, 13], [12, 13],
            [6, 12], [7, 13], [6, 7], [6, 8], [7, 9],
            [8, 10], [9, 11], [2, 3], [1, 2], [1, 3],
            [2, 4], [3, 5], [4, 6], [5, 7]
        ]
        
        # Draw keypoints
        for i, (kp, conf) in enumerate(zip(keypoints, confidence)):
            if conf > conf_threshold:
                x, y = int(kp[0]), int(kp[1])
                cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)
        
        # Draw skeleton connections
        for connection in skeleton:
            pt1_idx, pt2_idx = connection[0] - 1, connection[1] - 1
            
            if (pt1_idx < len(keypoints) and pt2_idx < len(keypoints) and
                confidence[pt1_idx] > conf_threshold and confidence[pt2_idx] > conf_threshold):
                
                pt1 = tuple(map(int, keypoints[pt1_idx][:2]))
                pt2 = tuple(map(int, keypoints[pt2_idx][:2]))
                cv2.line(frame, pt1, pt2, (255, 0, 0), 2)
    
    def get_cloud_payload(self, person_data):
        """
        Prepare minimal payload for cloud VLM analysis
        """
        return {
            'timestamp': person_data['timestamp'],
            'frame_id': person_data['frame_id'],
            'alert_type': person_data['decision']['alert_type'],
            'keypoints': person_data['keypoints'],
            'temporal_features': person_data['temporal_features'],
            'local_confidence': person_data['decision']['confidence']
        }


def main():
    """
    Example usage
    """
    # Initialize processor
    processor = PrivacyPreservingVideoProcessor(model_size='n')
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    print("Starting privacy-preserving video processing...")
    print("Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Process frame
        result = processor.process_frame(frame, apply_privacy=True)
        
        # Display results
        display_frame = result['display_frame']
        stats = result['stats']
        
        # Add statistics overlay
        cv2.putText(
            display_frame,
            f"Cloud: {stats['cloud_percentage']:.1f}% | Total: {stats['total_frames']}",
            (10, display_frame.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )
        
        cv2.imshow('Privacy-Preserving Monitoring', display_frame)
        
        # Check for cloud transmission
        for person in result['persons']:
            decision = person['decision']
            if decision['action'] in ['SEND_TO_CLOUD', 'SEND_TO_CLOUD_IMMEDIATELY']:
                payload = processor.get_cloud_payload(person)
                print(f"\n[CLOUD] {decision['alert_type']} - Confidence: {decision['confidence']:.2f}")
                print(f"Payload size: ~{len(json.dumps(payload))} bytes")
                
                # Here you would send to your cloud VLM
                # response = send_to_cloud_vlm(payload, frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    # Print final statistics
    stats = processor.process_frame(frame, apply_privacy=False)['stats']
    print("\n=== Final Statistics ===")
    print(f"Total frames processed: {stats['total_frames']}")
    print(f"Sent to cloud: {stats['cloud_frames']} ({stats['cloud_percentage']:.1f}%)")
    print(f"Local only: {stats['local_frames']} ({100 - stats['cloud_percentage']:.1f}%)")


if __name__ == "__main__":
    main()
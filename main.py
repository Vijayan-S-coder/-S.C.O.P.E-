import cv2
import cvzone
import numpy as np
from cvzone.FPS import FPS
from ultralytics import YOLO
from datetime import datetime
import math

# Initialize webcam with resolution 1280x720
# cap = cv2.VideoCapture(0)
# cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
# cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Load video file for testing
cap = cv2.VideoCapture('test1_crowd.mp4')

# Load YOLOv8s-pose model (Small version for better detail on small objects)
model = YOLO('yolov8s-pose.pt')

# Initialize FPS counter
fpsReader = FPS()

# Frame counter for flashing effect
frame_counter = 0

# Cumulative person count
total_persons_scanned = 0

# Alert log (keep last 5 entries)
alert_log = []

# Track if crowd alert was already logged this frame cycle
prev_crowd_alert = False

# Hysteresis state for crowd alert (prevents flickering)
crowd_alert_active = False

# Smart Fall Verification: Timer dictionary {person_id: frame_count}
fall_timers = {}

# Set of IDs already counted for cumulative total (to avoid double counting)
counted_ids = set()

# Display frame size (for final output only)
DISPLAY_WIDTH = 1020
DISPLAY_HEIGHT = 600

# ========== FESTIVAL MODE: Position History Tracking ==========
# {track_id: [(center_x, center_y, frame_num), ...]} - stores last 100 positions
position_history = {}
HISTORY_LENGTH = 100  # ~3 seconds at 30fps
STATIC_THRESHOLD = 30  # pixels - if moved less than this, mark as static

# ========== CYBERPUNK THEME COLORS ==========
NEON_CYAN = (255, 255, 0)  # BGR - Cyan
NEON_MAGENTA = (255, 0, 255)  # BGR - Magenta  
NEON_RED = (0, 0, 255)  # BGR - Red
NEON_GREEN = (0, 255, 0)  # BGR - Green
NEON_YELLOW = (0, 255, 255)  # BGR - Yellow
GLASS_BLACK = (20, 20, 20)  # Semi-transparent base

# Radar animation angle
radar_angle = 0

# Alert targets for visual crosshairs
alert_targets = []  # [(x, y, alert_type), ...]
stagnation_zone = None  # Center of stagnation if detected


# ========== HELPER FUNCTIONS ==========
def draw_crosshair(img, center, size=40, color=NEON_RED, thickness=2):
    """Draw a flashing crosshair/reticle at the target location"""
    x, y = int(center[0]), int(center[1])
    # Outer circle
    cv2.circle(img, (x, y), size, color, thickness)
    # Inner circle
    cv2.circle(img, (x, y), size // 3, color, thickness)
    # Cross lines
    cv2.line(img, (x - size - 10, y), (x - size // 2, y), color, thickness)
    cv2.line(img, (x + size // 2, y), (x + size + 10, y), color, thickness)
    cv2.line(img, (x, y - size - 10), (x, y - size // 2), color, thickness)
    cv2.line(img, (x, y + size // 2), (x, y + size + 10), color, thickness)
    # Corner brackets
    bracket_size = size // 2
    # Top-left
    cv2.line(img, (x - size, y - size), (x - size + bracket_size, y - size), color, thickness)
    cv2.line(img, (x - size, y - size), (x - size, y - size + bracket_size), color, thickness)
    # Top-right
    cv2.line(img, (x + size, y - size), (x + size - bracket_size, y - size), color, thickness)
    cv2.line(img, (x + size, y - size), (x + size, y - size + bracket_size), color, thickness)
    # Bottom-left
    cv2.line(img, (x - size, y + size), (x - size + bracket_size, y + size), color, thickness)
    cv2.line(img, (x - size, y + size), (x - size, y + size - bracket_size), color, thickness)
    # Bottom-right
    cv2.line(img, (x + size, y + size), (x + size - bracket_size, y + size), color, thickness)
    cv2.line(img, (x + size, y + size), (x + size, y + size - bracket_size), color, thickness)


def draw_dotted_line(img, pt1, pt2, color, thickness=2, gap=10):
    """Draw a dotted line between two points"""
    dist = np.sqrt((pt2[0] - pt1[0])**2 + (pt2[1] - pt1[1])**2)
    pts = []
    for i in np.arange(0, dist, gap):
        r = i / dist
        x = int((pt1[0] * (1 - r) + pt2[0] * r))
        y = int((pt1[1] * (1 - r) + pt2[1] * r))
        pts.append((x, y))
    for i, pt in enumerate(pts):
        if i % 2 == 0:
            cv2.circle(img, pt, thickness, color, -1)


def draw_radar(img, center, radius, angle, color=NEON_CYAN):
    """Draw a spinning radar animation"""
    x, y = center
    # Outer circle
    cv2.circle(img, (x, y), radius, color, 1)
    cv2.circle(img, (x, y), radius - 10, color, 1)
    cv2.circle(img, (x, y), radius - 20, (color[0]//2, color[1]//2, color[2]//2), 1)
    # Cross lines
    cv2.line(img, (x - radius, y), (x + radius, y), (color[0]//3, color[1]//3, color[2]//3), 1)
    cv2.line(img, (x, y - radius), (x, y + radius), (color[0]//3, color[1]//3, color[2]//3), 1)
    # Sweeping line
    end_x = int(x + radius * np.cos(np.radians(angle)))
    end_y = int(y + radius * np.sin(np.radians(angle)))
    cv2.line(img, (x, y), (end_x, end_y), color, 2)
    # Fade trail
    for i in range(1, 6):
        trail_angle = angle - i * 8
        trail_x = int(x + radius * np.cos(np.radians(trail_angle)))
        trail_y = int(y + radius * np.sin(np.radians(trail_angle)))
        alpha = 1 - (i * 0.15)
        trail_color = (int(color[0]*alpha), int(color[1]*alpha), int(color[2]*alpha))
        cv2.line(img, (x, y), (trail_x, trail_y), trail_color, 1)
    # Center dot
    cv2.circle(img, (x, y), 3, color, -1)


def calculate_track_speed(track_id, current_pos, frame_num):
    """Calculate average speed of a track over recent history"""
    global position_history
    
    if track_id not in position_history:
        position_history[track_id] = []
    
    # Add current position
    position_history[track_id].append((current_pos[0], current_pos[1], frame_num))
    
    # Keep only last HISTORY_LENGTH entries
    if len(position_history[track_id]) > HISTORY_LENGTH:
        position_history[track_id] = position_history[track_id][-HISTORY_LENGTH:]
    
    history = position_history[track_id]
    
    if len(history) < 2:
        return 0, 0  # speed, total_distance
    
    # Calculate total distance moved
    total_dist = 0
    for i in range(1, len(history)):
        dx = history[i][0] - history[i-1][0]
        dy = history[i][1] - history[i-1][1]
        total_dist += np.sqrt(dx*dx + dy*dy)
    
    # Average speed (pixels per frame)
    avg_speed = total_dist / len(history) if len(history) > 0 else 0
    
    return avg_speed, total_dist


def is_static_object(track_id):
    """Check if a track is static (poster/photo filter)"""
    if track_id not in position_history:
        return False
    
    history = position_history[track_id]
    
    if len(history) < HISTORY_LENGTH // 2:  # Need at least 50 frames
        return False
    
    # Calculate total distance from first to last position
    first_pos = history[0]
    last_pos = history[-1]
    total_movement = np.sqrt((last_pos[0] - first_pos[0])**2 + (last_pos[1] - first_pos[1])**2)
    
    return total_movement < STATIC_THRESHOLD

while True:
    # Read frame from video (ORIGINAL HIGH RESOLUTION - NO RESIZE HERE)
    success, frame = cap.read()
    if not success:
        # Reset video to beginning for infinite loop
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        success, frame = cap.read()
        if not success:
            print("Failed to read from video")
            break
    
    # Get original frame dimensions (e.g., 1920x1080)
    orig_height, orig_width = frame.shape[:2]
    
    # Calculate scale factors for coordinate mapping (for display later)
    scale_x = DISPLAY_WIDTH / orig_width
    scale_y = DISPLAY_HEIGHT / orig_height
    
    # Define ROI on ORIGINAL frame coordinates (scaled from display coordinates)
    # Display ROI: [[50, 80], [970, 80], [970, 550], [50, 550]]
    orig_roi = np.array([
        [int(50 / scale_x), int(80 / scale_y)],
        [int(970 / scale_x), int(80 / scale_y)],
        [int(970 / scale_x), int(550 / scale_y)],
        [int(50 / scale_x), int(550 / scale_y)]
    ], dtype=np.int32)
    
    # Calculate ROI area (in original frame pixels) for occupancy calculation
    roi_area = cv2.contourArea(orig_roi)
    
    # ========== RUN YOLO ON ORIGINAL HIGH-RES FRAME ==========
    # imgsz=1280 for better small object detection
    # conf=0.25 to catch partially hidden people in crowds
    # iou=0.7 to allow overlapping boxes in dense crowds
    results = model.track(
        frame, 
        imgsz=1280,
        conf=0.25, 
        iou=0.7, 
        classes=[0], 
        persist=True, 
        tracker='botsort.yaml', 
        verbose=False
    )
    
    # Count persons INSIDE the ROI zone only (excluding STATIC objects)
    person_count_in_zone = 0
    static_count = 0  # Count of static objects (posters/photos)
    total_person_area_in_roi = 0  # For occupancy/congestion calculation
    detections = []  # Store detections for drawing
    current_track_ids = set()  # Track IDs in current frame
    all_speeds = []  # For calculating average crowd speed
    alert_targets = []  # Reset alert targets each frame

    for result in results:
        boxes = result.boxes
        keypoints_data = result.keypoints  # Get keypoints for pose
        
        if boxes is not None and len(boxes) > 0:
            for i, box in enumerate(boxes):
                # Get bounding box coordinates (on ORIGINAL frame)
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                w, h = x2 - x1, y2 - y1
                
                # Get confidence score
                conf = float(box.conf[0])
                
                # Get track ID (unique person identifier)
                track_id = int(box.id[0]) if box.id is not None else -1
                current_track_ids.add(track_id)
                
                # Calculate center point (on original frame)
                center_x = x1 + w // 2
                center_y = y1 + h // 2
                
                # Calculate foot position (bottom center of bbox)
                foot_x = center_x
                foot_y = y2  # Bottom of bounding box
                
                # ========== FESTIVAL MODE: Track Speed & Static Detection ==========
                track_speed, total_movement = calculate_track_speed(track_id, (center_x, center_y), frame_counter)
                is_static = is_static_object(track_id)
                
                # Check if person is inside ROI zone (using ORIGINAL coordinates)
                inside_roi = cv2.pointPolygonTest(orig_roi, (center_x, center_y), False) >= 0
                
                # Calculate person bounding box area
                person_area = w * h
                
                # Get keypoints for this person (if available)
                person_keypoints = None
                if keypoints_data is not None and i < len(keypoints_data.xy):
                    person_keypoints = keypoints_data.xy[i].cpu().numpy()
                
                # Store detection with all info (ORIGINAL coordinates)
                detections.append({
                    'bbox': (x1, y1, w, h),
                    'conf': conf,
                    'track_id': track_id,
                    'center': (center_x, center_y),
                    'foot': (foot_x, foot_y),
                    'inside_roi': inside_roi,
                    'keypoints': person_keypoints,
                    'area': person_area,
                    'speed': track_speed,
                    'is_static': is_static
                })
                
                # Count only if inside ROI AND not static
                if inside_roi:
                    if is_static:
                        static_count += 1
                    else:
                        person_count_in_zone += 1
                        total_person_area_in_roi += person_area
                        all_speeds.append(track_speed)
                    
                    # Update cumulative count (only count new IDs that are not static)
                    if track_id != -1 and track_id not in counted_ids and not is_static:
                        counted_ids.add(track_id)
                        total_persons_scanned += 1
    
    # ========== CALCULATE OCCUPANCY/CONGESTION RATE ==========
    # Occupancy % = (Sum of Person Areas / ROI Area) * 100
    occupancy_rate = (total_person_area_in_roi / roi_area) * 100 if roi_area > 0 else 0
    
    # ========== FESTIVAL MODE: Calculate Average Crowd Speed ==========
    avg_crowd_speed = np.mean(all_speeds) if all_speeds else 0
    
    # Clean up fall_timers for IDs no longer in frame
    fall_timers = {tid: count for tid, count in fall_timers.items() if tid in current_track_ids}
    
    # Clean up position_history for IDs no longer in frame
    position_history = {tid: hist for tid, hist in position_history.items() if tid in current_track_ids}
    
    # ========== FESTIVAL LOGIC: Stagnation vs Flow Detection ==========
    # NEW RULES:
    # - CROWD CRUSH WARNING: Occupancy > 40% AND Speed < 2 px/frame (dense AND stuck)
    # - HIGH FLOW: Occupancy > 40% BUT Speed > 2 px/frame (dense but moving)
    # - SAFE: Normal conditions
    
    stagnation_detected = False
    high_flow_detected = False
    stagnation_zone = None
    
    if occupancy_rate > 40 and avg_crowd_speed < 2:
        # CROWD CRUSH WARNING - Dense and stuck!
        crowd_alert_active = True
        stagnation_detected = True
        status = 'CRUSH WARNING'
        crowd_level = 'CRITICAL'
        status_color = NEON_RED
        box_color = NEON_RED
        
        # Calculate center of stagnation zone (average of all person centers in ROI)
        roi_centers = [(d['center'][0], d['center'][1]) for d in detections if d['inside_roi'] and not d['is_static']]
        if roi_centers:
            stagnation_zone = (
                int(np.mean([c[0] for c in roi_centers])),
                int(np.mean([c[1] for c in roi_centers]))
            )
        
        if not prev_crowd_alert:
            alert_time = datetime.now().strftime('%H:%M:%S')
            alert_log.append(f'{alert_time} - CRUSH WARNING!')
            alert_log = alert_log[-5:]
            prev_crowd_alert = True
            
    elif occupancy_rate > 40 and avg_crowd_speed >= 2:
        # HIGH FLOW - Dense but moving (Yellow warning)
        high_flow_detected = True
        crowd_alert_active = False
        status = 'HIGH FLOW'
        crowd_level = 'Elevated'
        status_color = NEON_YELLOW
        box_color = NEON_YELLOW
        prev_crowd_alert = False
        
    elif occupancy_rate < 30 and avg_crowd_speed >= 2:
        # SAFE - Normal flow
        crowd_alert_active = False
        status = 'SAFE'
        crowd_level = 'Normal'
        status_color = NEON_GREEN
        box_color = NEON_GREEN
        prev_crowd_alert = False
    else:
        # Transitional state - keep previous
        if not crowd_alert_active:
            status = 'MONITORING'
            crowd_level = 'Moderate'
            status_color = NEON_CYAN
            box_color = NEON_CYAN
    
    # ========== DRAW ON HIGH-RES FRAME FIRST ==========
    
    # Draw ROI polygon (Neon Cyan zone) on ORIGINAL high-res frame
    cv2.polylines(frame, [orig_roi], isClosed=True, color=NEON_CYAN, thickness=3)
    # Semi-transparent fill for ROI
    overlay_roi = frame.copy()
    cv2.fillPoly(overlay_roi, [orig_roi], (50, 50, 20))
    frame = cv2.addWeighted(overlay_roi, 0.15, frame, 0.85, 0)
    
    # Draw heatmap (Red circles at feet) on high-res frame - only for non-static
    heatmap_overlay = frame.copy()
    for det in detections:
        if det['inside_roi'] and not det['is_static']:
            foot_x, foot_y = det['foot']
            # Scale circle radius based on original resolution
            radius = int(25 / scale_x)  # Larger radius for high-res
            cv2.circle(heatmap_overlay, (foot_x, foot_y), radius, NEON_RED, -1)
    frame = cv2.addWeighted(heatmap_overlay, 0.3, frame, 0.7, 0)
    
    # Increment frame counter for flashing effect
    frame_counter += 1
    
    # ========== DRAW BOUNDING BOXES AND DETECT FALLS (on high-res frame) ==========
    fall_targets = []  # Store fall locations for crosshair targeting
    
    for det in detections:
        x1, y1, w, h = det['bbox']
        conf = det['conf']
        track_id = det['track_id']
        center_x, center_y = det['center']
        inside_roi = det['inside_roi']
        keypoints = det['keypoints']
        person_area = det['area']
        is_static = det['is_static']
        track_speed = det['speed']
        
        x2, y2 = x1 + w, y1 + h
        
        # Scale line thickness and text for high-res
        thickness_scale = max(1, int(3 / scale_x))
        corner_length = int(30 / scale_x)
        
        # ========== STATIC OBJECT DETECTION (Gray Box) ==========
        if is_static:
            # Draw gray box for static objects (posters/photos)
            static_color = (100, 100, 100)  # Gray
            cvzone.cornerRect(frame, (x1, y1, w, h), l=corner_length, t=thickness_scale, rt=1,
                             colorR=static_color, colorC=static_color)
            label = f'STATIC:{track_id}'
            cvzone.putTextRect(frame, label, (x1, y1 - 10),
                              scale=1, thickness=2, colorR=static_color,
                              colorT=(200, 200, 200), offset=5)
            continue  # Skip fall detection for static objects
        
        # ========== ROBUST FALL DETECTION (Aspect-Ratio Logic) ==========
        # This logic is resolution-independent and works on any camera zoom
        is_fall_pose = False
        
        # ===== RULE 1: Bounding Box Aspect Ratio =====
        # Standing person: h > w (tall rectangle)
        # Fallen person: w > h (wide rectangle)
        aspect_ratio = w / h if h > 0 else 0
        rule1_bbox_wide = aspect_ratio > 1.1  # Width is 10% larger than Height
        
        # ===== RULE 3: Vertical Compression Check =====
        # If height is significantly smaller than width, confirms fall
        rule3_compressed = h < w * 0.8  # Height is less than 80% of Width
        
        # ===== RULE 2: Skeleton Angle (Main Fix) =====
        rule2_angle_fall = False
        skeleton_angle = None
        
        if keypoints is not None and len(keypoints) >= 17:
            # Keypoint indices (COCO format):
            # 0: Nose, 5: Left Shoulder, 6: Right Shoulder
            # 11: Left Hip, 12: Right Hip
            # 15: Left Ankle, 16: Right Ankle
            
            left_shoulder = keypoints[5]
            right_shoulder = keypoints[6]
            left_ankle = keypoints[15]
            right_ankle = keypoints[16]
            
            # Check if keypoints are valid (confidence > 0)
            left_shoulder_valid = left_shoulder[0] > 0 and left_shoulder[1] > 0
            right_shoulder_valid = right_shoulder[0] > 0 and right_shoulder[1] > 0
            left_ankle_valid = left_ankle[0] > 0 and left_ankle[1] > 0
            right_ankle_valid = right_ankle[0] > 0 and right_ankle[1] > 0
            
            # Calculate Neck (midpoint of shoulders)
            neck_valid = left_shoulder_valid and right_shoulder_valid
            if neck_valid:
                neck_x = (left_shoulder[0] + right_shoulder[0]) / 2
                neck_y = (left_shoulder[1] + right_shoulder[1]) / 2
            
            # Calculate Ankle midpoint
            ankles_valid = left_ankle_valid or right_ankle_valid
            if ankles_valid:
                if left_ankle_valid and right_ankle_valid:
                    ankle_x = (left_ankle[0] + right_ankle[0]) / 2
                    ankle_y = (left_ankle[1] + right_ankle[1]) / 2
                elif left_ankle_valid:
                    ankle_x, ankle_y = left_ankle[0], left_ankle[1]
                else:
                    ankle_x, ankle_y = right_ankle[0], right_ankle[1]
            
            # Calculate angle of body relative to vertical Y-axis
            if neck_valid and ankles_valid:
                # Vector from neck to ankles
                dx = ankle_x - neck_x
                dy = ankle_y - neck_y  # Positive = ankles below neck (normal)
                
                # Calculate angle from vertical (0 = standing straight, 90 = horizontal)
                # Using atan2 to get angle in radians, then convert to degrees
                if dy != 0:
                    # Angle from vertical axis
                    skeleton_angle = abs(np.degrees(np.arctan2(abs(dx), abs(dy))))
                else:
                    skeleton_angle = 90  # Completely horizontal
                
                # Rule 2: Angle > 45° (leaning heavily) or > 60° (nearly flat)
                if skeleton_angle > 60:
                    rule2_angle_fall = True
                elif skeleton_angle > 45 and rule3_compressed:
                    rule2_angle_fall = True
        
        # ===== COMBINED VERIFICATION (Double-Check to Prevent False Positives) =====
        # Alert triggers ONLY if: (Rule 1 AND Rule 3) OR (Rule 2 AND Rule 3)
        # This prevents alerts when someone is walking, carrying bags, or bending slightly
        
        if (rule1_bbox_wide and rule3_compressed) or (rule2_angle_fall and rule3_compressed):
            is_fall_pose = True
        
        # Additional safety: Only consider fall if confidence is high enough
        if is_fall_pose and conf < 0.5:
            is_fall_pose = False
        
        # ========== SMART FALL VERIFICATION (Time-Based) ==========
        is_confirmed_fall = False
        
        if is_fall_pose and track_id != -1:
            if track_id in fall_timers:
                fall_timers[track_id] += 1
            else:
                fall_timers[track_id] = 1
            
            if fall_timers[track_id] >= 30:
                is_confirmed_fall = True
        else:
            if track_id in fall_timers:
                del fall_timers[track_id]
        
        # ========== DRAW BOUNDING BOXES ON HIGH-RES FRAME ==========
        if is_confirmed_fall:
            fall_color = NEON_MAGENTA
            cvzone.cornerRect(frame, (x1, y1, w, h), l=corner_length, t=thickness_scale+2, rt=2,
                             colorR=fall_color, colorC=fall_color)
            
            label = f'ID:{track_id} FALL!' if track_id != -1 else f'FALL {conf:.2f}'
            cvzone.putTextRect(frame, label, (x1, y1 - 15),
                              scale=1.5, thickness=2, colorR=fall_color,
                              colorT=(255, 255, 255), offset=8)
            
            # Add to fall targets for crosshair
            fall_targets.append((center_x, center_y, track_id))
            
            if (frame_counter // 15) % 2 == 0:
                cvzone.putTextRect(frame, 'MEDICAL EMERGENCY', (x1, y2 + 40),
                                  scale=2, thickness=3, colorR=NEON_RED,
                                  colorT=(255, 255, 255), offset=10)
                # Draw flashing crosshair
                draw_crosshair(frame, (center_x, center_y), size=int(60/scale_x), color=NEON_RED, thickness=3)
            
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            alert_time = datetime.now().strftime('%H:%M:%S')
            print(f'FALL DETECTED [ID:{track_id}] at [{timestamp}]')
            
            if frame_counter % 30 == 0:
                alert_log.append(f'{alert_time} - Fall ID:{track_id}')
                alert_log = alert_log[-5:]
                
        elif is_fall_pose and track_id != -1:
            warning_color = (0, 165, 255)
            cvzone.cornerRect(frame, (x1, y1, w, h), l=corner_length, t=thickness_scale+2, rt=2,
                             colorR=warning_color, colorC=warning_color)
            
            timer_count = fall_timers.get(track_id, 0)
            label = f'ID:{track_id} Verifying... ({timer_count}/30)'
            cvzone.putTextRect(frame, label, (x1, y1 - 15),
                              scale=1.2, thickness=2, colorR=warning_color,
                              colorT=(255, 255, 255), offset=8)
        else:
            # Normal bounding box with speed indicator
            current_box_color = box_color if inside_roi else (150, 150, 150)
            cvzone.cornerRect(frame, (x1, y1, w, h), l=corner_length, t=thickness_scale, rt=1,
                             colorR=current_box_color, colorC=current_box_color)
            
            # Show ID and speed
            speed_str = f'{track_speed:.1f}px/f' if track_speed > 0 else ''
            label = f'ID:{track_id} {speed_str}' if track_id != -1 else f'{conf:.2f}'
            cvzone.putTextRect(frame, label, (x1, y1 - 10),
                              scale=1, thickness=2, colorR=current_box_color,
                              colorT=(255, 255, 255), offset=5)
    
    # ========== DRAW STAGNATION CROSSHAIR (if detected) ==========
    if stagnation_detected and stagnation_zone and (frame_counter // 10) % 2 == 0:
        draw_crosshair(frame, stagnation_zone, size=int(100/scale_x), color=NEON_RED, thickness=4)
    
    # ========== NOW RESIZE FOR DISPLAY ==========
    display_frame = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
    
    # ========== DRAW TARGETING LINES (Dotted lines to alerts) ==========
    # Scale fall targets to display coordinates
    sidebar_alert_x = DISPLAY_WIDTH + 150  # Center of sidebar
    
    for i, (fx, fy, tid) in enumerate(fall_targets):
        # Scale to display coordinates
        display_fx = int(fx * scale_x)
        display_fy = int(fy * scale_y)
        # Draw dotted line from sidebar to target (will draw on combined frame later)
    
    # Draw semi-transparent status bar at the top (Cyberpunk style)
    overlay = display_frame.copy()
    cv2.rectangle(overlay, (0, 0), (display_frame.shape[1], 80), GLASS_BLACK, -1)
    display_frame = cv2.addWeighted(overlay, 0.7, display_frame, 0.3, 0)
    # Neon border on status bar
    cv2.line(display_frame, (0, 80), (display_frame.shape[1], 80), NEON_CYAN, 2)
    
    # Display crowd count, occupancy rate, and status on the status bar (Futuristic font)
    cv2.putText(display_frame, f'ZONE: {person_count_in_zone}', (20, 35),
                cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(display_frame, f'FLOW: {avg_crowd_speed:.1f}px/f', (180, 35),
                cv2.FONT_HERSHEY_DUPLEX, 0.8, NEON_CYAN, 2)
    cv2.putText(display_frame, f'DENSITY: {occupancy_rate:.1f}%', (400, 35),
                cv2.FONT_HERSHEY_DUPLEX, 0.8, NEON_YELLOW, 2)
    cv2.putText(display_frame, f'STATUS: {status}', (20, 65),
                cv2.FONT_HERSHEY_DUPLEX, 0.9, status_color, 2)
    if static_count > 0:
        cv2.putText(display_frame, f'STATIC: {static_count}', (620, 35),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, (100, 100, 100), 2)
    
    # Show FPS on screen
    fps, display_frame = fpsReader.update(display_frame, pos=(850, 70), bgColor=NEON_MAGENTA,
                                   textColor=(255, 255, 255), scale=1.5, thickness=2)
    
    # ========== CREATE CYBERPUNK GLASSMORPHISM SIDEBAR ==========
    sidebar_width = 300
    sidebar_height = display_frame.shape[0]
    
    # Create semi-transparent black sidebar (Glassmorphism effect)
    sidebar = np.zeros((sidebar_height, sidebar_width, 3), dtype=np.uint8)
    sidebar[:] = GLASS_BLACK
    
    # Add noise texture for glass effect
    noise = np.random.randint(0, 15, (sidebar_height, sidebar_width), dtype=np.uint8)
    for c in range(3):
        sidebar[:, :, c] = cv2.add(sidebar[:, :, c], noise)
    
    # Neon cyan border on left edge
    cv2.line(sidebar, (0, 0), (0, sidebar_height), NEON_CYAN, 3)
    
    # Header with glow effect
    cv2.rectangle(sidebar, (0, 0), (sidebar_width, 60), (15, 15, 15), -1)
    cv2.line(sidebar, (0, 60), (sidebar_width, 60), NEON_CYAN, 1)
    cv2.putText(sidebar, 'S.C.O.P.E', (20, 42),
                cv2.FONT_HERSHEY_DUPLEX, 1.1, NEON_CYAN, 2)
    
    # System Info Section
    y_offset = 90
    
    cv2.putText(sidebar, 'SYSTEM STATUS', (15, y_offset),
                cv2.FONT_HERSHEY_DUPLEX, 0.5, (100, 100, 100), 1)
    y_offset += 25
    
    cv2.putText(sidebar, 'Engine:', (15, y_offset),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, (150, 150, 150), 1)
    cv2.putText(sidebar, 'ONLINE', (100, y_offset),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, NEON_GREEN, 1)
    # Pulsing dot
    dot_brightness = int(128 + 127 * np.sin(frame_counter * 0.1))
    cv2.circle(sidebar, (270, y_offset - 5), 6, (0, dot_brightness, 0), -1)
    
    y_offset += 28
    cv2.putText(sidebar, 'Resolution:', (15, y_offset),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, (150, 150, 150), 1)
    cv2.putText(sidebar, f'{orig_width}x{orig_height}', (120, y_offset),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, (255, 255, 255), 1)
    
    y_offset += 28
    cv2.putText(sidebar, 'Total Scanned:', (15, y_offset),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, (150, 150, 150), 1)
    cv2.putText(sidebar, f'{total_persons_scanned}', (150, y_offset),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, NEON_CYAN, 1)
    
    y_offset += 28
    cv2.putText(sidebar, 'Active Tracks:', (15, y_offset),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, (150, 150, 150), 1)
    cv2.putText(sidebar, f'{len(current_track_ids) - static_count}', (145, y_offset),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, (255, 255, 255), 1)
    
    y_offset += 28
    cv2.putText(sidebar, 'Static Objects:', (15, y_offset),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, (150, 150, 150), 1)
    cv2.putText(sidebar, f'{static_count}', (150, y_offset),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, (100, 100, 100), 1)
    
    # Divider
    y_offset += 20
    cv2.line(sidebar, (15, y_offset), (sidebar_width - 15, y_offset), NEON_CYAN, 1)
    
    # Festival Metrics Section
    y_offset += 25
    cv2.putText(sidebar, 'FESTIVAL METRICS', (15, y_offset),
                cv2.FONT_HERSHEY_DUPLEX, 0.5, (100, 100, 100), 1)
    
    y_offset += 28
    cv2.putText(sidebar, 'Crowd Level:', (15, y_offset),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, (150, 150, 150), 1)
    level_color = NEON_GREEN if crowd_level in ['Normal', 'Low'] else (NEON_YELLOW if crowd_level == 'Elevated' else NEON_RED)
    cv2.putText(sidebar, crowd_level, (135, y_offset),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, level_color, 1)
    
    y_offset += 28
    cv2.putText(sidebar, 'Avg Flow:', (15, y_offset),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, (150, 150, 150), 1)
    flow_color = NEON_GREEN if avg_crowd_speed >= 2 else NEON_RED
    cv2.putText(sidebar, f'{avg_crowd_speed:.2f} px/f', (110, y_offset),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, flow_color, 1)
    
    y_offset += 28
    cv2.putText(sidebar, 'Density:', (15, y_offset),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, (150, 150, 150), 1)
    density_color = NEON_GREEN if occupancy_rate < 40 else NEON_RED
    cv2.putText(sidebar, f'{occupancy_rate:.1f}%', (100, y_offset),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, density_color, 1)
    
    # Density bar with glow
    bar_x = 170
    bar_width_px = 110
    bar_h = 14
    cv2.rectangle(sidebar, (bar_x, y_offset - 12), (bar_x + bar_width_px, y_offset + 2), (40, 40, 40), -1)
    fill_width = int((min(occupancy_rate, 100) / 100) * bar_width_px)
    cv2.rectangle(sidebar, (bar_x, y_offset - 12), (bar_x + fill_width, y_offset + 2), density_color, -1)
    cv2.rectangle(sidebar, (bar_x, y_offset - 12), (bar_x + bar_width_px, y_offset + 2), NEON_CYAN, 1)
    
    # Divider
    y_offset += 25
    cv2.line(sidebar, (15, y_offset), (sidebar_width - 15, y_offset), NEON_CYAN, 1)
    
    # Alert Log Section
    y_offset += 25
    cv2.putText(sidebar, 'ALERT LOG', (15, y_offset),
                cv2.FONT_HERSHEY_DUPLEX, 0.5, (100, 100, 100), 1)
    
    y_offset += 10
    log_box_height = 100
    cv2.rectangle(sidebar, (10, y_offset), (sidebar_width - 10, y_offset + log_box_height), (15, 15, 15), -1)
    cv2.rectangle(sidebar, (10, y_offset), (sidebar_width - 10, y_offset + log_box_height), (60, 60, 60), 1)
    
    log_y = y_offset + 20
    if alert_log:
        for log_entry in alert_log[-4:]:
            if 'Fall' in log_entry:
                log_color = NEON_MAGENTA
            elif 'CRUSH' in log_entry:
                log_color = NEON_RED
            else:
                log_color = (200, 200, 200)
            cv2.putText(sidebar, log_entry, (18, log_y),
                        cv2.FONT_HERSHEY_DUPLEX, 0.4, log_color, 1)
            log_y += 22
    else:
        cv2.putText(sidebar, 'No alerts', (18, log_y),
                    cv2.FONT_HERSHEY_DUPLEX, 0.4, (80, 80, 80), 1)
    
    # ========== RADAR ANIMATION ==========
    radar_center = (sidebar_width - 55, sidebar_height - 55)
    radar_radius = 40
    draw_radar(sidebar, radar_center, radar_radius, radar_angle, NEON_CYAN)
    radar_angle = (radar_angle + 3) % 360  # Spin speed
    
    # Footer
    cv2.putText(sidebar, '[Q] EXIT', (15, sidebar_height - 15),
                cv2.FONT_HERSHEY_DUPLEX, 0.45, (80, 80, 80), 1)
    
    # Combine frame and sidebar
    combined_frame = np.hstack((display_frame, sidebar))
    
    # ========== DRAW TARGETING DOTTED LINES ON COMBINED FRAME ==========
    # Draw dotted lines from sidebar to fall targets
    for i, (fx, fy, tid) in enumerate(fall_targets):
        display_fx = int(fx * scale_x)
        display_fy = int(fy * scale_y)
        # Line from alert log area to the person
        sidebar_point = (DISPLAY_WIDTH + 100, 420 + i * 25)
        if (frame_counter // 8) % 2 == 0:
            draw_dotted_line(combined_frame, sidebar_point, (display_fx, display_fy), NEON_MAGENTA, thickness=3, gap=15)
    
    # Draw dotted line to stagnation zone if active
    if stagnation_detected and stagnation_zone and (frame_counter // 8) % 2 == 0:
        display_sx = int(stagnation_zone[0] * scale_x)
        display_sy = int(stagnation_zone[1] * scale_y)
        sidebar_stag_point = (DISPLAY_WIDTH + 150, 350)
        draw_dotted_line(combined_frame, sidebar_stag_point, (display_sx, display_sy), NEON_RED, thickness=3, gap=12)
    
    # Display the combined frame
    cv2.imshow('S.C.O.P.E - Festival Monitor', combined_frame)
    
    # Exit on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()

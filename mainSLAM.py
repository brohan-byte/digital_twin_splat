from monoSLAM import *
import cv2
import numpy as np 
import os 
import glob
import json
import math
from loop_closure import detect_and_correct_loops, compute_bow_vector
  
FLIP = np.diag([1., -1., -1., 1.])
seq_path = "frames"
 
left_paths = sorted(glob.glob(os.path.join(seq_path, "*.png")))
 
K = np.array([
    [1280.0,    0.0,  960.0],
    [   0.0, 1280.0,  540.0],
    [   0.0,    0.0,    1.0]
], dtype=np.float32)
 
orb = cv2.ORB_create(
    nfeatures=3000,        # Increase from 1000/1500 to 3000
    scaleFactor=1.2,
    nlevels=8,
    edgeThreshold=31,
    patchSize=31
)
bf_cross = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

vocab_file = "orb_vocab.npy"
if not os.path.exists(vocab_file):
    raise FileNotFoundError(f"Missing vocabulary matrix! Please run the training script first.")

print("[VOCAB] loading vocabulary...", flush=True)
vocabulary = np.load(vocab_file)
print(f"[VOCAB] loaded shape={vocabulary.shape}", flush=True)

# BoW vectors are computed manually from ORB descriptors using the saved vocabulary.
slam_map = Map()
 
print("[INIT] reading first image...", flush=True)
img0 = cv2.imread(left_paths[0], cv2.IMREAD_GRAYSCALE)
h, w       = img0.shape[:2]
print("[INIT] extracting ORB from first image...", flush=True)
kp0_l, des0_l = orb.detectAndCompute(img0, None)
print(f"[INIT] frame0 keypoints={len(kp0_l)}", flush=True)
 
T_wc = np.eye(4)
c2w  = np.linalg.inv(T_wc)
bow0 = compute_bow_vector(des0_l, vocabulary)

kf0 = KeyFrame(
    0,
    left_paths[0],
    c2w,
    kp0_l,
    des0_l,
    bow_vector=bow0
)

img1 = cv2.imread(left_paths[1], cv2.IMREAD_GRAYSCALE)
kp1_l, des1_l = orb.detectAndCompute(img1, None)
 
init_matches = filter_matches(bf_cross.match(des0_l, des1_l))
pts0 = np.float32([kp0_l[m.queryIdx].pt for m in init_matches])
pts1 = np.float32([kp1_l[m.trainIdx].pt for m in init_matches])
E, emask = cv2.findEssentialMat(pts0, pts1, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
_, R, t, pmask = cv2.recoverPose(E, pts0, pts1, K)
 
# 1. FORCE A STABLE INITIAL PHYSICAL SCALE (0.25 units baseline step)
initial_scale = 0.25
t_scaled = t.ravel() * initial_scale

# 2. CORRECT TRANSFORMATION LOGIC
# cv2.recoverPose outputs the transformation from frame 0 to frame 1.
# T_1_0 transforms points from World (Frame 0) -> Camera 1
T_1_0 = np.eye(4)
T_1_0[:3, :3] = R
T_1_0[:3, 3]  = t_scaled

# c2w1 is the Camera-to-World matrix for Frame 1 (Inverse of world-to-camera)
c2w1 = np.linalg.inv(T_1_0)

# T_wc1 is the World-to-Camera matrix used by your tracker
T_wc1 = T_1_0.copy() 
 
# 3. CORRECT PROJECTION MATRICES FOR TRIANGULATION
P0 = K @ np.eye(3, 4)
P1 = K @ T_1_0[:3, :] # Maps World (Frame 0) to Camera 1
 
valid  = pmask.ravel() == 255
pts0_u = pts0[valid]
pts1_u = pts1[valid]
init_matches_u = [init_matches[i] for i, v in enumerate(valid) if v]
 
pts4d = cv2.triangulatePoints(P0, P1, pts0_u.T, pts1_u.T)
pts4d /= pts4d[3]
bow1 = compute_bow_vector(des1_l, vocabulary)

kf1 = KeyFrame(
    1,
    left_paths[1],
    c2w1, # Correctly passes the camera position matrix out
    kp1_l,
    des1_l,
    bow_vector=bow1
)
 
for m, pt4d in zip(init_matches_u, pts4d.T):
    # Filter out any points that triangulated behind the camera plane
    if pt4d[2] <= 0:
        continue
    point_id = slam_map.add_point(
        position_w=pt4d[:3],
        descriptor=des0_l[m.queryIdx],
        keyframe_id=kf0.id,
        kp_idx=m.queryIdx,
        uv=kp0_l[m.queryIdx].pt
    )
    kf0.add_landmark(m.queryIdx, point_id)
    kf1.add_landmark(m.trainIdx, point_id)
    slam_map.points[point_id].add_observation(kf1.id, m.trainIdx, kp1_l[m.trainIdx].pt)
 
slam_map.add_keyframe(kf0)
slam_map.add_keyframe(kf1)
 
# Feed the updated non-zero spatial values into the tracking system state variables
T_wc           = T_wc1.copy()
last_good_T_wc = T_wc.copy()
prev_good_T_wc = T_wc.copy() 
last_keyframe  = kf1
last_tracking_ref = kf1
 
frames = [
    {"file_path": os.path.relpath(left_paths[0]), "transform_matrix": (c2w  @ FLIP).tolist()},
    {"file_path": os.path.relpath(left_paths[1]), "transform_matrix": (c2w1 @ FLIP).tolist()},
]
 
tracking_lost_count = 0
MAX_LOST = 30
FRAME_STRIDE = 5
c2w_prev = c2w1.copy()
last_frame_keypoints = kp1_l
last_frame_descriptors = des1_l
prev_R_dbg = T_wc1[:3, :3].copy()
for i in range(2, len(left_paths)):
    if i % FRAME_STRIDE != 0:
        continue
    print(f"\n[FRAME {i}] processing", flush=True)

    img_l = cv2.imread(left_paths[i], cv2.IMREAD_GRAYSCALE)
    if img_l is None:
        continue

    kp_l, des_l = orb.detectAndCompute(img_l, None)
    if des_l is None or len(kp_l) == 0:
        print(f"[{i}] skip: no descriptors", flush=True)
        tracking_lost_count += 1
        if tracking_lost_count > MAX_LOST:
            print(f"[TRACKING LOST] Sustained visibility loss for {tracking_lost_count} frames. Stopping early.", flush=True)
            break
        continue

    # 3.1 Local Feature Map Selection
    local_point_ids = set()
    recent_keyframes = slam_map.keyframes[-10:]
    for kf in recent_keyframes:
        for pid in kf.landmark_for_kp.values():
            if pid in slam_map.points:
                local_point_ids.add(pid)
    
    pnp_pts3d, pnp_pts2d, pnp_index = [], [], []
    matches_to_map = []

    if local_point_ids:
        point_ids = list(local_point_ids)
        desc_map = np.array([slam_map.points[pid].descriptor for pid in point_ids], dtype=np.uint8)

        matches_to_map = filter_matches(
            bf_cross.match(des_l, desc_map),
            max_distance=50
        )

        for m in matches_to_map:
            point_id = point_ids[m.trainIdx]
            if point_id not in slam_map.points:
                continue
            pnp_pts3d.append(slam_map.points[point_id].position_w)
            pnp_pts2d.append(kp_l[m.queryIdx].pt)
            pnp_index.append((m.queryIdx, point_id))

    pnp_pts3d = np.array(pnp_pts3d, dtype=np.float32)
    pnp_pts2d = np.array(pnp_pts2d, dtype=np.float32)

    # 3.2 State Machine Strategy Execution (Strict PnP Map Alignment)
    pnp_success = False
    used_vo_fallback = False
    num_inliers = 0

    if len(pnp_pts3d) >= 8:
        
        T_rel_predicted = last_good_T_wc @ np.linalg.inv(prev_good_T_wc)
        T_wc_predicted = T_rel_predicted @ last_good_T_wc

        rvec_guess, _ = cv2.Rodrigues(T_wc_predicted[:3, :3])
        tvec_guess = T_wc_predicted[:3, 3].reshape(3, 1)

        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            pnp_pts3d,
            pnp_pts2d,
            K,
            np.zeros(4),
            useExtrinsicGuess=True, 
            rvec=rvec_guess,
            tvec=tvec_guess,
            iterationsCount=200,
            reprojectionError=4.0,
            confidence=0.99,
            flags=cv2.SOLVEPNP_EPNP,
        )
        
        if success and inliers is not None and len(inliers) >= 8:
            rvec, tvec = cv2.solvePnPRefineLM(
                pnp_pts3d[inliers.ravel()],
                pnp_pts2d[inliers.ravel()],
                K,
                np.zeros(4),
                rvec,
                tvec,
            )
            num_inliers = len(inliers)
            
        # Strict alignment quality check to prevent low-inlier mathematical stagnation
        if success and num_inliers >= 8 and (num_inliers / max(len(matches_to_map), 1)) > 0.10:

            R, _ = cv2.Rodrigues(rvec)

            T_wc = np.eye(4)
            T_wc[:3, :3] = R
            T_wc[:3, 3] = tvec.ravel()

            c2w = np.linalg.inv(T_wc)

            # ---------- Motion sanity check ----------
            T_rel_check = T_wc @ np.linalg.inv(last_good_T_wc)

            trans_jump = np.linalg.norm(T_rel_check[:3, 3])

            rvec_check, _ = cv2.Rodrigues(T_rel_check[:3, :3])
            rot_jump_deg = np.degrees(np.linalg.norm(rvec_check))

            if trans_jump > 0.5 or rot_jump_deg > 5.0:
                print(
                    f"[{i}] Rejecting PnP: Δt={trans_jump:.3f}, ΔR={rot_jump_deg:.2f}°",
                    flush=True
                )
                pnp_success = False
            else:
                pnp_success = True
                prev_good_T_wc = last_good_T_wc.copy()
                last_good_T_wc = T_wc.copy()
                tracking_lost_count = 0
    
    # 3.3 Robust Visual Odometry Fallback for Custom Footage
    if not pnp_success and last_frame_descriptors is not None:
        vo_matches = filter_matches(
            bf_cross.match(last_frame_descriptors, des_l),
            max_distance=50
        )

        if len(vo_matches) >= 8:
            pts_prev = np.float32([last_frame_keypoints[m.queryIdx].pt for m in vo_matches])
            pts_curr = np.float32([kp_l[m.trainIdx].pt for m in vo_matches])

            E, emask = cv2.findEssentialMat(
                pts_prev,
                pts_curr,
                K,
                method=cv2.RANSAC,
                prob=0.999,
                threshold=1.0
            )

            if E is not None and E.shape == (3, 3):
                _, R_rel, t_rel, pmask = cv2.recoverPose(
                    E,
                    pts_prev,
                    pts_curr,
                    K,
                    mask=emask
                )
                rvec, _ = cv2.Rodrigues(R_rel)
                rot_deg = np.degrees(np.linalg.norm(rvec))
                if rot_deg > 10:
                    print(f"[{i}] VO rejected: {rot_deg:.2f}° rotation", flush=True)
                else:
                # --- CUSTOM FOOTAGE VELOCITY REGULARIZER ---
                    pixel_displacements = np.linalg.norm(pts_curr - pts_prev, axis=1)
                    mean_flow = float(np.mean(pixel_displacements)) if len(pixel_displacements) > 0 else 1.0
                    
                    if len(slam_map.keyframes) >= 2:
                        kf_curr = slam_map.keyframes[-1]
                        kf_prev = slam_map.keyframes[-2]
                        
                        last_dist = float(np.linalg.norm(kf_curr.pose_c2w[:3, 3] - kf_prev.pose_c2w[:3, 3]))
                        frame_gap = max(kf_curr.id - kf_prev.id, 1)
                        historical_step = last_dist / frame_gap
                        
                        if mean_flow < 2.0: 
                            scale = historical_step * 0.5 # Camera slowing down
                        else:
                            scale = historical_step # Maintain constant velocity assumption
                    else:
                        scale = 0.25 # Initial frame unit baseline step
                    
                    scale = np.clip(scale, 0.05, 0.50) # Safe tracking speed corridor boundaries
                    print(f"[{i}] VO Fallback Active. Scale applied: {scale:.3f}", flush=True)
                    
                    T_rel = np.eye(4)
                    T_rel[:3, :3] = R_rel
                    T_rel[:3, 3] = t_rel.ravel() * scale

                    T_wc_prev = np.linalg.inv(c2w_prev)

                    T_wc = T_rel @ T_wc_prev
                    c2w = np.linalg.inv(T_wc)
                    prev_good_T_wc = last_good_T_wc.copy()  
                    last_good_T_wc = T_wc.copy()
                    used_vo_fallback = True
                    tracking_lost_count += 1

    # Absolute catastrophic tracking blackout handling
    if not pnp_success and not used_vo_fallback:
        tracking_lost_count += 1
        print(f"[{i}] tracking failed; skipping frame", flush=True)

        if tracking_lost_count > MAX_LOST:
            print(f"[TRACKING LOST] Sustained visibility loss for {tracking_lost_count} frames. Stopping early.", flush=True)
            break

        continue

    # Absolute loop exit condition check
    if tracking_lost_count > MAX_LOST:
        print(f"[TRACKING LOST] Sustained visibility loss for {tracking_lost_count} frames. Stopping early.", flush=True)
        break

    # ============================================================
    # 4. INSTANTIATE CORE CONTAINER UNCONDITIONAL TO SAFETY NETS
    # ============================================================
    current_kf = KeyFrame(i, left_paths[i], c2w, kp_l, des_l)
    current_kf.bow_vector = compute_bow_vector(des_l, vocabulary)

    if pnp_success:
        for inlier_idx in inliers.ravel():
            kp_idx, point_id = pnp_index[inlier_idx]
            current_kf.add_landmark(kp_idx, point_id)

    tracking_ratio = 0.0
    if pnp_success and inliers is not None:
        tracking_ratio = len(inliers) / max(len(kp_l), 1)

    T_wc_last_kf = np.linalg.inv(last_keyframe.pose_c2w)
    T_rel_since_kf = T_wc @ np.linalg.inv(T_wc_last_kf)
    translation_since_kf = float(np.linalg.norm(T_rel_since_kf[:3, 3]))

    rvec_since_kf, _ = cv2.Rodrigues(T_rel_since_kf[:3, :3])
    rot_deg_since_kf = math.degrees(float(np.linalg.norm(rvec_since_kf)))

    MIN_TRANSLATION = 0.01   # tune to your scene's units (initial_scale=0.25 baseline)
    MIN_ROT_DEG = 0.5

    has_enough_motion = translation_since_kf >= MIN_TRANSLATION

    MIN_KF_GAP = 3
    should_add_kf = (
        has_enough_motion
        and (i - last_keyframe.id >= MIN_KF_GAP)
        and (
            pnp_success
            or used_vo_fallback
        )
    )

    # ============================================================
    # 5. KEYFRAME PROMOTION & BACKEND GRAPH MAINTENANCE
    # ============================================================
    if should_add_kf:
        print(f"[{i}] adding keyframe", flush=True)

        if pnp_success:
            for kp_idx, point_id in current_kf.landmark_for_kp.items():
                if point_id in slam_map.points:
                    slam_map.points[point_id].add_observation(i, kp_idx, kp_l[kp_idx].pt)

        new_points = triangulate_between_keyframes(
            last_keyframe, kp_l, des_l, T_wc, K, bf_cross
        )

        for prev_kp_idx, curr_kp_idx, position_w, descriptor in new_points:
            if curr_kp_idx in current_kf.landmark_for_kp:
                continue

            point_id = slam_map.add_point(
                position_w=position_w,
                descriptor=descriptor,
                keyframe_id=current_kf.id,
                kp_idx=curr_kp_idx,
                uv=kp_l[curr_kp_idx].pt
            )

            current_kf.add_landmark(curr_kp_idx, point_id)
            last_keyframe.add_landmark(prev_kp_idx, point_id)

            slam_map.points[point_id].add_observation(last_keyframe.id, prev_kp_idx, last_keyframe.keypoints[prev_kp_idx].pt)
            slam_map.points[point_id].add_observation(current_kf.id, curr_kp_idx, kp_l[curr_kp_idx].pt)

        slam_map.add_keyframe(current_kf)

        if len(slam_map.keyframes) % 10 == 0:
            local_bundle_adjustment(slam_map, K, window_size=3)

        loop_closed = detect_and_correct_loops(slam_map, current_kf, K, bf_cross)

        if loop_closed:
            c2w = current_kf.pose_c2w
            T_wc = np.linalg.inv(c2w)
            prev_good_T_wc = T_wc.copy()
            last_good_T_wc = T_wc.copy()

        last_keyframe = current_kf

    # Move descriptor arrays and absolute matrices forward frame-to-frame
    last_frame_keypoints = kp_l
    last_frame_descriptors = des_l
    c2w_prev = c2w.copy()

    # ============================================================
    # 6. EXPORT METRICS & POSE STORAGE
    # ============================================================
    frames.append({
        "file_path": os.path.relpath(left_paths[i]),
        "transform_matrix": (c2w @ FLIP).tolist()
    })

    # if i % 20 == 0:
    #     removed = slam_map.cull_bad_points(i)
    #     print(f"[{i}] culled {removed} bad points, remaining={len(slam_map.points)}", flush=True)

    # --- rotation-angle logging (isolates rotation-only motion from translation) ---
    rvec_dbg, _ = cv2.Rodrigues(T_wc[:3, :3])
    rot_deg = math.degrees(float(np.linalg.norm(rvec_dbg)))

    # frame-to-frame relative rotation, in case absolute angle wraps/stays flat

        
    R_curr_dbg = T_wc[:3, :3]
    R_rel_dbg = R_curr_dbg @ prev_R_dbg.T
    rvec_rel_dbg, _ = cv2.Rodrigues(R_rel_dbg)
    rel_rot_deg = math.degrees(float(np.linalg.norm(rvec_rel_dbg)))
    prev_R_dbg = R_curr_dbg.copy()

    print(
        f"[{i}] "
        f"map_matches={len(matches_to_map)}, "
        f"pnp_success={pnp_success}, "
        f"vo_fallback={used_vo_fallback}, "
        f"ratio={tracking_ratio:.2f}, "
        f"map={len(slam_map.points)}, "
        f"pos={c2w[:3, 3].round(3)}, "
        f"rot_deg={rot_deg:.5f}, "
        f"rel_rot_deg={rel_rot_deg:.5f}",
        flush=True
    )

transforms = {
    "camera_model": "OPENCV",
    "fl_x": float(K[0, 0]), "fl_y": float(K[1, 1]),
    "cx":   float(K[0, 2]), "cy":   float(K[1, 2]),
    "w": int(w), "h": int(h),
    "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
    "frames": frames,
}
with open("transforms.json", "w") as f:
    json.dump(transforms, f, indent=2)
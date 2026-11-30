import cv2
import numpy as np 
from scipy.optimize import least_squares


class MapPoint:
    def __init__(self, point_id, position_w, descriptor, created_frame):
        self.id = point_id
        self.position_w = position_w
        self.descriptor = descriptor.copy()
        self.created_frame = created_frame
        self.observations = []

    def add_observation(self, keyframe_id, kp_idx, uv):
        self.observations.append((keyframe_id, kp_idx, uv))


class KeyFrame:
    def __init__(self, frame_id, file_path, pose_c2w, keypoints, descriptors, bow_vector=None):
        self.id = frame_id
        self.file_path = file_path
        self.pose_c2w = pose_c2w.copy()
        self.keypoints = keypoints
        self.descriptors = descriptors
        self.landmark_for_kp = {}
        self.bow_vector = bow_vector

    def add_landmark(self, kp_idx, point_id):
        self.landmark_for_kp[kp_idx] = point_id


class Map:
    def __init__(self):
        self.keyframes = []
        self.points = {}
        self.next_point_id = 0
        self._desc_cache = ([], None)
        self._dirty = True
        

    def add_keyframe(self, keyframe):
        self.keyframes.append(keyframe)

    def add_point(self, position_w, descriptor, keyframe_id, kp_idx, uv):
        point_id = self.next_point_id

        point = MapPoint(
            point_id,
            position_w,
            descriptor,
            keyframe_id
        )

        point.add_observation(keyframe_id, kp_idx, uv)

        self.points[point_id] = point
        self.next_point_id += 1
        self._dirty = True
        return point_id
    
    def cull_bad_points(self, current_frame_id, min_age=15):
        to_remove = []
        
        recent_kf_ids = [kf.id for kf in self.keyframes[-5:]] if self.keyframes else []

        for pid, mp in self.points.items():
            age = current_frame_id - mp.created_frame
            
        
            if age < min_age:
                continue

            num_obs = len(mp.observations)
            
        
            if num_obs <= 2:
                to_remove.append(pid)
                continue

    
            obs_kf_ids = [obs[0] for obs in mp.observations]
            has_recent_activity = any(kf_id in obs_kf_ids for kf_id in recent_kf_ids)
            
            if age > 60 and not has_recent_activity:
                to_remove.append(pid)
                continue

        # Safely purge from map dictionary
        for pid in to_remove:
        
            for kf in self.keyframes:
            
                corrupted_keys = [k for k, v in kf.landmark_for_kp.items() if v == pid]
                for k in corrupted_keys:
                    del kf.landmark_for_kp[k]
            
            del self.points[pid]

        if len(to_remove) > 0:
            self._dirty = True
            
        return len(to_remove)
        


def cam_to_world(point_cam, c2w):
    point_h = np.array([point_cam[0], point_cam[1], point_cam[2], 1.0])
    point_w = c2w @ point_h
    return point_w[:3] / point_w[3]

def get_descriptors(slam_map):
    if slam_map._dirty:
        if not slam_map.points:
            slam_map._desc_cache = ([], None)
        else:
            ids = list(slam_map.points.keys())
            descs = np.array([slam_map.points[pid].descriptor for pid in ids], dtype=np.uint8)
            slam_map._desc_cache = (ids, descs)
        slam_map._dirty = False
    return slam_map._desc_cache

def filter_matches(matches, max_distance=50):
    matches = sorted(matches, key=lambda m: m.distance)
    return [m for m in matches if m.distance < max_distance]

def triangulate_between_keyframes(kf_prev, kp_curr, des_curr, T_wc_curr, K, bf_cross):
    T_prev = np.linalg.inv(kf_prev.pose_c2w)
    T_curr = T_wc_curr

    P_prev = K @ T_prev[:3, :]
    P_curr = K @ T_curr[:3, :]

    matches = filter_matches(
        bf_cross.match(kf_prev.descriptors, des_curr),
        max_distance=40
    )

    if len(matches) < 8:
        return []

    pts_prev = np.float32([kf_prev.keypoints[m.queryIdx].pt for m in matches])
    pts_curr = np.float32([kp_curr[m.trainIdx].pt for m in matches])

    pts4d = cv2.triangulatePoints(P_prev, P_curr, pts_prev.T, pts_curr.T)
    pts4d /= pts4d[3]

    results = []

    for m, pt4d in zip(matches, pts4d.T):
        prev_kp_idx = m.queryIdx
        curr_kp_idx = m.trainIdx

        X = pt4d[:3]
        X_h = np.array([X[0], X[1], X[2], 1.0])

        z_prev = (T_prev @ X_h)[2]
        z_curr = (T_curr @ X_h)[2]

        if z_prev <= 0 or z_curr <= 0:
            continue

        x_prev = P_prev @ X_h
        x_curr = P_curr @ X_h

        x_prev = x_prev[:2] / x_prev[2]
        x_curr = x_curr[:2] / x_curr[2]

        err_prev = np.linalg.norm(x_prev - kf_prev.keypoints[prev_kp_idx].pt)
        err_curr = np.linalg.norm(x_curr - kp_curr[curr_kp_idx].pt)

        if err_prev > 3.0 or err_curr > 3.0:
            continue

        parallax = np.linalg.norm(
            np.array(kf_prev.keypoints[prev_kp_idx].pt) -
            np.array(kp_curr[curr_kp_idx].pt)
        )

        if parallax < 8.0:
            continue
        if X[2] < 0.05 or X[2] > 20.0:
            continue

        results.append(
            (prev_kp_idx, curr_kp_idx, X, des_curr[curr_kp_idx])
        )

    results = sorted(results, key=lambda r: r[2][2])
    return results[:300]

def project_point(K, T_wc, X_w):
    X_h = np.array([X_w[0], X_w[1], X_w[2], 1.0])
    X_c = T_wc @ X_h
    if X_c[2] <= 1e-6:
        return None
    u = K[0, 0] * X_c[0] / X_c[2] + K[0, 2]
    v = K[1, 1] * X_c[1] / X_c[2] + K[1, 2]
    return np.array([u, v])

def local_bundle_adjustment(slam_map, K, window_size=5):
    if len(slam_map.keyframes) < 2:
        return

    active_kfs = slam_map.keyframes[-window_size:]
    fixed_kf = active_kfs[0]     # The first frame in the window is fully anchored
    moving_kfs = active_kfs[1:]  # Only these frames change variables
    
    active_point_ids = set()
    for kf in active_kfs:
        for pid in kf.landmark_for_kp.values():
            if pid in slam_map.points:
                active_point_ids.add(pid)
    active_point_ids = list(active_point_ids)

    MAX_BA_POINTS = 300
    if len(active_point_ids) > MAX_BA_POINTS:
        active_point_ids = active_point_ids[:MAX_BA_POINTS]

    # Save the static anchor pose values so we can query them inside the residuals
    T_fixed_wc = np.linalg.inv(fixed_kf.pose_c2w)
    rvec_fixed, _ = cv2.Rodrigues(T_fixed_wc[:3, :3])
    tvec_fixed = T_fixed_wc[:3, 3]

    moving_kf_id_to_idx = {kf.id: idx for idx, kf in enumerate(moving_kfs)}
    pid_to_idx = {pid: idx for idx, pid in enumerate(active_point_ids)}

    # Pack parameters: EXCLUDE the fixed frame camera variables entirely from x0
    x0 = []
    for kf in moving_kfs:
        T_wc = np.linalg.inv(kf.pose_c2w)
        rvec, _ = cv2.Rodrigues(T_wc[:3, :3])
        tvec = T_wc[:3, 3]
        x0.extend(rvec.ravel())
        x0.extend(tvec.ravel())

    for pid in active_point_ids:
        x0.extend(slam_map.points[pid].position_w)
    
    x0 = np.array(x0, dtype=np.float64)

    observations = [] 
    for kf in active_kfs:
        for kp_idx, pid in kf.landmark_for_kp.items():
            if pid in pid_to_idx:
                pt_idx = pid_to_idx[pid]
                uv = kf.keypoints[kp_idx].pt
                observations.append((kf.id, pt_idx, np.array(uv)))

    if not observations:
        return

    def residuals(params):
        num_moving_kfs = len(moving_kfs)
        cams = params[:num_moving_kfs * 6].reshape((num_moving_kfs, 6))
        pts = params[num_moving_kfs * 6:].reshape((len(active_point_ids), 3))

        res = []
        for kf_id, pt_idx, uv_target in observations:
            X_w = pts[pt_idx]

            if kf_id == fixed_kf.id:
                rvec = rvec_fixed
                tvec = tvec_fixed
            else:
                moving_idx = moving_kf_id_to_idx[kf_id]
                rvec = cams[moving_idx, :3]
                tvec = cams[moving_idx, 3:]
            
            R, _ = cv2.Rodrigues(rvec)
            X_c = R @ X_w + tvec
            if X_c[2] <= 1e-6:
                res.extend([1e4, 1e4]) 
                continue

            u = K[0, 0] * X_c[0] / X_c[2] + K[0, 2]
            v = K[1, 1] * X_c[1] / X_c[2] + K[1, 2]
            
            res.extend([u - uv_target[0], v - uv_target[1]])
        
        return np.array(res, dtype=np.float64)

    print(f"[BA] Optimizing {len(moving_kfs)} moving cams, {len(active_point_ids)} points.", flush=True)
    
    result = least_squares(
        residuals,
        x0,
        method="trf",
        loss="huber",
        f_scale=3.0,
        max_nfev=5,
        verbose=0
    )

    # Unpack updated parameters safely back into only the moving keyframes
    optimized_params = result.x
    num_moving_kfs = len(moving_kfs)
    cams_opt = optimized_params[:num_moving_kfs * 6].reshape((num_moving_kfs, 6))
    
    for idx, kf in enumerate(moving_kfs):
        rvec = cams_opt[idx, :3]
        tvec = cams_opt[idx, 3:]    
        R, _ = cv2.Rodrigues(rvec)
        T_wc = np.eye(4)
        T_wc[:3, :3] = R
        T_wc[:3, 3] = tvec
        kf.pose_c2w = np.linalg.inv(T_wc)

    # Unpack updated 3D coordinates back into map landmarks
    pts_opt = optimized_params[num_moving_kfs * 6:].reshape((len(active_point_ids), 3))
    for pid, idx in pid_to_idx.items():
        slam_map.points[pid].position_w = pts_opt[idx]
def estimate_vo_scale(last_keyframe, slam_map, vo_matches, pmask, R_rel, t_rel, K):
    T_rel_unit = np.eye(4)
    T_rel_unit[:3, :3] = R_rel
    T_rel_unit[:3, 3] = t_rel.ravel()

    T_wc_prev = np.linalg.inv(last_keyframe.pose_c2w)
    
    ratios = []
    valid = pmask.ravel() == 255

    for idx, m in enumerate(vo_matches):
        if not valid[idx]:
            continue
        if m.queryIdx not in last_keyframe.landmark_for_kp:
            continue
            
        pid = last_keyframe.landmark_for_kp[m.queryIdx]
        if pid not in slam_map.points:
            continue
            
        # Get absolute map depth relative to previous frame
        X_w = slam_map.points[pid].position_w
        X_h = np.append(X_w, 1.0)
        depth_known = (T_wc_prev @ X_h)[2]
        if depth_known <= 0.01:
            continue

        # Compute unscaled camera depth from relative transformation
        X_c_prev = T_wc_prev @ X_h
        X_c_curr_unit = T_rel_unit @ X_c_prev
        depth_unit = X_c_curr_unit[2]
        
        # Scale factor = known absolute depth / unscaled relative depth
        if depth_unit > 0.01:
            ratios.append(depth_known / depth_unit)

    if len(ratios) < 5:
        return None  # Not enough valid geometry to trust scale recovery
        
    return float(np.median(ratios))
import cv2
import numpy as np 
import os 
import glob
import json

FLIP = np.diag([1., -1., -1., 1.])
class MapPoint:
    def __init__(self, point_id, position_w, descriptor):
        self.id = point_id
        self.position_w = position_w
        self.descriptor = descriptor.copy()
        self.observations = []

    def add_observation(self, keyframe_id, kp_idx, uv):
        self.observations.append((keyframe_id, kp_idx, uv))


class KeyFrame:
    def __init__(self, frame_id, file_path, pose_c2w, keypoints, descriptors):
        self.id = frame_id
        self.file_path = file_path
        self.pose_c2w = pose_c2w.copy()
        self.keypoints = keypoints
        self.descriptors = descriptors
        self.landmark_for_kp = {}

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
        self.next_point_id += 1

        point = MapPoint(point_id, position_w, descriptor)
        point.add_observation(keyframe_id, kp_idx, uv)

        self.points[point_id] = point
        self._dirty = True
        return point_id
    
    def cull_bad_points(self):
        to_remove = [pid for pid, mp in self.points.items() if len(mp.observations) < 2]
        for pid in to_remove:
            del self.points[pid]
        self._dirty = True
        return len(to_remove)
    
def triangulate_stereo(kp_l, des_l, kp_r, des_r, matches, K, baseline):
    points_cam = {}
    for m in matches:
        pt_l = kp_l[m.queryIdx].pt
        pt_r = kp_r[m.trainIdx].pt
        dy = abs(pt_l[1] - pt_r[1])
        disparity = pt_l[0] - pt_r[0]
        if dy < 1.5 and 1.0 < disparity < 96.0:
            z = K[0, 0] * baseline / disparity
            x = (pt_l[0] - K[0, 2]) * z / K[0, 0]
            y = (pt_l[1] - K[1, 2]) * z / K[1, 1]
            points_cam[m.queryIdx] = np.array([x, y, z], dtype=np.float64)
    return points_cam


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
seq_path = "00"

left_dir = os.path.join(seq_path, "image_0")

right_dir = os.path.join(seq_path, "image_1")

left_paths = sorted(glob.glob(os.path.join(left_dir, "*.png")))

right_paths = sorted(glob.glob(os.path.join(right_dir, "*.png")))

K = np.array([
    [718.856, 0.0, 607.1928],
    [0.0, 718.856, 185.2157],
    [0.0, 0.0, 1.0]
], dtype=np.float64)

baseline = 0.537
orb = cv2.ORB_create(nfeatures=2000)
bf_cross = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
bf_knn = cv2.BFMatcher(cv2.NORM_HAMMING)
slam_map = Map()
img0 = cv2.imread(left_paths[0], cv2.IMREAD_GRAYSCALE)
img0_r = cv2.imread(right_paths[0], cv2.IMREAD_GRAYSCALE)
h, w = img0.shape[:2]
kp0_l, des0_l = orb.detectAndCompute(img0, None)
kp0_r, des0_r = orb.detectAndCompute(img0_r, None)
T_wc = np.eye(4)
c2w = np.linalg.inv(T_wc)
kf0 = KeyFrame(
    frame_id=0,
    file_path=left_paths[0],
    pose_c2w=c2w.copy(),
    keypoints=kp0_l,
    descriptors=des0_l
)
stereo_matches = filter_matches(
    bf_cross.match(des0_l, des0_r),
    max_distance=50
)
points_cam = triangulate_stereo(kp0_l, des0_l, kp0_r, des0_r, stereo_matches, K, baseline)

for kp_idx, point_cam in points_cam.items():
    point_w = cam_to_world(point_cam, c2w)
    point_id = slam_map.add_point(
        position_w=point_w,
        descriptor=des0_l[kp_idx],
        keyframe_id=kf0.id,
        kp_idx=kp_idx,
        uv=kp0_l[kp_idx].pt
    )
    kf0.add_landmark(kp_idx, point_id)
slam_map.add_keyframe(kf0)
frames = [{
    "file_path": left_paths[0],
    "transform_matrix": (c2w @ FLIP).tolist()
}]
last_keyframe = kf0
last_good_T_wc = T_wc.copy()
for i in range(1, len(left_paths)):
    img_l = cv2.imread(left_paths[i], cv2.IMREAD_GRAYSCALE)
    img_r = cv2.imread(right_paths[i], cv2.IMREAD_GRAYSCALE)
    kp_l, des_l = orb.detectAndCompute(img_l, None)
    kp_r, des_r = orb.detectAndCompute(img_r, None)
    point_ids, desc_map = get_descriptors(slam_map)
    matches_to_map = filter_matches(
        bf_cross.match(des_l, desc_map),
        max_distance=50
    )

    pnp_pts3d = []
    pnp_pts2d = []
    pnp_index = []   # (kp_idx_in_curr_frame, point_id)

    for m in matches_to_map:
        point_id = point_ids[m.trainIdx]
        pnp_pts3d.append(slam_map.points[point_id].position_w)
        pnp_pts2d.append(kp_l[m.queryIdx].pt)
        pnp_index.append((m.queryIdx, point_id))

    pnp_pts3d = np.array(pnp_pts3d, dtype=np.float64)
    pnp_pts2d = np.array(pnp_pts2d, dtype=np.float64)

    if len(pnp_pts3d) < 8:
        print(f"[{i}] map sparse ({len(pnp_pts3d)}), falling back to VO")
        vo_matches = filter_matches(bf_cross.match(last_keyframe.descriptors, des_l))
        pnp_pts3d, pnp_pts2d, pnp_index = [], [], []
        for m in vo_matches:
            if m.queryIdx not in last_keyframe.landmark_for_kp:
                continue
            pid = last_keyframe.landmark_for_kp[m.queryIdx]
            if pid not in slam_map.points:
                continue
            pnp_pts3d.append(slam_map.points[pid].position_w)
            pnp_pts2d.append(kp_l[m.trainIdx].pt)
            pnp_index.append((m.trainIdx, pid))
        pnp_pts3d = np.array(pnp_pts3d, dtype=np.float64)
        pnp_pts2d = np.array(pnp_pts2d, dtype=np.float64)
        if len(pnp_pts3d) < 8:
            print(f"[{i}] skip: VO fallback also failed"); continue
    
    rvec_guess, _ = cv2.Rodrigues(last_good_T_wc[:3, :3])
    tvec_guess = last_good_T_wc[:3, 3].reshape(3, 1)

    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        pnp_pts3d,
        pnp_pts2d,
        K,
        distCoeffs=np.zeros(4),
        rvec=rvec_guess,
        tvec=tvec_guess,
        useExtrinsicGuess=True,
        iterationsCount=300,
        reprojectionError=3.0,
        confidence=0.999,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success or inliers is None or len(inliers) < 20:
        print(f"Skipping {i}: weak PnP")
        continue

    R, _ = cv2.Rodrigues(rvec)

    T_wc = np.eye(4)
    T_wc[:3, :3] = R
    T_wc[:3, 3] = tvec.ravel()

    last_good_T_wc = T_wc.copy()

    c2w = np.linalg.inv(T_wc)
    
    current_kf = KeyFrame(
        frame_id=i,
        file_path=left_paths[i],
        pose_c2w=c2w,
        keypoints=kp_l,
        descriptors=des_l
    )
  
    for inlier_idx in inliers.ravel():
        kp_idx, point_id = pnp_index[inlier_idx]
        current_kf.add_landmark(kp_idx, point_id)
    tracking_ratio = len(inliers) / max(len(kp_l), 1)
    should_add_keyframe = tracking_ratio < 0.3 or i - last_keyframe.id >= 10

    if should_add_keyframe:
        for kp_idx, point_id in current_kf.landmark_for_kp.items():
            slam_map.points[point_id].add_observation(
                current_kf.id,
                kp_idx,
                kp_l[kp_idx].pt
            )

        stereo_matches = filter_matches(
            bf_cross.match(des_l, des_r),
            max_distance=50
        )

        points_cam = triangulate_stereo(
            kp_l, des_l,
            kp_r, des_r,
            stereo_matches,
            K,
            baseline
        )

        for kp_idx, point_cam in points_cam.items():
            if kp_idx in current_kf.landmark_for_kp:
                continue

            point_w = cam_to_world(point_cam, c2w)

            point_id = slam_map.add_point(
                position_w=point_w,
                descriptor=des_l[kp_idx],
                keyframe_id=current_kf.id,
                kp_idx=kp_idx,
                uv=kp_l[kp_idx].pt
            )

            current_kf.add_landmark(kp_idx, point_id)

        slam_map.add_keyframe(current_kf)
        last_keyframe = current_kf

    frames.append({
        "file_path": left_paths[i],
        "transform_matrix": (c2w @ FLIP).tolist()
    })
    if i % 20 == 0:
        removed = slam_map.cull_bad_points()
        print(f"[{i}] culled {removed} bad points, remaining={len(slam_map.points)}")

    print(
        f"Frame {i}: "
        f"map_matches={len(matches_to_map)}, "
        f"inliers={len(inliers)}, "
        f"map_points={len(slam_map.points)}, "
        f"position={c2w[:3, 3]}"
    )




transforms = {
    "camera_model": "OPENCV",
    "fl_x": float(K[0, 0]),
    "fl_y": float(K[1, 1]),
    "cx": float(K[0, 2]),
    "cy": float(K[1, 2]),
    "w": int(w),
    "h": int(h),
    "k1": 0.0,
    "k2": 0.0,
    "p1": 0.0,
    "p2": 0.0,
    "frames": frames
}
with open("transforms.json", "w") as f:
    json.dump(transforms, f, indent=2) 
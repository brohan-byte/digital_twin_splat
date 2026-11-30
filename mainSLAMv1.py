from monoSLAM import *
import cv2
import numpy as np 
import os 
import glob
import json
from loop_closurev1 import detect_and_correct_loops, compute_bow_vector

  
FLIP = np.diag([1., -1., -1., 1.])
seq_path = "00"
 
left_dir   = os.path.join(seq_path, "image_0")
left_paths = sorted(glob.glob(os.path.join(left_dir, "*.png")))
 
K = np.array([
    [718.856, 0.0,     607.1928],
    [0.0,     718.856, 185.2157],
    [0.0,     0.0,     1.0     ],
], dtype=np.float64)
 
orb      = cv2.ORB_create(nfeatures=2000)
bf_cross = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

vocab_file = "orb_vocab.npy"
if not os.path.exists(vocab_file):
    raise FileNotFoundError(f"Missing vocabulary matrix! Please run the training script first.")

vocabulary = np.load(vocab_file)

bow_extractor = cv2.BOWImgDescriptorExtractor(orb, cv2.BFMatcher(cv2.NORM_L2))
bow_extractor.setVocabulary(vocabulary)
slam_map = Map()
 
img0       = cv2.imread(left_paths[0], cv2.IMREAD_GRAYSCALE)
h, w       = img0.shape[:2]
kp0_l, des0_l = orb.detectAndCompute(img0, None)
 
T_wc = np.eye(4)
c2w  = np.linalg.inv(T_wc)
bow0 = compute_bow_vector(des0_l, bow_extractor)

kf0 = KeyFrame(
    0,
    left_paths[0],
    c2w,
    kp0_l,
    des0_l,
    bow_vector=bow0
)

img1          = cv2.imread(left_paths[1], cv2.IMREAD_GRAYSCALE)
kp1_l, des1_l = orb.detectAndCompute(img1, None)
 
init_matches = filter_matches(bf_cross.match(des0_l, des1_l))
pts0 = np.float32([kp0_l[m.queryIdx].pt for m in init_matches])
pts1 = np.float32([kp1_l[m.trainIdx].pt for m in init_matches])
 
E, emask = cv2.findEssentialMat(pts0, pts1, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
_, R, t, pmask = cv2.recoverPose(E, pts0, pts1, K)
 
T_wc1 = np.eye(4)
T_wc1[:3, :3] = R
T_wc1[:3, 3]  = t.ravel()
c2w1 = np.linalg.inv(T_wc1)
 
P0   = K @ np.eye(3, 4)
P1   = K @ T_wc1[:3, :]
 
valid        = pmask.ravel() == 255
pts0_u       = pts0[valid]
pts1_u       = pts1[valid]
init_matches_u = [init_matches[i] for i, v in enumerate(valid) if v]
 
pts4d = cv2.triangulatePoints(P0, P1, pts0_u.T, pts1_u.T)
pts4d /= pts4d[3]
bow1 = compute_bow_vector(des1_l, bow_extractor)

kf1 = KeyFrame(
    1,
    left_paths[1],
    c2w1,
    kp1_l,
    des1_l,
    bow_vector=bow1
)
 
for m, pt4d in zip(init_matches_u, pts4d.T):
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
 
T_wc           = T_wc1.copy()
last_good_T_wc = T_wc.copy()
last_keyframe  = kf1
 
frames = [
    {"file_path": os.path.relpath(left_paths[0]), "transform_matrix": (c2w  @ FLIP).tolist()},
    {"file_path": os.path.relpath(left_paths[1]), "transform_matrix": (c2w1 @ FLIP).tolist()},
]
 

 
for i in range(2, len(left_paths)):
    img_l         = cv2.imread(left_paths[i], cv2.IMREAD_GRAYSCALE)
    kp_l, des_l   = orb.detectAndCompute(img_l, None)
 
    if des_l is None:
        print(f"[{i}] skip: no descriptors"); continue
 
    point_ids, desc_map = get_descriptors(slam_map)
 
    pnp_pts3d, pnp_pts2d, pnp_index = [], [], []
 
    if desc_map is not None:
        matches_to_map = filter_matches(bf_cross.match(des_l, desc_map))
        for m in matches_to_map:
            point_id = point_ids[m.trainIdx]
            pnp_pts3d.append(slam_map.points[point_id].position_w)
            pnp_pts2d.append(kp_l[m.queryIdx].pt)
            pnp_index.append((m.queryIdx, point_id))
    else:
        matches_to_map = []
 
    pnp_pts3d = np.array(pnp_pts3d, dtype=np.float64)
    pnp_pts2d = np.array(pnp_pts2d, dtype=np.float64)
 
    if len(pnp_pts3d) < 8:
        print(f"[{i}] map sparse ({len(pnp_pts3d)}), falling back to VO")
        vo_matches    = filter_matches(bf_cross.match(last_keyframe.descriptors, des_l))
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
    tvec_guess    = last_good_T_wc[:3, 3].reshape(3, 1)
 
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        pnp_pts3d, pnp_pts2d, K, np.zeros(4),
        rvec=rvec_guess, tvec=tvec_guess, useExtrinsicGuess=True,
        iterationsCount=300, reprojectionError=3.0, confidence=0.999,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
 
    if not success or inliers is None or len(inliers) < 20:
        print(f"[{i}] skip: weak PnP"); continue
 
    R, _ = cv2.Rodrigues(rvec)
    T_wc = np.eye(4)
    T_wc[:3, :3] = R
    T_wc[:3, 3]  = tvec.ravel()
    last_good_T_wc = T_wc.copy()
    c2w = np.linalg.inv(T_wc)
 
    bow_i = compute_bow_vector(des_l, bow_extractor)

    current_kf = KeyFrame(
        i,
        left_paths[i],
        c2w,
        kp_l,
        des_l,
        bow_vector=bow_i
    )
 
    for inlier_idx in inliers.ravel():
        kp_idx, point_id = pnp_index[inlier_idx]
        current_kf.add_landmark(kp_idx, point_id)
 
    tracking_ratio  = len(inliers) / max(len(kp_l), 1)
    should_add_kf   = tracking_ratio < 0.3 or i - last_keyframe.id >= 10
 
    if should_add_kf:

        for kp_idx, point_id in current_kf.landmark_for_kp.items():
            slam_map.points[point_id].add_observation(
                i,
                kp_idx,
                kp_l[kp_idx].pt
            )

        new_points = triangulate_between_keyframes(
            last_keyframe,
            kp_l,
            des_l,
            T_wc,
            K,
            bf_cross
        )

        for kp_idx, position_w, descriptor in new_points:
            if kp_idx in current_kf.landmark_for_kp:
                continue

            point_id = slam_map.add_point(
                position_w=position_w,
                descriptor=descriptor,
                keyframe_id=current_kf.id,
                kp_idx=kp_idx,
                uv=kp_l[kp_idx].pt
            )

            current_kf.add_landmark(kp_idx, point_id)

        slam_map.add_keyframe(current_kf)

        local_bundle_adjustment(slam_map, K, window_size=6)

        loop_closed = detect_and_correct_loops(
            slam_map,
            current_kf,
            K,
            bf_cross
        )

        if loop_closed:
            c2w = current_kf.pose_c2w
            T_wc = np.linalg.inv(c2w)
            last_good_T_wc = T_wc.copy()

        last_keyframe = current_kf
 
    frames.append({
        "file_path": os.path.relpath(left_paths[i]),
        "transform_matrix": (c2w @ FLIP).tolist()
    })
 
    if i % 20 == 0:
        removed = slam_map.cull_bad_points()
        print(f"[{i}] culled {removed} bad points, remaining={len(slam_map.points)}")
 
    print(
        f"[{i}] "
        f"map_matches={len(matches_to_map)}, "
        f"inliers={len(inliers)}, "
        f"ratio={tracking_ratio:.2f}, "
        f"map={len(slam_map.points)}, "
        f"pos={c2w[:3,3].round(2)}"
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
 
 
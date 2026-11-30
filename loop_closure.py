import cv2
import numpy as np
from scipy.optimize import least_squares

from monoSLAM import filter_matches, local_bundle_adjustment
from scipy.sparse import lil_matrix

def build_jac_sparsity(num_kfs, edges):
    n_params = num_kfs * 6
    n_res = 6 + len(edges) * 6  # anchor residual + 6 per edge
    S = lil_matrix((n_res, n_params), dtype=bool)

    S[0:6, 0:6] = True  # anchor term depends only on kf 0

    row = 6
    for from_idx, to_idx, _, _ in edges:
        S[row:row+6, from_idx*6:from_idx*6+6] = True
        S[row:row+6, to_idx*6:to_idx*6+6] = True
        row += 6

    return S.tocsr()

def compute_bow_vector(descriptors, vocabulary):
    if descriptors is None or len(descriptors) == 0:
        return None

    if vocabulary is None or len(vocabulary) == 0:
        return None

    desc = descriptors.astype(np.float32)
    vocab = vocabulary.astype(np.float32)

    matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    matches = matcher.match(desc, vocab)

    if len(matches) == 0:
        return None

    word_ids = [m.trainIdx for m in matches]
    hist = np.bincount(word_ids, minlength=len(vocab)).astype(np.float64)

    norm = np.linalg.norm(hist)
    if norm < 1e-9:
        return None

    return hist / norm


def bow_similarity(kf1, kf2):
    if kf1.bow_vector is None or kf2.bow_vector is None:
        return 0.0

    return float(np.dot(kf1.bow_vector.ravel(), kf2.bow_vector.ravel()))


def find_loop_candidates(
    slam_map,
    current_kf,
    skip_recent=30,      # Increased default to ignore local neighborhood
    min_frame_dist=150,  # FIX: Must be at least 150 frames older to be a real loop
    sim_threshold=0.25,
    max_candidates=5,
):
    candidates = []

    if len(slam_map.keyframes) <= skip_recent:
        return candidates

    for candidate in slam_map.keyframes[:-skip_recent]:
        # ------------------------------------------------------------
        # CONSTRAINT 1: Temporal distance safety gate
        # ------------------------------------------------------------
        if abs(current_kf.id - candidate.id) < min_frame_dist:
            continue

        score = bow_similarity(current_kf, candidate)

        if score >= sim_threshold:
            candidates.append((score, candidate))

    candidates.sort(reverse=True, key=lambda x: x[0])
    return candidates[:max_candidates]


def verify_loop_candidate(
    slam_map,
    current_kf,
    candidate_kf,
    K,
    bf_cross,
    min_matches=40,
    min_pnp_points=25,
    min_inliers=40
):
    if current_kf.descriptors is None or candidate_kf.descriptors is None:
        return None

    matches = filter_matches(
        bf_cross.match(current_kf.descriptors, candidate_kf.descriptors),
        max_distance=45,
    )

    if len(matches) < min_matches:
        return None

    pnp_pts3d = []
    pnp_pts2d = []
    candidate_matches = []

    for m in matches:
        curr_kp_idx = m.queryIdx
        cand_kp_idx = m.trainIdx

        if cand_kp_idx not in candidate_kf.landmark_for_kp:
            continue

        pid = candidate_kf.landmark_for_kp[cand_kp_idx]
        if pid not in slam_map.points:
            continue

        pnp_pts3d.append(slam_map.points[pid].position_w)
        pnp_pts2d.append(current_kf.keypoints[curr_kp_idx].pt)
        candidate_matches.append((curr_kp_idx, pid))

    if len(pnp_pts3d) < min_pnp_points:
        return None

    pnp_pts3d = np.array(pnp_pts3d, dtype=np.float64)
    pnp_pts2d = np.array(pnp_pts2d, dtype=np.float64)

    # ------------------------------------------------------------
    # FIX: Switched from SOLVEPNP_ITERATIVE to SOLVEPNP_SQPNP
    # This prevents the loop closer solver from crashing on bad initial seeds!
    # ------------------------------------------------------------
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        pnp_pts3d,
        pnp_pts2d,
        K,
        np.zeros(4),
        useExtrinsicGuess=False,
        iterationsCount=200,
        reprojectionError=4.0,
        confidence=0.99,
        flags=cv2.SOLVEPNP_SQPNP, 
    )

    if not success or inliers is None or len(inliers) < min_inliers:
        return None

    R, _ = cv2.Rodrigues(rvec)

    T_wc_corrected = np.eye(4)
    T_wc_corrected[:3, :3] = R
    T_wc_corrected[:3, 3] = tvec.ravel()

    return {
        "candidate_kf": candidate_kf,
        "inliers": inliers.ravel(),
        "candidate_matches": candidate_matches,
        "T_wc_corrected": T_wc_corrected,
        "num_inliers": int(len(inliers)),
    }


def select_best_loop(slam_map, current_kf, K, bf_cross):
    candidates = find_loop_candidates(
        slam_map,
        current_kf,
        skip_recent=30,
        min_frame_dist=150, # Enforced temporal floor
        sim_threshold=0.45,
        max_candidates=5
    )
    best_loop = None

    for score, candidate_kf in candidates:
        loop = verify_loop_candidate(
            slam_map,
            current_kf,
            candidate_kf,
            K,
            bf_cross,
        )

        if loop is None:
            continue

        loop["bow_score"] = score

        if best_loop is None or loop["num_inliers"] > best_loop["num_inliers"]:
            best_loop = loop

    return best_loop


def fuse_loop_landmarks(slam_map, current_kf, loop):
    for idx in loop["inliers"]:
        kp_idx, old_pid = loop["candidate_matches"][idx]

        current_kf.add_landmark(kp_idx, old_pid)

        if old_pid in slam_map.points:
            slam_map.points[old_pid].add_observation(
                current_kf.id,
                kp_idx,
                current_kf.keypoints[kp_idx].pt,
            )


def build_pose_graph_edges(slam_map, current_kf, loop):
    keyframes = slam_map.keyframes
    edges = []

    for i in range(1, len(keyframes)):
        T_prev_wc = np.linalg.inv(keyframes[i - 1].pose_c2w)
        T_curr_wc = np.linalg.inv(keyframes[i].pose_c2w)
        T_rel = T_curr_wc @ np.linalg.inv(T_prev_wc)
        edges.append((i - 1, i, T_rel, 1.0))

    candidate_kf = loop["candidate_kf"]
    T_wc_corrected = loop["T_wc_corrected"]

    from_idx = keyframes.index(candidate_kf)
    to_idx = keyframes.index(current_kf)

    T_from_wc = np.linalg.inv(candidate_kf.pose_c2w)

    T_rel_loop = T_wc_corrected @ np.linalg.inv(T_from_wc)
    edges.append((from_idx, to_idx, T_rel_loop, 15.0))

    return edges


def optimize_pose_graph(slam_map, edges):
    keyframes = slam_map.keyframes
    num_kfs = len(keyframes)

    x0 = []
    for kf in keyframes:
        T_wc = np.linalg.inv(kf.pose_c2w)
        rvec, _ = cv2.Rodrigues(T_wc[:3, :3])
        tvec = T_wc[:3, 3]
        x0.extend(rvec.ravel())
        x0.extend(tvec.ravel())

    x0 = np.array(x0, dtype=np.float64)

    def residuals(params):
        cams = params.reshape((num_kfs, 6))
        res = []
        res.extend((cams[0] - x0[:6]) * 100.0)

        for from_idx, to_idx, T_target, weight in edges:
            R_from, _ = cv2.Rodrigues(cams[from_idx, :3])
            T_from = np.eye(4)
            T_from[:3, :3] = R_from
            T_from[:3, 3] = cams[from_idx, 3:]

            R_to, _ = cv2.Rodrigues(cams[to_idx, :3])
            T_to = np.eye(4)
            T_to[:3, :3] = R_to
            T_to[:3, 3] = cams[to_idx, 3:]

            T_rel_est = T_to @ np.linalg.inv(T_from)

            R_err = T_rel_est[:3, :3] @ T_target[:3, :3].T
            r_err, _ = cv2.Rodrigues(R_err)
            t_err = T_rel_est[:3, 3] - T_target[:3, 3]

            res.extend(r_err.ravel() * weight)
            res.extend(t_err.ravel() * weight)

        return np.array(res, dtype=np.float64)

    sparsity = build_jac_sparsity(num_kfs, edges)

    result = least_squares(
        residuals,
        x0,
        method="trf",
        loss="huber",
        f_scale=1.0,
        max_nfev=100,
        jac_sparsity=sparsity,
    )

    cams_opt = result.x.reshape((num_kfs, 6))

    for idx, kf in enumerate(keyframes):
        rvec = cams_opt[idx, :3]
        tvec = cams_opt[idx, 3:]

        R, _ = cv2.Rodrigues(rvec)

        T_wc = np.eye(4)
        T_wc[:3, :3] = R
        T_wc[:3, 3] = tvec

        kf.pose_c2w = np.linalg.inv(T_wc)

    return result


def detect_and_correct_loops(slam_map, current_kf, K, bf_cross):
    if len(slam_map.keyframes) < 15:
        return False

    if current_kf.bow_vector is None:
        return False

    # ------------------------------------------------------------
    # CONSTRAINT 2: Dynamic Cooldown Gate on the Map State
    # ------------------------------------------------------------
    if not hasattr(slam_map, "last_closed_keyframe_id"):
        slam_map.last_closed_keyframe_id = -1

    MIN_KEYFRAMES_BETWEEN_LOOPS = 45  # Space optimization cycles out
    if current_kf.id - slam_map.last_closed_keyframe_id < MIN_KEYFRAMES_BETWEEN_LOOPS:
        return False

    loop = select_best_loop(slam_map, current_kf, K, bf_cross)

    if loop is None:
        return False

    candidate_kf = loop["candidate_kf"]

    print(
        f"\n[LOOP CLOSURE] Frame {current_kf.id} matched "
        f"historical Frame {candidate_kf.id} "
        f"with {loop['num_inliers']} inliers, "
        f"BoW score={loop['bow_score']:.3f}"
    )

    fuse_loop_landmarks(slam_map, current_kf, loop)

    edges = build_pose_graph_edges(slam_map, current_kf, loop)

    print(f"[LOOP CLOSURE] Optimizing pose graph with {len(edges)} edges...")
    optimize_pose_graph(slam_map, edges)

    print("[LOOP CLOSURE] Running global bundle adjustment...")
    local_bundle_adjustment(
        slam_map,
        K,
        window_size=min(len(slam_map.keyframes), 10)
    )

    # Update cooldown anchor upon optimization success
    slam_map.last_closed_keyframe_id = current_kf.id
    return True
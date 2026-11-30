import json
import numpy as np
import matplotlib.pyplot as plt

FLIP = np.diag([1., -1., -1., 1.])

def load_transforms(path):
    with open(path) as f:
        data = json.load(f)

    centers = []
    ids = []

    for frame in data["frames"]:
        c2w_nerf = np.array(frame["transform_matrix"], dtype=np.float64)

        c2w = c2w_nerf @ FLIP

        centers.append(c2w[:3, 3])

        name = frame["file_path"].split("/")[-1]
        ids.append(int(name.split(".")[0]))

    return np.array(ids), np.array(centers)

def load_kitti_gt(path):
    poses = []

    with open(path) as f:
        for line in f:
            vals = np.array([float(x) for x in line.split()])
            T = np.eye(4)
            T[:3, :] = vals.reshape(3, 4)
            poses.append(T)

    centers = np.array([T[:3, 3] for T in poses])
    return centers

def align_umeyama(X, Y):
    mu_x = X.mean(axis=0)
    mu_y = Y.mean(axis=0)

    Xc = X - mu_x
    Yc = Y - mu_y

    C = (Yc.T @ Xc) / len(X)
    U, D, Vt = np.linalg.svd(C)

    S = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        S[2, 2] = -1

    R = U @ S @ Vt
    var_x = np.mean(np.sum(Xc ** 2, axis=1))
    scale = np.trace(np.diag(D) @ S) / var_x
    t = mu_y - scale * R @ mu_x

    X_aligned = (scale * (R @ X.T)).T + t
    return X_aligned, scale, R, t

ids, est_centers = load_transforms("transforms.json")
gt_all = load_kitti_gt("00/00.txt")

gt_centers = gt_all[ids]

est_aligned, scale, R, t = align_umeyama(est_centers, gt_centers)

errors = np.linalg.norm(est_aligned - gt_centers, axis=1)

print(f"Frames evaluated: {len(ids)}")
print(f"Scale alignment: {scale:.4f}")
print(f"Mean ATE: {errors.mean():.3f} m")
print(f"Median ATE: {np.median(errors):.3f} m")
print(f"RMSE ATE: {np.sqrt(np.mean(errors ** 2)):.3f} m")
print(f"Max ATE: {errors.max():.3f} m")

plt.figure()
plt.plot(gt_centers[:, 0], gt_centers[:, 2], label="KITTI GT")
plt.plot(est_aligned[:, 0], est_aligned[:, 2], label="Estimated aligned")
plt.axis("equal")
plt.legend()
plt.xlabel("X")
plt.ylabel("Z")
plt.title("Trajectory comparison")
plt.show()

plt.figure()
plt.plot(ids, errors)
plt.xlabel("Frame")
plt.ylabel("ATE error after alignment (m)")
plt.title("Absolute trajectory error")
plt.show()
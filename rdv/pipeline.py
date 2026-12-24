"""Relative navigation to a non-cooperative target from one monocular camera.

1. Offline map: render keyframes around the target from known viewpoints, detect ORB features and
   lift each to a 3D point on the target (face buffer + ray/plane intersection).
2. Place recognition: every query descriptor votes for the keyframe of its best match (C++ matcher
   over the whole map); the top keyframes are the candidate "places".
3. Pose: 2D-3D matches against the top keyframes -> PnP + RANSAC -> Levenberg-Marquardt refinement.
"""
import numpy as np
import cv2
from .render import K, make_target, render, look_at, backproject
from .match import knn2, ratio_matches

ORB = cv2.ORB_create(nfeatures=600, scaleFactor=1.2, nlevels=6, fastThreshold=12)

def sphere_dirs(n):
    """n roughly uniform unit directions (Fibonacci sphere)."""
    i = np.arange(n) + 0.5
    phi, th = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)

def cam_pose(view_dir, rng_m, roll_deg=0.0):
    """Camera at rng_m along view_dir looking at the target centre; returns R, t (camera from target)."""
    C = view_dir * rng_m
    up = np.array([0, 0, 1.0]) if abs(view_dir[2]) < 0.95 else np.array([1.0, 0, 0])
    R = look_at(C, up=up)
    Rr = cv2.Rodrigues(np.array([0, 0, np.deg2rad(roll_deg)]))[0]
    R = Rr @ R
    return R, -R @ C

def build_map(n_kf=80, rng_m=8.0, faces=None):
    faces = faces or make_target()
    kfs = []
    for k, d in enumerate(sphere_dirs(n_kf)):
        R, t = cam_pose(d, rng_m)
        img, fid = render(faces, R, t, seed=1000 + k)
        kps, des = ORB.detectAndCompute(img, None)
        pts3, dsc = [], []
        for kp, ds in zip(kps or [], des if des is not None else []):
            u, v = kp.pt; f = fid[int(round(v)), int(round(u))]
            if f < 0:
                continue
            pts3.append(backproject(u, v, R, t, faces[f][0])); dsc.append(ds)
        kfs.append(dict(dir=d, R=R, t=t, thumb=thumb(img),
                        X=np.array(pts3).reshape(-1, 3), D=np.array(dsc, np.uint8).reshape(-1, 32)))
    db = np.concatenate([k["D"] for k in kfs])
    owner = np.concatenate([np.full(len(k["D"]), i) for i, k in enumerate(kfs)])
    X = np.concatenate([k["X"] for k in kfs])
    return dict(kfs=kfs, db=db, owner=owner, X=X, faces=faces)

def thumb(img):
    """Baseline global descriptor: 32x24 thumbnail, zero-mean, unit-norm (as in simple VPR baselines)."""
    t = cv2.resize(img, (32, 24), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    t -= t.mean(); return t / (np.linalg.norm(t) + 1e-6)

def retrieve_votes(M, des, top=3, ratio=0.85):
    qi, j = ratio_matches(des, M["db"], ratio=ratio)
    votes = np.bincount(M["owner"][j], minlength=len(M["kfs"]))
    return np.argsort(-votes)[:top], votes

def retrieve_thumb(M, img, top=3):
    s = np.array([k["thumb"] @ thumb(img) for k in M["kfs"]])
    return np.argsort(-s)[:top]

def estimate_pose(M, kps, des, cand, ratio=0.85):
    """2D-3D matching against the candidate keyframes, PnP-RANSAC, then LM refinement on inliers."""
    sel = np.isin(M["owner"], cand)
    db, X = M["db"][sel], M["X"][sel]
    qi, j = ratio_matches(des, db, ratio=ratio)
    if len(qi) < 6:
        return None
    p2 = np.float64([kps[i].pt for i in qi]); p3 = X[j]
    ok, rv, tv, inl = cv2.solvePnPRansac(p3, p2, K, None, iterationsCount=300, reprojectionError=3.0,
                                         confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < 8:
        return None
    inl = inl.ravel()
    rv, tv = cv2.solvePnPRefineLM(p3[inl], p2[inl], K, None, rv, tv)
    return cv2.Rodrigues(rv)[0], tv.ravel(), len(inl), len(qi)

def rot_err_deg(Ra, Rb):
    return np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))

"""Tiny synthetic renderer: a textured satellite (box body + two solar panels) seen by a pinhole camera.

Returns the image, a face-id buffer (which face each pixel shows) and the ground-truth pose, so every
estimate can be scored exactly. Painter's algorithm + per-face homography warps; no GPU needed."""
import numpy as np
import cv2

W, H, F = 640, 480, 500.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]], dtype=np.float64)

def _texture(seed, kind):
    rng = np.random.default_rng(seed)
    t = np.full((256, 256), 90 if kind == "body" else 40, np.uint8)
    if kind == "panel":                       # solar-cell grid with small random variation
        for i in range(0, 256, 32):
            for j in range(0, 256, 32):
                t[i + 2:i + 30, j + 2:j + 30] = rng.integers(30, 80)
        cv2.rectangle(t, (rng.integers(0, 200), rng.integers(0, 200)), (rng.integers(0, 256), rng.integers(0, 256)), 200, 3)
    else:                                     # insulation blanket patches, labels and fittings
        for _ in range(40):
            x, y = rng.integers(0, 230, 2); w, h = rng.integers(8, 60, 2)
            cv2.rectangle(t, (int(x), int(y)), (int(x + w), int(y + h)), int(rng.integers(20, 255)), -1)
        for _ in range(15):
            cv2.circle(t, tuple(int(v) for v in rng.integers(10, 246, 2)), int(rng.integers(3, 12)), int(rng.integers(0, 255)), -1)
    return cv2.GaussianBlur(t, (3, 3), 0)

def make_target():
    """Faces as (4 corners in target frame (m), texture). Body 2.0 x 1.4 x 1.4 m, panels 1.2 x 2.4 m each side."""
    a, b, c = 1.0, 0.7, 0.7
    v = lambda *p: np.array(p, float)
    faces = [
        [v(a, -b, -c), v(a, b, -c), v(a, b, c), v(a, -b, c)], [v(-a, b, -c), v(-a, -b, -c), v(-a, -b, c), v(-a, b, c)],
        [v(-a, b, -c), v(-a, b, c), v(a, b, c), v(a, b, -c)], [v(-a, -b, c), v(-a, -b, -c), v(a, -b, -c), v(a, -b, c)],
        [v(-a, -b, c), v(a, -b, c), v(a, b, c), v(-a, b, c)], [v(-a, b, -c), v(a, b, -c), v(a, -b, -c), v(-a, -b, -c)],
    ]
    kinds = ["body"] * 6
    for s in (1, -1):                         # panels, both sides (double-sided quads)
        y0, y1 = s * (b + 0.1), s * (b + 2.5)
        quad = [v(-0.6, y0, 0), v(0.6, y0, 0), v(0.6, y1, 0), v(-0.6, y1, 0)]
        faces += [quad, quad[::-1]]; kinds += ["panel", "panel"]
    return [(np.array(f), _texture(i, k)) for i, (f, k) in enumerate(zip(faces, kinds))]

def look_at(cam_pos, target=np.zeros(3), up=np.array([0, 0, 1.0])):
    """Rotation world->camera for a camera at cam_pos looking at target (camera z forward, y down)."""
    z = target - cam_pos; z /= np.linalg.norm(z)
    x = np.cross(z, up); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])

def rot(axis, deg):
    return cv2.Rodrigues(np.asarray(axis, float) / np.linalg.norm(axis) * np.deg2rad(deg))[0]

def render(faces, R, t, sun=np.array([0.3, -0.5, 0.8]), noise=3.0, seed=0, stars=True):
    """R, t: camera-from-target pose (X_cam = R X_target + t). Returns gray image, face-id buffer (-1 = space)."""
    rng = np.random.default_rng(seed)
    img = np.zeros((H, W), np.float32); fid = np.full((H, W), -1, np.int16)
    if stars:
        for _ in range(60):
            img[rng.integers(0, H), rng.integers(0, W)] = rng.integers(60, 200)
    sun = sun / np.linalg.norm(sun)
    order = []
    for i, (P, tex) in enumerate(faces):
        Pc = (R @ P.T).T + t
        if (Pc[:, 2] < 0.2).any():
            continue
        n = np.cross(P[1] - P[0], P[2] - P[1]); n /= np.linalg.norm(n)
        if (R @ n) @ Pc.mean(0) >= 0:          # back-face culling
            continue
        order.append((Pc[:, 2].mean(), i, Pc, max(0.25, float(n @ sun)), tex))
    for _, i, Pc, shade, tex in sorted(order, key=lambda o: -o[0]):   # far to near
        uv = (K @ Pc.T).T; uv = (uv[:, :2] / uv[:, 2:]).astype(np.float32)
        src = np.float32([[0, 0], [255, 0], [255, 255], [0, 255]])
        Hm = cv2.getPerspectiveTransform(src, uv)
        warped = cv2.warpPerspective(tex.astype(np.float32) * shade, Hm, (W, H))
        mask = cv2.warpPerspective(np.ones_like(tex, np.float32), Hm, (W, H)) > 0.5
        img[mask] = warped[mask]; fid[mask] = i
    img += rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), fid

def backproject(u, v, R, t, face):
    """3D target-frame point seen at pixel (u, v), by intersecting the camera ray with the face plane."""
    P = face
    n = np.cross(P[1] - P[0], P[2] - P[1])
    ray_c = np.linalg.inv(K) @ np.array([u, v, 1.0])
    C = -R.T @ t; d = R.T @ ray_c                     # camera centre and ray in target frame
    s = n @ (P[0] - C) / (n @ d)
    return C + s * d

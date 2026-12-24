import numpy as np, cv2
from rdv.render import make_target, render, backproject, K
from rdv.match import knn2, knn2_numpy, _knn2_cpp
from rdv.pipeline import build_map, cam_pose, ORB, retrieve_votes, estimate_pose, rot_err_deg

def test_cpp_matcher_matches_numpy():
    assert _knn2_cpp is not None, "run ./build.sh first"
    r = np.random.default_rng(1)
    q, db = r.integers(0, 256, (200, 32), np.uint8), r.integers(0, 256, (5000, 32), np.uint8)
    a, b = knn2(q, db), knn2_numpy(q, db)
    assert (a[1] == b[1]).all() and (a[2] == b[2]).all()

def test_backproject_roundtrip():
    faces = make_target(); R, t = cam_pose(np.array([1.0, 0.2, 0.1]) / np.linalg.norm([1, 0.2, 0.1]), 8)
    X = np.array([1.0, 0.1, -0.2])                      # a point on the +x body face
    u, v, w = K @ (R @ X + t)
    assert np.allclose(backproject(u / w, v / w, R, t, faces[0][0]), X, atol=1e-9)

def test_pose_on_unseen_view():
    M = build_map(n_kf=40)
    d = np.array([0.6, -0.5, 0.62]); d /= np.linalg.norm(d)
    R, t = cam_pose(d, 9.0, roll_deg=40)
    img, _ = render(M["faces"], R, t, sun=np.array([-0.2, 0.4, 0.9]), seed=123)
    kps, des = ORB.detectAndCompute(img, None)
    cand, _ = retrieve_votes(M, des)
    Re, te, inl, _ = estimate_pose(M, kps, des, cand)
    assert rot_err_deg(Re, R) < 2 and np.linalg.norm(te - t) < 0.2

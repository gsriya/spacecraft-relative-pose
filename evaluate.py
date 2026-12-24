"""Evaluates place recognition, pose estimation and runtime; writes docs/results.json.

Test views never reuse the map's renders: new viewpoints, ranges, camera roll, sun direction and noise."""
import json, time, sys
import numpy as np, cv2
from rdv.pipeline import (build_map, cam_pose, ORB, retrieve_votes, retrieve_thumb, estimate_pose,
                          rot_err_deg, sphere_dirs)
from rdv.render import render, rot
from rdv.match import knn2, knn2_numpy

def view_dir(R, t):
    C = -R.T @ t; return C / np.linalg.norm(C)

def correct_place(M, R, t, cand, k=3):
    """A retrieved keyframe is a correct place if it is among the k keyframes closest in viewing direction."""
    ang = np.array([np.arccos(np.clip(kf["dir"] @ view_dir(R, t), -1, 1)) for kf in M["kfs"]])
    return cand in np.argsort(ang)[:k]

def run_set(M, name, n, rng_lo, rng_hi, noise, roll, seed):
    r = np.random.default_rng(seed); out = []
    for i in range(n):
        d = r.normal(size=3); d /= np.linalg.norm(d)
        R, t = cam_pose(d, r.uniform(rng_lo, rng_hi), r.uniform(-180, 180) if roll else 0.0)
        img, _ = render(M["faces"], R, t, sun=r.normal(size=3), noise=noise, seed=50000 + seed + i)
        t0 = time.perf_counter(); kps, des = ORB.detectAndCompute(img, None); t1 = time.perf_counter()
        cv_, _ = retrieve_votes(M, des); t2 = time.perf_counter()
        est = estimate_pose(M, kps, des, cv_); t3 = time.perf_counter()
        ct = retrieve_thumb(M, img)
        kf = M["kfs"][cv_[0]]
        o = dict(vote_r1=bool(correct_place(M, R, t, cv_[0])), vote_r3=any(correct_place(M, R, t, c) for c in cv_),
                 thumb_r1=bool(correct_place(M, R, t, ct[0])), thumb_r3=any(correct_place(M, R, t, c) for c in ct),
                 kf_rot_err=rot_err_deg(kf["R"], R), t_orb=t1 - t0, t_ret=t2 - t1, t_pose=t3 - t2,
                 range=float(np.linalg.norm(t)))
        if est:
            o.update(rot_err=rot_err_deg(est[0], R), pos_err=float(np.linalg.norm(est[1] - t)),
                     inliers=int(est[2]))
        out.append(o)
    return summarise(name, out)

def summarise(name, out):
    n = len(out); ok = [o for o in out if "rot_err" in o]
    succ = [o for o in ok if o["rot_err"] < 5 and o["pos_err"] < 0.05 * o["range"]]
    med = lambda k, L: float(np.median([o[k] for o in L])) if L else None
    return dict(set=name, n=n,
                place_recall_at1=dict(votes=np.mean([o["vote_r1"] for o in out]), thumbnail=np.mean([o["thumb_r1"] for o in out])),
                place_recall_at3=dict(votes=np.mean([o["vote_r3"] for o in out]), thumbnail=np.mean([o["thumb_r3"] for o in out])),
                pose_success=len(succ) / n,
                median_rot_err_deg=med("rot_err", succ), median_pos_err_pct=(float(np.median([o["pos_err"] / o["range"] for o in succ])) * 100 if succ else None),
                p90_rot_err_deg=float(np.percentile([o["rot_err"] for o in succ], 90)) if succ else None,
                baseline_nearest_keyframe_rot_success=float(np.mean([o["kf_rot_err"] < 5 for o in out])),
                baseline_nearest_keyframe_median_rot_err_deg=med("kf_rot_err", out),
                ms=dict(orb=1e3 * med("t_orb", out), retrieval=1e3 * med("t_ret", out), pose=1e3 * med("t_pose", out)))

MIN_TRACK_INLIERS = 25   # quality gate on the tracked pose (no ground truth used)

def tumble_sequence(M, frames=150, spin_deg=2.0, track=True, seed=7):
    """Target tumbles about a tilted axis while the chaser closes from 16 m to 6 m."""
    r = np.random.default_rng(seed); axis = np.array([0.3, 0.8, 0.5])
    d0 = np.array([1.0, 0.4, 0.3]); d0 /= np.linalg.norm(d0)
    Rc, _ = cam_pose(d0, 1.0)
    prev, res = None, []
    for f in range(frames):
        Rt = rot(axis, spin_deg * f)                      # target attitude
        rng_m = 16 - 10 * f / (frames - 1)
        R = Rc @ Rt.T; t = np.array([0, 0, rng_m])        # camera-from-target
        img, _ = render(M["faces"], R, t, sun=np.array([0.5, -0.3, 0.8]), noise=5, seed=90000 + f)
        kps, des = ORB.detectAndCompute(img, None)
        t0 = time.perf_counter()
        if track and prev is not None:                    # temporal prior: keyframes near last view direction
            vd = view_dir(*prev)
            cand = np.argsort([-kf["dir"] @ vd for kf in M["kfs"]])[:4]
            mode = "track"
        else:
            cand, _ = retrieve_votes(M, des); mode = "relocalise"
        est = estimate_pose(M, kps, des, cand)
        if mode == "track" and (est is None or est[2] < MIN_TRACK_INLIERS):  # weak or lost: place recognition
            cand, _ = retrieve_votes(M, des); est = estimate_pose(M, kps, des, cand); mode = "relocalise"
        dt = time.perf_counter() - t0
        good = est is not None and rot_err_deg(est[0], R) < 5 and np.linalg.norm(est[1] - t) < 0.05 * rng_m
        prev = (est[0], est[1]) if est is not None else None
        res.append(dict(frame=f, range=rng_m, mode=mode, ok=bool(good), ms=dt * 1e3,
                        rot_err=rot_err_deg(est[0], R) if est else None))
    ok = [x for x in res if x["ok"]]
    return dict(frames=frames, track=track, success=len(ok) / frames,
                median_rot_err_deg=float(np.median([x["rot_err"] for x in ok])),
                median_ms_match_and_pose=float(np.median([x["ms"] for x in res])),
                relocalisations=sum(x["mode"] == "relocalise" for x in res)), res

if __name__ == "__main__":
    np.random.seed(0)
    t0 = time.time(); M = build_map(); print(f"map: {len(M['kfs'])} keyframes, {len(M['db'])} 3D-landmark descriptors, {time.time()-t0:.1f}s")
    R = dict(map=dict(keyframes=len(M["kfs"]), descriptors=int(len(M["db"]))))
    R["test"] = run_set(M, "test: 6-14 m, random roll, random sun, noise 5", 300, 6, 14, 5, True, 1)
    R["far"] = run_set(M, "far: 14-22 m, noise 8", 150, 14, 22, 8, True, 2)
    R["no_roll"] = run_set(M, "no roll (fair to thumbnail baseline)", 150, 6, 14, 5, False, 3)
    R["sequence_tracking"], seq = tumble_sequence(M, track=True)
    R["sequence_every_frame_relocalise"], _ = tumble_sequence(M, track=False)
    q = np.random.default_rng(0).integers(0, 256, (600, 32), np.uint8)
    t = time.perf_counter(); a = knn2(q, M["db"]); tc = time.perf_counter() - t
    t = time.perf_counter(); b = knn2_numpy(q, M["db"]); tn = time.perf_counter() - t
    R["matcher"] = dict(queries=600, database=int(len(M["db"])), cpp_ms=tc * 1e3, numpy_ms=tn * 1e3,
                        speedup=tn / tc, identical=bool((a[1] == b[1]).all() and (a[2] == b[2]).all()))
    json.dump(R, open("docs/results.json", "w"), indent=2, default=float)
    json.dump(seq, open("docs/sequence.json", "w"), indent=1, default=float)
    print(json.dumps(R, indent=2, default=float))

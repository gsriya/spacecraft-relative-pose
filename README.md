# spacecraft-relative-pose

**Monocular camera pose estimation and place recognition for close-proximity operations around a non-cooperative, tumbling spacecraft.** This is the perception problem behind on-orbit servicing, inspection, formation flying and collision avoidance. The time-critical matching runs in **C++** (bound to Python with pybind11), and everything is scored against exact ground truth.

> Synthetic data: a simple textured satellite model rendered by a small pinhole renderer in this repo (`rdv/render.py`). The numbers show that the method and the engineering work. They are **not** a claim about flight imagery (see Limitations).

## Pipeline
1. **Offline map:** render 80 keyframes on a sphere around the target from known viewpoints. Detect ORB features and lift each one to a **3D landmark on the target**, using the renderer's face buffer and a ray/plane intersection. This gives 43,069 landmark descriptors.
2. **Place recognition (lost-in-space start):** every query descriptor is matched against the whole map with a Lowe ratio test and **votes** for its keyframe. The top 3 keyframes are the candidate places.
3. **Camera pose:** 2D–3D matches against the candidate keyframes, then **PnP (EPnP) + RANSAC** (3 px threshold), then **Levenberg–Marquardt** refinement on the inliers. The output is the full 6-DoF pose of the target relative to the camera.
4. **Tracking (sequence mode):** once a pose exists, only the 4 keyframes nearest the last viewing direction are searched. If that fails, it falls back to place recognition.

### Performance-critical C++ (`cpp/hamming.cpp`)
- **What it does:** brute-force k=2 Hamming matcher for 256-bit ORB descriptors. It reads each descriptor as 4×uint64, uses hardware `popcount`, releases the GIL and splits queries across threads.
- **Speed:** 600 queries against the 43k-descriptor map take **22 ms in C++ vs 2.6 s in NumPy (118× faster)**, with **identical** best and second-best distances (checked in `tests/` and `docs/results.json`).
- **Effect:** this is what lets whole-map place recognition run at about 25 ms per frame on 2 CPU cores.

## Results (`python evaluate.py` → `docs/results.json`)
Test views never reuse map renders. Each one has a new viewpoint, range, camera roll, sun direction and sensor noise.

**A pose counts as a success** if its rotation error is under 5° and its position error is under 5% of the range.

**A place counts as correct** if the retrieved keyframe is one of the 3 closest in viewing direction.

| Set | Place Recall@1 (votes / thumbnail baseline) | Recall@3 | Pose success | Median rot. error | Median pos. error | 90th pct rot. |
|---|---|---|---|---|---|---|
| **Test** (300 views, 6–14 m, any roll) | **90.0%** / 7.3% | **98.7%** / 16.0% | **92.7%** | **0.66°** | **0.28%** of range | 1.91° |
| Far (150 views, 14–22 m, more noise) | 72.7% / 2.7% | 85.3% / 12.7% | 57.3% | 1.52° | 0.57% | 3.50° |
| No roll (150 views, fair to the thumbnail baseline) | 89.3% / 27.3% | 99.3% / 43.3% | 90.0% | 0.51° | 0.22% | 1.49° |

- **Baselines:** the thumbnail baseline is a 32×24 global image descriptor, a common simple visual-place-recognition baseline. The pose baseline is "take the best keyframe's pose". It gets within 5° on only 0.3% of test views (median error 89°), so the PnP stage is doing the real work.
- **Tumbling-target sequence** (150 frames, target spinning 2° per frame about a tilted axis, chaser closing from 16 m to 6 m):
  - **Tracking:** 91.3% success, 0.63° median error, **4.1 ms** per frame for matching and pose.
  - **Relocalising every frame:** 96.0% success, 30.2 ms per frame.
  - **The trade-off:** tracking is about 7× cheaper but loses about 5 points of success. Its failures are mostly borderline poses (4–6° error) at long range, plus one wrong 19° solution. A minimum-inlier gate did not separate these from good poses, so detecting them needs a better check (see Next steps).
- **Runtime per frame** (2 CPU cores, Python + C++): ORB about 3 ms, place recognition about 25 ms, pose about 3 ms (9 ms at far range, where RANSAC has fewer inliers).

## Limitations
1. **Synthetic renderer, not flight imagery.** It has no specular reflections from foil, no lens effects, Earth backgrounds or eclipse, and uses a simple box-plus-panels target. Real data such as ESA/Stanford's **SPEED+** (which includes hardware-in-the-loop lab images) is the necessary next test.
2. **Known target model.** The map is built from the same 3D model that renders the test images. A real mission would build it from CAD or from an inspection fly-around.
3. **Long range degrades fast.** Below about 120 px across, ORB finds few features on the target (57% success at 14–22 m).
4. **Background stars** are included as distractor features, but the textures are hand-made and the noise is simple Gaussian.
5. **No sensor fusion yet.** This is camera-only. There is no IMU, LiDAR or depth.

## Next steps
- Test on SPEED+.
- Add a constant-velocity / EKF motion prior to reject inconsistent poses (catching the tracking failures above).
- Fuse a range sensor (LiDAR or ToF) to fix scale at long range.
- Use a learned keypoint or heatmap network on an embedded GPU.
- Port the whole per-frame loop to C++ for hardware-in-the-loop testing.

## Run
```
pip install -r requirements.txt
./build.sh                       # compiles cpp/hamming.cpp into rdv/ (g++, -O3 -march=native)
python -m pytest -q tests        # C++ == NumPy matcher, back-projection, pose on an unseen view
python evaluate.py               # about 50 s on 2 cores; writes docs/results.json and docs/sequence.json
```
Author: Sriya Gurrawar · github.com/gsriya

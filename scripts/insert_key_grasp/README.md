# Insert-key visual grasp experiment

Run from the RoboDojo root:

```bash
bash scripts/insert_key_grasp/run.sh --output-dir outputs/insert_key_grasp/new_run
```

The output directory must be new. This is a fixed-layout experiment (seed 0,
arx_x5), restoring the left-arm joint state in
`outputs/insert_key_left_above/state.json`. The default flow grasps the upper
shaft, lifts it by 15 cm, moves the left tool rightward to world X = -0.015 m,
then rotates it +90 degrees about world Z (counterclockwise viewed from above).
Only after the free round bow faces right does the right arm move, staging its
open gripper 11 cm to the right of the true bow centre, with its wrist camera
aimed toward the left tool reference. The default
flow then attempts the visual right-hand transfer described below. Use
`--stop-at-handover-ready` to stop at the previous preparation endpoint, or
`--stop-after-close` to omit lifting and all handover stages. Insertion is opt-in.

## Right-wrist visual insertion

After a verified right-only hold, `--insert` turns the gripped key tip-down and
stages it about 45 mm above the slot before asking a vision model whether to
keep the current yaw, align to the slit, or use the opposite orientation. If
it rotates, it requests a second visual confirmation before descent. Example
of collecting the first pose and running GPT-6 Astra through the local 4141
Responses proxy, then replaying the annotation in a second run:

```bash
bash scripts/insert_key_grasp/run.sh --capture-insert-pose \
  --output-dir outputs/insert_key_grasp/astra_round1
python3 -m scripts.insert_key_grasp.insertion_vlm_proxy \
  outputs/insert_key_grasp/astra_round1/insertion/000_standoff
bash scripts/insert_key_grasp/run.sh --insert \
  --insert-seed outputs/insert_key_grasp/astra_round1/insertion \
  --output-dir outputs/insert_key_grasp/astra_round2
```

The stand-alone annotator writes `annotation.png`, `annotation.json`, and
`direction.json`. Replay re-executes the physical transfer and staging; it does
not load a simulator snapshot. It rejects mismatched wrist views and requests a
fresh 4141 review if it must rotate and no matching review annotation exists.
To collect all annotations in the first run, supply
`--insert-vlm-command 'python3 -m scripts.insert_key_grasp.insertion_vlm_proxy'`
to `--capture-insert-pose`. To use Ollama instead, replace `YOUR_VISION_MODEL`
with an installed vision-capable model:

```bash
bash scripts/insert_key_grasp/run.sh --insert \
  --insert-vlm-command 'python3 scripts/insert_key_grasp/insertion_vlm_ollama.py --model YOUR_VISION_MODEL' \
  --output-dir outputs/insert_key_grasp/new_insert_run
```

A custom `--insert-vlm-command` receives one JSON request on stdin with
`instruction`, `image_size`, and the absolute `wrist_image` and
`guide_image` paths. It must return only the JSON response specified in
`instruction`, in native wrist-image pixels. `uncertain` or invalid geometry
stops the stage. No backend is contacted in the default transfer-only run.

The insertion controller uses **only the right wrist**, not head-camera evidence.
The earlier handover still uses its existing two-camera checks; video still
includes all three views for inspection. Astra annotates `base_box` around the
entire slot housing and two widely separated `base_points` on its top surface,
in addition to the key, slit, entry and slit-axis annotations. Old insertion
seeds without these base fields must be reannotated in a matching fresh view.

The controller starts a separate SAM2 stream for the exposed key, slit and base
at the first annotated standoff, before yaw rotation. It tracks every rotation
step, review view, approach and insertion step without resetting that stream.
The initial slit mask must support the annotated entry and both axis endpoints
and must not overlap the key substantially. The two base points and entry are
stored in the initial image. Two points alone cannot determine a general
perspective transform, so the tracker additionally selects up to 160 texture
features within the base, away from the key and slit. Forward/backward optical
flow, live camera/slot-plane reprojection, SAM2 mask support and RANSAC fit a
reference-to-current homography. This transports the two landmarks and the hole
entry together, even when the slit itself is hidden. It does not use a partial
mask centroid as the entry or substitute a camera-only prediction when tracking
fails. Features are not automatically reseeded on potentially wrong surfaces.

Texture-based frames need at least eight inlier features distributed around the
opening, at least 60% RANSAC agreement, <=1 px forward/backward error, <=3 px
camera-plane prediction error and <=2 mm entry drift from the initial stationary
plane anchor. The current base mask must agree with the warped reference mask;
when not covered by the key, the slit must also support the inferred entry.
Side-wall features that disagree with the top-plane projection are discarded.
Insufficient texture, excessive occlusion, a moved base or inconsistent geometry
stops motion instead of allowing an unverified push. These experimental gates
are not a calibrated accuracy guarantee. A fresh model review after rotation
must still agree with the base-derived hole position before descent.

Reflective housing textures may not survive wrist rotation. On texture loss,
the tracker instead warps the initial base outline with calibrated camera/plane
geometry and fits a small image translation from the current SAM2 outer contour.
Only actual contour pixels close to the housing's convex envelope are matched;
slit/occluder notches are excluded, and filled-in hull pixels are never evidence.
It requires at least 80 boundary samples, >=75% bidirectional contour support
within 3 px, median forward error <=1.5 px, and visible contour support surrounding
the inferred opening. The same 2 mm world-drift and visible-slit checks still
apply. This mode is logged as `calibrated_outline`: it is not an independently
observed full homography or rotation estimate (a circular base cannot provide
one). It continues only while the base outline provides fresh image evidence.
It compares the key tip projected onto the plane of the opening with the
opening point, rather than forcing raw pixels at different depths to coincide.
The insertion push is in increments of at most 2 mm. At the entrance, after
both targets are aligned, it continues deriving the entry from visible base
features and checks the visible shaft on each frame, since the very tip
and the opening can become occluded. Loss of the shaft, grasp slip, excessive
lateral error, or stalled axial movement aborts. Simulator geometry supplies
coarse staging and depth calibration, grasp checks and final verification;
it does not replace the pre-contact SAM2 lateral error. This stage stops with
the key inserted and held; it does not turn or release the key.

`insertion/` contains the wrist RGB, VLM decision, SAM2 masks, alignment
overlays (yellow: tip, cyan: tip projected onto the slot plane, red: opening),
observations, and depth verification. `failure.txt` records an aborted run.
`hole_reference.json` stores the pre-rotation entry and two base landmarks;
`hole_tracking.json` records feature counts, residuals, homography, world drift,
inferred entry and tracking failures at each step. Each tracked folder's
`hole_prediction.png` shows the warped base in cyan, tracked features in green,
the two base landmarks in yellow and the inferred hole entry in red.

To validate on an existing continuous sequence without restarting physics:

```bash
python -m scripts.insert_key_grasp.check_base_replay \
  outputs/insert_key_grasp/astra_early_hole/insertion \
  outputs/insert_key_grasp/new_base_replay
```

The output directory must be new. This requests fresh base landmarks through
4141, runs GPU SAM2 on the saved wrist sequence and uses its recorded camera
poses. `records.json` and per-frame `base_tracking.png` report the checks.
Passing replay validates image tracking only, not insertion or new robot moves.

Continuous video recording is enabled by default. `execution.mp4` shows the head,
left wrist, and right wrist side by side, starting at the restored initial hover
and ending at completion or a caught error. The overlay includes simulation time,
the motion/observation phase, and motion target coordinates. Recording hooks all
`env.sim_step` calls, including movements between the saved observation images.
It samples at 25 frames per simulation second and adds stage/terminal frames;
SAM2/IK wall-clock waits are not replayed at their elapsed wall-clock duration.
Startup before the hover state is established is not recorded.

Extra rendering increases execution time. Use `--video-fps 10` for fewer samples,
`--video-fps 50` for more, or `--no-video` to disable recording. Video capture does
not run SAM2 on every video frame. It uses synchronized camera rendering and
streams H.264 through the installed `ffmpeg` executable, without saving each video
frame as a PNG. The RGB buffer access depends on the current capture-manager API.

`video_frames.jsonl` maps each video frame to the simulation step, simulation time,
wall-clock time, phase and target. `video_summary.json` records frame counts and
encoder status; encoder diagnostics are in `video_ffmpeg.log`. On Python exceptions,
the recorder attempts a final error frame and finalizes the video before exit.
Fragmented MP4 also preserves already encoded fragments if the process is killed;
the final frames/summary are not guaranteed on a hard kill or a renderer crash.

`prompts.json` contains the multimodal assistant's visual interpretation of the
saved 640×480 wrist image: key bounding box, upper-shaft grasp point `[368,69]`,
round-bow receiver point `[320,140]`, shaft axis,
and positive/negative SAM2 prompts for the two fingers of the left gripper.
This is a saved model-produced annotation, not an external vision API call on
each run. Each new run saves its own copy of the prompts. New layouts or camera
poses need a fresh visual annotation.

The simulator runs in the existing RoboDojo runtime. A separate SAM2 worker
uses `tracker/.venv-sam2` and its SAM2.1 Tiny weights, with `LD_LIBRARY_PATH` and
`PYTHONPATH` removed from that subprocess. Inference defaults to `cuda:0`, using
the inherited GPU visibility and full precision. Video frames and temporal
state remain offloaded to CPU to limit GPU memory use alongside Isaac Sim;
the model computations run on GPU. CUDA failures stop the run without silently
switching devices. Pass `--sam2-device cpu` for explicit CPU inference, which
also hides CUDA from SAM2's positional-encoding caches.
Each tracking record includes the actual model device, image loading/inference
and geometry/artifact timings, and (on CUDA) peak allocated model-process memory.
SAM2's video predictor retains temporal memory; this adapter
appends normalized frames to its inference-state image list. That internal
state interface is tied to the installed SAM2 source and should be rechecked
when upgrading it.

For each frame the worker saves three masks and an overlay. It extracts short
upper inner contour edges as finger end caps, and uses each cap's midpoint.
Near closure, when contour simplification merges the cap corner into the long
edge, it uses the dense inner mask boundary across the observed 38-pixel cap
height. This fallback assumes this fixed wrist camera and finger geometry.
The model-selected shaft and receiver points are transferred using the tracked key
mask's principal-axis coordinates, then constrained to its foreground. This
geometric point transfer assumes the key stays rigid and visible; it is not a
learned keypoint tracker.

Control uses calibrated RGB rays intersecting the known horizontal tabletop
plane (table center z + half thickness). The key contact plane is 4 mm above
that plane. The physical fingertip extends 12.57 mm beyond the configured
`gripper_bias` control reference (derived from the finger URDF origin and STL
vertices); the final control-reference height includes this offset. Object simulator poses are not used to select the grasp point.
The wrist-camera transform is camera-to-world in USD/OpenGL coordinates.
Because Fabric can leave USD world poses stale, the controller composes the
static link-to-camera transform with the live physics pose of link6.
The robot URDF and actual arm joint state provide inverse kinematics.

After rotating the gripper's closing axis perpendicular to the key shaft,
the controller descends in short Cartesian segments, observing after each.
At contact height it applies bounded XY corrections. Closure requires:

- perpendicular distance from grasp point to finger-tip line ≤ 6 pixels;
- segment parameter between 0.15 and 0.85;
- midpoint distance to grasp point ≤ 12 pixels;
- valid visible masks and successful motion tracking.

These thresholds are experiment settings, not calibrated grasp guarantees.
The controller preflights IK and checks tracking error; it does not implement a
full arm/environment collision planner. Mask disappearance, unreachable paths,
large visual jumps or failed alignment stop the procedure.

After closure, `handover.py` uses actual joint drives and contact forces to lift
the key; it never attaches or teleports the object. Simulator object poses
validate at least 6 cm of key rise and at most 15 mm of drift
relative to the left tool. Failed lift or hold checks stop handover preparation.
The user-authorized post-grasp stage uses the true key pose for bow direction
and receiver targeting. The key asset origin is the round-bow centre and its
local +Z axis points from the shaft toward the bow. Planar-table SAM2 point
transfer is not used after lifting; these stages save RGB and separate
validation records instead.

The donor remains pointing down and presents the bow toward world +X. The
receiver starts from a world -X facing reference and stays open during preparation. The donor retracts
5 cm higher along world +Z, and the receiver stages 5 cm higher before approaching
the raised bow with the same relative offset.

Before approaching, the receiver aims its wrist camera's optical axis at the
live left tool reference. The orientation calculation uses both tool positions
and the calibrated camera-to-tool mounting transform, including its translation;
the coarse aim does not depend on detecting the key. The receiver then approaches
along one preflighted trajectory with Cartesian samples at most 1 cm apart,
aimed at the left tool position measured before approach. The left arm holds
still during this motion. Intermediate samples do not stop for image capture,
file writes, or settling; the redundant 150-step wait after approach is removed.
Visual feedback stages still wait for synchronized images and SAM2 results.
`right_wrist_aim_check.json` records targets, actual tip positions,
and optical-axis angular errors. Right preparation moves enforce the existing
6 mm position / 0.05 rad orientation tracking limits: a failed movement stops
before further approach instead of continuing to a misleading visibility failure.

Readiness still requires a rendered
right-camera key mask of at least 80 pixels, the projected bow at least 24 px
inside the image, and visible key pixels within 12 px of that projection. The
renderer instance mask is explicitly ground-truth visibility validation, not
a SAM2 mask or a control input. These checks do not verify an actual handoff.
The staged paths use IK and tool clearance, not a full dual-arm collision planner.

Actual transfer is implemented in `transfer.py`. `transfer_prompts.json` contains
the assistant's visual boxes/positive-negative points from run33's
`035_handover_ready` head and right-wrist RGB images after the 5 cm lift and
wrist aiming. The head-view visible key box is `[309,229,345,248]`; the two
right-hand black fingers have separate masks. Wrist finger boxes extend to the
bottom of the image, with positive points on their lower surfaces as well as
near their tips. SAM2 initializes from these boxes and points on the first frame
of each camera stream, then tracks the masks with temporal memory.
These saved prompts are specific to that layout and preparation pose. Verify them
against new handover-ready images after changing the height or wrist aiming;
both cameras' prompts may need to be refreshed. Inspect
them with `check_transfer_prompts.py`; it runs the existing GPU SAM2 worker
without starting the simulator and writes `outputs/insert_key_grasp/transfer_prompt_check`.

Head and right-wrist streams have independent SAM2 temporal states sharing one
model. `--stop-at-handover-ready` stops before the transfer.
After initializing at the handover-ready pose, the receiver aligns the tracked
key point to the projected physical midpoint between the two fingertip end caps
in the right-wrist image, holding its original orientation. The camera and
gripper share a rigid mount, so arm translation and roll do not move this target
in the wrist image at fixed finger joint positions. The projection uses the live
finger joints, the finger meshes and the calibrated camera mount, not the image
center or wrist finger masks. In `run_36`, the mesh-predicted fingertip pixels
had a midpoint near `[320.0,275.3]` with less than 0.003 px drift over 12 frames.
If the error to the projected midpoint exceeds 8 px, tool-axis advance is
paused and lateral correction is applied. Within that gate, translation combines
approach with pixel-error compensation using the live camera Jacobian. Each
step is at most 8 mm, with both views tracked afterwards. Completion requires
both wrist centering and a 35 mm **tool-axis** gap from the physical fingertip
midpoint to the key; this is not a bound on total Euclidean distance.
Adjust `PRE_ROLL_KEY_CLEARANCE_M`, `PRE_ROLL_TRANSLATION_STEP_M`,
`WRIST_CENTER_TOLERANCE_PX`, and `WRIST_CENTER_GAIN` in `transfer.py`.
The wrist overlay shows a white cross and tolerance circle at the projected grasp center.
`right_translation_steps.json` logs the measured pixel error, advance gate,
axial gap and movement command before each step; `right_translation_check.json`
records completion. Only then does the receiver hold its reached position and
roll 90 degrees about **local X**, in 10-degree increments. The direction is
chosen before moving from the available `joint6` travel, preferring +90 degrees
when it fits with a 0.05 rad margin. Either sign yields the same jaw closing
axis, with the jaws exchanged. `right_roll_check.json` records the chosen
direction and predicted joint endpoint.
In the head view, each fingertip is the middle foreground pixel in the leftmost
occupied column of its entire SAM2 mask; no FK end-cap window or contour check
is used. The wrist SAM2 stream tracks only the key during transfer, not the fingers.
The selected key point is transported by RGB optical flow checked against its
SAM2 mask; centroid translation is a logged fallback. Disappearing masks, an
unsupported point, or inconsistent triangulation stop approach.

Fine alignment uses key-minus-grasp-center errors from both cameras,
with calibrated image Jacobians and a maximum 8 mm movement per observation.
The head midpoint must be within 3.5 px of the key and the wrist midpoint within
9 px; perpendicular distances must be within 3/7 px respectively and the key
must fall inside the middle 60% of both fingertip segments. Key ground truth is
only a separate last contact-position check (9 mm), plus donor/slip validation;
it does not replace the image servo error. The 8 cm general tool-reference
clearance becomes 2.5 cm **only in receiver transfer moves**, which also enforce
6 mm translation/0.05 rad orientation tracking checks even if preparation's
checks have been manually disabled. This clearance is not collision planning.

After both-view alignment, the right gripper closes in five increments with
SAM2 masks saved throughout. Aperture and key drift must pass before the left
gripper opens. No arm correction uses extrapolated points during closure.
The receiver then withdraws 35 mm and lifts 35 mm; only a successful right-only
hold check produces `transferred_to_right`. The key is never attached or teleported.
`transfer_observations.json`, `right_roll_check.json`, `transfer_preclose_gate.json`,
`right_close_check.json`, and `transfer_result.json` record these stages.
Each transfer observation folder contains both views' masks and overlays.
The continuous `execution.mp4` includes all the new motion and release stages.

Artifacts include `initial_state.json`, `visual_plan.json`, `motions.json`,
`observations.json`, `preclose_gate.json`, per-frame RGB/masks/overlays, and
`result.json` or `failure.txt`. Lift and handover checks are in `lift_check.json`
and `handover_check.json`; `left_rotation_check.json` records the yaw convention,
true bow direction, and right-arm joint drift while it waits. Post-close frames are listed in
`handover_observations.json`. The simulator is closed when the run finishes.

Generate a stage-by-stage visualization (not a real-time motion recording):

```bash
python scripts/insert_key_grasp/summarize.py outputs/insert_key_grasp/new_run
```

This produces `model_annotation.png`, `summary.jpg`, and `stages.gif`.
The frame overlays use yellow for the key, green/blue for the two fingers,
cyan for the fingertip connecting line, red for the tracked grasp point, and
magenta for the fingertip-line midpoint.


Upper-point measurement on run03 (14 frames): the uppermost/rightmost pixel of
left-finger mask was 20.40 ± 1.13 pixels from the existing contour-estimated
left end-cap midpoint (range 18.74–22.61). The median vector was (+5.5,+19.5)
pixels. This is a relative image measurement, not independent ground-truth
calibration. The distance to the two-finger midpoint changed from 206.15 to
87.37 pixels during closure, so one finger corner cannot directly replace the
gripper center. Recompute these measurements using:

```bash
python scripts/insert_key_grasp/measure_tip_offsets.py outputs/insert_key_grasp/run03
```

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
Only after the left arm finishes that rotation does the right arm move, staging
its open gripper at a fixed offset from the left tool, with its wrist camera
aimed toward the left tool reference. The default
flow then attempts the visual right-hand transfer described below. Use
`--stop-at-handover-ready` to stop at the previous preparation endpoint, or
`--stop-after-close` to omit lifting and all handover stages. Insertion is opt-in.

## Run the three stages separately

The first boundary is saved after lift verification, before the left arm moves
into handover position. After the right-only lift test passes, the left arm
returns along its handover waypoints to the initial pre-grasp hover with the
gripper open. The second boundary is saved only after that return succeeds,
before any insertion staging. The final return frame is `left_returned_to_hover`.
Previously saved right-hand checkpoints still contain the old left-arm pose;
rerun stage two to generate a checkpoint with the left arm parked.
Each output directory must be new:

```bash
bash scripts/insert_key_grasp/run.sh --stop-after-lift \
  --output-dir outputs/insert_key_grasp/stage1_lift
bash scripts/insert_key_grasp/run.sh \
  --resume-checkpoint outputs/insert_key_grasp/stage1_lift/left_lifted_checkpoint.json \
  --output-dir outputs/insert_key_grasp/stage2_transfer
bash scripts/insert_key_grasp/resume_insert.sh \
  outputs/insert_key_grasp/stage2_transfer/right_transferred_checkpoint.json \
  --output-dir outputs/insert_key_grasp/stage3_rotation \
  --stop-after-insert-rotation
bash scripts/insert_key_grasp/resume_insert.sh \
  outputs/insert_key_grasp/stage3_rotation/insertion/rotation_review_checkpoint.json \
  --output-dir outputs/insert_key_grasp/stage3_insert
```

A continuous run with `--insert` also saves both boundaries as it reaches them.
If the handover fails, the left-lift checkpoint is still available for retries.
Resume verifies the restored grasp with the hand that holds the key at that
boundary; it does not restore PhysX contact caches.

`execution.mp4` uses the benchmark's default render settings and H.264
encoding (`libx264`, CRF 23, `yuv420p`). The recorder defaults to 25 FPS and
warms up the cameras before writing its first frame. Unlike benchmark episode
videos, it keeps the three camera views and stage labels in one video.

## Right-wrist visual insertion

After a verified right-only hold, `--insert` turns the gripped key tip-down and
stages it about 45 mm above the slot before asking a vision model whether to
keep the current yaw, align to the slit, or use the opposite orientation. If
it rotates, it requests a second visual confirmation before descent. The
default annotator is DeepSeek-V4.1-Flash through the same OpenAI-compatible
endpoint the DeepSeek Harness uses (`https://agi.tongji.edu.cn/v1`, credential
`TONGJI_API_KEY` from the harness store or the environment). Example of
collecting the first pose and annotating it, then replaying the annotation in
a second run:

```bash
bash scripts/insert_key_grasp/run.sh --capture-insert-pose \
  --output-dir outputs/insert_key_grasp/deepseek_round1
python3 -m scripts.insert_key_grasp.insertion_vlm_deepseek \
  outputs/insert_key_grasp/deepseek_round1/insertion/000_standoff
bash scripts/insert_key_grasp/run.sh --insert \
  --insert-seed outputs/insert_key_grasp/deepseek_round1/insertion \
  --output-dir outputs/insert_key_grasp/deepseek_round2
```

The stand-alone annotator writes `annotation.png`, `annotation.json`, and
`direction.json`. Using `--insert-seed` alone re-executes the physical transfer
and staging. It rejects mismatched wrist views and requests a fresh DeepSeek
review if it must rotate and no matching review annotation exists.

Endpoint latency dominates this stage, so two shortcuts exist. `--thinking off`
on the annotator disables the model's reasoning trace and usually turns a
ten-minute call into a short one:

```bash
bash scripts/insert_key_grasp/run.sh --insert \
  --insert-vlm-command 'python3 -m scripts.insert_key_grasp.insertion_vlm_deepseek --thinking off' \
  --output-dir outputs/insert_key_grasp/fast_insert
```

`--insert-annotation PATH` reuses an already saved annotation (a frame folder or
a file such as `vlm_response.txt`) for the standoff instead of calling the model
again. The reuse is recorded in `vlm_reuse.json` with the landmark drift against
the annotated view and is refused above 30 px. It applies to the standoff only;
a rotation review still asks the model, since that frame is captured after the
rotation. Reusing is safe for the angle because the yaw now comes from the
tracked mask, but the SAM2 seed boxes still assume a similar view.

At the initial standoff the key can hide the slit completely. When the model
answers `uncertain`, or its annotation fails the geometry checks, the wrist
first moves up to 20 mm toward the image-down direction (the camera axis that
pushes static scene points toward the top of the wrist image), keeping the held
key in place while the slot rises above it. It re-captures, overwrites
`standoff_checkpoint.json` with the new pose and view, and asks again, for at
most two offsets. The offsets, projected slot rise and the reason for each
retry are saved in `insertion/clear_view.json`; the run stops only after the
last offset still fails. `--thinking off` on the annotator disables the model's
reasoning trace for faster debugging.

That same image-down offset is applied once to a fresh standoff **before** the
annotation, right after staging: the held key moves with the camera, so the
stationary opening rises clear of it and the opening mask is not hidden behind
the key when SAM2 is seeded and measured. The applied shift, the projected slot
rise (typically ~45 px at the default 20 mm step) and the resulting frame are
written to `insertion/pre_rotation_offset.json`. Because the base then fills
more of the view, the model often returns a full-frame `base_box`; that is
harmless, since housing tracking degrades to `sam2_only` instead of aborting.
`--insert-annotate-first` restores the previous order (annotate on the wide
standoff, offset afterwards).

An opening box that sits entirely inside the key box's horizontal span is
treated as the dark key tip in front of the slit, not as the slit, and triggers
the same clear-view offset. After the initial yaw rotation the model reviews
the key again; if that review asks for another yaw instead of `keep`, one
bounded correction is applied from the review's own annotation and a fresh
review must return `keep` before descent. A second disagreement still stops.

### Resume without replaying the handover

The insertion flow saves `insertion/standoff_checkpoint.json` before the first
visual review and `insertion/pre_descent_checkpoint.json` after yaw and slot
verification, before alignment/approach motion. To save and stop at the latter:

```bash
bash scripts/insert_key_grasp/run.sh --capture-insert-pose \
  --insert-vlm-command 'python3 -m scripts.insert_key_grasp.insertion_vlm_deepseek' \
  --output-dir outputs/insert_key_grasp/save_insert_pose
bash scripts/insert_key_grasp/resume_insert.sh \
  outputs/insert_key_grasp/save_insert_pose/insertion/pre_descent_checkpoint.json \
  --output-dir outputs/insert_key_grasp/resumed_insert
```

An aligned checkpoint reuses its annotation and starts a fresh SAM2 tracker
without another VLM call. To stop before any VLM call, omit `--insert-vlm-command`
in the capture run and resume from `standoff_checkpoint.json`; that resume still
needs visual review (or `--insert-seed` with a matching saved annotation).
The files store joint/drive and key states, not PhysX contact caches. Resume
rebuilds the same seed-0 scene and rejects grasp slip. A standoff resume captures
and annotates a fresh view; a pre-descent resume also rejects a wrist view that
no longer matches its reused annotation.
To split the third stage immediately before the post-rotation VLM review, use
`--stop-after-insert-rotation` as shown above. The first half performs the initial
annotation and physical rotation, captures `rotation_review`, and saves
`rotation_review_checkpoint.json` without calling the review model. Resuming that
checkpoint performs the review and starts a fresh SAM2 tracker from the accepted
review image; it does not repeat the initial annotation or physical rotation. If
the initial annotation is already `keep`, no rotation review is needed and the
first half instead stops with the usual verified `pre_descent_checkpoint.json`.
To collect all annotations in the first run, supply
`--insert-vlm-command 'python3 -m scripts.insert_key_grasp.insertion_vlm_deepseek'`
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
`instruction`, in native wrist-image pixels. `uncertain` or invalid geometry at
the standoff triggers the clear-view offsets above; elsewhere it stops the
stage. No backend is contacted in the default transfer-only run.

The insertion controller uses **only the right wrist**, not head-camera evidence.
The earlier handover still uses its existing two-camera checks; video still
includes all three views for inspection. The annotator marks `base_box` around the
entire slot housing and two widely separated `base_points` on its top surface,
in addition to the key, slit, entry and slit-axis annotations. Old insertion
seeds without these base fields must be reannotated in a matching fresh view.

The controller starts a separate SAM2 stream for the exposed key, slit and base
at the first annotated standoff, before yaw rotation. It tracks every rotation
step, review view, approach and insertion step without resetting that stream.
Housing tracking is an accuracy aid, not a requirement: when the base mask
cannot be initialized (for example the model returns a full-frame `base_box`),
the stage logs `INSERT_BASE_TRACK_SKIPPED`, writes `insertion/base_track.json`,
and follows the segmented opening alone (`mode: sam2_only`). In that mode the
opening entry is the mask centroid projected onto the slot plane, the review
skips the base-position cross-check, and the run stops as soon as SAM2 loses the
opening, because no housing prediction is available to carry it.

`--insert-simple` replaces the whole orientation stage with a single servo: no
axis measurement, no rotation, no review, no housing track. It repeatedly aligns
the key mask's topmost pixel with the opening mask's topmost pixel in the slot
plane, then descends 4 mm vertically, up to 24 steps or 26 mm below the surface.
If SAM2 loses either mask it skips the lateral correction and keeps descending,
which is the intended behaviour when the slit is occluded. Per-step depth, mask
pixel counts, both tops and the applied offset go to `insertion/simple_insert.json`.
Because the key occludes the opening on the way down, the opening's top is
averaged over the last `5` measurements (taken in the slot plane, so camera
motion between steps does not bias the filter) and the target sits
`--insert-top-margin` pixels (default `4`) below it, so the tip enters the
opening instead of grazing its edge. A run of more than five frames without the
opening stops correcting and keeps descending.
Aiming at the top edge is biased laterally, because the opening is elongated and
its topmost row is one extreme of the slot. The default `--insert-target mixed`
therefore takes the lateral aim from the centre of the largest inscribed disc
(the round end a key actually enters) while keeping the vertical aim relative to
the top edge; the disc centre itself sits ~31 px lower and would dive.
`center` and `top` aim at both coordinates from one feature. The key's own aim
point is the centroid of its top five rows rather than a single row's median.
The key's aim point is also projected onto a plane at the tip's own height, not
onto the slot plane: at a ~45 mm standoff the parallax between those two planes
is about 16 mm, which otherwise shows up as a constant lateral offset after
insertion.
While `depth_m < 0` the tip is still above the slot plane, so the stage descends
straight down without any lateral correction and only starts trimming once the
tip reaches the plane; per-step records carry `descend_only` for that.
The rigid-grasp tolerance is also relaxed in this mode (`10 mm` / `20 deg`
instead of `2.5 mm` / `6 deg`): driving the key into the slot deflects it past
the alignment-stage limit, which aborted a run at 6.9 deg just above the plane.
It is meant to run as stage 3B from the stage 3A boundary, e.g.
`resume_insert.sh .../rotation_review_checkpoint.json --insert-simple`: that
boundary stops before its review annotation, so the simple path annotates the
rotated view once to seed SAM2 and then descends without any further check.
Pass `--insert-mask-source` to drop that call too: it rebuilds the SAM2 prompts
from a frame's saved `mask_1`/`mask_2` (bounding box plus a centroid point)
instead of asking the model. The argument accepts a frame folder or a whole run
directory, in which case the latest frame containing masks is used. Stage 3B
restores the same pose as 3A's last frame, so those boxes apply directly.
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
Reference-mask pixels on the wrist-image border are also excluded: the housing
can be clipped there, and after camera motion that clipped edge lands inside
the image and would otherwise be compared against a real contour.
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
the DeepSeek endpoint, runs GPU SAM2 on the saved wrist sequence and uses its
recorded camera poses. `records.json` and per-frame `base_tracking.png` report the checks.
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

The receiver's initial camera position is a fixed offset from the left tool;
it does not read the key pose. `--stop-at-handover-ready` captures RGB before
checking the visual annotations or attempting the actual handoff.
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
both cameras' prompts may need to be refreshed. Pass a retuned JSON file with
`--transfer-prompts PATH`. Inspect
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
The selected bow pixels are triangulated once and stored in the left tool
frame. Every subsequent view reprojects that same 3D point; SAM2 checks mask
support without changing the target. Missing support or inconsistent initial
triangulation stops approach. There is no whole-key centroid fallback.

Fine alignment uses key-minus-grasp-center errors from both cameras,
with calibrated image Jacobians and a maximum 8 mm movement per observation.
The head midpoint must be within 3.5 px of the key and the wrist midpoint within
9 px; perpendicular distances must be within 3/7 px respectively and the key
must fall inside the middle 60% of both fingertip segments. The 9 mm contact
gate uses the visual anchor, not the key pose. The 8 cm general tool-reference
clearance becomes 2.5 cm **only in receiver transfer moves**, which also enforce
6 mm translation/0.05 rad orientation tracking checks even if preparation's
checks have been manually disabled. This clearance is not collision planning.

After both-view alignment, the right gripper closes in five increments. The
fixed head camera checks local bow motion against the expected projection;
loss of visible features stops release. Aperture must also pass before the left
gripper opens. No arm correction uses extrapolated points during closure.
The receiver then withdraws 35 mm in seven 5 mm steps. Each `right_withdraw_01`
through `right_withdraw_07` captures a frame and updates the same local bow
tracker in the head camera before the next move. If tracking or reprojection
fails, the sequence stops. The receiver then lifts 35 mm; only a successful
right-only hold check produces `transferred_to_right`. The key is never attached
or teleported. Before the donor returns, the receiver moves another 50 mm toward
world +X (`RIGHT_KEY_CLEARANCE_M` in `handover.py`) so the still-open donor
fingers cannot drag against the held key during their return rotation; the
clearance pose is captured as `right_key_cleared` and recorded in the transfer
result.
`transfer_observations.json`, `right_roll_check.json`, `transfer_preclose_gate.json`,
`right_close_check.json`, and `transfer_result.json` record these stages.
Servo observation folders contain both views' masks and overlays. Closure and
hold-test folders log head-camera reprojection checks. Lift verification,
checkpoint restoration, and insertion are separate stages and still use
simulator state; this handover is not an end-to-end benchmark policy.
The continuous `execution.mp4` includes all the new motion and release stages.

Artifacts include `initial_state.json`, `visual_plan.json`, `motions.json`,
`observations.json`, `preclose_gate.json`, per-frame RGB/masks/overlays, and
`result.json` or `failure.txt`. Lift and handover checks are in `lift_check.json`
and `handover_check.json`; `left_rotation_check.json` records the yaw convention,
donor yaw command and right-arm joint drift while it waits. Post-close frames are listed in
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

## Initial-bbox model comparison

`vlm_bbox_benchmark.py` sends every stage that produces first-frame SAM2 boxes
to the three vision models configured for the Tongji provider in the DeepSeek
Harness profile. It reads the model ids from
`$DSH_PROFILE_DIR/cordis.patch.yml` (fallback
`~/.dsh/profiles/web/cordis.patch.yml`) and the `TONGJI_API_KEY` credential from
the harness store. Covered stages: grasp initialization (left wrist), handover
head and right wrist, insertion standoff, and the post-rotation review. The
grasp/handover stages normally reuse the saved `prompts.json` /
`transfer_prompts.json`; the benchmark asks each model to regenerate those
initial boxes with an equivalent instruction. The insertion stages reuse
`VLM_INSTRUCTION`.

```bash
python3 scripts/insert_key_grasp/vlm_bbox_benchmark.py
python3 scripts/insert_key_grasp/vlm_bbox_benchmark.py --stages insertion_standoff \
  --models Kimi-K3.1-Pro,GLM-5.3-Flash
```

Each call is timed serially. A timestamped run folder under
`outputs/insert_key_grasp/vlm_bbox_benchmark/` holds `results.json` (raw reply,
parsed boxes, usage and elapsed time), `summary.csv`, `summary.md`, per-call
raw JSON and an annotated overlay. Reference boxes are the existing saved
annotations, not independent ground truth. `--dry-run` prints the plan without
calling the endpoint.

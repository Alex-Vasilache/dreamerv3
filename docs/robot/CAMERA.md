# The phone camera: the arena's foveated vision on the real robot

Status 2026-12-14: built and checked without hardware (parity, cost, a smoke
run against a fake phone). Not yet run on the phone; the app side is a patch
(`tools/robot/dev/dreamerbridge_camera.patch`) waiting to be applied and built.
Off by default: with `env.robot.camera False` the spaces, the wire format and
the policy manifest are byte-for-byte what they were.

## What the agent sees

The same as in the arena (`embodied/envs/arena.py`, `vision: retina`, the
settings of e45312):

| | arena (sim) | real robot (this) |
|---|---|---|
| camera | MuJoCo eye camera, 70 deg fovy | the phone's **front** camera (screen side, looks out of the face) |
| frame | 192 x 192 render | central square of a 640 x 480 CameraX frame, box-filtered to 192 x 192 |
| frame rate | new render every `cam_every 2` steps at 65 Hz | newest camera frame taken every `cam_every 2` steps (camera ~30 fps) |
| retina | `Retina(192, 48, fovea 4, reach 96, ecc)` | the same, `numpy_vision.Retina`, output bit-identical |
| gaze | action `gaze` (2), target = 0.5 x clip(a), low-passed tau 80 ms | the same (`numpy_vision.Eye`, on the phone) |
| gaze in obs | `life[0:2]` | `gaze_pos` (2) -- obs and action keys must differ |
| encoder | `enc.simple` depth 16, mults 2-3-4, kernel 3, strided | the same (`robot_camera` block) |

Config: `--configs robot robot_camera` (sets `env.robot.camera True` and the
strided conv encoder/decoder). The `env.robot.cam_*` keys mirror the arena's:
`cam_eye 48, cam_fovea 4, cam_reach 96, cam_mode ecc, cam_render 192,
cam_every 2, cam_gaze True, cam_gaze_scale 0.5, cam_gaze_tau_s 0.08`.
`cam_gaze False` keeps the image fixed at the centre (no gaze action).

Field of view: the Pixel 3a front camera is 84 deg diagonal (4:3), so the
central square is about 57 deg wide, not the arena's 70. For learning from
scratch on the robot this does not matter; a sim-to-real comparison should set
the arena's `cam_fov` to the measured value. Mounting tilt likewise.

## Where each part runs

```
CameraX (Kotlin, own thread)          Python control loop (Chaquopy)
 640x480 RGBA, keep-only-latest        every control step:
 -> centre square, upright,             Eye.observe(): every cam_every steps
    box filter to 192x192 RGB  ------>    take the newest frame (integral image,
 EyeCamera.latest() / frameCount()        once per frame); retina at the gaze
                                        NumpyPolicy: MLP(vec) ++ CNN(eye) tokens
                                          -> posterior -> actor (drive, gaze)
                                        Eye.move(gaze action) for the next step
                                        obs frame: header + 6912-byte blob
```

- **Retina on the phone**, in numpy (`dreamerv3/deploy/numpy_vision.py`).
  Sending the 192 px frame instead would be 110 KB per step (7 MB/s). The
  retina is split: the integral image is built once per camera frame
  (`set_frame`), each step only gathers 4 x 48 x 48 box corners at the current
  gaze. Exactly the arena's numbers: a padded-free int32 integral image with
  the same edge rounding (`test_numpy_vision.py`: 0 of 2.8 M pixels differ).
- **Gaze state on the phone.** The phone owns it in both modes, so the image
  and the gaze it was taken at always belong together. Onboard, the policy's
  gaze action moves it (`PolicyRunner.act`); when the trainer drives, the act
  frame carries `gaze` and the app moves it. A reset re-centres it.
- **The conv encoder on the phone** (`numpy_vision.ConvEncoder`, hooked into
  `NumpyPolicy._encode`): im2col + one matmul per layer. Its tokens follow the
  MLP's, as `rssm.Encoder` concatenates them. The actor has one head per action
  key (`meta['act_keys'] = ['drive', 'gaze']`), concatenated in sorted order
  as `DictConcat` feeds them back to the RSSM.
- **Ahead of the sensors.** The next image is fixed once the gaze has moved
  (end of `act`), so `PolicyRunner.prepare()` -- which already runs the GRU in
  the slack after the wheels were driven -- also forms the retina and runs the
  conv encoder. `act()` then finds the tokens cached and only the MLP,
  posterior and actor are on the sensor-to-wheels path. The image is then at
  most one control period older than at sensing time (the camera pipeline's
  own latency, ~30-60 ms, is larger).

## How frames reach the trainer

The obs frame already had a binary blob slot, unused upstream. With the camera
on it carries the retina image the policy saw, raw RGB uint8, plus in the
header `eye` (shape), `gaze` (the gaze it was taken at), `gaze_act` (onboard:
the gaze action the phone's policy took, recorded as `executed/gaze` the way
the wheels are) and `eye_age_ms`. Packer: `bridge_link.eye_frame`; reader:
`robot.py:_take_eye`. A frame without an image keeps the previous one and
counts `log/eye_missing`.

Bandwidth: 6912 B + ~0.1 KB header per step, **450 KB/s (3.6 Mbit/s) at
65 Hz**, about 7x the proprio stream. Fine on the lab WiFi. It is *not* fine
on the Saion-Europe link, where one TCP connection tops out near 200 KB/s
(`weight_streams` note in robot.py): run the trainer near the robot (IAS for
the Germany robot), or use `cam_eye 32` (3 KB/step, 200 KB/s) at a cost in
acuity. Not compressed: the retina is noisy camera data, zlib would gain
~1.3x for CPU on the phone.

Replay: 6.9 KB per step is 6.9 GB per 1e6 steps (the robot block keeps 1e6 =
4.3 h), on top of the proprio data; the online actor keeps its own copy
(`online_actor_replay_size`). Size `--mem` accordingly or lower both.

## Cost

Measured on a Saion CPU (Xeon Gold 6130, `test_numpy_vision.py`), scaled to
the Pixel 3a by the proprio policy step (3.49 ms there, 0.70 ms here, x5.0):

| | Saion CPU | Pixel 3a (est.) |
|---|---|---|
| proprio step (today's policy) | 0.70 ms | 3.49 ms (measured) |
| conv encoder (48x48x3 -> 6x6x64, ~3.5 M MAC) | 0.73 ms | ~3.6 ms |
| retina sample (per step) | 0.25 ms | ~1.3 ms |
| set_frame (per camera frame, every 2nd step) | 0.50 ms | ~2.5 ms |
| full camera step, no prepare | 1.59 ms | ~7.9 ms |
| `act()` after `prepare()` (on the sensor path) | 0.53 ms | ~2.6 ms |

So against the 15.4 ms period at 65 Hz the whole camera step fits even
without `prepare`, and with it the sensor-to-wheels part is smaller than
today's proprio step. EyeCamera's own conversion (640x480 -> 192x192 box
filter in Kotlin, on the camera thread) is not measured; `EyeCamera.info()`
reports `analyze_ms`, printed at camera start. The policy export grows from
5.4 to 8.0 MB float32 (2.0 MB int8; int8 moves the action mean by 1e-4).

## Checks

| check | result |
|---|---|
| `tools/robot/dev/test_numpy_vision.py`: retina vs `embodied/envs/retina.py` | 0 pixels differ (400 frames, both retina modes) |
| same: NumpyPolicy vs the real `Agent.policy` (`robot robot_camera`, fresh weights, 60 steps, 30 camera frames, gaze moving) | max rel err tokens 8e-7, deter 1e-6, logits 3e-6, drive and gaze heads 6e-6 |
| same: `PolicyRunner.prepare()` ahead | actions identical (0 difference) |
| smoke: real `SmartphoneRobot` + online trainer (`robot robot_camera`, onboard, int8 pushes) on a P100 vs `fake_onboard_phone.py` with a synthetic camera, 5 min onboard | bootstrap then onboard; 138 camera-policy pushes installed (every 2.2 s); 6852 camera frames; `train/loss/eye` 29 -> 19 in the first minutes, learner 4.3k samples/s; replay holds `eye`, `gaze_pos` and the phone's `gaze` action, and the recorded gaze obeys the low-pass to 1.5e-8; 0 eye frames missing. (49.7 of 65 Hz held: the fake phone shared 3 CPUs with the learner and actor; not a phone number.) |
| regressions (camera off) | `test_onboard_protocol.py` OK, `test_driver_executed.py` 4 passed, `test_numpy_hrl_policy.py --configs robot robot_hrl` OK |

## Not done / next

- Not run on the phone. The Kotlin conversion, the Chaquopy byte[] ->
  numpy path (buffer protocol, with a `bytes()` fallback) and the front
  camera's orientation need checking on the device: hold something to the
  robot's left and check it is on the left of the eye image (TensorBoard
  report with `--run.log_video True`, or a replay chunk).
- The sims (`robot_sim`, `robot_mujoco`) do not render a camera: with
  `camera True` they would feed black images. `robot_life` has its own
  camera (`life_vision`), not wired to these keys.
- Emotion on a camera policy: `deploy/emotion.py` rolls the prior with
  2-dim actions; with the gaze head the action is 4-dim. Untested.

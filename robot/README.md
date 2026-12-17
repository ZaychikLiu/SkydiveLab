# MT1 reaching with two fixed cameras

[Meta-World evaluation](https://metaworld.farama.org/evaluation/evaluation/) counts an episode as successful if any step returns `info["success"] == 1`. This run uses the 50 training goal positions of MT1 reach-v3, one episode each, with a 500-step cap. Each action advances the actual MuJoCo simulator. No physical robot, language model, network inference or desktop frames are involved.

| Policy | Input | Successful episodes, seed 17 |
|---|---|---:|
| idle | Zero command | 0/50 |
| center | Fixed workspace midpoint, integrated commands | 8/50 |
| state | Meta-World scripted expert with observation including goal | 50/50 |
| rgb | Two 192×192 fixed RGB views every 12 steps, integrated commands | 50/50 |
| rgb_proprio | Same images and current hand xyz | 50/50 |
| rgb with stride 500 | Only the two initial images, integrated commands | 50/50 |

The two-camera policy detects a red marker in the built-in topview and corner2 images. It estimates the target by triangulation with fixed camera calibration. The RGB controller estimates its own pose from the commanded Cartesian increments, a known reset position and a 45 mm fingertip offset. The offset was calibrated against simulator geometry during a five-goal development run on seed 11. The evaluation seed is different. No dynamic goal coordinates, depth maps, segmentation masks, rewards or success flags are passed to the visual controllers. Only the evaluator uses success to stop. The state expert can emit an action-clipping warning. Commands are clipped to the action bounds before stepping.

The goal never moves. Matching the state expert here establishes that the visual path works on this task. The first-image control reached the same score. This experiment offers no evidence for an advantage from continuous observation and says little about contact manipulation or instruction following. The state policy is a privileged reference, not a mathematical upper bound.

## Reproduction

Run inside this directory with a fresh Python 3.11 environment. The recorded results used macOS offscreen rendering. On a Linux TPU host the following is a CPU payload for the fleet scheduler's CPU job class. It requires the OSMesa shared library on the worker. Linux software rendering reproduced the same success counts. Avoid setting MUJOCO_GL on macOS.

```sh
python3.11 -m venv /tmp/robot-reach
. /tmp/robot-reach/bin/activate
python -m pip install -r requirements.txt
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
python -c 'import ctypes; ctypes.CDLL("libOSMesa.so.8")'
python reach.py --seed 17 --output /tmp/reach17.json
python reach.py --seed 17 --policies rgb --stride 500 --output /tmp/once17.json
```

For a non-rendering smoke test run `python reach.py --policies idle center state --episodes 2 --steps 60 --output /tmp/smoke.json` before exporting OSMesa variables. No job is submitted by this script. TPU cores are unused.

## TPU-RTX projection test

[Device run](rtx_tpu.json) with [TPU-RTX](https://github.com/ZaychikLiu/tpu-rtx/tree/9ad99c9b687be0d2171e123e55b4059b0b5d91bd), Python 3.12, JAX TPU 0.10.2, MuJoCo 3.3.7, Meta-World 3.0.0, Gymnasium 1.2.1 and packaging 26.4. Put the renderer checkout on PYTHONPATH, then run `python robot/rtx_bridge.py --tpu --output rtx.json` from the project root. The older JAX 0.4.38 lacks the expected Pallas CompilerParams interface.

The model adapter represents the MuJoCo goal site with a previously transparent sphere in the rendering view only. A host simulator supplies actual poses. The device renders meshes and marker ID masks for 8 poses with 2 fixed cameras. The scorer checks 16/16 segmentation centers against a pinhole projection, with worst error 0.200 px. Independent color triangulation recovered 8/8 goals within 7.78 mm. This checks projection and readout only. The state and target marker are supplied by the simulator, and the controller is evaluated separately. The test uses known colors and camera calibration.

## Mid-episode redirects

Run `python redirect.py --seed 27 --output redirect27.json` in the reach environment. This custom perturbation changes the goal once between steps 6 and 13 to another MT1 training position more than 11 cm away. The arm is not reset. Only post-change successes count, with a 100-step total limit. The evaluator verifies agreement of the displayed position, simulator success and TCP distance. Policies do not receive the new goal or switch time. Initial uses one stereo pair. Static filter and retarget both observe every six steps. Static filter rejects changes larger than 4 cm, while retarget accepts a fresh valid triangulation. This is a custom control experiment outside the official benchmark.

On seed 27 the [baseline](redirect27.json) scored 0/50 with the initial pair, 0/50 with the static filter, and 11/50 with unconditional retargeting. In diagnostic images, occlusion sometimes left small red highlights on the gripper that passed the color test. The checked estimator requires at least 12 and 2 red pixels in the respective views and at most 12 mm between the two viewing rays. On rejection the controller retains its previous target.

The [checked runs](checked.json) scored 48/50 on the same switches and 49/50 on a fresh training-task draw with seed 905. Run the command above with `--checked` and each seed, using a different output file per seed. Only the checked policy ran on 905. All runs used host CPU physics and OSMesa. These color and camera thresholds are specific to this scene. The controller has no language input. This test isolates the effect of updating a visual target during motion.

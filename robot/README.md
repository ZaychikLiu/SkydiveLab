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

Run inside this directory with a fresh Python 3.11 environment. The recorded results used macOS offscreen rendering. On a Linux TPU host the following is a CPU payload for the fleet scheduler's CPU job class. It requires the OSMesa shared library on the worker. Linux software rendering has not been verified. Avoid setting MUJOCO_GL on macOS.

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

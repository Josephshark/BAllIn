from pathlib import Path
import threading
import time
import mujoco
import mujoco.viewer
import numpy as np
from pynput import keyboard

MODEL_PATH = Path(__file__).resolve().parent / "models" / "ball_only.xml"

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)
ball_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")

FORCE_MAG = 15.0     # N for held movement keys
TORQUE_MAG = 3.0     # N*m for held yaw/spin keys
YAW_RATE = 1.8       # rad/s heading turn rate when holding q/e
CAM_DISTANCE = 2.2   # meters behind ball
CAM_ELEVATION = -22  # degrees downward pitch

MOVE_KEYS = {"u", "h", "j", "k", "q", "e"}

lock = threading.Lock()
state = {
    "force": np.zeros(3, dtype=np.float64),
    "torque": np.zeros(3, dtype=np.float64),
    "offset": np.zeros(3, dtype=np.float64),
    "pulse_until": 0.0,
    "keys_held": set(),
    "yaw": 0.0,
    "follow_cam": True,
    "reset": False,
}

presets = {
    "center": np.zeros(3, dtype=np.float64),
    "top": np.array([0.0, 0.0, 0.25], dtype=np.float64),
    "front": np.array([0.30, 0.0, 0.0], dtype=np.float64),
    "side": np.array([0.0, 0.25, 0.12], dtype=np.float64),
}


def keys_to_ft(keys_held: set[str], yaw: float, dt_sim: float) -> tuple[np.ndarray, np.ndarray, float]:
    new_yaw = yaw
    if "q" in keys_held:
        new_yaw += YAW_RATE * dt_sim
    if "e" in keys_held:
        new_yaw -= YAW_RATE * dt_sim

    # Body/heading frame: u = -X, j = +X, h = -Y, k = +Y
    f_body = np.zeros(3, dtype=np.float64)
    if "u" in keys_held:
        f_body[0] -= FORCE_MAG
    if "j" in keys_held:
        f_body[0] += FORCE_MAG
    if "h" in keys_held:
        f_body[1] -= FORCE_MAG
    if "k" in keys_held:
        f_body[1] += FORCE_MAG

    c, s = np.cos(new_yaw), np.sin(new_yaw)
    f_world = np.array(
        [
            c * f_body[0] - s * f_body[1],
            s * f_body[0] + c * f_body[1],
            0.0,
        ],
        dtype=np.float64,
    )

    t_world = np.zeros(3, dtype=np.float64)
    if "q" in keys_held:
        t_world[2] += TORQUE_MAG
    if "e" in keys_held:
        t_world[2] -= TORQUE_MAG

    return f_world, t_world, new_yaw


def on_press(key):
    try:
        ch = key.char.lower()
    except AttributeError:
        return
    with lock:
        if ch == "x":
            state["reset"] = True
        elif ch == "c":
            state["follow_cam"] = not state["follow_cam"]
            print(f"[CAM FOLLOW] {state['follow_cam']}")
        elif ch in MOVE_KEYS:
            state["keys_held"].add(ch)


def on_release(key):
    try:
        ch = key.char.lower()
    except AttributeError:
        return
    with lock:
        state["keys_held"].discard(ch)


def input_worker():
    print("\n--- Controls ---")
    print("  Hold u/j       -> -X / +X force (heading frame)")
    print("  Hold h/k       -> -Y / +Y force (heading frame)")
    print("  Hold q/e       -> +/-Z yaw torque & rotate heading/camera")
    print("  Press c        -> toggle chase camera follow")
    print("  Press x        -> reset ball & yaw")
    print("  f x y z / t x y z / center|top|front|side -> terminal commands")
    print("----------------\n")

    while True:
        try:
            cmd = input().strip().lower().split()
        except EOFError:
            break
        if not cmd:
            continue

        with lock:
            if cmd[0] in {"reset", "x"}:
                state["reset"] = True
                print("[RESET]")
            elif cmd[0] == "cam":
                state["follow_cam"] = not state["follow_cam"]
                print(f"[CAM FOLLOW] {state['follow_cam']}")
            elif cmd[0] in presets:
                state["offset"] = presets[cmd[0]].copy()
                print(f"[POINT] {cmd[0]} -> {state['offset']}")
            elif cmd[0] == "f" and len(cmd) == 4:
                try:
                    state["force"] = np.array(
                        [float(cmd[1]), float(cmd[2]), float(cmd[3])], dtype=np.float64
                    )
                    state["torque"] = np.zeros(3, dtype=np.float64)
                    state["pulse_until"] = time.perf_counter() + 0.5
                    print(f"[FORCE] {state['force']} at {state['offset']}")
                except ValueError:
                    print("Invalid numbers. Example: f 15 0 0")
            elif cmd[0] == "t" and len(cmd) == 4:
                try:
                    state["torque"] = np.array(
                        [float(cmd[1]), float(cmd[2]), float(cmd[3])], dtype=np.float64
                    )
                    state["force"] = np.zeros(3, dtype=np.float64)
                    state["pulse_until"] = time.perf_counter() + 0.5
                    print(f"[TORQUE] {state['torque']} at {state['offset']}")
                except ValueError:
                    print("Invalid numbers. Example: t 0 5 0")
            else:
                print("Unknown command. Try: 'f 15 0 0', 't 0 5 0', 'top', 'cam', or 'x'")


listener = keyboard.Listener(on_press=on_press, on_release=on_release)
listener.start()
threading.Thread(target=input_worker, daemon=True).start()

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        t0 = time.perf_counter()
        dt_sim = model.opt.timestep

        with lock:
            if state["reset"]:
                mujoco.mj_resetData(model, data)
                state["force"][:] = 0.0
                state["torque"][:] = 0.0
                state["pulse_until"] = 0.0
                state["keys_held"].clear()
                state["yaw"] = 0.0
                state["reset"] = False

            f_key, t_key, new_yaw = keys_to_ft(state["keys_held"], state["yaw"], dt_sim)
            state["yaw"] = new_yaw
            yaw = state["yaw"]
            follow_cam = state["follow_cam"]

            now = time.perf_counter()
            if now < state["pulse_until"]:
                f_now = f_key + state["force"]
                t_now = t_key + state["torque"]
            else:
                f_now = f_key
                t_now = t_key
            off_now = state["offset"].copy()

        data.xfrc_applied[:] = 0.0
        data.qfrc_applied[:] = 0.0
        if np.any(f_now) or np.any(t_now):
            app_pt = np.asarray(data.xpos[ball_body_id] + off_now, dtype=np.float64)
            mujoco.mj_applyFT(
                model,
                data,
                f_now,
                t_now,
                app_pt,
                ball_body_id,
                data.qfrc_applied,
            )

        mujoco.mj_step(model, data)

        if follow_cam:
            viewer.cam.lookat[:] = data.xpos[ball_body_id]
            viewer.cam.distance = CAM_DISTANCE
            viewer.cam.elevation = CAM_ELEVATION
            viewer.cam.azimuth = np.degrees(yaw) + 180.0

        viewer.sync()

        dt = dt_sim - (time.perf_counter() - t0)
        if dt > 0:
            time.sleep(dt)

listener.stop()
from pathlib import Path
import threading
import time
import mujoco
import mujoco.viewer
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "models" / "ball_only.xml"

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)
ball_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")

lock = threading.Lock()
state = {
    "force": np.zeros(3),        # World force (N)
    "torque": np.zeros(3),       # World torque (N*m)
    "offset": np.zeros(3),       # Offset from ball center (m)
    "pulse_until": 0.0,          # Timestamp when impulse stops
    "reset": False,
}

presets = {
    "center": np.zeros(3),
    "top": np.array([0.0, 0.0, 0.25]),
    "front": np.array([0.30, 0.0, 0.0]),
    "side": np.array([0.0, 0.25, 0.12]),
}


def input_worker():
    print("\n--- Terminal Commands (Type and press Enter) ---")
    print("  f <x> <y> <z>  -> 0.5s force pulse in N (e.g., 'f 15 0 0')")
    print("  t <x> <y> <z>  -> 0.5s torque pulse in N*m (e.g., 't 0 5 0')")
    print("  center | top | front | side -> move where force is applied")
    print("  r              -> reset ball to center")
    print("------------------------------------------------\n")

    while True:
        try:
            cmd = input().strip().lower().split()
        except EOFError:
            break
        if not cmd:
            continue

        with lock:
            if cmd[0] == "r":
                state["reset"] = True
                print("[RESET]")
            elif cmd[0] in presets:
                state["offset"] = presets[cmd[0]].copy()
                print(f"[POINT] {cmd[0]} -> {state['offset']}")
            elif cmd[0] == "f" and len(cmd) == 4:
                try:
                    state["force"] = np.array([float(cmd[1]), float(cmd[2]), float(cmd[3])])
                    state["torque"] = np.zeros(3)
                    state["pulse_until"] = time.time() + 0.5
                    print(f"[FORCE] {state['force']} at {state['offset']}")
                except ValueError:
                    print("Invalid numbers. Example: f 15 0 0")
            elif cmd[0] == "t" and len(cmd) == 4:
                try:
                    state["torque"] = np.array([float(cmd[1]), float(cmd[2]), float(cmd[3])])
                    state["force"] = np.zeros(3)
                    state["pulse_until"] = time.time() + 0.5
                    print(f"[TORQUE] {state['torque']} at {state['offset']}")
                except ValueError:
                    print("Invalid numbers. Example: t 0 5 0")
            else:
                print("Unknown command. Try: 'f 15 0 0', 't 0 5 0', 'top', or 'r'")


threading.Thread(target=input_worker, daemon=True).start()

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        t0 = time.time()

        with lock:
            if state["reset"]:
                mujoco.mj_resetData(model, data)
                state["force"][:] = 0.0
                state["torque"][:] = 0.0
                state["pulse_until"] = 0.0
                state["reset"] = False

            active = time.time() < state["pulse_until"]
            f_now = state["force"].copy() if active else np.zeros(3)
            t_now = state["torque"].copy() if active else np.zeros(3)
            off_now = state["offset"].copy()

data.xfrc_applied[:] = 0.0
        data.qfrc_applied[:] = 0.0
        if np.any(f_now) or np.any(t_now):
            app_pt = data.xpos[ball_body_id] + off_now
            mujoco.mj_applyFT(
                model,
                data,
                np.asarray(f_now, dtype=np.float64),
                np.asarray(t_now, dtype=np.float64),
                np.asarray(app_pt, dtype=np.float64),
                ball_body_id,
                data.qfrc_applied,
            )

        mujoco.mj_step(model, data)
        viewer.sync()

        dt = model.opt.timestep - (time.time() - t0)
        if dt > 0:
            time.sleep(dt)
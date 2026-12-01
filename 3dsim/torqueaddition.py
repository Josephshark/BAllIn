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

# --- Adjustable Omni-Wheel Geometry Parameters ---
BALL_RADIUS = 0.30                  # m (60 cm diameter ball)
WHEEL_RADIUS = 0.06                 # m (omni-wheel radius)
AZIMUTHS_DEG = (0.0, 120.0, 240.0)  # deg around +Z
TILT_DEG = 15.0                     # upward tilt angle of wheels (deg)
CONTACT_ELEV_DEG = 15.0             # elevation of contact above equator (deg)
DRIVE_SIGNS = (1.0, 1.0, 1.0)       # flip to -1.0 for any reversed motor

FORCE_MAG = 15.0     # N for held movement keys
TORQUE_MAG = 3.0     # N*m for held yaw/spin keys
YAW_RATE = 1.8       # rad/s heading turn rate when holding q/e
CAM_DISTANCE = 2.2   # meters behind ball
CAM_ELEVATION = -22  # degrees downward pitch

MOVE_KEYS = {"u", "h", "j", "k", "q", "e"}


def build_omni_geometry(
    ball_radius: float,
    azimuths_deg: tuple[float, float, float],
    tilt_deg: float,
    contact_elev_deg: float,
    drive_signs: tuple[float, float, float],
):
    alpha = np.deg2rad(tilt_deg)
    elev = np.deg2rad(contact_elev_deg)
    r_list, d_list = [], []

    for phi_deg, sgn in zip(azimuths_deg, drive_signs):
        phi = np.deg2rad(phi_deg)
        u_r = np.array([np.cos(phi), np.sin(phi), 0.0], dtype=np.float64)
        u_t = np.array([-np.sin(phi), np.cos(phi), 0.0], dtype=np.float64)
        u_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        r_i = ball_radius * (np.cos(elev) * u_r + np.sin(elev) * u_z)
        d_raw = sgn * (np.cos(alpha) * u_t + np.sin(alpha) * np.cross(u_z, u_t))
        d_hat = d_raw / np.linalg.norm(d_raw)

        r_list.append(r_i)
        d_list.append(d_hat)

    return np.array(r_list), np.array(d_list)


def rotate_xy(vecs: np.ndarray, yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return vecs @ rot.T


R_CONTACTS, D_HATS = build_omni_geometry(
    BALL_RADIUS, AZIMUTHS_DEG, TILT_DEG, CONTACT_ELEV_DEG, DRIVE_SIGNS
)

lock = threading.Lock()
state = {
    "force": np.zeros(3, dtype=np.float64),
    "torque": np.zeros(3, dtype=np.float64),
    "motor_torques": np.zeros(3, dtype=np.float64),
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


def keys_to_ft(keys_held: set[str], yaw: float, dt_sim: float):
    new_yaw = yaw
    if "q" in keys_held:
        new_yaw += YAW_RATE * dt_sim
    if "e" in keys_held:
        new_yaw -= YAW_RATE * dt_sim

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
        [c * f_body[0] - s * f_body[1], s * f_body[0] + c * f_body[1], 0.0],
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
    print("  m <t1> <t2> <t3> -> 0.5s 3-motor torque pulse in N*m (e.g., 'm 0.5 0 0')")
    print("  Hold u/j / h/k   -> -X/+X, -Y/+Y force (heading frame)")
    print("  Hold q/e         -> +/-Z yaw torque & rotate heading/camera")
    print("  Press c / x      -> toggle camera follow / reset")
    print("  f x y z / t x y z / center|top|front|side -> direct wrench tests")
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
            elif cmd[0] == "m" and len(cmd) == 4:
                try:
                    state["motor_torques"] = np.array(
                        [float(cmd[1]), float(cmd[2]), float(cmd[3])], dtype=np.float64
                    )
                    state["force"] = np.zeros(3, dtype=np.float64)
                    state["torque"] = np.zeros(3, dtype=np.float64)
                    state["pulse_until"] = time.perf_counter() + 0.5
                    print(f"[MOTORS] tau={state['motor_torques']} N*m")
                except ValueError:
                    print("Invalid numbers. Example: m 0.5 0 0")
            elif cmd[0] == "f" and len(cmd) == 4:
                try:
                    state["force"] = np.array(
                        [float(cmd[1]), float(cmd[2]), float(cmd[3])], dtype=np.float64
                    )
                    state["torque"] = np.zeros(3, dtype=np.float64)
                    state["motor_torques"] = np.zeros(3, dtype=np.float64)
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
                    state["motor_torques"] = np.zeros(3, dtype=np.float64)
                    state["pulse_until"] = time.perf_counter() + 0.5
                    print(f"[TORQUE] {state['torque']} at {state['offset']}")
                except ValueError:
                    print("Invalid numbers. Example: t 0 5 0")
            else:
                print("Unknown command. Try: 'm 0.5 0 0', 'f 15 0 0', 'top', or 'x'")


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
                state["motor_torques"][:] = 0.0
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
                tau_m = state["motor_torques"].copy()
            else:
                f_now = f_key
                t_now = t_key
                tau_m = np.zeros(3, dtype=np.float64)
            off_now = state["offset"].copy()

        data.xfrc_applied[:] = 0.0
        data.qfrc_applied[:] = 0.0

        # Apply direct key/terminal force & torque if active
        if np.any(f_now) or np.any(t_now):
            app_pt = np.asarray(data.xpos[ball_body_id] + off_now, dtype=np.float64)
            mujoco.mj_applyFT(
                model, data, f_now, t_now, app_pt, ball_body_id, data.qfrc_applied
            )

        # Apply 3 omni-wheel contact forces rotated by current heading yaw
        if np.any(tau_m):
            r_world = rotate_xy(R_CONTACTS, yaw)
            d_world = rotate_xy(D_HATS, yaw)
            f_mags = tau_m / max(WHEEL_RADIUS, 1e-6)
            for i in range(3):
                if f_mags[i] != 0.0:
                    app_pt_i = np.asarray(data.xpos[ball_body_id] + r_world[i], dtype=np.float64)
                    f_i = f_mags[i] * d_world[i]
                    mujoco.mj_applyFT(
                        model,
                        data,
                        f_i,
                        np.zeros(3, dtype=np.float64),
                        app_pt_i,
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
from pathlib import Path
import threading
import time
import mujoco
import mujoco.viewer
import numpy as np
from pynput import keyboard

MODEL_PATH = Path(__file__).resolve().parent / "models" / "ball_stage1.xml"

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)
ball_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")
if ball_body_id < 0:
    raise ValueError("Body 'ball' not found in MJCF model.")

# --- Adjustable Omni-Wheel Geometry Parameters ---
BALL_RADIUS = 0.30                  # m (60 cm diameter ball)
WHEEL_RADIUS = 0.075                # m (15 cm diameter omni-wheel -> 0.075 m radius)
AZIMUTHS_DEG = (35.0, 155.0, 275.0) # deg around +Z
TILT_DEG = -30.0                    # upward/downward tilt of wheel axle (deg)
CONTACT_ELEV_DEG = 30.0             # elevation of contact above equator (deg)
DRIVE_SIGNS = (1.0, 1.0, 1.0)       # flip to -1.0 for any reversed motor

# --- Passive Wheel / Drivetrain Resistance (N / (m/s)) ---
# Models motor back-EMF + gearbox viscous drag along wheel roll & passive roller drag
B_DRIVE = 12.0   # resistance along each wheel's traction direction
B_ROLLER = 2.0   # passive lateral/roller drag tangent to sphere

FORCE_MAG = 15.0     # N for held movement keys
TORQUE_MAG = 3.0     # N*m for held yaw/spin keys
YAW_RATE = 1.8       # rad/s heading turn rate when holding q/e
CAM_DISTANCE = 2.2   # meters behind ball
CAM_ELEVATION = -22  # degrees downward pitch

MOVE_KEYS = {"u", "h", "j", "k", "q", "e"}


def build_omni_geometry_from_angles(
    ball_radius: float,
    azimuths_deg: tuple[float, float, float],
    tilt_deg: float,
    contact_elev_deg: float,
    drive_signs: tuple[float, float, float],
):
    alpha = np.deg2rad(tilt_deg)        # upward/downward tilt of wheel axle (deg)
    elev = np.deg2rad(contact_elev_deg) # contact elevation above equator (deg)
    u_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    r_list, d_list, a_list = [], [], []

    for phi_deg, sgn in zip(azimuths_deg, drive_signs):
        phi = np.deg2rad(phi_deg)
        u_r = np.array([np.cos(phi), np.sin(phi), 0.0], dtype=np.float64)
        u_t = np.array([-np.sin(phi), np.cos(phi), 0.0], dtype=np.float64)

        # Contact point on ball surface
        r_hat = np.cos(elev) * u_r + np.sin(elev) * u_z
        r_hat /= np.linalg.norm(r_hat)
        r_i = ball_radius * r_hat

        # Wheel spin axis: horizontal tangent u_t tilted toward +Z/-Z by `alpha`
        a_raw = np.cos(alpha) * u_t + np.sin(alpha) * u_z
        a_hat = a_raw / np.linalg.norm(a_raw)

        # Traction direction tangent to ball surface (perpendicular to spin axis & radial)
        t_raw = sgn * np.cross(a_hat, r_hat)
        t_hat = t_raw / np.linalg.norm(t_raw)

        r_list.append(r_i)
        d_list.append(t_hat)
        a_list.append(a_hat)

    return (
        np.array(r_list, dtype=np.float64),
        np.array(d_list, dtype=np.float64),
        np.array(a_list, dtype=np.float64),
    )


def build_omni_geometry_from_vectors(
    r_vecs: np.ndarray,
    a_vecs: np.ndarray,
    drive_signs: tuple[float, float, float],
):
    """Build contact offsets, traction unit vectors, and normalized spin axes from FreeCAD vectors (in meters)."""
    r_arr = np.asarray(r_vecs, dtype=np.float64)
    a_arr = np.asarray(a_vecs, dtype=np.float64)
    d_list, a_list = [], []

    for i in range(3):
        r_hat = r_arr[i] / np.linalg.norm(r_arr[i])
        a_hat = a_arr[i] / np.linalg.norm(a_arr[i])
        t_raw = drive_signs[i] * np.cross(a_hat, r_hat)
        d_list.append(t_raw / np.linalg.norm(t_raw))
        a_list.append(a_hat)

    return r_arr, np.array(d_list, dtype=np.float64), np.array(a_list, dtype=np.float64)


def rotate_xy(vecs: np.ndarray, yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return vecs @ rot.T


def draw_wheel_viz(viewer, ball_pos, r_world, d_world, a_world, f_vecs):
    scn = viewer.user_scn
    scn.ngeom = 0
    max_geoms = scn.maxgeom

    def add_line(p0, p1, radius, rgba):
        if scn.ngeom >= max_geoms:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            np.eye(3, dtype=np.float64).flatten(),
            np.asarray(rgba, dtype=np.float64),
        )
        mujoco.mjv_connector(
            g,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            radius,
            np.asarray(p0, dtype=np.float64),
            np.asarray(p1, dtype=np.float64),
        )
        scn.ngeom += 1

    def add_dot(pos, radius, rgba):
        if scn.ngeom >= max_geoms:
            return
        g = scn.geoms[scn.ngeom]
        mat = np.eye(3, dtype=np.float64).flatten()
        mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([radius, 0.0, 0.0], dtype=np.float64),
            np.asarray(pos, dtype=np.float64),
            mat,
            np.asarray(rgba, dtype=np.float64),
        )
        scn.ngeom += 1

    for i in range(3):
        pt = ball_pos + r_world[i]
        r_hat_i = r_world[i] / np.linalg.norm(r_world[i])
        hub_pt = ball_pos + r_world[i] + WHEEL_RADIUS * r_hat_i

        # Cyan dot: wheel contact point
        add_dot(pt, 0.012, [0.1, 0.9, 1.0, 0.95])
        # Magenta rod: wheel axle / spin axis
        add_line(hub_pt - 0.06 * a_world[i], hub_pt + 0.06 * a_world[i], 0.005, [0.85, 0.3, 0.95, 0.95])
        # Green rod: wheel traction/drive direction
        add_line(pt, pt + 0.12 * d_world[i], 0.005, [0.2, 0.95, 0.3, 0.9])
        # Amber rod: net contact traction + drag force vector
        if np.linalg.norm(f_vecs[i]) > 1e-6:
            f_dir = f_vecs[i] / np.linalg.norm(f_vecs[i])
            arrow_len = np.clip(0.08 + 0.02 * np.linalg.norm(f_vecs[i]), 0.08, 0.35)
            add_line(pt, pt + arrow_len * f_dir, 0.008, [1.0, 0.65, 0.1, 1.0])


# --- Startup call ---
R_CONTACTS, D_HATS, A_HATS = build_omni_geometry_from_angles(
    BALL_RADIUS, AZIMUTHS_DEG, TILT_DEG, CONTACT_ELEV_DEG, DRIVE_SIGNS
)

print("R_CONTACTS (m):\n", np.round(R_CONTACTS, 4))
print("D_HATS (unit):\n", np.round(D_HATS, 4))
print("A_HATS (unit):\n", np.round(A_HATS, 4))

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
        if model.nu >= 3:
            data.ctrl[:3] = 0.0

        # Apply direct key/terminal force & torque if active
        if np.any(f_now) or np.any(t_now):
            app_pt = np.asarray(data.xpos[ball_body_id] + off_now, dtype=np.float64)
            mujoco.mj_applyFT(
                model, data, f_now, t_now, app_pt, ball_body_id, data.qfrc_applied
            )

        # Compute 3 omni-wheel contact forces rotated by current heading yaw
        r_world = rotate_xy(R_CONTACTS, yaw)
        d_world = rotate_xy(D_HATS, yaw)
        a_world = rotate_xy(A_HATS, yaw)
        f_mags = tau_m / max(WHEEL_RADIUS, 1e-6)
        f_applied_list = [np.zeros(3, dtype=np.float64) for _ in range(3)]

        # Send commanded motor torques to wheel actuators if present in XML
        if model.nu >= 3:
            for i in range(3):
                data.ctrl[i] = DRIVE_SIGNS[i] * tau_m[i]

        # Ball linear & angular velocity in world frame: cvel = [ang_vel (3), lin_vel (3)]
        omega_b = data.cvel[ball_body_id, :3]
        v_b = data.cvel[ball_body_id, 3:]

        for i in range(3):
            # Surface velocity of ball at contact point i
            v_surf_i = v_b + np.cross(omega_b, r_world[i])

            # Decompose surface velocity along wheel drive axis and passive roller tangent
            v_drive = np.dot(v_surf_i, d_world[i])
            v_lat_vec = v_surf_i - v_drive * d_world[i]

            # Active traction force + passive drivetrain/roller drag
            f_drive_i = f_mags[i] * d_world[i]
            f_drag_i = -B_DRIVE * v_drive * d_world[i] - B_ROLLER * v_lat_vec
            f_total_i = f_drive_i + f_drag_i
            f_applied_list[i] = f_total_i

            if np.linalg.norm(f_total_i) > 1e-9:
                app_pt_i = np.asarray(data.xpos[ball_body_id] + r_world[i], dtype=np.float64)
                mujoco.mj_applyFT(
                    model,
                    data,
                    f_total_i,
                    np.zeros(3, dtype=np.float64),
                    app_pt_i,
                    ball_body_id,
                    data.qfrc_applied,
                )

        mujoco.mj_step(model, data)

        draw_wheel_viz(viewer, data.xpos[ball_body_id], r_world, d_world, a_world, f_applied_list)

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
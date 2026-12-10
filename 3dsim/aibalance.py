import math
from pathlib import Path
import queue
import string
import threading
import time
import tkinter as tk
from tkinter import filedialog
import matplotlib.pyplot as plt
import mujoco
import mujoco.viewer
import numpy as np

try:
    from stable_baselines3 import PPO

    SB3_AVAILABLE = True
except ImportError:
    PPO = None
    SB3_AVAILABLE = False

SCRIPT_DIR = Path(__file__).resolve().parent
XML_PATH = str(SCRIPT_DIR / "models" / "ball_stage2.xml")

# --- Google Drive Desktop Paths ---
DRIVE_REL_MODEL_PATH = Path("ballbot_rl") / "ppo_ballbot_yaw_long.zip"
DRIVE_REL_FALLBACK_MODEL = Path("ballbot_rl") / "ppo_ballbot_untethered.zip"
DRIVE_REL_CHECKPOINT_DIR = Path("ballbot_rl") / "checkpoints"
LOCAL_MODEL_CACHE = SCRIPT_DIR / "ppo_ballbot_yaw_long.zip"

# --- Geometry & Drivetrain Parameters ---
BALL_RADIUS = 0.30
WHEEL_RADIUS = 0.075
AZIMUTHS_DEG = (35.0, 155.0, 275.0)
TILT_DEG = -30.0
CONTACT_ELEV_DEG = 30.0
DRIVE_SIGNS = (1.0, 1.0, 1.0)

# --- M8325s 100KV Datasheet & 12S3P Drivetrain Limits ---
KT_NM_PER_A = 0.083
MOTOR_KV = 100.0
I_CONT_FREE_AIR = 40.0    # 3.32 Nm continuous
I_CONT_FORCED_AIR = 60.0  # 4.98 Nm continuous (forced air)
I_PEAK_3S = 80.0          # 6.64 Nm peak (3-second)
GEAR_RATIO = 1.0          # Set > 1.0 if using a gearbox

CONT_MOTOR_TORQUE = KT_NM_PER_A * I_CONT_FREE_AIR * GEAR_RATIO   # 3.32 Nm
MAX_MOTOR_TORQUE = KT_NM_PER_A * I_PEAK_3S * GEAR_RATIO          # 6.64 Nm

# Runtime capability & derating options (adjust carefully for existing PPO checkpoints)
ACTIVE_TORQUE_CAP = MAX_MOTOR_TORQUE       # e.g. CONT_MOTOR_TORQUE for continuous-only tests
MAX_WHEEL_SPEED_RAD_S = 140.0              # Safety wheel-spin cap (rad/s)
ENABLE_SPEED_DERATING = False              # Optional linear back-EMF torque roll-off at high speed
NOMINAL_PACK_VOLTAGE = 44.4                # ~12S nominal (3.7V * 12)
IMU_NOISE_DEFAULT = False                  # Toggle live with 'i' key or 'imu' terminal command

# Top-of-chair push / lean disturbance force & yaw torque command
KEY_PUSH_FORCE = 18.0                     # N horizontal force at chair top from u/j/h/k/f or 1-6
CHAIR_PUSH_HEIGHT = 0.55                  # m above frame origin (mimics upper-chair/lean force)
KEY_YAW_TORQUE = 8.0                      # Nm yaw torque command from q/e

# Wheel spin inertia & damping (independent from ball body)
WHEEL_INERTIA = 0.005
WHEEL_SPIN_DAMPING = 0.12

# Roof tether default spring/damper values when active
TETHER_STIFFNESS = 300.0
TETHER_DAMPING = 90.0

# Contact drag & gentle motion damping
B_DRIVE = 3.0
B_ROLLER = 1.0
ANGULAR_DAMPING = 1.2
LINEAR_DAMPING = 1.5

YAW_RATE = 1.0
PULSE_DURATION = 1.5
HOLD_WINDOW = 0.18

# Time-scale presets for slow-mo / normal / fast inspection
TIME_SCALE_PRESETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)

WHEEL_PUSH_KEY_MAP = {
    "1": (0, +1.0),
    "2": (0, -1.0),
    "3": (1, +1.0),
    "4": (1, -1.0),
    "5": (2, +1.0),
    "6": (2, -1.0),
}


class IMUSimulator:
    """Simulates angle jitter, gyro rate noise, turn-on bias, and gyro random walk."""

    def __init__(self, dt: float = 0.002, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.dt = float(dt)
        self.angle_noise_std = np.deg2rad([0.012, 0.012, 0.020])
        self.gyro_noise_std = np.array([0.0002, 0.0002, 0.0003], dtype=np.float64)
        self.gyro_walk_std = 1e-5
        self.reset(seed=seed)

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.angle_bias = np.deg2rad(self.rng.normal(0.0, 0.10, size=3))
        self.gyro_bias = self.rng.normal(0.0, 0.001, size=3)

    def step(self, true_angles_rad: np.ndarray, true_rates_rad_s: np.ndarray, dt: float | None = None):
        step_dt = self.dt if dt is None else max(float(dt), 1e-6)
        self.gyro_bias += self.rng.normal(
            0.0, self.gyro_walk_std * math.sqrt(step_dt), size=3
        )
        self.angle_bias[:2] += self.gyro_bias[:2] * step_dt * 0.2

        meas_angles = (
            np.asarray(true_angles_rad, dtype=np.float64)
            + self.angle_bias
            + self.rng.normal(0.0, self.angle_noise_std)
        )
        meas_rates = (
            np.asarray(true_rates_rad_s, dtype=np.float64)
            + self.gyro_bias
            + self.rng.normal(0.0, self.gyro_noise_std)
        )
        return meas_angles, meas_rates


def wrap_angle_deg(deg: float) -> float:
    return ((deg + 180.0) % 360.0) - 180.0


def apply_motor_limits(
    tau_cmd: np.ndarray,
    wheel_omegas: np.ndarray,
    torque_cap: float = ACTIVE_TORQUE_CAP,
) -> np.ndarray:
    """Enforce torque cap, optional speed-dependent back-EMF derating, and wheel-speed ceiling."""
    taus = np.asarray(tau_cmd, dtype=np.float64).copy()
    cap = max(0.0, float(torque_cap))

    if ENABLE_SPEED_DERATING:
        # Approximate no-load angular speed from Kv and nominal pack voltage
        no_load_omega = max(
            (MOTOR_KV * 2.0 * math.pi / 60.0) * NOMINAL_PACK_VOLTAGE / max(GEAR_RATIO, 1e-6),
            1e-3,
        )
        for i in range(3):
            speed_ratio = min(abs(float(wheel_omegas[i])) / no_load_omega, 0.95)
            avail_tau = cap * (1.0 - speed_ratio)
            taus[i] = float(np.clip(taus[i], -avail_tau, avail_tau))
    else:
        taus = np.clip(taus, -cap, cap)

    # Prevent accelerating further past MAX_WHEEL_SPEED_RAD_S in the same direction
    for i in range(3):
        if wheel_omegas[i] >= MAX_WHEEL_SPEED_RAD_S and taus[i] > 0.0:
            taus[i] = 0.0
        elif wheel_omegas[i] <= -MAX_WHEEL_SPEED_RAD_S and taus[i] < 0.0:
            taus[i] = 0.0

    return taus


def find_synced_drive_model() -> Path | None:
    """Find latest yaw_long checkpoint/model or synced model in Google Drive on desktop."""
    candidate_roots = [
        Path.home() / "Google Drive" / "My Drive",
        Path.home() / "Google Drive",
        Path.home() / "My Drive",
    ]
    for letter in string.ascii_uppercase:
        drive_root = Path(f"{letter}:/")
        if drive_root.exists():
            candidate_roots.append(drive_root / "My Drive")
            candidate_roots.append(drive_root / "Shared drives")
            candidate_roots.append(drive_root / "Google Drive" / "My Drive")

    for root in candidate_roots:
        if not root.exists():
            continue
        ckpt_dir = root / DRIVE_REL_CHECKPOINT_DIR
        if ckpt_dir.is_dir():
            yaw_zips = sorted(
                ckpt_dir.glob("*yaw*.zip"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if yaw_zips:
                return yaw_zips[0]
            all_zips = sorted(
                ckpt_dir.glob("*.zip"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if all_zips:
                return all_zips[0]

        for rel in (DRIVE_REL_MODEL_PATH, DRIVE_REL_FALLBACK_MODEL):
            exact = root / rel
            if exact.exists():
                return exact
    return None


def resolve_ai_policy_path() -> Path | None:
    """Locate the trained PPO model from desktop Google Drive or local disk."""
    synced = find_synced_drive_model()
    if synced is not None:
        return synced

    if LOCAL_MODEL_CACHE.exists():
        return LOCAL_MODEL_CACHE

    local_zips = sorted(
        SCRIPT_DIR.glob("*.zip"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return local_zips[0] if local_zips else None


def load_ppo_model(zip_path: Path):
    """Safely load a PPO checkpoint/model from disk."""
    if not SB3_AVAILABLE:
        print(
            "[AI] stable-baselines3 not installed locally; run `pip install stable-baselines3` to use AI policy."
        )
        return None
    try:
        loaded = PPO.load(str(zip_path), device="cpu")
        obs_dim = loaded.observation_space.shape[0]
        print(f"[AI] Loaded PPO model ({obs_dim} obs) from {zip_path}")
        return loaded
    except Exception as exc:
        print(f"[AI] Failed to load {zip_path}: {exc}")
        return None


def choose_model_file(initial_dir: Path) -> Path | None:
    """Open a file dialog to select a PPO .zip checkpoint or model."""
    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askopenfilename(
            title="Select PPO Ballbot Model (.zip)",
            initialdir=str(
                initial_dir if initial_dir.exists() else Path.home()
            ),
            filetypes=[("PPO Model ZIP", "*.zip"), ("All Files", "*.*")],
        )
        root.destroy()
        return Path(selected) if selected else None
    except Exception as exc:
        print(f"[AI] Could not open file picker: {exc}")
        return None


def start_model_picker_button(picker_queue: queue.Queue, initial_name: str):
    """Launch a small button window so you can pick any model .zip anytime."""
    state = {"win": None, "label": None}

    def _run_gui():
        try:
            win = tk.Tk()
            win.title("Ballbot Model Picker")
            win.geometry("300x110")
            win.attributes("-topmost", True)
            state["win"] = win

            lbl = tk.Label(
                win, text=f"Active: {initial_name}", wraplength=280, pady=4
            )
            lbl.pack()
            state["label"] = lbl

            def on_click():
                picker_queue.put(("PICK_MODEL", None))

            btn = tk.Button(
                win,
                text="Choose Model (.zip)",
                command=on_click,
                padx=12,
                pady=6,
            )
            btn.pack(pady=4)

            def _on_close():
                state["win"] = None
                state["label"] = None
                win.destroy()

            win.protocol("WM_DELETE_WINDOW", _on_close)
            win.mainloop()
        except Exception:
            pass

    def _set_label(text: str):
        win = state.get("win")
        lbl = state.get("label")
        if win is not None and lbl is not None:
            try:
                win.after(0, lambda t=text: lbl.config(text=t))
            except Exception:
                pass

    def _close_gui():
        win = state.get("win")
        if win is not None:
            try:
                win.after(0, win.destroy)
            except Exception:
                pass

    t = threading.Thread(target=_run_gui, daemon=True)
    t.start()
    return _set_label, _close_gui


class TelemetryLog:
    def __init__(self, stride: int = 5):
        self.stride = stride
        self.step_count = 0
        self.t = []
        self.roll_deg = []
        self.pitch_deg = []
        self.ball_roll_deg = []
        self.ball_pitch_deg = []
        self.tau = []

    def clear(self):
        self.step_count = 0
        self.t.clear()
        self.roll_deg.clear()
        self.pitch_deg.clear()
        self.ball_roll_deg.clear()
        self.ball_pitch_deg.clear()
        self.tau.clear()

    def record(self, now: float, roll: float, pitch: float, ball_pos, active_tau):
        self.step_count += 1
        if self.step_count % self.stride != 0:
            return
        ball_roll = float(ball_pos[1]) / BALL_RADIUS
        ball_pitch = float(ball_pos[0]) / BALL_RADIUS

        self.t.append(now)
        self.roll_deg.append(math.degrees(roll))
        self.pitch_deg.append(math.degrees(pitch))
        self.ball_roll_deg.append(math.degrees(ball_roll))
        self.ball_pitch_deg.append(math.degrees(ball_pitch))
        self.tau.append(tuple(float(x) for x in active_tau))

    def plot(self):
        if len(self.t) < 2:
            print("[PLOT] Not enough samples recorded yet.")
            return

        t = np.asarray(self.t)
        roll_deg = np.asarray(self.roll_deg)
        pitch_deg = np.asarray(self.pitch_deg)
        ball_roll_deg = np.asarray(self.ball_roll_deg)
        ball_pitch_deg = np.asarray(self.ball_pitch_deg)
        tau = np.asarray(self.tau)

        fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)

        axes[0].plot(t, roll_deg, label="frame roll (deg)")
        axes[0].plot(t, pitch_deg, label="frame pitch (deg)")
        axes[0].set_ylabel("Frame Angle (deg)")
        axes[0].set_title("Ballbot Angles & Motor Telemetry")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(loc="upper right", fontsize=8)

        axes[1].plot(t, ball_roll_deg, label="ball roll angle (deg)")
        axes[1].plot(t, ball_pitch_deg, label="ball pitch angle (deg)")
        axes[1].set_ylabel("Ball Angle (deg)")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(loc="upper right", fontsize=8)

        axes[2].plot(t, tau[:, 0], label="tau_0 (Nm)")
        axes[2].plot(t, tau[:, 1], label="tau_1 (Nm)")
        axes[2].plot(t, tau[:, 2], label="tau_2 (Nm)")
        axes[2].axhline(
            CONT_MOTOR_TORQUE,
            color="orange",
            linestyle=":",
            label=f"cont ±{CONT_MOTOR_TORQUE:.2f} Nm",
        )
        axes[2].axhline(-CONT_MOTOR_TORQUE, color="orange", linestyle=":")
        axes[2].axhline(
            MAX_MOTOR_TORQUE,
            color="red",
            linestyle="--",
            label=f"peak ±{MAX_MOTOR_TORQUE:.2f} Nm",
        )
        axes[2].axhline(-MAX_MOTOR_TORQUE, color="red", linestyle="--")
        axes[2].set_ylabel("Torque (Nm)")
        axes[2].set_xlabel("Sim Time (s)")
        axes[2].grid(True, alpha=0.3)
        axes[2].legend(loc="upper right", ncol=3, fontsize=8)

        plt.tight_layout()
        plt.show()


def build_local_wheel_frames():
    """Build contact positions, traction directions, and spin axes in local frame coords."""
    elev = math.radians(CONTACT_ELEV_DEG)
    tilt = math.radians(TILT_DEG)

    r_contacts = []
    d_hats = []
    a_hats = []

    for az_deg, sign in zip(AZIMUTHS_DEG, DRIVE_SIGNS):
        az = math.radians(az_deg)
        rad_dir = np.array([math.cos(az), math.sin(az), 0.0], dtype=np.float64)
        tan_dir = np.array([-math.sin(az), math.cos(az), 0.0], dtype=np.float64)
        up_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        r_c = BALL_RADIUS * (math.cos(elev) * rad_dir + math.sin(elev) * up_dir)
        a_base = math.cos(tilt) * tan_dir + math.sin(tilt) * up_dir
        a_hat = a_base / np.linalg.norm(a_base)

        d_raw = np.cross(a_hat, r_c / BALL_RADIUS)
        d_hat = sign * (d_raw / np.linalg.norm(d_raw))

        r_contacts.append(r_c)
        d_hats.append(d_hat)
        a_hats.append(a_hat)

    return (
        np.array(r_contacts, dtype=np.float64),
        np.array(d_hats, dtype=np.float64),
        np.array(a_hats, dtype=np.float64),
    )


def yaw_rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )


def solve_wheel_torques_from_wrench(
    f_des_xy: np.ndarray,
    tau_z_des: float,
    r_world: np.ndarray,
    d_world: np.ndarray,
    torque_limit: float,
) -> np.ndarray:
    """Map desired horizontal ball force (Fx, Fy) and yaw torque (Tz) to 3 wheel torques."""
    B = np.zeros((3, 3), dtype=np.float64)
    for i in range(3):
        B[0, i] = d_world[i, 0]
        B[1, i] = d_world[i, 1]
        B[2, i] = np.cross(r_world[i], d_world[i])[2]

    w_des = np.array([f_des_xy[0], f_des_xy[1], tau_z_des], dtype=np.float64)
    f_wheels = np.linalg.pinv(B) @ w_des
    tau_wheels = f_wheels * WHEEL_RADIUS
    return np.clip(tau_wheels, -torque_limit, torque_limit)


def rod_basis_from_axis(axis: np.ndarray) -> np.ndarray:
    """Build a 3x3 rotation matrix whose local +Z aligns with `axis` safely."""
    axis_arr = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(axis_arr))
    if norm < 1e-8 or not math.isfinite(norm):
        z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        z = axis_arr / norm

    helper = (
        np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(z[0]) < 0.9
        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )
    x = np.cross(helper, z)
    x_norm = float(np.linalg.norm(x))
    x = (
        x / x_norm
        if x_norm >= 1e-8
        else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    )
    y = np.cross(z, x)
    return np.column_stack((x, y, z))


def draw_vector(scn, p0, vec, rgba, radius=0.006):
    vec_arr = np.asarray(vec, dtype=np.float64)
    if not np.all(np.isfinite(vec_arr)):
        return
    norm = float(np.linalg.norm(vec_arr))
    if norm < 1e-6 or scn.ngeom >= scn.maxgeom:
        return
    p1 = np.asarray(p0, dtype=np.float64) + vec_arr
    mujoco.mjv_connector(
        scn.geoms[scn.ngeom],
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        radius,
        np.asarray(p0, dtype=np.float64),
        p1,
    )
    scn.geoms[scn.ngeom].rgba[:] = rgba
    scn.ngeom += 1


def draw_contact_dot(scn, pos, rgba, radius=0.012):
    pos_arr = np.asarray(pos, dtype=np.float64)
    if scn.ngeom >= scn.maxgeom or not np.all(np.isfinite(pos_arr)):
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, 0.0, 0.0], dtype=np.float64),
        pos_arr,
        np.eye(3, dtype=np.float64).flatten(),
        np.array(rgba, dtype=np.float64),
    )
    scn.ngeom += 1


def draw_spinning_wheel(
    scn, wheel_center, spin_axis, wheel_angle, radius=WHEEL_RADIUS
):
    """Draw a thin disc and a rotating spoke showing independent wheel spin."""
    center_arr = np.asarray(wheel_center, dtype=np.float64)
    if scn.ngeom + 2 >= scn.maxgeom or not np.all(np.isfinite(center_arr)):
        return
    rot = rod_basis_from_axis(spin_axis)

    g_disc = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g_disc,
        mujoco.mjtGeom.mjGEOM_CYLINDER,
        np.array([radius, radius, 0.012], dtype=np.float64),
        center_arr,
        rot.flatten(),
        np.array([0.85, 0.85, 0.15, 0.45], dtype=np.float64),
    )
    scn.ngeom += 1

    spoke_dir = (
        math.cos(wheel_angle) * rot[:, 0] + math.sin(wheel_angle) * rot[:, 1]
    )
    draw_vector(
        scn,
        center_arr - spoke_dir * (radius * 0.85),
        spoke_dir * (radius * 1.7),
        [1.0, 0.95, 0.2, 0.95],
        radius=0.004,
    )


def draw_wheel_viz(
    scn, contacts, spin_axes, drive_dirs, forces_on_ball, wheel_angles
):
    for i in range(3):
        p = contacts[i]
        outward = p / max(float(np.linalg.norm(p)), 1e-6)
        wheel_center = p + outward * (WHEEL_RADIUS * 0.65)

        draw_spinning_wheel(scn, wheel_center, spin_axes[i], wheel_angles[i])
        draw_contact_dot(scn, p, [0.0, 0.9, 1.0, 0.95], radius=0.011)
        draw_vector(
            scn,
            p,
            spin_axes[i] * 0.14,
            [0.95, 0.15, 0.85, 0.9],
            radius=0.0045,
        )
        draw_vector(
            scn, p, drive_dirs[i] * 0.14, [0.15, 0.90, 0.25, 0.9], radius=0.005
        )
        draw_vector(
            scn,
            p,
            forces_on_ball[i] * 0.015,
            [1.0, 0.55, 0.05, 0.95],
            radius=0.0065,
        )


def compute_balance_torques(
    data,
    ball_id,
    roll: float,
    pitch: float,
    w_frame: np.ndarray,
    r_world: np.ndarray,
    d_world: np.ndarray,
):
    """Cascaded PD tilt & ball-position controller when 'b' is toggled ON."""
    ball_pos = data.xpos[ball_id]
    ball_vel = data.qvel[0:3]

    kp_pos, kd_pos = 0.22, 0.18
    max_lean = 0.14  # rad (~8 deg)

    des_roll = np.clip(
        -kp_pos * ball_pos[1] - kd_pos * ball_vel[1], -max_lean, max_lean
    )
    des_pitch = np.clip(
        kp_pos * ball_pos[0] + kd_pos * ball_vel[0], -max_lean, max_lean
    )

    roll_err = roll - des_roll
    pitch_err = pitch - des_pitch

    kp_tilt, kd_tilt = 170.0, 68.0
    fx_des = -kp_tilt * pitch_err - kd_tilt * w_frame[1]
    fy_des = kp_tilt * roll_err - kd_tilt * w_frame[0]

    return solve_wheel_torques_from_wrench(
        np.array([fx_des, fy_des], dtype=np.float64),
        0.0,
        r_world,
        d_world,
        ACTIVE_TORQUE_CAP,
    )


def build_ai_obs(
    expected_dim: int,
    roll: float,
    pitch: float,
    yaw_frame: float,
    w_frame: np.ndarray,
    p_ball: np.ndarray,
    ball_vel: np.ndarray,
    prev_tau: np.ndarray,
    cmd_vx: float,
    cmd_vy: float,
    cmd_wz: float,
) -> np.ndarray:
    """Build observation vector matching 16-obs command models, 13-obs, or 12-obs models."""
    scale = ACTIVE_TORQUE_CAP if ACTIVE_TORQUE_CAP > 1e-6 else MAX_MOTOR_TORQUE
    norm_prev_tau = np.clip(prev_tau / scale, -1.5, 1.5)
    if expected_dim == 16:
        return np.array(
            [
                roll,
                pitch,
                yaw_frame,
                w_frame[0],
                w_frame[1],
                w_frame[2],
                p_ball[0],
                p_ball[1],
                ball_vel[0],
                ball_vel[1],
                norm_prev_tau[0],
                norm_prev_tau[1],
                norm_prev_tau[2],
                cmd_vx,
                cmd_vy,
                cmd_wz,
            ],
            dtype=np.float32,
        )
    if expected_dim == 13:
        return np.array(
            [
                roll,
                pitch,
                yaw_frame,
                w_frame[0],
                w_frame[1],
                w_frame[2],
                p_ball[0],
                p_ball[1],
                ball_vel[0],
                ball_vel[1],
                norm_prev_tau[0],
                norm_prev_tau[1],
                norm_prev_tau[2],
            ],
            dtype=np.float32,
        )
    return np.array(
        [
            roll,
            pitch,
            w_frame[0],
            w_frame[1],
            w_frame[2],
            p_ball[0],
            p_ball[1],
            ball_vel[0],
            ball_vel[1],
            norm_prev_tau[0],
            norm_prev_tau[1],
            norm_prev_tau[2],
        ],
        dtype=np.float32,
    )


def set_tether_state(model, tether_id, enabled: bool):
    if tether_id >= 0:
        model.tendon_stiffness[tether_id] = TETHER_STIFFNESS if enabled else 0.0
        model.tendon_damping[tether_id] = TETHER_DAMPING if enabled else 0.0


def stdin_reader(cmd_queue: queue.Queue):
    """Read terminal lines in a background thread without blocking the viewer loop."""
    while True:
        try:
            line = input()
        except EOFError:
            break
        except Exception:
            continue
        if line is not None:
            cmd_queue.put(line.strip())


def main():
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)

    ball_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")
    frame_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "frame")
    tether_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_TENDON, "roof_tether"
    )

    r_local, d_local, a_local = build_local_wheel_frames()
    imu_sim = IMUSimulator(dt=model.opt.timestep)

    ai_policy = None
    ai_enabled = False
    policy_path = resolve_ai_policy_path()
    if policy_path is not None:
        ai_policy = load_ppo_model(policy_path)
        if ai_policy is not None:
            print("[AI] Press 'a' or use the Model Picker button to switch models.")
    else:
        print("[AI] No Drive/local PPO model found yet.")

    held_until = {}
    yaw = 0.0
    cam_yaw_smoothed = None
    motors_enabled = True
    balance_enabled = False
    tether_enabled = True
    imu_noise_enabled = IMU_NOISE_DEFAULT
    paused = False
    single_step_requested = False
    speed_idx = TIME_SCALE_PRESETS.index(1.0)
    time_scale = TIME_SCALE_PRESETS[speed_idx]
    set_tether_state(model, tether_id, tether_enabled)

    # Desired velocity & yaw-rate commands for 16-obs command-following policies
    cmd_vx = 0.0
    cmd_vy = 0.0
    cmd_wz = 0.0

    wheel_angles = np.zeros(3, dtype=np.float64)
    wheel_omegas = np.zeros(3, dtype=np.float64)
    telem = TelemetryLog(stride=5)

    pulse_tau = np.zeros(3, dtype=np.float64)
    pulse_end_time = 0.0
    prev_tau = np.zeros(3, dtype=np.float64)
    zero3 = np.zeros(3, dtype=np.float64)

    cmd_queue = queue.Queue()
    picker_queue = queue.Queue()
    reader_thread = threading.Thread(
        target=stdin_reader, args=(cmd_queue,), daemon=True
    )
    reader_thread.start()
    set_picker_label, close_picker_gui = start_model_picker_button(
        picker_queue, policy_path.name if policy_path is not None else "None"
    )

    def set_speed_value(new_scale: float):
        nonlocal time_scale, speed_idx
        time_scale = float(np.clip(new_scale, 0.01, 5.0))
        speed_idx = min(
            range(len(TIME_SCALE_PRESETS)),
            key=lambda i: abs(TIME_SCALE_PRESETS[i] - time_scale),
        )
        print(f"[SPEED] Time scale: {time_scale:.2f}x")

    def reset_sim_state():
        nonlocal pulse_end_time, cmd_vx, cmd_vy, cmd_wz, yaw
        mujoco.mj_resetData(model, data)
        imu_sim.reset()
        pulse_tau[:] = 0.0
        pulse_end_time = 0.0
        prev_tau[:] = 0.0
        wheel_angles[:] = 0.0
        wheel_omegas[:] = 0.0
        cmd_vx = 0.0
        cmd_vy = 0.0
        cmd_wz = 0.0
        yaw = 0.0
        print("[RESET] Simulation & IMU biases reset (commands zeroed).")

    def key_callback(keycode):
        nonlocal motors_enabled, balance_enabled, ai_enabled, tether_enabled, imu_noise_enabled
        nonlocal paused, single_step_requested, speed_idx, time_scale
        ch = chr(keycode).lower() if 0 < keycode < 128 else ""
        if ch == "p":
            paused = not paused
            print(
                f"[PAUSE] Simulation {'PAUSED (freeze frame)' if paused else 'RESUMED'}"
            )
        elif ch == ".":
            paused = True
            single_step_requested = True
            print("[STEP] Stepping 1 physics frame.")
        elif ch == "[":
            speed_idx = max(0, speed_idx - 1)
            time_scale = TIME_SCALE_PRESETS[speed_idx]
            print(f"[SPEED] Time scale: {time_scale:.2f}x")
        elif ch == "]":
            speed_idx = min(len(TIME_SCALE_PRESETS) - 1, speed_idx + 1)
            time_scale = TIME_SCALE_PRESETS[speed_idx]
            print(f"[SPEED] Time scale: {time_scale:.2f}x")
        elif ch == "m":
            motors_enabled = not motors_enabled
            if not motors_enabled:
                pulse_tau[:] = 0.0
                wheel_omegas[:] = 0.0
            print(f"[MODE] Motors: {'ON' if motors_enabled else 'OFF'}")
        elif ch == "a":
            if ai_policy is None:
                print("[AI] No PPO model loaded.")
            else:
                ai_enabled = not ai_enabled
                if ai_enabled:
                    balance_enabled = False
                print(
                    f"[MODE] AI PPO policy: {'ON' if ai_enabled else 'OFF'}"
                )
        elif ch == "b":
            balance_enabled = not balance_enabled
            if balance_enabled:
                ai_enabled = False
            print(
                f"[MODE] Balance controller: {'ON' if balance_enabled else 'OFF'}"
            )
        elif ch == "t":
            tether_enabled = not tether_enabled
            set_tether_state(model, tether_id, tether_enabled)
            print(
                f"[MODE] Roof tether: {'ON' if tether_enabled else 'OFF'}"
            )
        elif ch == "i":
            imu_noise_enabled = not imu_noise_enabled
            print(
                f"[IMU] Noise simulator: {'ON' if imu_noise_enabled else 'OFF'}"
            )
        elif ch == "r":
            reset_sim_state()
        elif ch in (
            "u",
            "j",
            "h",
            "k",
            "q",
            "e",
            "f",
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
        ):
            held_until[ch] = time.perf_counter() + HOLD_WINDOW

    print(
        f"M8325s 100KV Limits (gear={GEAR_RATIO}x): cont={CONT_MOTOR_TORQUE:.2f} Nm, peak={MAX_MOTOR_TORQUE:.2f} Nm, active_cap={ACTIVE_TORQUE_CAP:.2f} Nm"
    )
    print("Top-of-Chair Lean / Push & Yaw Controls (AI stays active):")
    print(
        "  u/j: -X / +X chair-top push  |  h/k: -Y / +Y chair-top push  |  f: +X chair-top push"
    )
    print(
        "  q/e: +Z / -Z yaw torque      |  a: toggle AI PPO policy     |  b: toggle balance PD (OFF)"
    )
    print("Wheel-Direction Chair Push Controls (same 18 N top push):")
    print(
        "  1/2: Wheel 0 direction (+/-)  |  3/4: Wheel 1 direction (+/-)  |  5/6: Wheel 2 direction (+/-)"
    )
    print(
        f"  m: toggle motors (ON)      |  t: toggle roof tether (ON)  |  i: toggle IMU noise ({'ON' if imu_noise_enabled else 'OFF'})  |  r: reset"
    )
    print("Freeze & Speed Controls:")
    print("  p: freeze/unpause          |  .: single physics step (when frozen)")
    print("  [/]: slower / faster sim speed (0.05x .. 2.0x)")
    print(
        "  Terminal commands: 'cmd <vx> <vy> <wz>', 'm <t0> <t1> <t2>', 'stop', 'p', 'step', 'speed <mult>', 'pick', 'a', 'b', 't', 'i', 'r'"
    )

    with mujoco.viewer.launch_passive(
        model, data, key_callback=key_callback
    ) as viewer:
        viewer.cam.distance = 2.6
        viewer.cam.elevation = -16.0

        while viewer.is_running():
            step_start = time.perf_counter()
            now = data.time
            now_wall = time.perf_counter()

            while not picker_queue.empty():
                msg, _ = picker_queue.get_nowait()
                if msg == "PICK_MODEL":
                    init_dir = (
                        policy_path.parent
                        if policy_path is not None
                        else SCRIPT_DIR
                    )
                    chosen = choose_model_file(init_dir)
                    if chosen is not None:
                        loaded = load_ppo_model(chosen)
                        if loaded is not None:
                            ai_policy = loaded
                            policy_path = chosen
                            ai_enabled = True
                            balance_enabled = False
                            prev_tau[:] = 0.0
                            set_picker_label(f"Active: {chosen.name}")
                            print(
                                f"[AI] Switched to {chosen.name} (AI policy ON)"
                            )

            while not cmd_queue.empty():
                cmd = cmd_queue.get_nowait()
                if not cmd:
                    continue
                parts = cmd.lower().split()
                if parts[0] == "cmd" and len(parts) == 4:
                    try:
                        cmd_vx = float(parts[1])
                        cmd_vy = float(parts[2])
                        cmd_wz = float(parts[3])
                        print(
                            f"[CMD] Target set: vx={cmd_vx:.2f} m/s, vy={cmd_vy:.2f} m/s, wz={cmd_wz:.2f} rad/s"
                        )
                    except ValueError:
                        print("[CMD] Usage: cmd <vx> <vy> <wz>")
                elif parts[0] == "stop":
                    pulse_tau[:] = 0.0
                    pulse_end_time = 0.0
                    cmd_vx = 0.0
                    cmd_vy = 0.0
                    cmd_wz = 0.0
                    print("[CMD] Stopped motor pulse & zeroed velocity/yaw commands.")
                elif parts[0] == "pick":
                    init_dir = (
                        policy_path.parent
                        if policy_path is not None
                        else SCRIPT_DIR
                    )
                    chosen = choose_model_file(init_dir)
                    if chosen is not None:
                        loaded = load_ppo_model(chosen)
                        if loaded is not None:
                            ai_policy = loaded
                            policy_path = chosen
                            ai_enabled = True
                            balance_enabled = False
                            prev_tau[:] = 0.0
                            set_picker_label(f"Active: {chosen.name}")
                            print(
                                f"[AI] Switched to {chosen.name} (AI policy ON)"
                            )
                elif parts[0] == "m" and len(parts) == 4:
                    try:
                        taus = np.array(
                            [float(parts[1]), float(parts[2]), float(parts[3])],
                            dtype=np.float64,
                        )
                        pulse_tau[:] = apply_motor_limits(taus, wheel_omegas)
                        pulse_end_time = now + PULSE_DURATION
                        motors_enabled = True
                        print(
                            f"[CMD] Motor pulse {pulse_tau} Nm for {PULSE_DURATION}s"
                        )
                    except ValueError:
                        print("[CMD] Usage: m <t0> <t1> <t2>")
                elif parts[0] == "p":
                    paused = not paused
                    print(
                        f"[PAUSE] Simulation {'PAUSED (freeze frame)' if paused else 'RESUMED'}"
                    )
                elif parts[0] == "step":
                    paused = True
                    single_step_requested = True
                    print("[STEP] Stepping 1 physics frame.")
                elif parts[0] == "speed" and len(parts) == 2:
                    try:
                        set_speed_value(float(parts[1]))
                    except ValueError:
                        print("[CMD] Usage: speed <multiplier>, e.g. speed 0.1")
                elif parts[0] == "a":
                    if ai_policy is None:
                        print("[AI] No PPO model loaded.")
                    else:
                        ai_enabled = not ai_enabled
                        if ai_enabled:
                            balance_enabled = False
                        print(
                            f"[MODE] AI PPO policy: {'ON' if ai_enabled else 'OFF'}"
                        )
                elif parts[0] == "b":
                    balance_enabled = not balance_enabled
                    if balance_enabled:
                        ai_enabled = False
                    print(
                        f"[MODE] Balance controller: {'ON' if balance_enabled else 'OFF'}"
                    )
                elif parts[0] == "t":
                    tether_enabled = not tether_enabled
                    set_tether_state(model, tether_id, tether_enabled)
                    print(
                        f"[MODE] Roof tether: {'ON' if tether_enabled else 'OFF'}"
                    )
                elif parts[0] == "i":
                    imu_noise_enabled = not imu_noise_enabled
                    print(
                        f"[IMU] Noise simulator: {'ON' if imu_noise_enabled else 'OFF'}"
                    )
                elif parts[0] == "r":
                    reset_sim_state()

            active_keys = {
                k for k, exp in held_until.items() if exp >= now_wall
            }

            R_frame = data.xmat[frame_id].reshape(3, 3)
            z_f = R_frame[:, 2]
            true_roll = math.atan2(z_f[1], z_f[2])
            true_pitch = math.atan2(-z_f[0], z_f[2])
            true_yaw_frame = math.atan2(R_frame[1, 0], R_frame[0, 0])
            true_w_frame = data.qvel[9:12].copy()

            if imu_noise_enabled:
                noisy_angles, noisy_rates = imu_sim.step(
                    np.array([true_roll, true_pitch, true_yaw_frame], dtype=np.float64),
                    true_w_frame,
                    dt=model.opt.timestep,
                )
                roll, pitch, yaw_frame = (
                    float(noisy_angles[0]),
                    float(noisy_angles[1]),
                    float(noisy_angles[2]),
                )
                w_frame = noisy_rates
            else:
                roll, pitch, yaw_frame = true_roll, true_pitch, true_yaw_frame
                w_frame = true_w_frame

            r_world = (R_frame @ r_local.T).T
            d_world = (R_frame @ d_local.T).T
            a_world = (R_frame @ a_local.T).T

            p_ball = data.xpos[ball_id]
            p_frame = data.xpos[frame_id]
            contacts_world = p_ball[None, :] + r_world

            advance_sim = (not paused) or single_step_requested
            single_step_requested = False

            if advance_sim:
                if "q" in active_keys:
                    yaw += YAW_RATE * model.opt.timestep
                if "e" in active_keys:
                    yaw -= YAW_RATE * model.opt.timestep

            # Compute top-of-chair push force in world XY (does NOT override AI/balance motor control)
            dir_local = np.zeros(3, dtype=np.float64)
            if "u" in active_keys:
                dir_local[0] -= 1.0
            if "j" in active_keys:
                dir_local[0] += 1.0
            if "h" in active_keys:
                dir_local[1] -= 1.0
            if "k" in active_keys:
                dir_local[1] += 1.0
            if "f" in active_keys:
                dir_local[0] += 1.0

            push_dir_world = np.zeros(3, dtype=np.float64)
            if np.linalg.norm(dir_local) > 0:
                dir_local /= np.linalg.norm(dir_local)
                R_heading = yaw_rot_z(yaw_frame if abs(yaw_frame) > 1e-4 else yaw)
                push_dir_world = R_heading @ dir_local

            for key_ch, (wheel_idx, push_sign) in WHEEL_PUSH_KEY_MAP.items():
                if key_ch in active_keys:
                    push_dir_world += push_sign * d_world[wheel_idx]

            push_dir_world[2] = 0.0
            f_chair_push_world = np.zeros(3, dtype=np.float64)
            push_dir_norm = float(np.linalg.norm(push_dir_world))
            if push_dir_norm > 0.0:
                f_chair_push_world = (
                    KEY_PUSH_FORCE * push_dir_world / push_dir_norm
                )

            tau_z_yaw_key = 0.0
            if "q" in active_keys:
                tau_z_yaw_key += KEY_YAW_TORQUE
            if "e" in active_keys:
                tau_z_yaw_key -= KEY_YAW_TORQUE

            active_tau = np.zeros(3, dtype=np.float64)
            if motors_enabled:
                if now <= pulse_end_time:
                    active_tau = apply_motor_limits(pulse_tau, wheel_omegas)
                elif ai_enabled and ai_policy is not None:
                    ball_vel = data.qvel[0:3]
                    expected_dim = ai_policy.observation_space.shape[0]
                    obs = build_ai_obs(
                        expected_dim,
                        roll,
                        pitch,
                        yaw_frame,
                        w_frame,
                        p_ball,
                        ball_vel,
                        prev_tau,
                        cmd_vx,
                        cmd_vy,
                        cmd_wz,
                    )
                    action, _ = ai_policy.predict(obs, deterministic=True)
                    raw_tau = (
                        np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
                        * ACTIVE_TORQUE_CAP
                    )
                    if abs(tau_z_yaw_key) > 0.0:
                        yaw_trim = solve_wheel_torques_from_wrench(
                            np.zeros(2, dtype=np.float64),
                            tau_z_yaw_key,
                            r_world,
                            d_world,
                            min(CONT_MOTOR_TORQUE, ACTIVE_TORQUE_CAP),
                        )
                        raw_tau = raw_tau + yaw_trim
                    active_tau = apply_motor_limits(raw_tau, wheel_omegas)
                elif balance_enabled:
                    raw_tau = compute_balance_torques(
                        data, ball_id, roll, pitch, w_frame, r_world, d_world
                    )
                    if abs(tau_z_yaw_key) > 0.0:
                        yaw_trim = solve_wheel_torques_from_wrench(
                            np.zeros(2, dtype=np.float64),
                            tau_z_yaw_key,
                            r_world,
                            d_world,
                            min(CONT_MOTOR_TORQUE, ACTIVE_TORQUE_CAP),
                        )
                        raw_tau = raw_tau + yaw_trim
                    active_tau = apply_motor_limits(raw_tau, wheel_omegas)
                elif abs(tau_z_yaw_key) > 0.0:
                    raw_tau = solve_wheel_torques_from_wrench(
                        np.zeros(2, dtype=np.float64),
                        tau_z_yaw_key,
                        r_world,
                        d_world,
                        min(CONT_MOTOR_TORQUE, ACTIVE_TORQUE_CAP),
                    )
                    active_tau = apply_motor_limits(raw_tau, wheel_omegas)

            forces_on_ball = np.zeros((3, 3), dtype=np.float64)

            if advance_sim:
                prev_tau = active_tau.copy()
                telem.record(now, true_roll, true_pitch, p_ball, active_tau)

                data.xfrc_applied[:] = 0.0
                data.qfrc_applied[:] = 0.0

                if data.qvel.shape[0] >= 12:
                    data.qfrc_applied[0:3] -= LINEAR_DAMPING * data.qvel[0:3]
                    data.qfrc_applied[3:6] -= ANGULAR_DAMPING * data.qvel[3:6]
                    data.qfrc_applied[6:9] -= LINEAR_DAMPING * data.qvel[6:9]
                    data.qfrc_applied[9:12] -= ANGULAR_DAMPING * data.qvel[9:12]

                # Apply top-of-chair push / lean force at upper chair height
                if np.linalg.norm(f_chair_push_world) > 0.0:
                    p_chair_top = p_frame + np.array(
                        [0.0, 0.0, CHAIR_PUSH_HEIGHT], dtype=np.float64
                    )
                    mujoco.mj_applyFT(
                        model,
                        data,
                        f_chair_push_world,
                        zero3,
                        p_chair_top,
                        frame_id,
                        data.qfrc_applied,
                    )

                v_ball_lin = data.qvel[0:3]
                w_ball = data.qvel[3:6]
                v_frame_lin = data.qvel[6:9]
                w_frame_true = data.qvel[9:12]

                for i in range(3):
                    r_b = contacts_world[i] - p_ball
                    r_f = contacts_world[i] - p_frame

                    v_b_pt = v_ball_lin + np.cross(w_ball, r_b)
                    v_f_pt = v_frame_lin + np.cross(w_frame_true, r_f)
                    v_rel = v_b_pt - v_f_pt

                    v_drive = float(np.dot(v_rel, d_world[i]))
                    v_lat_vec = (
                        v_rel
                        - v_drive * d_world[i]
                        - float(np.dot(v_rel, a_world[i])) * a_world[i]
                    )

                    target_spin_rate = v_drive / WHEEL_RADIUS
                    wheel_torque = active_tau[i] - WHEEL_SPIN_DAMPING * (
                        wheel_omegas[i] - target_spin_rate
                    )
                    wheel_omegas[i] += (
                        wheel_torque / WHEEL_INERTIA
                    ) * model.opt.timestep
                    wheel_angles[i] = (
                        wheel_angles[i] + wheel_omegas[i] * model.opt.timestep
                    ) % (2.0 * math.pi)

                    f_drive = (active_tau[i] / WHEEL_RADIUS) * d_world[i]
                    f_drag = (
                        -B_DRIVE * v_drive * d_world[i] - B_ROLLER * v_lat_vec
                    )
                    f_total_ball = f_drive + f_drag

                    forces_on_ball[i] = f_total_ball

                    mujoco.mj_applyFT(
                        model,
                        data,
                        f_total_ball,
                        zero3,
                        contacts_world[i],
                        ball_id,
                        data.qfrc_applied,
                    )
                    mujoco.mj_applyFT(
                        model,
                        data,
                        -f_total_ball,
                        zero3,
                        contacts_world[i],
                        frame_id,
                        data.qfrc_applied,
                    )

                mujoco.mj_step(model, data)

            # Smoothly track chair yaw without jolting across ±180 deg wrap
            desired_cam_az = wrap_angle_deg(math.degrees(true_yaw_frame) + 180.0)
            if cam_yaw_smoothed is None:
                cam_yaw_smoothed = desired_cam_az
            else:
                diff = wrap_angle_deg(desired_cam_az - cam_yaw_smoothed)
                cam_yaw_smoothed = wrap_angle_deg(
                    cam_yaw_smoothed + 0.08 * diff
                )

            viewer.cam.azimuth = cam_yaw_smoothed
            viewer.cam.lookat[:] = p_ball + np.array(
                [0.0, 0.0, 0.25], dtype=np.float64
            )

            viewer.user_scn.ngeom = 0
            draw_wheel_viz(
                viewer.user_scn,
                contacts_world,
                a_world,
                d_world,
                forces_on_ball,
                wheel_angles,
            )
            viewer.sync()

            elapsed = time.perf_counter() - step_start
            target_wall_dt = (
                model.opt.timestep / max(time_scale, 1e-3)
                if not paused
                else model.opt.timestep
            )
            sleep_time = target_wall_dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    close_picker_gui()
    telem.plot()


if __name__ == "__main__":
    main()
import argparse
from collections import deque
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

from classical_ballbot import CascadedBallbotConfig, CascadedBallbotController

try:
    from stable_baselines3 import PPO

    SB3_AVAILABLE = True
except ImportError:
    PPO = None
    SB3_AVAILABLE = False

SCRIPT_DIR = Path(__file__).resolve().parent
XML_PATH = str(SCRIPT_DIR / "models" / "ball_stage2.xml")

# --- Google Drive Desktop Paths ---
DRIVE_REL_V5_MODEL_PATH = Path("ballbot_rl_lean_v5_fresh") / "ppo_ballbot_lean_v5_fresh.zip"
DRIVE_REL_V5_CHECKPOINT_DIR = Path("ballbot_rl_lean_v5_fresh") / "checkpoints"
DRIVE_REL_V4_MODEL_PATH = Path("ballbot_rl_lean_v4") / "ppo_ballbot_lean_v4.zip"
DRIVE_REL_V4_CHECKPOINT_DIR = Path("ballbot_rl_lean_v4") / "checkpoints"
DRIVE_REL_V3_MODEL_PATH = Path("ballbot_rl_lean_v3") / "ppo_ballbot_lean_v3.zip"
DRIVE_REL_V3_CHECKPOINT_DIR = Path("ballbot_rl_lean_v3") / "checkpoints"
DRIVE_REL_LEAN_MODEL_PATH = Path("ballbot_rl_lean") / "ppo_ballbot_lean_balance.zip"
DRIVE_REL_LEAN_CHECKPOINT_DIR = Path("ballbot_rl_lean") / "checkpoints"
DRIVE_REL_V2_MODEL_PATH = Path("ballbot_rl_lean_v2") / "ppo_ballbot_lean_v2.zip"
DRIVE_REL_V2_CHECKPOINT_DIR = Path("ballbot_rl_lean_v2") / "checkpoints"
DRIVE_REL_MODEL_PATH = Path("ballbot_rl") / "ppo_ballbot_yaw_long.zip"
DRIVE_REL_FALLBACK_MODEL = Path("ballbot_rl") / "ppo_ballbot_untethered.zip"
DRIVE_REL_CHECKPOINT_DIR = Path("ballbot_rl") / "checkpoints"
LOCAL_MODEL_CACHE = SCRIPT_DIR / "ppo_ballbot_lean_v5_fresh.zip"

# --- Geometry & Drivetrain Parameters ---
BALL_RADIUS = 0.30
WHEEL_RADIUS = 0.075
AZIMUTHS_DEG = (35.0, 155.0, 275.0)
TILT_DEG = -30.0
CONTACT_ELEV_DEG = 30.0
DRIVE_SIGNS = (1.0, 1.0, 1.0)

# --- M8325s 100KV Datasheet & Drivetrain Limits ---
KT_NM_PER_A = 0.083
MOTOR_KV = 100.0
I_CONT_FREE_AIR = 40.0    # 3.32 Nm continuous
I_CONT_FORCED_AIR = 60.0  # 4.98 Nm continuous (forced air)
I_PEAK_3S = 80.0          # 6.64 Nm peak (3-second)
GEAR_RATIO = 1.0          # Set > 1.0 if using a gearbox

CONT_MOTOR_TORQUE = KT_NM_PER_A * I_CONT_FREE_AIR * GEAR_RATIO   # 3.32 Nm
MAX_MOTOR_TORQUE = KT_NM_PER_A * I_PEAK_3S * GEAR_RATIO          # 6.64 Nm

# Runtime capability & derating options
ACTIVE_TORQUE_CAP = MAX_MOTOR_TORQUE       # e.g. CONT_MOTOR_TORQUE or 2.0 for bench/Arduino tests
LEAN_POLICY_TORQUE_SCALE = CONT_MOTOR_TORQUE  # Matches Colab BallbotLeanBalanceEnv default
WHEEL_SPEED_NORM_RAD_S = 40.0              # Matches Colab w_norm scale
MAX_WHEEL_SPEED_RAD_S = 140.0              # Safety wheel-spin cap (rad/s)
ENABLE_SPEED_DERATING = False              # Optional linear back-EMF torque roll-off at high speed
NOMINAL_PACK_VOLTAGE = 44.4                # ~12S nominal (3.7V * 12)
IMU_NOISE_DEFAULT = False                  # Toggle live with 'i' key or 'imu' terminal command
TETHER_DEFAULT = False                     # Start untethered to match lean-balance training
STACK_SIZE = 3                             # 3 x 12 = 36-D (v4/v5), 3 x 13 = 39-D (v3)
HUD_PERIOD_S = 0.5                         # Console telemetry printout interval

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


class FrameStacker:
    """Mirrors SB3 VecFrameStack(n_stack=3) for fixed-width base observations."""

    def __init__(self, n_stack: int = STACK_SIZE):
        self.n_stack = int(n_stack)
        self.buf: deque[np.ndarray] = deque(maxlen=self.n_stack)

    def reset(self, initial_obs: np.ndarray):
        obs = np.asarray(initial_obs, dtype=np.float32).reshape(-1)
        self.buf.clear()
        for _ in range(self.n_stack):
            self.buf.append(obs.copy())

    def push_and_get(self, obs_vec: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs_vec, dtype=np.float32).reshape(-1)
        if len(self.buf) < self.n_stack:
            self.reset(obs)
        else:
            self.buf.append(obs)
        return np.concatenate(list(self.buf), axis=0).astype(np.float32)


def resolve_frame_omega_slice(model: mujoco.MjModel, frame_id: int):
    jnt_id = int(model.body_jntadr[frame_id])
    if jnt_id >= 0 and model.jnt_type[jnt_id] == mujoco.mjtJoint.mjJNT_FREE:
        v_adr = int(model.jnt_dofadr[jnt_id])
        return slice(v_adr + 3, v_adr + 6)
    return None


def get_frame_omega(model: mujoco.MjModel, data: mujoco.MjData, frame_id: int, frame_w_slice) -> np.ndarray:
    if frame_w_slice is not None:
        return data.qvel[frame_w_slice].copy()
    return data.cvel[frame_id, 0:3].copy()


def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix into a normalized [w, x, y, z] quaternion."""
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, np.asarray(R, dtype=np.float64).flatten())
    norm = float(np.linalg.norm(quat))
    if norm > 1e-8:
        quat /= norm
    else:
        quat[:] = (1.0, 0.0, 0.0, 0.0)
    if quat[0] < 0.0:
        quat = -quat
    return quat


def apply_motor_limits(
    tau_cmd: np.ndarray,
    wheel_omegas: np.ndarray,
    torque_cap: float = ACTIVE_TORQUE_CAP,
) -> np.ndarray:
    """Enforce torque cap, optional speed-dependent back-EMF derating, and wheel-speed ceiling."""
    taus = np.asarray(tau_cmd, dtype=np.float64).copy()
    cap = max(0.0, float(torque_cap))

    if ENABLE_SPEED_DERATING:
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

    for i in range(3):
        if wheel_omegas[i] >= MAX_WHEEL_SPEED_RAD_S and taus[i] > 0.0:
            taus[i] = 0.0
        elif wheel_omegas[i] <= -MAX_WHEEL_SPEED_RAD_S and taus[i] < 0.0:
            taus[i] = 0.0

    return taus


def _latest_zip(ckpt_dir: Path, glob_pat: str = "*.zip") -> Path | None:
    if not ckpt_dir.is_dir():
        return None
    zips = sorted(ckpt_dir.glob(glob_pat), key=lambda p: p.stat().st_mtime, reverse=True)
    return zips[0] if zips else None


def find_synced_drive_model() -> Path | None:
    """Find latest v5/v4/v3/v2/lean checkpoint/model first, then legacy Drive models."""
    candidate_roots = [
        Path.home() / "Google Drive" / "My Drive",
        Path.home() / "Google Drive",
        Path.home() / "My Drive",
    ]
    for letter in string.ascii_uppercase:
        drive_root = Path(f"{letter}:/")
        if drive_root.exists():
            candidate_roots.extend([
                drive_root / "My Drive",
                drive_root / "Shared drives",
                drive_root / "Google Drive" / "My Drive",
            ])

    for root in candidate_roots:
        if not root.exists():
            continue
        for ckpt_dir, exact_rel in (
            (DRIVE_REL_V5_CHECKPOINT_DIR, DRIVE_REL_V5_MODEL_PATH),
            (DRIVE_REL_V4_CHECKPOINT_DIR, DRIVE_REL_V4_MODEL_PATH),
            (DRIVE_REL_V3_CHECKPOINT_DIR, DRIVE_REL_V3_MODEL_PATH),
            (DRIVE_REL_V2_CHECKPOINT_DIR, DRIVE_REL_V2_MODEL_PATH),
        ):
            ckpt = _latest_zip(root / ckpt_dir)
            if ckpt is not None:
                return ckpt
            exact = root / exact_rel
            if exact.exists():
                return exact

        lean_ckpt = _latest_zip(root / DRIVE_REL_LEAN_CHECKPOINT_DIR, "*lean*.zip") or _latest_zip(
            root / DRIVE_REL_LEAN_CHECKPOINT_DIR
        )
        if lean_ckpt is not None:
            return lean_ckpt
        lean_exact = root / DRIVE_REL_LEAN_MODEL_PATH
        if lean_exact.exists():
            return lean_exact

        ckpt_dir = root / DRIVE_REL_CHECKPOINT_DIR
        yaw_ckpt = _latest_zip(ckpt_dir, "*yaw*.zip") or _latest_zip(ckpt_dir)
        if yaw_ckpt is not None:
            return yaw_ckpt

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


def policy_torque_scale_for_dim(obs_dim: int) -> float:
    if obs_dim in (12 * STACK_SIZE, 13 * STACK_SIZE, 13):
        return LEAN_POLICY_TORQUE_SCALE
    return ACTIVE_TORQUE_CAP


def load_ppo_model(zip_path: Path):
    """Safely load a PPO checkpoint/model from disk."""
    if not SB3_AVAILABLE:
        print(
            "[AI] stable-baselines3 not installed locally; run `pip install stable-baselines3` to use AI policy."
        )
        return None
    try:
        loaded = PPO.load(str(zip_path), device="cpu")
        obs_dim = int(loaded.observation_space.shape[0])
        if obs_dim == 12 * STACK_SIZE:
            mode_hint = f"yaw-invariant stacked ({STACK_SIZE}x12)"
        elif obs_dim == 13 * STACK_SIZE:
            mode_hint = f"v3 stacked ({STACK_SIZE}x13)"
        elif obs_dim == 13:
            mode_hint = "v2 lean-balance (quat+wheels)"
        else:
            mode_hint = f"{obs_dim}-obs"
        print(f"[AI] Loaded PPO model ({obs_dim} obs, {mode_hint}) from {zip_path}")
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
            initialdir=str(initial_dir if initial_dir.exists() else Path.home()),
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

            lbl = tk.Label(win, text=f"Active: {initial_name}", wraplength=280, pady=4)
            lbl.pack()
            state["label"] = lbl

            def on_click():
                picker_queue.put(("PICK_MODEL", None))

            btn = tk.Button(win, text="Choose Model (.zip)", command=on_click, padx=12, pady=6)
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
        axes[2].axhline(CONT_MOTOR_TORQUE, color="orange", linestyle=":", label=f"cont ±{CONT_MOTOR_TORQUE:.2f} Nm")
        axes[2].axhline(-CONT_MOTOR_TORQUE, color="orange", linestyle=":")
        axes[2].axhline(MAX_MOTOR_TORQUE, color="red", linestyle="--", label=f"peak ±{MAX_MOTOR_TORQUE:.2f} Nm")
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

    r_contacts, d_hats, a_hats = [], [], []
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
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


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
    x = x / x_norm if x_norm >= 1e-8 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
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


def draw_spinning_wheel(scn, wheel_center, spin_axis, wheel_angle, radius=WHEEL_RADIUS):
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

    spoke_dir = math.cos(wheel_angle) * rot[:, 0] + math.sin(wheel_angle) * rot[:, 1]
    draw_vector(
        scn,
        center_arr - spoke_dir * (radius * 0.85),
        spoke_dir * (radius * 1.7),
        [1.0, 0.95, 0.2, 0.95],
        radius=0.004,
    )


def draw_wheel_viz(scn, contacts, spin_axes, drive_dirs, forces_on_ball, wheel_angles):
    for i in range(3):
        p = contacts[i]
        outward = p / max(float(np.linalg.norm(p)), 1e-6)
        wheel_center = p + outward * (WHEEL_RADIUS * 0.65)

        draw_spinning_wheel(scn, wheel_center, spin_axes[i], wheel_angles[i])
        draw_contact_dot(scn, p, [0.0, 0.9, 1.0, 0.95], radius=0.011)
        draw_vector(scn, p, spin_axes[i] * 0.14, [0.95, 0.15, 0.85, 0.9], radius=0.0045)
        draw_vector(scn, p, drive_dirs[i] * 0.14, [0.15, 0.90, 0.25, 0.9], radius=0.005)
        draw_vector(scn, p, forces_on_ball[i] * 0.015, [1.0, 0.55, 0.05, 0.95], radius=0.0065)


def maybe_log_angles_hud(
    now_wall: float,
    last_print_ref: list[float],
    sim_time: float,
    true_roll: float,
    true_pitch: float,
    true_yaw: float,
    w_frame: np.ndarray,
    p_ball: np.ndarray,
    active_tau: np.ndarray,
    control_mode: str,
    period_s: float = HUD_PERIOD_S,
):
    if now_wall - last_print_ref[0] < period_s:
        return
    last_print_ref[0] = now_wall
    ball_roll_deg = math.degrees(float(p_ball[1]) / BALL_RADIUS)
    ball_pitch_deg = math.degrees(float(p_ball[0]) / BALL_RADIUS)
    print(
        f"[t={sim_time:5.2f}s mode={control_mode.upper():2s}] "
        f"frame(r={math.degrees(true_roll):+5.1f}°, p={math.degrees(true_pitch):+5.1f}°, y={math.degrees(true_yaw):+6.1f}°) "
        f"ball(r={ball_roll_deg:+5.1f}°, p={ball_pitch_deg:+5.1f}°, xy={p_ball[0]:+.2f},{p_ball[1]:+.2f}m) "
        f"w_z={w_frame[2]:+.2f} |tau|_max={np.max(np.abs(active_tau)):.2f}Nm"
    )


def build_base_12_obs(
    R_frame: np.ndarray,
    w_frame: np.ndarray,
    wheel_omegas: np.ndarray,
    prev_tau: np.ndarray,
    torque_scale: float = LEAN_POLICY_TORQUE_SCALE,
) -> np.ndarray:
    """Yaw-invariant 12-D body-frame gravity-vector observation for v4/v5."""
    denom = max(float(torque_scale), 1e-6)
    norm_prev_tau = np.clip(prev_tau / denom, -1.5, 1.5)
    g_body = np.asarray(R_frame, dtype=np.float64).reshape(3, 3).T @ np.array(
        [0.0, 0.0, -1.0], dtype=np.float64
    )
    w_norm = np.clip(np.asarray(wheel_omegas, dtype=np.float64) / WHEEL_SPEED_NORM_RAD_S, -5.0, 5.0)
    return np.array(
        [
            g_body[0], g_body[1], g_body[2],
            w_frame[0], w_frame[1], w_frame[2],
            w_norm[0], w_norm[1], w_norm[2],
            norm_prev_tau[0], norm_prev_tau[1], norm_prev_tau[2],
        ],
        dtype=np.float32,
    )


def build_base_13_obs(
    quat_frame: np.ndarray,
    w_frame: np.ndarray,
    wheel_omegas: np.ndarray,
    prev_tau: np.ndarray,
    torque_scale: float = LEAN_POLICY_TORQUE_SCALE,
) -> np.ndarray:
    denom = max(float(torque_scale), 1e-6)
    norm_prev_tau = np.clip(prev_tau / denom, -1.5, 1.5)
    q = np.asarray(quat_frame, dtype=np.float64).copy()
    qn = float(np.linalg.norm(q))
    q = q / qn if qn > 1e-8 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if q[0] < 0.0:
        q = -q
    w_norm = np.clip(np.asarray(wheel_omegas, dtype=np.float64) / WHEEL_SPEED_NORM_RAD_S, -5.0, 5.0)
    return np.array(
        [
            q[0], q[1], q[2], q[3],
            w_frame[0], w_frame[1], w_frame[2],
            w_norm[0], w_norm[1], w_norm[2],
            norm_prev_tau[0], norm_prev_tau[1], norm_prev_tau[2],
        ],
        dtype=np.float32,
    )


def build_ai_obs(
    expected_dim: int,
    stacker12: FrameStacker,
    stacker13: FrameStacker,
    R_frame: np.ndarray,
    quat_frame: np.ndarray,
    roll: float,
    pitch: float,
    yaw_frame: float,
    w_frame: np.ndarray,
    wheel_omegas: np.ndarray,
    p_ball: np.ndarray,
    ball_vel: np.ndarray,
    prev_tau: np.ndarray,
    cmd_vx: float,
    cmd_vy: float,
    cmd_wz: float,
    torque_scale: float = LEAN_POLICY_TORQUE_SCALE,
) -> np.ndarray:
    """Build obs for 36-D v4/v5, 39-D v3, 13-D v2, 16-D cmd, or legacy 12-D models."""
    if expected_dim == 12 * STACK_SIZE:
        obs12 = build_base_12_obs(R_frame, w_frame, wheel_omegas, prev_tau, torque_scale=torque_scale)
        return stacker12.push_and_get(obs12)

    if expected_dim == 13 * STACK_SIZE:
        obs13 = build_base_13_obs(quat_frame, w_frame, wheel_omegas, prev_tau, torque_scale=torque_scale)
        return stacker13.push_and_get(obs13)

    if expected_dim == 13:
        return build_base_13_obs(quat_frame, w_frame, wheel_omegas, prev_tau, torque_scale=torque_scale)

    denom = max(float(torque_scale), 1e-6)
    norm_prev_tau = np.clip(prev_tau / denom, -1.5, 1.5)

    if expected_dim == 16:
        return np.array(
            [
                roll, pitch, yaw_frame,
                w_frame[0], w_frame[1], w_frame[2],
                p_ball[0], p_ball[1], ball_vel[0], ball_vel[1],
                norm_prev_tau[0], norm_prev_tau[1], norm_prev_tau[2],
                cmd_vx, cmd_vy, cmd_wz,
            ],
            dtype=np.float32,
        )

    return np.array(
        [
            roll, pitch,
            w_frame[0], w_frame[1], w_frame[2],
            p_ball[0], p_ball[1], ball_vel[0], ball_vel[1],
            norm_prev_tau[0], norm_prev_tau[1], norm_prev_tau[2],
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--xml", type=str, default=None)
    parser.add_argument("--hud", action="store_true", help="Print periodic ball/frame angle HUD")
    parser.add_argument(
        "--mode",
        type=str,
        choices=("off", "ai", "classical"),
        default=None,
        help="Initial controller mode (defaults to ai if model loaded, else off)",
    )
    args = parser.parse_args()

    xml_path = args.xml or XML_PATH
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)

    ball_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")
    frame_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "frame")
    tether_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TENDON, "roof_tether")
    frame_w_slice = resolve_frame_omega_slice(model, frame_id)

    r_local, d_local, a_local = build_local_wheel_frames()
    imu_sim = IMUSimulator(dt=model.opt.timestep)
    stacker12 = FrameStacker(n_stack=STACK_SIZE)
    stacker13 = FrameStacker(n_stack=STACK_SIZE)
    classical_ctrl = CascadedBallbotController(
        CascadedBallbotConfig(
            wheel_radius=WHEEL_RADIUS,
            ball_radius=BALL_RADIUS,
            max_wheel_torque_nm=ACTIVE_TORQUE_CAP,
        )
    )

    ai_policy = None
    policy_torque_scale = LEAN_POLICY_TORQUE_SCALE
    policy_path = Path(args.model) if args.model else resolve_ai_policy_path()
    if policy_path is not None and policy_path.exists():
        ai_policy = load_ppo_model(policy_path)
        if ai_policy is not None:
            policy_torque_scale = policy_torque_scale_for_dim(int(ai_policy.observation_space.shape[0]))
            print("[AI] Press 'a' for AI, 'c' for classical, or use the Model Picker button.")
    else:
        print("[AI] No Drive/local PPO model found yet.")

    if args.mode == "ai" and ai_policy is None:
        print("[AI] Requested --mode ai, but no PPO model loaded; starting in OFF.")
        control_mode = "off"
    elif args.mode is not None:
        control_mode = args.mode
    else:
        control_mode = "ai" if ai_policy is not None else "off"

    held_until = {}
    yaw = 0.0
    cam_yaw_smoothed = None
    motors_enabled = True
    tether_enabled = TETHER_DEFAULT
    imu_noise_enabled = IMU_NOISE_DEFAULT
    hud_enabled = bool(args.hud)
    paused = False
    single_step_requested = False
    speed_idx = TIME_SCALE_PRESETS.index(1.0)
    time_scale = TIME_SCALE_PRESETS[speed_idx]
    set_tether_state(model, tether_id, tether_enabled)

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
    last_hud_print = [0.0]

    cmd_queue = queue.Queue()
    picker_queue = queue.Queue()
    reader_thread = threading.Thread(target=stdin_reader, args=(cmd_queue,), daemon=True)
    reader_thread.start()
    set_picker_label, close_picker_gui = start_model_picker_button(
        picker_queue, policy_path.name if policy_path is not None else "None"
    )

    def seed_stackers_from_current_state():
        R_f = data.xmat[frame_id].reshape(3, 3)
        q_f = rotmat_to_quat_wxyz(R_f)
        w_f = get_frame_omega(model, data, frame_id, frame_w_slice)
        obs12 = build_base_12_obs(R_f, w_f, wheel_omegas, prev_tau, torque_scale=policy_torque_scale)
        obs13 = build_base_13_obs(q_f, w_f, wheel_omegas, prev_tau, torque_scale=policy_torque_scale)
        stacker12.reset(obs12)
        stacker13.reset(obs13)

    def reset_sim_state():
        nonlocal pulse_end_time, cmd_vx, cmd_vy, cmd_wz, yaw
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        set_tether_state(model, tether_id, tether_enabled)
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
        classical_ctrl.reset(0.0)
        telem.clear()
        seed_stackers_from_current_state()
        print("[RESET] Simulation, IMU biases, classical state, frame stacks, and telemetry cleared.")

    def key_callback(keycode):
        nonlocal motors_enabled, control_mode, tether_enabled, imu_noise_enabled, hud_enabled
        nonlocal paused, single_step_requested, speed_idx, time_scale
        ch = chr(keycode).lower() if 0 < keycode < 128 else ""
        if ch == "p":
            paused = not paused
            print(f"[PAUSE] Simulation {'PAUSED (freeze frame)' if paused else 'RESUMED'}")
        elif ch == ".":
            paused = True
            single_step_requested = True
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
                control_mode = "off"
                pulse_tau[:] = 0.0
                wheel_omegas[:] = 0.0
            seed_stackers_from_current_state()
            print(f"[MODE] Motors: {'ON' if motors_enabled else 'OFF'} | Controller: {control_mode.upper()}")
        elif ch == "a":
            if ai_policy is None:
                print("[AI] No PPO model loaded.")
            elif control_mode == "ai":
                control_mode = "off"
                seed_stackers_from_current_state()
                print("[MODE] Controller: OFF")
            else:
                motors_enabled = True
                control_mode = "ai"
                seed_stackers_from_current_state()
                telem.clear()
                print("[MODE] Controller: AI")
        elif ch == "c":
            if control_mode == "classical":
                control_mode = "off"
                seed_stackers_from_current_state()
                print("[MODE] Controller: OFF")
            else:
                motors_enabled = True
                control_mode = "classical"
                R_f = data.xmat[frame_id].reshape(3, 3)
                classical_ctrl.reset(math.atan2(R_f[1, 0], R_f[0, 0]))
                seed_stackers_from_current_state()
                telem.clear()
                print("[MODE] Controller: CLASSICAL")
        elif ch == "t":
            tether_enabled = not tether_enabled
            set_tether_state(model, tether_id, tether_enabled)
            print(f"[MODE] Roof tether: {'ON' if tether_enabled else 'OFF'}")
        elif ch == "i":
            imu_noise_enabled = not imu_noise_enabled
            print(f"[IMU] Noise simulator: {'ON' if imu_noise_enabled else 'OFF'}")
        elif ch == "v":
            hud_enabled = not hud_enabled
            print(f"[HUD] Angle telemetry printout: {'ON' if hud_enabled else 'OFF'}")
        elif ch == "r":
            reset_sim_state()
        elif ch in ("u", "j", "h", "k", "q", "e", "f", "1", "2", "3", "4", "5", "6"):
            held_until[ch] = time.perf_counter() + HOLD_WINDOW

    def load_selected_model(chosen: Path):
        nonlocal ai_policy, policy_path, control_mode, motors_enabled, policy_torque_scale
        loaded = load_ppo_model(chosen)
        if loaded is not None:
            ai_policy = loaded
            policy_path = chosen
            policy_torque_scale = policy_torque_scale_for_dim(int(loaded.observation_space.shape[0]))
            motors_enabled = True
            control_mode = "ai"
            prev_tau[:] = 0.0
            seed_stackers_from_current_state()
            set_picker_label(f"Active: {chosen.name}")
            print(f"[AI] Switched to {chosen.name} (Controller: AI, scale={policy_torque_scale:.2f} Nm)")

    seed_stackers_from_current_state()
    print(
        f"M8325s 100KV Limits: cont={CONT_MOTOR_TORQUE:.2f} Nm, peak={MAX_MOTOR_TORQUE:.2f} Nm, cap={ACTIVE_TORQUE_CAP:.2f} Nm"
    )
    print(f"[MODE] Initial controller: {control_mode.upper()}")
    print(
        "Keys: a=AI | c=classical | m=motors | t=tether | i=IMU | v=angle HUD | u/j/h/k/f=frame-yaw push | q/e=yaw torque | r=reset"
    )

    try:
        with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
            viewer.cam.distance = 2.6
            viewer.cam.elevation = -16.0

            while viewer.is_running():
                step_start = time.perf_counter()
                now = data.time
                now_wall = time.perf_counter()

                while not picker_queue.empty():
                    msg, _ = picker_queue.get_nowait()
                    if msg == "PICK_MODEL":
                        init_dir = policy_path.parent if policy_path is not None else SCRIPT_DIR
                        chosen = choose_model_file(init_dir)
                        if chosen is not None:
                            load_selected_model(chosen)

                while not cmd_queue.empty():
                    cmd = cmd_queue.get_nowait()
                    if not cmd:
                        continue
                    parts = cmd.lower().split()
                    if parts[0] == "cmd" and len(parts) == 4:
                        try:
                            cmd_vx, cmd_vy, cmd_wz = float(parts[1]), float(parts[2]), float(parts[3])
                            print(f"[CMD] Target set: vx={cmd_vx:.2f}, vy={cmd_vy:.2f}, wz={cmd_wz:.2f}")
                        except ValueError:
                            print("[CMD] Usage: cmd <vx> <vy> <wz>")
                    elif parts[0] == "hud":
                        hud_enabled = not hud_enabled
                        print(f"[HUD] Angle telemetry printout: {'ON' if hud_enabled else 'OFF'}")
                    elif parts[0] == "mode" and len(parts) == 2 and parts[1] in ("off", "ai", "classical"):
                        if parts[1] == "ai" and ai_policy is None:
                            print("[AI] No PPO model loaded.")
                        else:
                            control_mode = parts[1]
                            motors_enabled = control_mode != "off"
                            if control_mode == "classical":
                                R_f = data.xmat[frame_id].reshape(3, 3)
                                classical_ctrl.reset(math.atan2(R_f[1, 0], R_f[0, 0]))
                            seed_stackers_from_current_state()
                            telem.clear()
                            print(f"[MODE] Controller: {control_mode.upper()}")
                    elif parts[0] == "stop":
                        pulse_tau[:] = 0.0
                        pulse_end_time = 0.0
                        cmd_vx = cmd_vy = cmd_wz = 0.0
                    elif parts[0] == "pick":
                        init_dir = policy_path.parent if policy_path is not None else SCRIPT_DIR
                        chosen = choose_model_file(init_dir)
                        if chosen is not None:
                            load_selected_model(chosen)
                    elif parts[0] == "plot":
                        telem.plot()
                    elif parts[0] == "m" and len(parts) == 4:
                        try:
                            taus = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
                            pulse_tau[:] = apply_motor_limits(taus, wheel_omegas)
                            pulse_end_time = now + PULSE_DURATION
                        except ValueError:
                            print("[CMD] Usage: m <t0> <t1> <t2>")

                R_frame = data.xmat[frame_id].reshape(3, 3)
                quat_frame = rotmat_to_quat_wxyz(R_frame)
                z_f = R_frame[:, 2]
                true_roll = math.atan2(z_f[1], z_f[2])
                true_pitch = math.atan2(-z_f[0], z_f[2])
                true_yaw = math.atan2(R_frame[1, 0], R_frame[0, 0])
                true_omega = get_frame_omega(model, data, frame_id, frame_w_slice)

                if imu_noise_enabled:
                    _, meas_omega = imu_sim.step(
                        np.array([true_roll, true_pitch, true_yaw]),
                        true_omega,
                        dt=model.opt.timestep,
                    )
                else:
                    meas_omega = true_omega

                active_keys = [k for k, exp in held_until.items() if exp > now_wall]

                # Build horizontal pushes in the frame's yaw-aligned coordinate system
                f_push_frame = np.zeros(3, dtype=np.float64)
                yaw_tau_cmd = 0.0
                for k in active_keys:
                    if k == "u":
                        f_push_frame[0] += KEY_PUSH_FORCE   # frame +X (forward)
                    elif k == "j":
                        f_push_frame[0] -= KEY_PUSH_FORCE   # frame -X (backward)
                    elif k == "h":
                        f_push_frame[1] += KEY_PUSH_FORCE   # frame +Y (left)
                    elif k == "k":
                        f_push_frame[1] -= KEY_PUSH_FORCE   # frame -Y (right)
                    elif k == "f":
                        f_push_frame[0] += KEY_PUSH_FORCE   # forward
                    elif k == "q":
                        yaw_tau_cmd += KEY_YAW_TORQUE
                    elif k == "e":
                        yaw_tau_cmd -= KEY_YAW_TORQUE

                f_chair_push_world = yaw_rot_z(true_yaw) @ f_push_frame

                r_world = (R_frame @ r_local.T).T
                d_world = (R_frame @ d_local.T).T
                a_world = (R_frame @ a_local.T).T

                should_step = (not paused) or single_step_requested
                single_step_requested = False

                active_tau = np.zeros(3, dtype=np.float64)
                forces_on_ball = np.zeros((3, 3), dtype=np.float64)

                if should_step:
                    substeps = max(1, int(round(4 * time_scale)))
                    for _ in range(substeps):
                        if not motors_enabled or control_mode == "off":
                            active_tau = np.zeros(3, dtype=np.float64)
                        elif control_mode == "ai" and ai_policy is not None:
                            obs = build_ai_obs(
                                int(ai_policy.observation_space.shape[0]),
                                stacker12,
                                stacker13,
                                R_frame,
                                quat_frame,
                                true_roll,
                                true_pitch,
                                true_yaw,
                                meas_omega,
                                wheel_omegas,
                                data.xpos[ball_id],
                                data.qvel[0:3],
                                prev_tau,
                                cmd_vx,
                                cmd_vy,
                                cmd_wz,
                                torque_scale=policy_torque_scale,
                            )
                            action, _ = ai_policy.predict(obs, deterministic=True)
                            tau_cmd = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0) * policy_torque_scale
                            active_tau = apply_motor_limits(tau_cmd, wheel_omegas, ACTIVE_TORQUE_CAP)
                        elif control_mode == "classical":
                            tau_cmd = classical_ctrl.compute_torques(
                                R_frame=R_frame,
                                w_body=meas_omega,
                                wheel_omegas=wheel_omegas,
                                r_world=r_world,
                                d_world=d_world,
                                r_local=r_local,
                                d_local=d_local,
                                dt=model.opt.timestep,
                                torque_cap=ACTIVE_TORQUE_CAP,
                                cmd_wz=cmd_wz,
                            )
                            active_tau = apply_motor_limits(tau_cmd, wheel_omegas, ACTIVE_TORQUE_CAP)
                        elif now < pulse_end_time:
                            active_tau = apply_motor_limits(pulse_tau, wheel_omegas, ACTIVE_TORQUE_CAP)
                        else:
                            active_tau = np.zeros(3, dtype=np.float64)

                        prev_tau = active_tau.copy()

                        p_ball = data.xpos[ball_id]
                        p_frame = data.xpos[frame_id]
                        contacts_world = p_ball[None, :] + r_world

                        data.xfrc_applied[:] = 0.0
                        data.qfrc_applied[:] = 0.0

                        if model.nv >= 6:
                            data.qfrc_applied[0:3] -= LINEAR_DAMPING * data.qvel[0:3]
                            data.qfrc_applied[3:6] -= ANGULAR_DAMPING * data.qvel[3:6]
                        if frame_w_slice is not None:
                            data.qfrc_applied[frame_w_slice] -= ANGULAR_DAMPING * data.qvel[frame_w_slice]

                        if np.linalg.norm(f_chair_push_world) > 0.0 or abs(yaw_tau_cmd) > 0.0:
                            p_top = p_frame + np.array([0.0, 0.0, CHAIR_PUSH_HEIGHT], dtype=np.float64)
                            tau_yaw_vec = np.array([0.0, 0.0, yaw_tau_cmd], dtype=np.float64)
                            mujoco.mj_applyFT(
                                model, data, f_chair_push_world, tau_yaw_vec,
                                p_top, frame_id, data.qfrc_applied,
                            )

                        v_ball_lin = data.qvel[0:3] if model.nv >= 3 else zero3
                        w_ball = data.qvel[3:6] if model.nv >= 6 else zero3
                        w_frame = get_frame_omega(model, data, frame_id, frame_w_slice)

                        for i in range(3):
                            r_b = contacts_world[i] - p_ball
                            r_f = contacts_world[i] - p_frame
                            v_rel = (v_ball_lin + np.cross(w_ball, r_b)) - np.cross(w_frame, r_f)

                            v_drive = float(np.dot(v_rel, d_world[i]))
                            v_lat_vec = (
                                v_rel
                                - v_drive * d_world[i]
                                - float(np.dot(v_rel, a_world[i])) * a_world[i]
                            )

                            target_spin = v_drive / WHEEL_RADIUS
                            wheel_torque = active_tau[i] - WHEEL_SPIN_DAMPING * (
                                wheel_omegas[i] - target_spin
                            )
                            wheel_omegas[i] += (wheel_torque / WHEEL_INERTIA) * model.opt.timestep
                            wheel_angles[i] += wheel_omegas[i] * model.opt.timestep

                            f_total_ball = (
                                (active_tau[i] / WHEEL_RADIUS) * d_world[i]
                                - B_DRIVE * v_drive * d_world[i]
                                - B_ROLLER * v_lat_vec
                            )
                            forces_on_ball[i] = f_total_ball

                            mujoco.mj_applyFT(
                                model, data, f_total_ball, zero3,
                                contacts_world[i], ball_id, data.qfrc_applied,
                            )
                            mujoco.mj_applyFT(
                                model, data, -f_total_ball, zero3,
                                contacts_world[i], frame_id, data.qfrc_applied,
                            )

                        mujoco.mj_step(model, data)

                    telem.record(data.time, true_roll, true_pitch, data.xpos[ball_id], active_tau)

                p_ball_now = data.xpos[ball_id]
                p_frame_now = data.xpos[frame_id]
                viewer.cam.lookat[:] = p_ball_now
                if cam_yaw_smoothed is None:
                    cam_yaw_smoothed = math.degrees(true_yaw)
                else:
                    delta = ((math.degrees(true_yaw) - cam_yaw_smoothed + 180.0) % 360.0) - 180.0
                    cam_yaw_smoothed += 0.08 * delta
                viewer.cam.azimuth = cam_yaw_smoothed

                with viewer.lock():
                    viewer.user_scn.ngeom = 0
                    draw_wheel_viz(
                        viewer.user_scn,
                        p_ball_now[None, :] + r_world,
                        a_world,
                        d_world,
                        forces_on_ball,
                        wheel_angles,
                    )
                    nose_dir_world = R_frame @ np.array([0.45, 0.0, 0.0], dtype=np.float64)
                    draw_vector(
                        viewer.user_scn,
                        p_frame_now + np.array([0.0, 0.0, 0.35]),
                        nose_dir_world,
                        [0.1, 0.95, 0.95, 0.95],
                        radius=0.008,
                    )
                    if np.linalg.norm(f_chair_push_world) > 0.0:
                        p_top = p_frame_now + np.array([0.0, 0.0, CHAIR_PUSH_HEIGHT])
                        draw_vector(viewer.user_scn, p_top, f_chair_push_world * 0.02, [1.0, 0.2, 0.2, 0.95], radius=0.008)

                if hud_enabled:
                    maybe_log_angles_hud(
                        now_wall,
                        last_hud_print,
                        data.time,
                        true_roll,
                        true_pitch,
                        true_yaw,
                        true_omega,
                        p_ball_now,
                        active_tau,
                        control_mode,
                    )

                viewer.sync()
                elapsed = time.perf_counter() - step_start
                dt_target = model.opt.timestep * 4
                if elapsed < dt_target:
                    time.sleep(dt_target - elapsed)
    finally:
        close_picker_gui()


if __name__ == "__main__":
    main()
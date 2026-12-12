import math
import os
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()


def resolve_local_xml() -> str:
  candidates = [
      HERE / "models" / "ball_stage2.xml",
      HERE / "ball_stage2.xml",
      HERE.parent / "models" / "ball_stage2.xml",
      HERE.parent / "ball_stage2.xml",
      Path.home() / "Desktop" / "ball_stage2.xml",
      Path.home() / "Downloads" / "ball_stage2.xml",
  ]
  for path in candidates:
    if path.exists():
      return str(path)

  for search_root in (HERE, Path.home()):
    if search_root.exists():
      for root, _, files in os.walk(search_root):
        if "ball_stage2.xml" in files:
          return str(Path(root) / "ball_stage2.xml")

  raise FileNotFoundError(
      "Could not find ball_stage2.xml locally. Place ball_stage2.xml next to"
      " this script or in ./models/ball_stage2.xml."
  )


XML_PATH = resolve_local_xml()
PLOT_SAVE_PATH = str(HERE / "polar_torque_avail_vs_pickup.png")

BALL_RADIUS = 0.30
WHEEL_RADIUS = 0.075
AZIMUTHS_DEG = (35.0, 155.0, 275.0)
TILT_DEG = -30.0
CONTACT_ELEV_DEG = 30.0
DRIVE_SIGNS = (1.0, 1.0, 1.0)
TORQUE_LIMIT = 2.0

MAX_TILT_DEG = 35.0
N_RADIAL = 36
N_THETA = 180

# Extra pickup margin factor above static gravity hold to arrest & reverse fall
PICKUP_ACCEL_FACTOR = 1.5


def build_local_wheel_frames():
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


def rpy_to_quat(roll_rad: float, pitch_rad: float, yaw_rad: float = 0.0):
  cr, sr = math.cos(0.5 * roll_rad), math.sin(0.5 * roll_rad)
  cp, sp = math.cos(0.5 * pitch_rad), math.sin(0.5 * pitch_rad)
  cy, sy = math.cos(0.5 * yaw_rad), math.sin(0.5 * yaw_rad)
  w = cr * cp * cy + sr * sp * sy
  x = sr * cp * cy - cr * sp * sy
  y = cr * sp * cy + sr * cp * sy
  z = cr * cp * sy - sr * sp * cy
  return np.array([w, x, y, z], dtype=np.float64)


def build_torque_box_samples(limit: float):
  vals = np.array([-limit, -0.5 * limit, 0.0, 0.5 * limit, limit], dtype=np.float64)
  grid = np.array(
      np.meshgrid(vals, vals, vals, indexing="ij"), dtype=np.float64
  ).reshape(3, -1).T
  nonzero = np.linalg.norm(grid, axis=1) > 1e-9
  return grid[nonzero]


def compute_polar_surfaces(xml_path: str, torque_limit: float):
  model = mujoco.MjModel.from_xml_path(xml_path)
  data = mujoco.MjData(model)

  ball_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")
  frame_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "frame")
  frame_jnt_id = -1
  for j in range(model.njnt):
    if model.jnt_bodyid[j] == frame_id:
      frame_jnt_id = j
      break

  r_local, d_local, _ = build_local_wheel_frames()
  tau_samples = build_torque_box_samples(torque_limit)

  # Radius r in degrees [0, MAX_TILT_DEG], angle theta in [0, 2*pi)
  # roll = r * cos(theta), pitch = r * sin(theta)
  r_deg_arr = np.linspace(0.0, MAX_TILT_DEG, N_RADIAL)
  theta_arr = np.linspace(0.0, 2.0 * math.pi, N_THETA, endpoint=False)
  THETA, R_DEG = np.meshgrid(theta_arr, r_deg_arr)  # shape (N_RADIAL, N_THETA)

  t_avail_inward = np.zeros_like(R_DEG, dtype=np.float64)
  t_pickup_needed = np.zeros_like(R_DEG, dtype=np.float64)

  g_vec = model.opt.gravity.copy()
  frame_mass = float(model.body_mass[frame_id]) if frame_id >= 0 else 0.0
  frame_ipos = (
      model.body_ipos[frame_id].copy() if frame_id >= 0 else np.zeros(3)
  )

  for ir in range(N_RADIAL):
    for it in range(N_THETA):
      r_deg = float(R_DEG[ir, it])
      th = float(THETA[ir, it])

      roll_deg = r_deg * math.cos(th)
      pitch_deg = r_deg * math.sin(th)
      r_rad = math.radians(roll_deg)
      p_rad = math.radians(pitch_deg)

      mujoco.mj_resetData(model, data)
      if frame_jnt_id >= 0:
        qadr = model.jnt_qposadr[frame_jnt_id]
        jtype = model.jnt_type[frame_jnt_id]
        if jtype == mujoco.mjtJoint.mjJNT_BALL and qadr + 4 <= model.nq:
          data.qpos[qadr : qadr + 4] = rpy_to_quat(r_rad, p_rad, 0.0)
        elif qadr < model.nq:
          data.qpos[qadr] = p_rad
      mujoco.mj_forward(model, data)

      R_frame = (
          data.xmat[frame_id].reshape(3, 3) if frame_id >= 0 else np.eye(3)
      )
      r_world = (R_frame @ r_local.T).T
      d_world = (R_frame @ d_local.T).T

      M_world = np.zeros((3, 3), dtype=np.float64)
      for w_idx in range(3):
        f_per_nm = d_world[w_idx] / WHEEL_RADIUS
        M_world[:, w_idx] = np.cross(r_world[w_idx], f_per_nm)

      # Direction pointing back toward the origin (center of polar plot)
      inward_xy = -np.array([math.cos(th), math.sin(th), 0.0], dtype=np.float64)
      norm_xy = float(np.linalg.norm(inward_xy[:2]))
      if norm_xy > 1e-9:
        inward_xy[:2] /= norm_xy
      else:
        inward_xy = np.array([1.0, 0.0, 0.0], dtype=np.float64)

      ball_torques = (M_world @ tau_samples.T).T
      proj = ball_torques @ inward_xy
      t_avail_inward[ir, it] = max(0.0, float(np.max(proj)))

      if frame_id >= 0 and ball_id >= 0:
        p_ball = data.xpos[ball_id]
        p_frame = data.xpos[frame_id]
        com_world = p_frame + (R_frame @ frame_ipos)
        lever = com_world - p_ball
        grav_torque_vec = np.cross(lever, frame_mass * g_vec)
        grav_mag = float(np.hypot(grav_torque_vec[0], grav_torque_vec[1]))
      else:
        tilt_rad = math.radians(r_deg)
        grav_mag = frame_mass * float(np.linalg.norm(g_vec)) * BALL_RADIUS * math.sin(tilt_rad)

      # Torque needed to pick it up = gravity hold + margin to decelerate & reverse tilt
      t_pickup_needed[ir, it] = PICKUP_ACCEL_FACTOR * grav_mag

  return THETA, R_DEG, t_avail_inward, t_pickup_needed


def main():
  THETA, R_DEG, t_avail, t_pickup = compute_polar_surfaces(XML_PATH, TORQUE_LIMIT)

  print(f"T_avail (inward) range: [{np.min(t_avail):.2f}, {np.max(t_avail):.2f}] N*m")
  print(f"T_pickup needed  range: [{np.min(t_pickup):.2f}, {np.max(t_pickup):.2f}] N*m")

  vmax = max(float(np.max(t_avail)), float(np.max(t_pickup)), 1e-6)

  fig, axes = plt.subplots(
      1, 2, subplot_kw={"projection": "polar"}, figsize=(12, 5.5)
  )

  p1 = axes[0].pcolormesh(
      THETA, R_DEG, t_avail, cmap="viridis", shading="auto", vmin=0.0, vmax=vmax
  )
  axes[0].set_rmax(MAX_TILT_DEG)
  axes[0].set_title(
      f"Available Inward Torque (±{TORQUE_LIMIT:.1f} Nm)\n"
      "r = tilt mag (0–35°), θ = lean angle",
      pad=16,
  )
  fig.colorbar(p1, ax=axes[0], shrink=0.75, pad=0.08, label="T_avail (N·m)")

  p2 = axes[1].pcolormesh(
      THETA, R_DEG, t_pickup, cmap="inferno", shading="auto", vmin=0.0, vmax=vmax
  )
  axes[1].set_rmax(MAX_TILT_DEG)
  axes[1].set_title(
      f"Torque Needed to Pick Up ({PICKUP_ACCEL_FACTOR:.1f}× grav)\n"
      "r = tilt mag (0–35°), θ = lean angle",
      pad=16,
  )
  fig.colorbar(p2, ax=axes[1], shrink=0.75, pad=0.08, label="T_pickup (N·m)")

  plt.tight_layout()
  plt.savefig(PLOT_SAVE_PATH, dpi=150, bbox_inches="tight")
  print("Saved polar plots:", PLOT_SAVE_PATH)


if __name__ == "__main__":
  main()
import math
import os
from pathlib import Path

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

MAX_EPISODE_SEC = 6.0
FRAME_SKIP = 4

BALL_RADIUS = 0.30
WHEEL_RADIUS = 0.075
AZIMUTHS_DEG = (35.0, 155.0, 275.0)
TILT_DEG = -30.0
CONTACT_ELEV_DEG = 30.0
DRIVE_SIGNS = (1.0, 1.0, 1.0)

INITIAL_TILT_DEG = 1.0
TORQUE_LIMITS_TO_TEST = (2.0, 3.5, 5.0, 7.5, 10.0, 15.0)

ENABLE_2S_SPEED_TAPER = False
MOTOR_NO_LOAD_OMEGA_RAD_S = 77.5
WHEEL_INERTIA = 0.005
WHEEL_SPIN_DAMPING = 0.12
B_DRIVE = 3.0
B_ROLLER = 1.0

KP_ROLL = 16.0
KD_ROLL = 4.0
KP_PITCH = 28.0
KD_PITCH = 6.0
KP_YAW = 12.0
KD_YAW = 3.0
TORQUE_GAIN = 0.50

ROLL_CMD_SIGN = +1.0
PITCH_CMD_SIGN = +1.0
YAW_CMD_SIGN = -1.0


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


class StandaloneBallbotEnv:

  def __init__(
      self,
      xml_path=XML_PATH,
      torque_limit=2.0,
      max_episode_sec=MAX_EPISODE_SEC,
      frame_skip=FRAME_SKIP,
  ):
    self.model = mujoco.MjModel.from_xml_path(xml_path)
    self.data = mujoco.MjData(self.model)
    self.ball_id = mujoco.mj_name2id(
        self.model, mujoco.mjtObj.mjOBJ_BODY, "ball"
    )
    self.frame_id = mujoco.mj_name2id(
        self.model, mujoco.mjtObj.mjOBJ_BODY, "frame"
    )

    self.frame_jnt_id = -1
    for j in range(self.model.njnt):
      if self.model.jnt_bodyid[j] == self.frame_id:
        self.frame_jnt_id = j
        break

    self.torque_limit = float(torque_limit)
    self.frame_skip = frame_skip
    self.max_steps = int(
        max_episode_sec / (self.model.opt.timestep * frame_skip)
    )
    self.step_count = 0

    self.r_local, self.d_local, self.a_local = build_local_wheel_frames()
    self.wheel_omegas = np.zeros(3, dtype=np.float64)
    self.zero3 = np.zeros(3, dtype=np.float64)
    self.last_tau = np.zeros(3, dtype=np.float64)

  def get_true_rpy(self):
    if self.frame_id >= 0:
      R_frame = self.data.xmat[self.frame_id].reshape(3, 3)
    else:
      R_frame = np.eye(3)
    z_f = R_frame[:, 2]
    roll = math.atan2(z_f[1], z_f[2])
    pitch = math.atan2(-z_f[0], z_f[2])
    yaw = math.atan2(R_frame[1, 0], R_frame[0, 0])
    return roll, pitch, yaw

  def get_obs(self):
    roll, pitch, yaw = self.get_true_rpy()
    w_frame = (
        self.data.cvel[self.frame_id][0:3].copy()
        if self.frame_id >= 0
        else np.zeros(3)
    )
    return np.array(
        [roll, pitch, yaw, w_frame[0], w_frame[1], w_frame[2]],
        dtype=np.float64,
    )

  def reset(self, tilt_deg=INITIAL_TILT_DEG):
    mujoco.mj_resetData(self.model, self.data)
    self.wheel_omegas[:] = 0.0
    self.last_tau[:] = 0.0
    self.step_count = 0

    if self.frame_jnt_id >= 0:
      qadr = self.model.jnt_qposadr[self.frame_jnt_id]
      jtype = self.model.jnt_type[self.frame_jnt_id]
      ang = math.radians(tilt_deg)
      if jtype == mujoco.mjtJoint.mjJNT_BALL and qadr + 4 <= self.model.nq:
        half = 0.5 * ang
        self.data.qpos[qadr : qadr + 4] = [
            math.cos(half),
            math.sin(half),
            0.0,
            0.0,
        ]
      elif qadr < self.model.nq:
        self.data.qpos[qadr] = ang

    mujoco.mj_forward(self.model, self.data)
    return self.get_obs()

  def step(self, tau_cmd_in):
    self.step_count += 1
    tau_cmd = np.clip(
        np.asarray(tau_cmd_in, dtype=np.float64),
        -self.torque_limit,
        self.torque_limit,
    )
    self.last_tau = tau_cmd.copy()

    for _ in range(self.frame_skip):
      self.data.xfrc_applied[:] = 0.0
      self.data.qfrc_applied[:] = 0.0

      if self.ball_id >= 0 and self.frame_id >= 0:
        R_frame = self.data.xmat[self.frame_id].reshape(3, 3)
        r_world = (R_frame @ self.r_local.T).T
        d_world = (R_frame @ self.d_local.T).T
        a_world = (R_frame @ self.a_local.T).T

        p_ball = self.data.xpos[self.ball_id]
        p_frame = self.data.xpos[self.frame_id]
        contacts_world = p_ball[None, :] + r_world

        v_ball_lin = self.data.cvel[self.ball_id][3:6]
        w_ball = self.data.cvel[self.ball_id][0:3]
        v_frame_lin = self.data.cvel[self.frame_id][3:6]
        w_frame = self.data.cvel[self.frame_id][0:3]

        for i in range(3):
          r_b = contacts_world[i] - p_ball
          r_f = contacts_world[i] - p_frame
          v_b_pt = v_ball_lin + np.cross(w_ball, r_b)
          v_f_pt = v_frame_lin + np.cross(w_frame, r_f)
          v_rel = v_b_pt - v_f_pt

          v_drive = float(np.dot(v_rel, d_world[i]))
          v_lat_vec = (
              v_rel
              - v_drive * d_world[i]
              - float(np.dot(v_rel, a_world[i])) * a_world[i]
          )

          tau_eff = tau_cmd[i]
          if ENABLE_2S_SPEED_TAPER:
            speed_frac = min(
                abs(self.wheel_omegas[i])
                / max(MOTOR_NO_LOAD_OMEGA_RAD_S, 1e-6),
                0.95,
            )
            tau_eff *= 1.0 - speed_frac

          target_spin_rate = v_drive / WHEEL_RADIUS
          wheel_torque = tau_eff - WHEEL_SPIN_DAMPING * (
              self.wheel_omegas[i] - target_spin_rate
          )
          self.wheel_omegas[i] += (
              wheel_torque / WHEEL_INERTIA
          ) * self.model.opt.timestep

          f_drive = (tau_eff / WHEEL_RADIUS) * d_world[i]
          f_drag = -B_DRIVE * v_drive * d_world[i] - B_ROLLER * v_lat_vec
          f_total_ball = f_drive + f_drag

          mujoco.mj_applyFT(
              self.model,
              self.data,
              f_total_ball,
              self.zero3,
              contacts_world[i],
              self.ball_id,
              self.data.qfrc_applied,
          )
          mujoco.mj_applyFT(
              self.model,
              self.data,
              -f_total_ball,
              self.zero3,
              contacts_world[i],
              self.frame_id,
              self.data.qfrc_applied,
          )

      mujoco.mj_step(self.model, self.data)

    roll, pitch, _ = self.get_true_rpy()
    tilt_mag = math.hypot(roll, pitch)
    terminated = bool(tilt_mag > math.radians(35.0))
    truncated = bool(self.step_count >= self.max_steps)
    return self.get_obs(), terminated, truncated


def measure_empirical_rpy_matrix(
    env: StandaloneBallbotEnv, test_tau=1.0, duration_s=0.20, tilt_deg=1.0
) -> np.ndarray:
  G = np.zeros((3, 3), dtype=np.float64)
  for wheel_idx in range(3):
    env.reset(tilt_deg=tilt_deg)
    r0, p0, y0 = env.get_true_rpy()
    while float(env.data.time) < duration_s:
      tau = np.zeros(3, dtype=np.float64)
      tau[wheel_idx] = test_tau
      _, term, trunc = env.step(tau)
      if term or trunc:
        break
    r1, p1, y1 = env.get_true_rpy()
    t_elap = max(float(env.data.time), 1e-6)
    G[:, wheel_idx] = np.array([r1 - r0, p1 - p0, y1 - y0]) / (
        test_tau * t_elap
    )
  return G


def run_for_limit(limit: float):
  env = StandaloneBallbotEnv(torque_limit=limit)
  G_emp = measure_empirical_rpy_matrix(
      env, test_tau=1.0, duration_s=0.20, tilt_deg=INITIAL_TILT_DEG
  )
  G_inv = np.linalg.pinv(G_emp)

  obs = env.reset(tilt_deg=INITIAL_TILT_DEG)
  t_hist, roll_h, pitch_h, yaw_h, tau_h = [], [], [], [], []
  term, trunc = False, False

  for _ in range(env.max_steps):
    roll, pitch, yaw, wx, wy, wz = obs
    yaw_err = math.atan2(math.sin(-yaw), math.cos(-yaw))

    u_rpy = np.array(
        [
            ROLL_CMD_SIGN * (KP_ROLL * roll + KD_ROLL * wx),
            PITCH_CMD_SIGN * (KP_PITCH * pitch + KD_PITCH * wy),
            YAW_CMD_SIGN * (KP_YAW * yaw_err + KD_YAW * wz),
        ],
        dtype=np.float64,
    )
    tau_raw = TORQUE_GAIN * (G_inv @ u_rpy)
    max_abs = float(np.max(np.abs(tau_raw)))
    if max_abs > limit and max_abs > 1e-9:
      tau_cmd = tau_raw * (limit / max_abs)
    else:
      tau_cmd = tau_raw

    obs, term, trunc = env.step(tau_cmd)
    r, p, y = env.get_true_rpy()
    t_hist.append(float(env.data.time))
    roll_h.append(math.degrees(r))
    pitch_h.append(math.degrees(p))
    yaw_h.append(math.degrees(y))
    tau_h.append(env.last_tau.copy())

    if term or trunc:
      break

  tau_arr = np.asarray(tau_h)
  final_t = t_hist[-1] if t_hist else 0.0
  max_tilt = max(
      max((abs(v) for v in roll_h), default=0.0),
      max((abs(v) for v in pitch_h), default=0.0),
  )
  peak_tau = float(np.max(np.abs(tau_arr))) if len(tau_arr) else 0.0
  final_r = roll_h[-1] if roll_h else 0.0
  final_p = pitch_h[-1] if pitch_h else 0.0
  return final_t, max_tilt, peak_tau, final_r, final_p, term, trunc


def main():
  print(
      f"{'Limit (Nm)':>10} | {'final_t':>7} | {'max_tilt':>8} | "
      f"{'peak_tau':>8} | {'final_r/p (deg)':>17} | {'status'}"
  )
  print("-" * 82)
  for lim in TORQUE_LIMITS_TO_TEST:
    final_t, max_tilt, peak_tau, fr, fp, term, trunc = run_for_limit(lim)
    status = "SURVIVED" if trunc and not term else ("FELL" if term else "STOP")
    print(
        f"{lim:10.1f} | {final_t:6.2f}s | {max_tilt:7.2f}° | "
        f"{peak_tau:7.2f} | {fr:+6.1f}/{fp:+6.1f} | {status}"
    )


if __name__ == "__main__":
  main()
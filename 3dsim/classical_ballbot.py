from dataclasses import dataclass
import math
import numpy as np


@dataclass
class CascadedBallbotConfig:
    wheel_radius: float = 0.075
    ball_radius: float = 0.30

    # Physical-ish balance scaling (tune for your 13 kg chassis + ball)
    frame_mass_kg: float = 13.0
    com_height_m: float = 0.45
    gravity: float = 9.81
    balance_sign: float = -1.0         # Flip between -1.0 and +1.0 if frame diverges

    # Inner tilt loop (start PD-only for sign & stability bring-up)
    kp_tilt: float = 260.0
    kd_tilt: float = 42.0
    ki_tilt: float = 0.0
    tilt_integral_limit: float = 0.08

    # Outer drift-bleed loop (keep 0.0 until inner balance holds)
    drift_gain: float = 0.0
    max_drift_lean_rad: float = math.radians(3.5)
    vel_lpf_alpha: float = 0.12

    # Separate yaw loop (keep 0.0 during initial sign isolation)
    kd_yaw: float = 0.0
    kp_yaw_hold: float = 0.0
    yaw_coupling_compensation: float = 0.0

    # Hard controller limits
    max_balance_force_n: float = 85.0
    max_yaw_wrench_nm: float = 0.0
    max_wheel_torque_nm: float = 3.32
    max_tau_slew_nm_per_s: float = 60.0
    wrench_reg: float = 1e-2


class CascadedBallbotController:
    """Wrench-first cascaded controller with yaw-nullspace decoupling and explicit limits."""

    def __init__(self, cfg: CascadedBallbotConfig | None = None):
        self.cfg = cfg or CascadedBallbotConfig()
        self.tilt_integral = np.zeros(2, dtype=np.float64)
        self.vel_est_body = np.zeros(2, dtype=np.float64)
        self.yaw_target: float | None = None
        self.prev_tau = np.zeros(3, dtype=np.float64)
        self.last_tau = np.zeros(3, dtype=np.float64)

    def reset(self, current_yaw: float | None = None):
        self.tilt_integral[:] = 0.0
        self.vel_est_body[:] = 0.0
        self.yaw_target = current_yaw
        self.prev_tau[:] = 0.0
        self.last_tau[:] = 0.0

    def estimate_body_xy_velocity(
        self,
        wheel_omegas: np.ndarray,
        w_body: np.ndarray,
        r_local: np.ndarray,
        d_local: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        v_drive_wheels = np.asarray(wheel_omegas, dtype=np.float64) * self.cfg.wheel_radius
        A = d_local[:, :2]
        v_rel_xy, _, _, _ = np.linalg.lstsq(A, v_drive_wheels, rcond=None)

        r_cross_w_xy = np.column_stack((-r_local[:, 1] * w_body[2], r_local[:, 0] * w_body[2]))
        v_frame_from_wheels_xy, _, _, _ = np.linalg.lstsq(
            A, np.sum(d_local[:, :2] * r_cross_w_xy, axis=1), rcond=None
        )

        raw_vel_xy = v_rel_xy - v_frame_from_wheels_xy
        alpha = float(np.clip(self.cfg.vel_lpf_alpha * (dt / 0.008), 0.0, 1.0))
        self.vel_est_body = (1.0 - alpha) * self.vel_est_body + alpha * raw_vel_xy
        return self.vel_est_body.copy()

    def _apply_slew_and_torque_limits(self, tau_target: np.ndarray, dt: float, cap: float) -> np.ndarray:
        max_step = max(self.cfg.max_tau_slew_nm_per_s * max(dt, 1e-6), 1e-6)
        delta = np.clip(tau_target - self.prev_tau, -max_step, max_step)
        slewed = np.clip(self.prev_tau + delta, -cap, cap)
        self.prev_tau = slewed.copy()
        self.last_tau = slewed.copy()
        return slewed

    def compute_torques(
        self,
        R_frame: np.ndarray,
        w_body: np.ndarray,
        wheel_omegas: np.ndarray,
        r_world: np.ndarray,
        d_world: np.ndarray,
        r_local: np.ndarray,
        d_local: np.ndarray,
        dt: float,
        torque_cap: float | None = None,
        cmd_wz: float = 0.0,
    ) -> np.ndarray:
        cfg = self.cfg
        R = np.asarray(R_frame, dtype=np.float64).reshape(3, 3)
        w = np.asarray(w_body, dtype=np.float64)
        cap = cfg.max_wheel_torque_nm if torque_cap is None else min(cfg.max_wheel_torque_nm, float(torque_cap))

        # 1. Tilt in body frame (upright g_body ≈ [0, 0, -1])
        g_body = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        tilt_x = -float(g_body[0])
        tilt_y = float(g_body[1])

        tilt_bias = np.zeros(2, dtype=np.float64)
        if cfg.drift_gain > 0.0:
            v_xy = self.estimate_body_xy_velocity(wheel_omegas, w, r_local, d_local, dt)
            raw_bias = -cfg.drift_gain * v_xy
            norm = float(np.linalg.norm(raw_bias))
            if norm > cfg.max_drift_lean_rad:
                raw_bias *= cfg.max_drift_lean_rad / norm
            tilt_bias = raw_bias

        err_x = tilt_x - tilt_bias[0]
        err_y = tilt_y - tilt_bias[1]

        if cfg.ki_tilt > 0.0 and abs(tilt_x) < 0.25 and abs(tilt_y) < 0.25:
            self.tilt_integral[0] = float(
                np.clip(self.tilt_integral[0] + err_x * dt, -cfg.tilt_integral_limit, cfg.tilt_integral_limit)
            )
            self.tilt_integral[1] = float(
                np.clip(self.tilt_integral[1] + err_y * dt, -cfg.tilt_integral_limit, cfg.tilt_integral_limit)
            )

        # Matching sign structure across X and Y during bring-up
        fx_body = cfg.balance_sign * (
            cfg.kp_tilt * err_x + cfg.kd_tilt * float(w[1]) + cfg.ki_tilt * self.tilt_integral[0]
        )
        fy_body = cfg.balance_sign * (
            cfg.kp_tilt * err_y + cfg.kd_tilt * float(w[0]) + cfg.ki_tilt * self.tilt_integral[1]
        )

        f_xy_body = np.array([fx_body, fy_body], dtype=np.float64)
        f_norm = float(np.linalg.norm(f_xy_body))
        if f_norm > cfg.max_balance_force_n:
            f_xy_body *= cfg.max_balance_force_n / f_norm

        # 2. Rotate XY balance force to world frame
        yaw = math.atan2(R[1, 0], R[0, 0])
        c, s = math.cos(yaw), math.sin(yaw)
        f_xy_world = np.array(
            [c * f_xy_body[0] - s * f_xy_body[1], s * f_xy_body[0] + c * f_xy_body[1]],
            dtype=np.float64,
        )

        # 3. Allocate XY balance force to wheels first (2x3 damped pseudoinverse)
        D_xy = d_world[:, :2].T
        reg_xy = (cfg.wrench_reg ** 2) * np.eye(2, dtype=np.float64)
        f_wheels_bal = (D_xy.T @ np.linalg.inv(D_xy @ D_xy.T + reg_xy)) @ f_xy_world

        # 4. Optional yaw damping & coupling compensation
        if abs(cmd_wz) > 1e-4:
            self.yaw_target = yaw
        tz_cmd = -cfg.kd_yaw * (float(w[2]) - cmd_wz)
        if cfg.kp_yaw_hold > 0.0 and self.yaw_target is not None and abs(cmd_wz) <= 1e-4:
            yaw_err = (yaw - self.yaw_target + math.pi) % (2.0 * math.pi) - math.pi
            tz_cmd -= cfg.kp_yaw_hold * yaw_err
        tz_cmd = float(np.clip(tz_cmd, -cfg.max_yaw_wrench_nm, cfg.max_yaw_wrench_nm))

        yaw_lever = np.array([np.cross(r_world[i], d_world[i])[2] for i in range(3)], dtype=np.float64)
        parasitic_yaw = float(np.dot(yaw_lever, f_wheels_bal))
        tz_net = tz_cmd - cfg.yaw_coupling_compensation * parasitic_yaw

        denom_yaw = float(np.dot(yaw_lever, yaw_lever)) + (cfg.wrench_reg ** 2)
        f_wheels_yaw = (tz_net / denom_yaw) * yaw_lever if cfg.max_yaw_wrench_nm > 0.0 else np.zeros(3)

        # 5. Convert wheel forces -> torques and apply explicit limits
        tau_target = (f_wheels_bal + f_wheels_yaw) * cfg.wheel_radius
        return self._apply_slew_and_torque_limits(tau_target, dt, cap)
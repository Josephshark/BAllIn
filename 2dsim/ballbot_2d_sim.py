import numpy as np
from scipy.linalg import solve_continuous_are
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.widgets import Slider, Button

# --- 1. Fixed Ball & Microcontroller Constants ---
g = 9.81
r_b = 0.30                  # 60 cm diameter sphere (m)
m_b = 4.0                   # Ball mass (kg)
I_b = (2/3) * m_b * r_b**2  # Hollow sphere inertia (kg*m^2)
l = 0.55                    # CoM height above ball center (m)
MAX_TORQUE = 80.0           # Motor torque saturation (N*m)

DT_ARDUINO = 0.005          # 200 Hz Arduino control loop (5 ms)
SIM_DURATION = 5.0          # Total simulation time (s)
ANIM_STRIDE = 4             # Render every 4th 5ms step -> 50 FPS smooth playback

# --- 2. Discrete-Time Nonlinear Solver ---
def run_simulation(m_c, theta_0_deg, q_x, q_theta, r_val, controller_on=True, imu_noise_deg=0.15):
    I_c = m_c * l**2 * 0.4

    # Linearized state-space matrices
    m11 = m_b + m_c + I_b / (r_b**2)
    m12 = m_c * l
    m21 = m_c * l
    m22 = I_c + m_c * l**2
    M_inv = np.linalg.inv(np.array([[m11, m12], [m21, m22]]))

    G_mat = np.array([[0.0, 0.0], [0.0, m_c * g * l]])
    F_vec = np.array([[1.0 / r_b], [-1.0]])

    A_lower = M_inv @ G_mat
    B_lower = M_inv @ F_vec

    A = np.zeros((4, 4))
    A[0, 1] = 1.0
    A[2, 3] = 1.0
    A[1, [0, 2]] = A_lower[0]
    A[3, [0, 2]] = A_lower[1]

    B = np.zeros((4, 1))
    B[1, 0] = B_lower[0, 0]
    B[3, 0] = B_lower[1, 0]

    # Compute LQR Gain Matrix K
    Q = np.diag([q_x, 5.0, q_theta, 40.0])
    R = np.array([[r_val]])
    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ B.T @ P

    # Step through fixed 5 ms (200 Hz) Arduino control intervals
    rng = np.random.default_rng(42)  # Deterministic noise seed for clean comparison
    n_steps = int(SIM_DURATION / DT_ARDUINO)
    t_hist = np.zeros(n_steps + 1)
    y_hist = np.zeros((4, n_steps + 1))

    state = np.array([0.0, 0.0, np.deg2rad(theta_0_deg), 0.0])
    y_hist[:, 0] = state

    end_idx = n_steps
    for step in range(n_steps):
        if controller_on:
            # Simulate noisy IMU + wheel encoder readings
            measured_state = state + np.array([
                rng.normal(0.0, 0.002),                      # Encoder position noise (2 mm)
                rng.normal(0.0, 0.01),                       # Encoder velocity noise
                rng.normal(0.0, np.deg2rad(imu_noise_deg)),  # IMU tilt noise (deg)
                rng.normal(0.0, np.deg2rad(imu_noise_deg * 3.0))  # Gyro rate noise
            ])
            u = (-K @ measured_state).item()
            u = np.clip(u, -MAX_TORQUE, MAX_TORQUE)
        else:
            u = 0.0  # Open-loop free fall

        # Integrate continuous physics over one 5 ms zero-order-hold window
        def step_dynamics(t, s):
            x, x_dot, theta, theta_dot = s
            sin_t, cos_t = np.sin(theta), np.cos(theta)
            M_nl = np.array([
                [m_b + m_c + I_b / (r_b**2), m_c * l * cos_t],
                [m_c * l * cos_t,            I_c + m_c * l**2]
            ])
            rhs = np.array([
                m_c * l * (theta_dot**2) * sin_t + u / r_b,
                m_c * g * l * sin_t - u
            ])
            accels = np.linalg.solve(M_nl, rhs)
            return [x_dot, accels[0], theta_dot, accels[1]]

        sol_step = solve_ivp(step_dynamics, (0.0, DT_ARDUINO), state, method='RK45')
        state = sol_step.y[:, -1]
        t_hist[step + 1] = (step + 1) * DT_ARDUINO
        y_hist[:, step + 1] = state

        # Stop if chair hits floor (> 65 deg)
        if abs(state[2]) > np.deg2rad(65.0):
            end_idx = step + 1
            break

    return t_hist[:end_idx + 1], y_hist[:, :end_idx + 1], K

# Initial simulation run
init_mc, init_theta0, init_qx, init_qtheta, init_r = 85.0, 10.0, 15.0, 400.0, 0.05
controller_enabled = [True]
t_sim, y_sim, K = run_simulation(init_mc, init_theta0, init_qx, init_qtheta, init_r, controller_enabled[0])

# --- 3. Setup Figure & Interactive Controls ---
fig, (ax_sim, ax_plot) = plt.subplots(1, 2, figsize=(12, 6.8))
plt.subplots_adjust(bottom=0.33, top=0.90)
fig.suptitle("2D Ball-Balancing Wheelchair: 200 Hz Discrete Arduino + IMU Noise Sim", fontsize=13, fontweight="bold")

# Left Subplot: Physical Animation
ax_sim.set_xlim(-1.2, 1.2)
ax_sim.set_ylim(-0.1, 1.5)
ax_sim.set_aspect('equal')
ax_sim.grid(True, linestyle='--', alpha=0.5)
ax_sim.axhline(0, color='black', linewidth=2)
ax_sim.set_xlabel("Floor Position x (m)")
ax_sim.set_ylabel("Height (m)")

ball_circle = plt.Circle((0, r_b), r_b, color='#2b5c8f', fill=True, alpha=0.85)
ax_sim.add_patch(ball_circle)
ball_spoke, = ax_sim.plot([], [], color='white', linewidth=2)
chassis_line, = ax_sim.plot([], [], color='#e63946', linewidth=5)
com_dot, = ax_sim.plot([], [], 'ko', markersize=8)
safety_left, = ax_sim.plot([], [], 'r--', alpha=0.4)
safety_right, = ax_sim.plot([], [], 'r--', alpha=0.4)
time_text = ax_sim.text(0.04, 0.92, '', transform=ax_sim.transAxes, fontsize=9)
gain_text = ax_sim.text(0.04, 0.85, f"K = {np.round(K[0], 1)}", transform=ax_sim.transAxes, fontsize=8.5, color='#1d3557')

# Right Subplot: Response Curves
line_theta, = ax_plot.plot(t_sim, np.rad2deg(y_sim[2]), label="Tilt Angle θ (deg)", color='#e63946', linewidth=2)
line_x, = ax_plot.plot(t_sim, y_sim[0], label="Ball Position x (m)", color='#2b5c8f', linewidth=2)
ax_plot.axhline(15, color='gray', linestyle=':', label="15° Safety Ring")
ax_plot.axhline(-15, color='gray', linestyle=':')
ax_plot.axhline(0, color='black', linewidth=0.8)
ax_plot.set_xlim(0, SIM_DURATION)
ax_plot.set_ylim(-25, 25)
ax_plot.set_xlabel("Time (s)")
ax_plot.set_ylabel("Value")
ax_plot.legend(loc="upper right")
ax_plot.grid(True, linestyle='--', alpha=0.5)
cursor_line = ax_plot.axvline(0, color='green', linestyle='--')

# Sliders & Buttons
ax_mc     = plt.axes([0.18, 0.22, 0.62, 0.025])
ax_theta0 = plt.axes([0.18, 0.18, 0.62, 0.025])
ax_qtheta = plt.axes([0.18, 0.14, 0.62, 0.025])
ax_qx     = plt.axes([0.18, 0.10, 0.62, 0.025])
ax_r      = plt.axes([0.18, 0.06, 0.62, 0.025])
ax_toggle = plt.axes([0.83, 0.14, 0.13, 0.06])
ax_reset  = plt.axes([0.83, 0.06, 0.13, 0.05])

s_mc     = Slider(ax_mc,     'Rider+Frame Mass (kg)', 15.0, 120.0,  valinit=init_mc, valstep=1.0)
s_theta0 = Slider(ax_theta0, 'Initial Tilt θ₀ (deg)',  1.0,  22.0,   valinit=init_theta0, valstep=0.5)
s_qtheta = Slider(ax_qtheta, 'Tilt Weight Q_θ',        50.0, 1500.0, valinit=init_qtheta, valstep=25.0)
s_qx     = Slider(ax_qx,     'Pos Weight Q_x',         1.0,  100.0,  valinit=init_qx, valstep=1.0)
s_r      = Slider(ax_r,      'Control Cost R',         0.01, 1.0,    valinit=init_r, valstep=0.01)

btn_toggle = Button(ax_toggle, 'Ctrl: ON', color='#a8dadc', hovercolor='#8ecae6')
btn_reset  = Button(ax_reset,  'Reset', hovercolor='0.85')

current_step = [0]

def refresh_sim():
    global t_sim, y_sim, K
    t_sim, y_sim, K = run_simulation(
        s_mc.val, s_theta0.val, s_qx.val, s_qtheta.val, s_r.val, controller_enabled[0]
    )
    line_theta.set_data(t_sim, np.rad2deg(y_sim[2]))
    line_x.set_data(t_sim, y_sim[0])
    if controller_enabled[0]:
        gain_text.set_text(f"K = {np.round(K[0], 1)}")
    else:
        gain_text.set_text("K = [0, 0, 0, 0] (OPEN-LOOP FREE FALL)")
    current_step[0] = 0
    fig.canvas.draw_idle()

def on_slider_change(val):
    refresh_sim()

for slider in (s_mc, s_theta0, s_qtheta, s_qx, s_r):
    slider.on_changed(on_slider_change)

def toggle_controller(event):
    controller_enabled[0] = not controller_enabled[0]
    if controller_enabled[0]:
        btn_toggle.label.set_text('Ctrl: ON')
        btn_toggle.color = '#a8dadc'
    else:
        btn_toggle.label.set_text('Ctrl: OFF (Fall)')
        btn_toggle.color = '#f4a261'
    refresh_sim()

def reset(event):
    controller_enabled[0] = True
    btn_toggle.label.set_text('Ctrl: ON')
    btn_toggle.color = '#a8dadc'
    for slider in (s_mc, s_theta0, s_qtheta, s_qx, s_r):
        slider.reset()

btn_toggle.on_clicked(toggle_controller)
btn_reset.on_clicked(reset)

# --- 4. Animation Loop ---
def update(frame):
    idx = current_step[0]
    if idx >= len(t_sim):
        idx = 0
        current_step[0] = 0
    current_step[0] += ANIM_STRIDE

    x = y_sim[0, idx]
    theta = y_sim[2, idx]
    t = t_sim[idx]

    bx, by = x, r_b
    ball_circle.center = (bx, by)
    phi = x / r_b  # True no-slip clockwise roll for +x
    ball_spoke.set_data([bx, bx + r_b * np.sin(phi)], [by, by + r_b * np.cos(phi)])

    cx = bx + (l + 0.25) * np.sin(theta)
    cy = by + (l + 0.25) * np.cos(theta)
    com_x = bx + l * np.sin(theta)
    com_y = by + l * np.cos(theta)

    chassis_line.set_data([bx, cx], [by, cy])
    com_dot.set_data([com_x], [com_y])

    lim = np.deg2rad(15.0)
    safety_left.set_data([bx, bx + 0.7 * np.sin(lim)], [by, by + 0.7 * np.cos(lim)])
    safety_right.set_data([bx, bx - 0.7 * np.sin(lim)], [by, by + 0.7 * np.cos(lim)])

    time_text.set_text(f"t = {t:.2f} s | θ = {np.rad2deg(theta):.1f}°")
    cursor_line.set_xdata([t, t])
    return ball_circle, ball_spoke, chassis_line, com_dot, safety_left, safety_right, time_text, cursor_line

ani = animation.FuncAnimation(fig, update, interval=20, blit=False, cache_frame_data=False)
plt.show()
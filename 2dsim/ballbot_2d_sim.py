import numpy as np
from scipy.linalg import solve_continuous_are
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# --- 1. Physical Parameters (Adjust to match your build) ---
g = 9.81          # Gravity (m/s^2)
r_b = 0.30        # Ball radius: 60 cm diameter sphere (m)
m_b = 4.0         # Ball mass (kg)
I_b = (2/3) * m_b * r_b**2  # Hollow sphere moment of inertia (kg*m^2)

m_c = 85.0        # Chassis + rider mass (kg) - change to ~15.0 for empty frame testing
l = 0.55          # CoM height above ball center (m)
I_c = m_c * l**2 * 0.4      # Chassis moment of inertia about CoM (kg*m^2)

# --- 2. Linearized State-Space Matrices (x = [x, x_dot, theta, theta_dot]) ---
# Mass matrix M * [x_ddot, theta_ddot]^T = G * [x, theta]^T + F * tau
m11 = m_b + m_c + I_b / (r_b**2)
m12 = m_c * l
m21 = m_c * l
m22 = I_c + m_c * l**2
M = np.array([[m11, m12],
              [m21, m22]])
M_inv = np.linalg.inv(M)

# Gravity stiffness and input mapping
G_mat = np.array([[0.0, 0.0],
                  [0.0, m_c * g * l]])
F_vec = np.array([[1.0 / r_b],
                  [-1.0]])  # Reaction torque pushes chassis opposite to ball torque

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

# --- 3. LQR Controller Design ---
# Penalize: [position x, velocity x_dot, tilt theta, angular vel theta_dot]
Q = np.diag([15.0, 5.0, 400.0, 40.0])  # High weight on theta keeps it upright
R = np.array([[0.05]])                  # Control effort penalty

P = solve_continuous_are(A, B, Q, R)
K = np.linalg.inv(R) @ B.T @ P
print("Computed LQR Gain Matrix K:", np.round(K, 3))

# --- 4. Nonlinear Dynamics Simulation ---
MAX_TORQUE = 80.0  # Motor torque saturation limit (N*m)

def nonlinear_dynamics(t, state):
    x, x_dot, theta, theta_dot = state
    
    # LQR state feedback: u = -K * x
    u = (-K @ state).item()
    u = np.clip(u, -MAX_TORQUE, MAX_TORQUE)
    
    # Full nonlinear equations of motion
    sin_t = np.sin(theta)
    cos_t = np.cos(theta)
    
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

# Initial condition: 10-degree forward lean (within your 15-deg safety ring)
theta_0 = np.deg2rad(10.0)
x0 = [0.0, 0.0, theta_0, 0.0]

t_span = (0, 5.0)
t_eval = np.linspace(0, 5.0, 250)  # 50 FPS playback
sol = solve_ivp(nonlinear_dynamics, t_span, x0, t_eval=t_eval, method='RK45')

# --- 5. Real-Time Matplotlib Visualization ---
fig, (ax_sim, ax_plot) = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("2D Ball-Balancing Wheelchair LQR Simulation (60 cm Sphere)", fontsize=13, fontweight="bold")

# Left Subplot: Physical Animation
ax_sim.set_xlim(-1.2, 1.2)
ax_sim.set_ylim(-0.1, 1.5)
ax_sim.set_aspect('equal')
ax_sim.grid(True, linestyle='--', alpha=0.5)
ax_sim.axhline(0, color='black', linewidth=2)  # Floor
ax_sim.set_xlabel("Floor Position x (m)")
ax_sim.set_ylabel("Height (m)")

ball_circle = plt.Circle((0, r_b), r_b, color='#2b5c8f', fill=True, alpha=0.85)
ax_sim.add_patch(ball_circle)
ball_spoke, = ax_sim.plot([], [], color='white', linewidth=2)      # Shows ball rotation
chassis_line, = ax_sim.plot([], [], color='#e63946', linewidth=5)  # Chair frame
com_dot, = ax_sim.plot([], [], 'ko', markersize=8)                 # Center of mass
safety_left, = ax_sim.plot([], [], 'r--', alpha=0.4)               # +15 deg safety bound
safety_right, = ax_sim.plot([], [], 'r--', alpha=0.4)              # -15 deg safety bound
time_text = ax_sim.text(0.05, 0.92, '', transform=ax_sim.transAxes)

# Right Subplot: Angle & Position Response
ax_plot.plot(sol.t, np.rad2deg(sol.y[2]), label="Tilt Angle θ (deg)", color='#e63946', linewidth=2)
ax_plot.plot(sol.t, sol.y[0], label="Ball Position x (m)", color='#2b5c8f', linewidth=2)
ax_plot.axhline(15, color='gray', linestyle=':', label="15° Safety Ring Limit")
ax_plot.axhline(0, color='black', linewidth=0.8)
ax_plot.set_xlim(0, 5.0)
ax_plot.set_ylim(-12, 18)
ax_plot.set_xlabel("Time (s)")
ax_plot.set_ylabel("Value")
ax_plot.legend(loc="upper right")
ax_plot.grid(True, linestyle='--', alpha=0.5)
cursor_line = ax_plot.axvline(0, color='green', linestyle='--')

def update(frame):
    x = sol.y[0, frame]
    theta = sol.y[2, frame]
    t = sol.t[frame]
    
    # Ball center & rotation spoke
    bx, by = x, r_b
    ball_circle.center = (bx, by)
    phi = -x / r_b  # Ball roll angle
    ball_spoke.set_data([bx, bx + r_b * np.sin(phi)], [by, by + r_b * np.cos(phi)])
    
    # Chassis rod from ball center to CoM
    cx = bx + (l + 0.25) * np.sin(theta)
    cy = by + (l + 0.25) * np.cos(theta)
    com_x = bx + l * np.sin(theta)
    com_y = by + l * np.cos(theta)
    
    chassis_line.set_data([bx, cx], [by, cy])
    com_dot.set_data([com_x], [com_y])
    
    # 15-degree safety ring reference lines
    lim = np.deg2rad(15.0)
    safety_left.set_data([bx, bx + 0.7 * np.sin(lim)], [by, by + 0.7 * np.cos(lim)])
    safety_right.set_data([bx, bx - 0.7 * np.sin(lim)], [by, by + 0.7 * np.cos(lim)])
    
    time_text.set_text(f"t = {t:.2f} s | θ = {np.rad2deg(theta):.1f}°")
    cursor_line.set_xdata([t, t])
    return ball_circle, ball_spoke, chassis_line, com_dot, safety_left, safety_right, time_text, cursor_line

ani = animation.FuncAnimation(fig, update, frames=len(t_eval), interval=20, blit=True)
plt.tight_layout()
plt.show()
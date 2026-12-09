import re
import numpy as np
import matplotlib.pyplot as plt

LOG_FILE = r"Diagnostics\serial_log.txt"

row_re = re.compile(
    r"^\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\|\s*"
    r"([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\|\s*"
    r"([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\|\s*"
    r"([01])\s+([01])\s+([01])\s*\|\s*"
    r"([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\|\s*"
    r"([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\|\s*"
    r"([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\|\s*"
    r"([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*$"
)

rows = []
with open(LOG_FILE, "r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        m = row_re.match(line.strip())
        if m:
            rows.append([float(x) for x in m.groups()])

if not rows:
    raise RuntimeError(f"No data rows parsed from {LOG_FILE}. Check log formatting.")

data = np.array(rows)
t = np.arange(len(data)) * 0.05  # ~50 ms print interval; adjust if needed

# Column slices
roll, pitch, yaw = data[:, 0], data[:, 1], data[:, 2]
wr, wp, wy = data[:, 3], data[:, 4], data[:, 5]
tr, tp, ty = data[:, 6], data[:, 7], data[:, 8]
n0, n1, n2 = data[:, 9], data[:, 10], data[:, 11]
v1, v2, v3 = data[:, 12], data[:, 13], data[:, 14]
v1_des, v2_des, v3_des = data[:, 15], data[:, 16], data[:, 17]
e1, e2, e3 = data[:, 18], data[:, 19], data[:, 20]
p1, p2, p3 = data[:, 21], data[:, 22], data[:, 23]

fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
fig.suptitle("IMU, Outer Torque, and Wheel Velocity Log")

# 1. Angles
axes[0].plot(t, roll, label="Roll (deg)")
axes[0].plot(t, pitch, label="Pitch (deg)")
axes[0].plot(t, yaw, label="Yaw (deg)")
axes[0].set_ylabel("Angle (deg)")
axes[0].legend(loc="upper right")
axes[0].grid(True, alpha=0.3)

# 2. Angular rates
axes[1].plot(t, wr, label="omega_R (rad/s)")
axes[1].plot(t, wp, label="omega_P (rad/s)")
axes[1].plot(t, wy, label="omega_Y (rad/s)")
axes[1].set_ylabel("Rate (rad/s)")
axes[1].legend(loc="upper right")
axes[1].grid(True, alpha=0.3)

# 3. Outer body torques
axes[2].plot(t, tr, label="tau_R")
axes[2].plot(t, tp, label="tau_P")
axes[2].plot(t, ty, label="tau_Y")
axes[2].set_ylabel("Torque")
axes[2].legend(loc="upper right")
axes[2].grid(True, alpha=0.3)

# 4. Desired vs sent wheel velocities (motor 1 & 2 shown; add motor 3 if desired)
axes[3].plot(t, v1_des, "--", label="v1_des")
axes[3].plot(t, v1, label="v1 (cmd)")
axes[3].plot(t, v2_des, "--", label="v2_des")
axes[3].plot(t, v2, label="v2 (cmd)")
axes[3].set_ylabel("Vel (rev/s)")
axes[3].set_xlabel("Approx. Time (s)")
axes[3].legend(loc="upper right")
axes[3].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
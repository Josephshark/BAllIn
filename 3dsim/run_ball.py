from pathlib import Path
import time
import mujoco
import mujoco.viewer

MODEL_PATH = Path(__file__).resolve().parent / "models" / "ball_only.xml"

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)

ball_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")

# Give a short initial horizontal push (force in N) during the first 0.2s
push_force = [8.0, 3.0, 0.0]

with mujoco.viewer.launch_passive(model, data) as viewer:
    last_print = 0.0

    while viewer.is_running():
        step_start = time.time()

        # Reset external forces each step before applying test push
        data.xfrc_applied[ball_body_id] = 0.0
        if data.time < 0.2:
            data.xfrc_applied[ball_body_id, :3] = push_force

        mujoco.mj_step(model, data)
        viewer.sync()

        if data.time - last_print >= 0.5:
            pos = data.qpos[:3]
            print(f"t={data.time:5.2f}s | pos=({pos[0]:6.3f}, {pos[1]:6.3f}, {pos[2]:6.3f})")
            last_print = data.time

        # Pace close to real-time
        dt = model.opt.timestep - (time.time() - step_start)
        if dt > 0:
            time.sleep(dt)
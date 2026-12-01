"""Replay dataset demonstrations in the simulator and save 480px agent-view frames as mp4."""
import os, sys, h5py, numpy as np, cv2
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
out = sys.argv[1]; ids = [int(x) for x in sys.argv[2].split(",")]
bm = benchmark.get_benchmark_dict()["libero_90"]()
root = "/lambda/nfs/Libero2/main/data/libero_data/libero_90"
os.makedirs(out, exist_ok=True)
for i in ids:
    t = bm.get_task(i)
    env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file), camera_heights=128, camera_widths=128)
    env.reset()
    with h5py.File(os.path.join(root, f"{t.name}_demo.hdf5")) as h:
        d = h["data"]; keys = sorted(d.keys(), key=lambda k: int(k.split("_")[1]))
        k = min(keys[:5], key=lambda k: d[k]["states"].shape[0]); states = d[k]["states"][:]
    w = cv2.VideoWriter(os.path.join(out, f"demo_{i:03d}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (480, 480))
    for s in states:
        env.sim.set_state_from_flattened(s); env.sim.forward()
        f = np.flipud(env.sim.render(camera_name="agentview", height=480, width=480))
        w.write(cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2BGR))
    w.release(); env.close(); print("demo", i, t.language, len(states))

import hashlib, json, mujoco
from pathlib import Path

root = Path.cwd()
xml_path = root / "mjcf/curiosity.xml"
hfield_path = root / "mjcf/meshes/visual/mars_terrain.png"

m = mujoco.MjModel.from_xml_path(str(xml_path))
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)

ground_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")
manifest = {
    "xml_path": str(xml_path),
    "xml_sha256": hashlib.sha256(xml_path.read_bytes()).hexdigest(),
    "hfield_path": str(hfield_path),
    "hfield_sha256": hashlib.sha256(hfield_path.read_bytes()).hexdigest(),
    "timestep": float(m.opt.timestep),
    "gravity": m.opt.gravity.tolist(),
    "integrator": int(m.opt.integrator),
    "solver": int(m.opt.solver),
    "spawn_chassis_qpos_xyz": d.qpos[:3].tolist(),
    "hfield_size": m.hfield_size.tolist(),
    "ground_friction": m.geom_friction[ground_id].tolist(),
    "ground_solref": m.geom_solref[ground_id].tolist(),
    "actuator_names": [
        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        for i in range(m.nu)
    ],
}
out = root / "benchmarks/baseline_manifest.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(manifest, indent=2))
print(f"Wrote {out}")
print(json.dumps(manifest, indent=2))

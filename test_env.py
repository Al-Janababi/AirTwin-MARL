import numpy as np, data, twin, env
D = data.load("/tmp/synth_csv", cache="/tmp/synth_cache.npz"); G = data.graph(3); T = twin.BoxTwin(G, D)
(tr, va, te) = env.split_bounds(len(D["C"])); T.set_reference(D["C"][tr[0]:tr[1]]); S = T.infer_source(D["C"].astype(float), D["u"].astype(float), D["v"].astype(float))
e = env.UrbanEnv(T, D, S, G, *tr, H=48); rng = np.random.default_rng(0); st = e.sample_starts(rng, 3)
o = e.reset(st); assert o.shape == (3, 12, env.OBS), o.shape
for _ in range(48): o, r, done = e.step(np.zeros((3, 12, 3)))
m = e.metrics(); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if not k.startswith("zone")})
assert abs(m["pm25_red"]) < 1e-3 and m["tmi_defined"] is False, "no-control must give 0% reduction and undefined TMI"
o = e.reset(st)
for _ in range(48): o, r, done = e.step(np.random.rand(3, 12, 3))
m2 = e.metrics(); print("random policy:", {k: round(v, 3) for k, v in m2.items() if k in ("pm25_red", "no2_red", "pre", "tmi")}); assert 0 <= m2["tmi"] <= 1
print("env tests passed")

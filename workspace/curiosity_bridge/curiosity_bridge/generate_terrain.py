#!/usr/bin/env python3
import os
import numpy as np
from PIL import Image

OUT_PATH = os.path.expanduser(
    "~/Desktop/Projects/New_Projects/curiosity_rover_MPC_RL/mjcf/meshes/visual/mars_terrain.png"
)
RES = 256
HALF_EXTENT = 25.0
SEED = 42

rng = np.random.default_rng(SEED)

x = np.linspace(-HALF_EXTENT,HALF_EXTENT,RES)
y = np.linspace(-HALF_EXTENT,HALF_EXTENT,RES)
X,Y = np.meshgrid(x,y)

h = (
    0.45*np.sin(0.22*X)*np.cos(0.18*Y)
    + 0.25 * np.sin(0.45*X+0.30*Y)
    + 0.12 * np.cos(0.80*X-0.65*Y)
)

for _ in range(35):
    cx,cy = rng.uniform(-18,18),rng.uniform(-18,18)
    r = rng.uniform(0.5,1.8)
    amp = rng.uniform(0.10,0.35)
    h+= amp*np.exp(-((X-cx)**2+(Y-cy)**2)/(2*r**2))
    
    
# Flatten a 3m spawn pad around (0, 0), then shift so pad height == 0.0
dist = np.hypot(X, Y)
blend = np.clip((dist - 2.5) / 2.5, 0.0, 1.0)
h = h * blend
h = np.maximum(h - h[res // 2, res // 2], 0.0)

h_u8 = np.clip((h / max(h.max(), 1e-6)) * 255, 0, 255).astype(np.uint8)
Image.fromarray(h_u8, mode="L").save(out_path)
print("Center pixel:", h_u8[res // 2, res // 2], "Max pixel:", h_u8.max())
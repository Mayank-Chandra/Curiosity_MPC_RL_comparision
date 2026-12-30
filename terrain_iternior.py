import numpy as np
from PIL import Image

png_path = "/home/mayank-linux/Desktop/Projects/New_Projects/curiosity_rover_MPC_RL/mjcf/meshes/visual/mars_terrain.png"
arr = np.array(Image.open(png_path), dtype=np.float32)
if arr.ndim == 3:
    arr = arr[..., 0]

half_x, half_y, z_scale = 25.0, 25.0, 1.2
h, w = arr.shape
z = (arr / max(arr.max(), 1.0)) * z_scale
gy, gx = np.gradient(z, (2 * half_y) / (h - 1), (2 * half_x) / (w - 1))
slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

yy, xx = np.mgrid[0:h, 0:w]
x_w = (xx / (w - 1) - 0.5) * 2 * half_x
y_w = (yy / (h - 1) - 0.5) * 2 * half_y

mask = (np.hypot(x_w, y_w) >= 4.0) & (np.abs(x_w) <= 18.0) & (np.abs(y_w) <= 18.0)
coords = np.argwhere(mask)
vals = slope_deg[mask]
for idx in coords[np.argsort(vals)[-8:][::-1]]:
    r, c = idx
    print(f"x={x_w[r,c]:6.2f}, y={y_w[r,c]:6.2f} -> slope={slope_deg[r,c]:5.1f} deg")
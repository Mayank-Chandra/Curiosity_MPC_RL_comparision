import numpy as np
from PIL import Image

png_path = "/home/mayank-linux/Desktop/Projects/New_Projects/curiosity_rover_MPC_RL/mjcf/meshes/visual/mars_terrain.png"
arr = np.array(Image.open(png_path), dtype=np.float32)
if arr.ndim == 3:
    arr = arr[..., 0]

# Match these to your <hfield size="x y z_top z_base"> in curiosity.xml
half_x, half_y, z_scale = 25.0, 25.0, 1.2
h, w = arr.shape
z = (arr / max(arr.max(), 1.0)) * z_scale

dx = (2 * half_x) / max(w - 1, 1)
dy = (2 * half_y) / max(h - 1, 1)
gy, gx = np.gradient(z, dy, dx)
slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

# Mask out the flat spawn pad around the center
yy, xx = np.mgrid[0:h, 0:w]
x_world = (xx / (w - 1) - 0.5) * 2 * half_x
y_world = (yy / (h - 1) - 0.5) * 2 * half_y
mask = np.hypot(x_world, y_world) >= 4.0

slope_masked = np.where(mask, slope_deg, -1.0)
idx = np.unravel_index(np.argmax(slope_masked), slope_masked.shape)
print(f"Steepest point: x={x_world[idx]:.2f} m, y={y_world[idx]:.2f} m, slope={slope_deg[idx]:.1f} deg")
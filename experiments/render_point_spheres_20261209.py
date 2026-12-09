"""원본 점 하나당 구 하나를 z-buffer와 고정 조명으로 렌더링한다."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from PIL import Image


def basis(direction):
    view = np.asarray(direction, dtype=np.float64)
    view /= np.linalg.norm(view)
    right = np.cross([0., 1., 0.], view)
    right /= np.linalg.norm(right)
    up = np.cross(view, right)
    return view, right, up


@njit(cache=True)
def sphere_maps(screen, depths, radius, width, height):
    owner = np.full((height, width), -1, np.int32)
    zbuffer = np.full((height, width), -np.inf, np.float32)
    shading = np.zeros((height, width), np.float32)
    specular = np.zeros((height, width), np.float32)
    light = np.array([-.42, .62, .662])
    light /= np.sqrt((light * light).sum())
    half = light + np.array([0., 0., 1.])
    half /= np.sqrt((half * half).sum())
    for i in range(len(screen)):
        cx, cy = screen[i]
        x0 = max(0, int(np.floor(cx - radius)))
        x1 = min(width - 1, int(np.ceil(cx + radius)))
        y0 = max(0, int(np.floor(cy - radius)))
        y1 = min(height - 1, int(np.ceil(cy + radius)))
        for y in range(y0, y1 + 1):
            ny = -(y + .5 - cy) / radius
            for x in range(x0, x1 + 1):
                nx = (x + .5 - cx) / radius
                q = nx * nx + ny * ny
                if q > 1:
                    continue
                nz = np.sqrt(1 - q)
                depth = depths[i] + radius * nz
                if depth <= zbuffer[y, x]:
                    continue
                zbuffer[y, x] = depth
                owner[y, x] = i
                lambert = max(0., nx * light[0] + ny * light[1] + nz * light[2])
                highlight = max(0., nx * half[0] + ny * half[1] + nz * half[2]) ** 28
                shading[y, x] = .42 + .53 * lambert
                specular[y, x] = .22 * highlight
    return owner, shading, specular


def prepare(xyz, direction=(.28, .35, .89), labels=None, canvas=(1800, 1080), bounds=None):
    """기하만 미리 계산한다. bounds는 투영 좌표의 ((xmin,xmax),(ymin,ymax))."""
    xyz = np.asarray(xyz, dtype=np.float64)
    width, height = canvas
    view, right, up = basis(direction)
    plane = np.stack([right, up], axis=1)
    xy = xyz @ plane
    distances = cKDTree(xyz).query(xyz, k=2)[0][:, 1]
    positive = distances[distances > 1e-10]
    radius = .62 * float(np.median(positive))
    if bounds is None:
        lo, hi = xy.min(0), xy.max(0)
        span = np.maximum(hi - lo, .2)
        lo -= span * [.065, .15]
        hi += span * [.065, .065]
    else:
        lo = np.asarray([bounds[0][0], bounds[1][0]], dtype=float)
        hi = np.asarray([bounds[0][1], bounds[1][1]], dtype=float)
    center = (lo + hi) / 2
    scale = min(width / (hi[0] - lo[0]), height / (hi[1] - lo[1]))
    screen = (xy - center) * scale
    screen[:, 0] += width / 2
    screen[:, 1] = height / 2 - screen[:, 1]
    owner, shading, specular = sphere_maps(screen, xyz @ view * scale, radius * scale, width, height)
    # 같은 원본 점을 평면에 투영한 부드러운 그림자. 모델 입력이나 점수는 변경하지 않는다.
    ground = xyz.copy()
    ground[:, 1] = xyz[:, 1].min() - radius
    ground[:, 0] += .10 * (xyz[:, 1] - ground[:, 1])
    ground[:, 2] -= .10 * (xyz[:, 1] - ground[:, 1])
    g = (ground @ plane - center) * scale
    gx = ((g[:, 0] + width / 2) / 4).astype(int)
    gy = ((height / 2 - g[:, 1]) / 4).astype(int)
    sh = np.zeros((height // 4 + 1, width // 4 + 1), np.float32)
    valid = (gx >= 0) & (gx < sh.shape[1]) & (gy >= 0) & (gy < sh.shape[0])
    np.add.at(sh, (gy[valid], gx[valid]), 1.)
    sh = gaussian_filter(sh, sigma=max(3., radius * scale * .65))
    if sh.max() > 0:
        sh = .20 * np.clip(sh / sh.max(), 0, 1)
    shadow = np.asarray(Image.fromarray((sh * 255).astype(np.uint8)).resize((width, height), Image.Resampling.BICUBIC))
    return {"owner": owner, "shade": shading, "specular": specular, "shadow": shadow,
            "radius_world": radius, "radius_pixels": radius * scale,
            "canvas": canvas, "direction": list(direction), "point_count": len(xyz)}


def render(prepared, base_colors, path, white=False):
    """색은 원본 GT/예측에서 정한 Nx3 RGB다. 조명은 모든 조건에서 동일하다."""
    base_colors = np.asarray(base_colors, dtype=np.float32)
    owner = prepared["owner"]
    h, w = owner.shape
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[:, :, 3] = prepared["shadow"]
    mask = owner >= 0
    colors = base_colors[owner[mask]] * prepared["shade"][mask, None] + prepared["specular"][mask, None]
    rgba[mask, :3] = (np.clip(colors, 0, 1) * 255).astype(np.uint8)
    rgba[mask, 3] = 255
    image = Image.fromarray(rgba, "RGBA")
    if white:
        background = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(background, image).convert("RGB")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    image.save(path, optimize=False)
    return str(path)

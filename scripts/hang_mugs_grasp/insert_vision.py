"""Image-space helpers for the vision-only insertion stage (no object ground truth)."""
import numpy as np


def mask_centroid(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError("Empty mask")
    return np.array([xs.mean(), ys.mean()])


def mask_bbox(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError("Empty mask")
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=float)


def mask_y_range(mask):
    ys, _ = np.nonzero(mask)
    if len(ys) == 0:
        raise ValueError("Empty mask")
    return float(ys.min()), float(ys.max())


def mask_bottom_point(mask):
    """Return the horizontal centre of the bottommost occupied image row."""
    rows, columns = np.nonzero(mask)
    if not rows.size:
        raise ValueError("Empty mask")
    bottom = rows.max()
    return np.array([columns[rows == bottom].mean(), bottom], dtype=float)


def mask_axis(mask):
    """Principal axis (unit vector) and extent of a mask."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 10:
        raise ValueError("Mask too small for an axis")
    points = np.column_stack([xs, ys]).astype(float)
    centred = points - points.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov(centred.T))
    axis = vectors[:, -1]
    projection = centred @ axis
    return axis, float(projection.max() - projection.min())


def tip_towards(mask, target_pixel):
    """Point of the mask closest to ``target_pixel`` (used as 'branch tip')."""
    ys, xs = np.nonzero(mask)
    points = np.column_stack([xs, ys]).astype(float)
    return points[int(np.argmin(np.linalg.norm(points - np.asarray(target_pixel, float), axis=1)))]


def branch_end(mask, target_pixel):
    """Use the near axial endpoint, not a side pixel of the branch."""
    axis, extent = mask_axis(mask)
    rows, cols = np.nonzero(mask)
    points = np.column_stack((cols, rows)).astype(float)
    along = points @ axis
    band = max(1.0, 0.05 * extent)
    ends = np.stack((points[along <= along.min() + band].mean(axis=0),
                     points[along >= along.max() - band].mean(axis=0)))
    return ends[np.argmin(np.linalg.norm(ends - target_pixel, axis=1))]


def backproject(pixel, intrinsics, camera_to_world, z):
    camera = np.asarray(camera_to_world, float)
    ray = np.linalg.solve(np.asarray(intrinsics, float), np.r_[pixel, 1.0])
    ray = camera[:3, :3] @ (ray * np.array([1.0, -1.0, -1.0]))
    if abs(ray[2]) < 1e-9:
        raise ValueError("Ray is parallel to the plane")
    distance = (z - camera[2, 3]) / ray[2]
    if distance <= 0:
        raise ValueError("Plane is behind the camera")
    return camera[:3, 3] + distance * ray


def project(point, intrinsics, camera_to_world):
    camera = np.asarray(camera_to_world, float)
    local = camera[:3, :3].T @ (np.asarray(point, float) - camera[:3, 3])
    if local[2] >= -1e-9:
        return None
    pixel = np.asarray(intrinsics, float) @ np.array([local[0], -local[1], -local[2]])
    return pixel[:2] / pixel[2]


def image_jacobian(tip, camera_to_world, intrinsics, target_pixel, depth_guess, step=0.004):
    """d(pixel)/d(world xy) at the handle depth, for image-space servo steps."""
    camera = np.asarray(camera_to_world, float)
    plane_z = float(tip[2])
    base = project(tip, intrinsics, camera)
    if base is None:
        raise ValueError("Tip is not visible to this camera")
    columns = []
    for axis in ((step, 0.0, 0.0), (0.0, step, 0.0)):
        probe = np.asarray(tip, float) + np.asarray(axis)
        pixel = project(probe, intrinsics, camera)
        if pixel is None:
            raise ValueError("Probe point left the camera")
        columns.append((pixel - base) / step)
    jacobian = np.column_stack(columns)
    if abs(np.linalg.det(jacobian)) < 1e-12:
        raise ValueError("Singular image Jacobian")
    return jacobian, plane_z

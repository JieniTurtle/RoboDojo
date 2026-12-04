"""Track the slot housing in wrist RGB and transport its annotated opening."""
import cv2
import numpy as np

from scripts.insert_key_grasp.insertion import HoleTrack, project, ray_on_z


# A large yaw correction is executed in ~15 degree captures, and SAM2 often
# drops the small opening for several of them while the key sweeps across it.
HOLE_INVISIBLE_BUDGET = 8


def transform_points(points, homography):
    result = cv2.perspectiveTransform(np.asarray(points, np.float32).reshape(-1, 1, 2), homography)
    if not np.isfinite(result).all():
        raise RuntimeError('Invalid base homography')
    return result[:, 0]


def fit_base_transform(reference, current, entry):
    if len(reference) < 8:
        raise RuntimeError('Too few visible base features; insertion stopped')
    homography, selected = cv2.findHomography(reference, current, cv2.RANSAC, 1.5)
    if homography is None or selected is None or not np.isfinite(homography).all():
        raise RuntimeError('Cannot estimate the base perspective transform')
    selected = selected.ravel().astype(bool)
    if selected.sum() < 8 or selected.mean() < .6:
        raise RuntimeError('Base feature matches disagree')
    hull = cv2.convexHull(np.asarray(reference[selected], np.float32))
    if cv2.contourArea(hull) < 200 or cv2.pointPolygonTest(hull, tuple(map(float, entry)), True) < -5:
        raise RuntimeError('Visible base features do not surround the opening')
    residual = np.linalg.norm(transform_points(reference[selected], homography) - current[selected], axis=1)
    if np.max(residual) > 2.5:
        raise RuntimeError('Base homography residual is too large')
    return homography, selected, float(np.sqrt(np.mean(residual ** 2)))


def fit_base_outline(reference_mask, base_mask, key_mask, homography, entry):
    shape = base_mask.shape
    reference_mask = np.asarray(reference_mask, dtype=np.uint8)
    predicted_mask = cv2.warpPerspective(reference_mask, homography, shape[::-1], flags=cv2.INTER_NEAREST)
    excluded = cv2.dilate(key_mask.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    # The reference mask can touch the wrist image border, where the housing is
    # clipped rather than ending. After camera motion that clipped edge lands
    # inside the image, so it is not evidence of the real housing outline.
    reference_border = np.zeros(shape, np.uint8)
    reference_border[0], reference_border[-1] = reference_mask[0], reference_mask[-1]
    reference_border[:, 0], reference_border[:, -1] = reference_mask[:, 0], reference_mask[:, -1]
    warped_border = cv2.warpPerspective(reference_border, homography, shape[::-1],
                                        flags=cv2.INTER_NEAREST) > 0
    excluded |= cv2.dilate(warped_border.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    excluded[:4] = excluded[-4:] = True
    excluded[:, :4] = excluded[:, -4:] = True

    def boundary(mask):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        edge = np.zeros(shape, np.uint8)
        if contours:
            contour = max(contours, key=cv2.contourArea)
            cv2.drawContours(edge, [contour], -1, 1, 1)
            envelope = np.zeros(shape, np.uint8)
            cv2.drawContours(envelope, [cv2.convexHull(contour)], -1, 1, 1)
            edge[cv2.distanceTransform(1 - envelope, cv2.DIST_L2, 5) > 2] = 0
        edge[excluded] = 0
        return edge, np.column_stack(np.nonzero(edge))[:, ::-1]

    expected_edge, expected = boundary(predicted_mask)
    observed_edge, observed = boundary(base_mask)
    if min(len(expected), len(observed)) < 80:
        raise RuntimeError('Too little visible base outline')
    distances = cv2.distanceTransform(1 - observed_edge, cv2.DIST_L2, 5)
    reverse_distances = cv2.distanceTransform(1 - expected_edge, cv2.DIST_L2, 5)
    best = None
    for vertical in range(-3, 4):
        for horizontal in range(-3, 4):
            offset = np.array([horizontal, vertical])
            translated = expected + offset
            reverse = observed - offset
            if ((translated < 0).any() or (translated >= shape[::-1]).any() or
                    (reverse < 0).any() or (reverse >= shape[::-1]).any()):
                continue
            forward_error = distances[translated[:, 1], translated[:, 0]]
            reverse_error = reverse_distances[reverse[:, 1], reverse[:, 0]]
            score = float(np.minimum(forward_error, 5).mean() + np.minimum(reverse_error, 5).mean())
            if best is None or score < best[0]:
                best = score, offset, forward_error, reverse_error
    if best is None:
        raise RuntimeError('Base outline left the wrist image')
    _, offset, forward_error, reverse_error = best
    supported = forward_error <= 3
    if (supported.sum() < 80 or supported.mean() < .75 or
            (reverse_error <= 3).mean() < .75 or np.median(forward_error) > 1.5):
        raise RuntimeError('Base outline does not match the calibrated plane projection')
    visible = expected[supported] + offset
    projected_entry = transform_points([entry], homography)[0] + offset
    hull = cv2.convexHull(visible.astype(np.float32))
    if cv2.contourArea(hull) < 200 or cv2.pointPolygonTest(hull, tuple(map(float, projected_entry)), False) < 0:
        raise RuntimeError('Visible base outline does not surround the opening')
    translation = np.eye(3)
    translation[:2, 2] = offset
    return translation @ homography, visible, float(np.sqrt(np.mean(forward_error[supported] ** 2)))


class BaseTrack:
    """Use visible housing features, not the centroid of an occluded slit."""

    def __init__(self, rgb, base_mask, hole_mask, key_mask, entry, axis, references,
                 intrinsics, camera, surface):
        opening = HoleTrack(hole_mask, key_mask, entry, axis, intrinsics, camera, surface)
        self.world = opening.world.copy()
        self.initial_world = self.world.copy()
        self.axis_world = opening.axis_world.copy()
        self.intrinsics, self.surface = intrinsics, surface
        self.entry = np.asarray(entry, np.float32)
        self.references = np.asarray(references, np.float32)
        self.mask = base_mask.astype(np.uint8)
        # The opening is rigid with the housing, so the reference hole mask
        # carried through the base homography predicts its current image shape
        # even while SAM2 loses it behind the rotating key.
        self.hole_reference = hole_mask.astype(np.uint8)
        self.expected_hole = hole_mask.copy()
        self.invisible_frames = 0
        self.homography = np.eye(3)
        self.outline_only = False
        self.plane_corners = opening.corners
        self.reference_quad = opening.reference_quad
        self.gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if not 200 <= base_mask.sum() <= base_mask.size * .6:
            raise RuntimeError('Base mask is missing or covers too much of the wrist view')
        support = cv2.dilate(self.mask, np.ones((7, 7), np.uint8))
        for pixel in self.references:
            column, row = np.rint(pixel).astype(int)
            if not (0 <= row < support.shape[0] and 0 <= column < support.shape[1] and support[row, column]):
                raise RuntimeError('Base mask does not support the two reference points')
        hull = cv2.convexHull(np.column_stack(np.nonzero(base_mask))[:, ::-1].astype(np.float32))
        if cv2.pointPolygonTest(hull, tuple(map(float, entry)), False) < 0:
            raise RuntimeError('Annotated opening is outside the base')
        feature_mask = cv2.erode(self.mask, np.ones((3, 3), np.uint8))
        feature_mask[cv2.dilate((key_mask | hole_mask).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0] = 0
        features = cv2.goodFeaturesToTrack(self.gray, 160, .03, 7, mask=feature_mask, blockSize=5)
        if features is None or len(features) < 8:
            self.outline_only = True
        self.reference_features = features[:, 0] if features is not None else np.empty((0, 2), np.float32)
        self.previous_features = self.reference_features.copy()
        self.feature_world = np.array([ray_on_z(pixel, intrinsics, camera, surface)
                                       for pixel in self.reference_features])
        self.reference_world = np.array([ray_on_z(pixel, intrinsics, camera, surface)
                                         for pixel in self.references])

    def predicted_mask(self, camera):
        return cv2.warpPerspective(self.mask, self.homography, self.mask.shape[::-1],
                                   flags=cv2.INTER_NEAREST) > 0

    def check_geometry(self, homography, camera):
        entry = transform_points([self.entry], homography)[0]
        height, width = self.mask.shape
        if not (4 <= entry[0] < width-4 and 4 <= entry[1] < height-4):
            raise RuntimeError('Base-derived opening left the wrist view')
        world = ray_on_z(entry, self.intrinsics, camera, self.surface)
        drift = float(np.linalg.norm(world - self.initial_world))
        if drift > .002:
            raise RuntimeError('Base-derived opening disagrees with stationary-plane geometry')
        references = transform_points(self.references, homography)
        expected_references = np.array([project(point, self.intrinsics, camera) for point in self.reference_world])
        if np.max(np.linalg.norm(references - expected_references, axis=1)) > 4:
            raise RuntimeError('Base reference points disagree with camera motion')
        return entry, world, drift, references

    def track_features(self, gray, base_mask, key_mask, camera):
        if self.outline_only:
            raise RuntimeError('Using housing outline after texture loss')
        predicted = np.array([project(point, self.intrinsics, camera) for point in self.feature_world], np.float32)
        current, forward, _ = cv2.calcOpticalFlowPyrLK(
            self.gray, gray, self.previous_features[:, None], predicted[:, None].copy(),
            winSize=(21, 21), maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        if current is None or forward is None or not np.isfinite(current).all():
            raise RuntimeError('Lost base optical flow')
        backward, reverse, _ = cv2.calcOpticalFlowPyrLK(
            gray, self.gray, current, None, winSize=(21, 21), maxLevel=3)
        if backward is None or reverse is None:
            raise RuntimeError('Lost reverse base optical flow')
        current = current[:, 0]
        valid = forward.ravel().astype(bool) & reverse.ravel().astype(bool)
        valid &= np.linalg.norm(backward[:, 0] - self.previous_features, axis=1) <= 1.
        valid &= np.linalg.norm(current - predicted, axis=1) <= 3.
        visible = cv2.dilate(base_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        visible &= ~(cv2.dilate(key_mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
        height, width = visible.shape
        columns, rows = np.rint(current).astype(int).T
        valid &= (columns >= 0) & (columns < width) & (rows >= 0) & (rows < height)
        valid &= visible[rows.clip(0, height-1), columns.clip(0, width-1)]
        reference = self.reference_features[valid]
        homography, selected, residual = fit_base_transform(reference, current[valid], self.entry)
        self.check_geometry(homography, camera)
        self.reference_features = reference[selected]
        self.previous_features = current[valid][selected]
        self.feature_world = self.feature_world[valid][selected]
        return homography, self.previous_features, residual

    def update(self, rgb, base_mask, hole_mask, key_mask, camera):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        feature_failure = None
        try:
            homography, witnesses, residual = self.track_features(gray, base_mask, key_mask, camera)
            method = 'texture_homography'
        except RuntimeError as error:
            feature_failure = str(error)
            quad = np.array([project(point, self.intrinsics, camera) for point in self.plane_corners], np.float32)
            plane_homography = cv2.getPerspectiveTransform(self.reference_quad, quad)
            homography, witnesses, residual = fit_base_outline(
                self.mask, base_mask, key_mask, plane_homography, self.entry)
            self.outline_only = True
            method = 'calibrated_outline'
        entry, world, drift, references = self.check_geometry(homography, camera)
        expected_mask = cv2.warpPerspective(self.mask, homography, self.mask.shape[::-1], flags=cv2.INTER_NEAREST) > 0
        observed = base_mask & ~(cv2.dilate(key_mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
        near_expected = cv2.dilate(expected_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        precision = np.count_nonzero(observed & near_expected) / max(np.count_nonzero(observed), 1)
        if precision < .7:
            raise RuntimeError('SAM2 base mask disagrees with tracked housing')
        self.expected_hole = cv2.warpPerspective(
            self.hole_reference, homography, self.mask.shape[::-1],
            flags=cv2.INTER_NEAREST) > 0
        column, row = np.rint(entry).astype(int)
        covered = cv2.dilate(key_mask.astype(np.uint8), np.ones((9, 9), np.uint8))[row, column] > 0
        # An empty SAM2 mask means the opening is not visible, not that it moved;
        # the base homography still carries its position. SAM2 can drop a small
        # opening while the key sweeps over it, so tolerate a short gap but not
        # a lasting one.
        hole_visible = np.count_nonzero(hole_mask) >= 8
        if hole_visible:
            self.invisible_frames = 0
        elif not covered:
            self.invisible_frames += 1
        if not covered and hole_visible:
            near_hole = cv2.dilate(hole_mask.astype(np.uint8), np.ones((7, 7), np.uint8))
            if not near_hole[row, column]:
                raise RuntimeError('Visible opening disagrees with the base-derived position')
        elif not covered and self.invisible_frames > HOLE_INVISIBLE_BUDGET:
            raise RuntimeError('Opening stayed invisible while the base predicted it exposed')
        self.world = world
        self.homography = homography
        self.gray = gray
        return {'mode': 'base_verified', 'usable': True, 'hole_occluded': bool(covered),
                'hole_visible': bool(hole_visible),
                'invisible_frames': self.invisible_frames,
                'method': method, 'texture_failure': feature_failure,
                'hole_world': world.tolist(), 'hole_xy': entry.tolist(),
                'base_reference_xy': references.tolist(), 'base_feature_xy': witnesses.tolist(),
                'feature_count': len(witnesses) if method == 'texture_homography' else 0,
                'outline_support_count': len(witnesses) if method == 'calibrated_outline' else 0,
                'reprojection_rms_px': residual,
                'mask_precision': float(precision), 'world_drift_m': drift,
                'homography': homography.tolist()}

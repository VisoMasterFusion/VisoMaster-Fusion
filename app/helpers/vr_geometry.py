"""Frame geometry description for the VR face-swap path.

The VR pipeline works in four steps: turn a bounding box in the flat video frame
into a *direction* on the viewing sphere, render an undistorted perspective crop
around that direction, swap the face inside the crop, then project the crop back
into the frame.  Three of those four steps need to agree on exactly how a pixel
in the frame maps to a direction.

That mapping used to be hardcoded for VR180 side-by-side equirectangular
content, where each eye covers 180° horizontally and 180° vertically.  That is a
convenient special case: it makes the *whole* stereo frame a valid 360°×180°
equirect, with the left eye occupying longitudes -180…0° and the right eye
0…180°, which is why the projection code could treat a stereo pair as a single
sphere.  Nothing else worked.

``VRGeometry`` makes the mapping explicit so that

* per-eye coverage is configurable (:data:`COVERAGE_MIN_DEG` …
  :data:`COVERAGE_MAX_DEG`, with 180° reproducing the old behaviour), and
* fisheye-encoded content (200° lenses and friends) works alongside
  equirectangular.

Both projections share one angle convention, so the rest of the pipeline is
unaffected by which one is in use:

``theta``
    Frame-level longitude in degrees, spanning ``±lon_span_deg / 2``.  In
    Both-Eyes mode the left eye occupies the negative half and the right eye the
    positive half, so a ``theta`` names one eye's view unambiguously.
``phi``
    Elevation in degrees, positive up.

Note that ``theta`` is *bookkeeping* only.  The eye is tracked separately, as an
explicit ``is_left_eye``, all the way down into the projection maths — it cannot
be recovered from a direction, because both eyes look the same way and therefore
produce identical rays.  (An earlier design gave each eye its own slice of a
widened longitude range; that silently breaks above 180° coverage, where the
slices run past ±180° and ``atan2`` folds them back on top of each other.)  All
ray maths is consequently done in the eye's own camera frame: ``x`` = optical
axis, ``y`` = right, ``z`` = up, matching the existing converters.

Pixel positions use the endpoint-inclusive ``size - 1`` convention that the
original converters used, so the default geometry reproduces their output.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

PROJECTION_EQUIRECTANGULAR = "Equirectangular"
PROJECTION_FISHEYE = "Fisheye (equidistant)"
PROJECTIONS = (PROJECTION_EQUIRECTANGULAR, PROJECTION_FISHEYE)

EYE_MODE_BOTH = "Both Eyes"
EYE_MODE_BOTH_SBS = "Both Eyes (SBS)"
EYE_MODE_BOTH_TB = "Both Eyes (TB)"
EYE_MODE_SINGLE = "Single Eye"

STEREO_LAYOUT_SBS = "sbs"
STEREO_LAYOUT_TB = "tb"
STEREO_LAYOUT_MONO = "mono"
STEREO_LAYOUTS = (STEREO_LAYOUT_SBS, STEREO_LAYOUT_TB, STEREO_LAYOUT_MONO)

COVERAGE_MIN_DEG = 90.0
COVERAGE_MAX_DEG = 360.0
COVERAGE_DEFAULT_DEG = 180.0

# A latitude/longitude parameterisation of the sphere stops being injective past
# ±90° elevation, so the vertical span an *equirectangular* frame can describe is
# capped at 180°.  Content whose vertical coverage genuinely exceeds that has to
# be stored as fisheye, which has no poles.
LAT_SPAN_MAX_DEG = 180.0

# Control keys this module reads.  Kept here so the worker and the UI layout
# cannot drift apart.
COVERAGE_CONTROL_KEY = "VRCoverageSlider"
PROJECTION_CONTROL_KEY = "VRProjectionSelection"
EYE_MODE_CONTROL_KEY = "VR180EyeModeSelection"


@dataclass(frozen=True)
class VRGeometry:
    """How pixels in a VR video frame map to directions on the viewing sphere.

    Frozen (and therefore hashable) so it can be used directly as an
    ``lru_cache`` key by the projection converters.
    """

    frame_height: int
    frame_width: int
    both_eyes: bool = True
    projection: str = PROJECTION_EQUIRECTANGULAR
    coverage_deg: float = COVERAGE_DEFAULT_DEG
    stereo_layout: str = STEREO_LAYOUT_SBS

    def __post_init__(self) -> None:
        layout = self.stereo_layout
        if layout not in STEREO_LAYOUTS:
            layout = STEREO_LAYOUT_SBS if self.both_eyes else STEREO_LAYOUT_MONO
        if layout == STEREO_LAYOUT_MONO:
            object.__setattr__(self, "both_eyes", False)
            object.__setattr__(self, "stereo_layout", STEREO_LAYOUT_MONO)
        elif not self.both_eyes:
            object.__setattr__(self, "stereo_layout", STEREO_LAYOUT_MONO)
        else:
            object.__setattr__(self, "stereo_layout", layout)

    @classmethod
    def from_control(
        cls, control: dict, frame_height: int, frame_width: int
    ) -> VRGeometry:
        """Build the geometry described by the UI control dict."""
        try:
            coverage = float(control.get(COVERAGE_CONTROL_KEY, COVERAGE_DEFAULT_DEG))
        except (TypeError, ValueError):
            # A slider mid-edit can briefly hold a non-numeric value.
            coverage = COVERAGE_DEFAULT_DEG
        coverage = min(max(coverage, COVERAGE_MIN_DEG), COVERAGE_MAX_DEG)

        projection = str(
            control.get(PROJECTION_CONTROL_KEY, PROJECTION_EQUIRECTANGULAR)
        )
        if projection not in PROJECTIONS:
            projection = PROJECTION_EQUIRECTANGULAR

        eye_mode = control.get(EYE_MODE_CONTROL_KEY, EYE_MODE_BOTH)
        if eye_mode == EYE_MODE_SINGLE:
            both_eyes = False
            stereo_layout = STEREO_LAYOUT_MONO
        elif eye_mode == EYE_MODE_BOTH_TB:
            both_eyes = True
            stereo_layout = STEREO_LAYOUT_TB
        else:
            both_eyes = True
            stereo_layout = STEREO_LAYOUT_SBS

        return cls(
            frame_height=int(frame_height),
            frame_width=int(frame_width),
            both_eyes=both_eyes,
            projection=projection,
            coverage_deg=coverage,
            stereo_layout=stereo_layout,
        )

    # ------------------------------------------------------------------
    # Derived sizes and spans
    # ------------------------------------------------------------------

    @property
    def is_fisheye(self) -> bool:
        return self.projection == PROJECTION_FISHEYE

    @property
    def is_sbs(self) -> bool:
        return self.both_eyes and self.stereo_layout == STEREO_LAYOUT_SBS

    @property
    def is_tb(self) -> bool:
        return self.both_eyes and self.stereo_layout == STEREO_LAYOUT_TB

    @property
    def eye_width(self) -> int:
        """Pixel width of a single eye's view."""
        return self.frame_width // 2 if self.is_sbs else self.frame_width

    @property
    def eye_height(self) -> int:
        """Pixel height of a single eye's view."""
        return self.frame_height // 2 if self.is_tb else self.frame_height

    @property
    def lon_span_deg(self) -> float:
        """Longitude range spanned by the *whole frame*."""
        return self.coverage_deg * (2.0 if self.both_eyes else 1.0)

    @property
    def lat_span_deg(self) -> float:
        """Latitude range spanned by a single eye's view.

        Derived from the horizontal coverage on the assumption of square angular
        pixels, which is what both an equirectangular remap and an equidistant
        fisheye produce.  A standard 2:1 VR180 frame has square eyes, so this
        gives back 180°.
        """
        span = self.coverage_deg * self.eye_height / max(self.eye_width, 1)
        return min(span, LAT_SPAN_MAX_DEG)

    @property
    def angular_pixel_span(self) -> float:
        """Pixel width one eye's angular coverage maps onto.

        Uses the endpoint-inclusive ``frame_width - 1`` convention of the original
        converters, so a standard 360-wide stereo frame gives each eye 179.5 px
        for its 180° — exactly reproducing the previous sampling.
        """
        return (self.frame_width - 1) / (2.0 if self.is_sbs else 1.0)

    @property
    def deg_per_pixel(self) -> float:
        """Angular size of one pixel.

        Exact everywhere for an equidistant fisheye; for equirectangular it is
        the horizontal scale at the equator only (longitude compresses towards
        the poles — see :meth:`bbox_angular_size_deg`).
        """
        return self.coverage_deg / max(self.angular_pixel_span, 1e-9)

    @property
    def reproduces_legacy_vr180(self) -> bool:
        """True when this geometry is the old hardcoded VR180 special case.

        Used to keep the longitude seam wrapping (and therefore bit-identical
        output) on the default settings path.
        """
        return (
            not self.is_fisheye
            and self.is_sbs
            and abs(self.coverage_deg - COVERAGE_DEFAULT_DEG) < 1e-6
        )

    @property
    def wraps_longitude(self) -> bool:
        """Whether a single view closes into a full circle.

        Only then may a sample that runs off one horizontal edge be wrapped to
        the other; otherwise it has to be clamped, because the pixels there
        belong to a different eye (or to nothing at all).
        """
        return not self.is_fisheye and abs(self.coverage_deg - 360.0) < 1e-6

    # ------------------------------------------------------------------
    # Eyes
    # ------------------------------------------------------------------

    def eye_of_pixel(self, x: float, y: float | None = None) -> bool | None:
        """Which eye a frame (x, y) coordinate belongs to.

        Returns True for the left/top eye, False for the right/bottom eye, and
        None when the frame holds a single view.
        """
        if not self.both_eyes:
            return None
        if self.is_tb:
            if y is None:
                return None
            return y < self.eye_height
        return x < self.eye_width

    def is_left_eye_pixel(self, x: float, y: float) -> bool | None:
        """Alias for :meth:`eye_of_pixel` requiring both x and y coordinates."""
        return self.eye_of_pixel(x, y)

    def eye_of_theta(self, theta: float) -> bool | None:
        """Which eye a frame-level longitude belongs to.

        The left/top eye owns the negative half of the frame's longitude range,
        which is also the left half of SBS pixels (or top half of TB pixels), so
        this agrees with :meth:`eye_of_pixel`.
        """
        if not self.both_eyes:
            return None
        return theta < 0.0

    def eye_x_offset(self, is_left_eye: bool | None) -> int:
        """First frame column belonging to an eye."""
        if not self.is_sbs or is_left_eye is None:
            return 0
        return 0 if is_left_eye else self.eye_width

    def eye_x_bounds(self, is_left_eye: bool | None) -> tuple[float, float]:
        """Inclusive first/last frame column belonging to an eye."""
        if not self.is_sbs or is_left_eye is None:
            return 0.0, float(self.frame_width - 1)
        if is_left_eye:
            return 0.0, float(self.eye_width - 1)
        return float(self.eye_width), float(self.frame_width - 1)

    def eye_y_offset(self, is_left_eye: bool | None) -> int:
        """First frame row belonging to an eye."""
        if not self.is_tb or is_left_eye is None:
            return 0
        return 0 if is_left_eye else self.eye_height

    def eye_y_bounds(self, is_left_eye: bool | None) -> tuple[float, float]:
        """Inclusive first/last frame row belonging to an eye."""
        if not self.is_tb or is_left_eye is None:
            return 0.0, float(self.frame_height - 1)
        if is_left_eye:
            return 0.0, float(self.eye_height - 1)
        return float(self.eye_height), float(self.frame_height - 1)

    # ``is_left_eye=None`` means "treat the frame as a single view", which is how
    # the stitcher has always signalled single-eye mode.  It therefore overrides
    # the eye layout rather than being merely unknown.

    def eye_coverage_deg(self, is_left_eye: bool | None) -> float:
        """Horizontal degrees the addressed view spans.

        ``None`` collapses the frame to a single view, so it spans the frame's
        whole longitude range rather than one eye's coverage.  On a stereo frame
        at default settings that is 360°, which is how the original code treated
        single-eye stitching.
        """
        return self.lon_span_deg if is_left_eye is None else self.coverage_deg

    def eye_pixel_span(self, is_left_eye: bool | None) -> float:
        """Pixel width the addressed view's angular coverage maps onto."""
        if is_left_eye is None or not self.is_sbs:
            return float(self.frame_width - 1)
        return self.angular_pixel_span

    def eye_pixel_height(self, is_left_eye: bool | None) -> float:
        """Pixel height the addressed view's vertical angular coverage maps onto."""
        if is_left_eye is None or not self.is_tb:
            return float(self.frame_height - 1)
        return (self.frame_height - 1) / 2.0

    def eye_pixel_center(self, is_left_eye: bool | None) -> float:
        """Frame column of an eye's optical axis."""
        span = self.eye_pixel_span(is_left_eye)
        if not self.is_sbs or is_left_eye is None:
            return span / 2.0
        return span / 2.0 if is_left_eye else span * 1.5

    def eye_pixel_center_y(self, is_left_eye: bool | None) -> float:
        """Frame row of an eye's optical axis."""
        span_y = self.eye_pixel_height(is_left_eye)
        if not self.is_tb or is_left_eye is None:
            return span_y / 2.0
        return span_y / 2.0 if is_left_eye else span_y * 1.5

    def eye_center_theta(self, is_left_eye: bool | None) -> float:
        """Frame-level longitude of an eye's optical axis."""
        if not self.both_eyes or is_left_eye is None:
            return 0.0
        return -self.coverage_deg / 2.0 if is_left_eye else self.coverage_deg / 2.0

    def fisheye_pixels_per_radian(self, is_left_eye: bool | None) -> float:
        """Equidistant fisheye scale factor.

        Radius from the optical axis is proportional to the angle away from it,
        with the full coverage circle's diameter spanning the shorter side of
        the eye's pixel rectangle (preserving eye_pixel_span when eyes are square).
        """
        half_angle_rad = math.radians(self.eye_coverage_deg(is_left_eye) / 2.0)
        span_x = self.eye_pixel_span(is_left_eye)
        span_y = self.eye_pixel_height(is_left_eye)
        view_w = self.frame_width if is_left_eye is None else self.eye_width
        view_h = self.frame_height if is_left_eye is None else self.eye_height
        diameter_px = min(span_x, span_y) if view_h < view_w else span_x
        return (diameter_px / 2.0) / max(half_angle_rad, 1e-9)

    def partner_theta(self, theta: float, is_left_eye: bool | None) -> float:
        """The same direction as seen by the other eye.

        Both eyes look the same way, so the partner sits at the identical
        eye-relative angle — one ``coverage_deg`` away in frame-level longitude.
        """
        if not self.both_eyes or is_left_eye is None:
            return theta
        return theta + self.coverage_deg if is_left_eye else theta - self.coverage_deg

    def partner_eye_angles(
        self, theta: float, phi: float, is_left_eye: bool | None
    ) -> tuple[float, float, bool | None]:
        """Return ``(partner_theta, phi, partner_is_left_eye)`` for the opposite eye."""
        if not self.both_eyes or is_left_eye is None:
            return theta, phi, None
        return self.partner_theta(theta, is_left_eye), phi, not is_left_eye

    def rotation_theta(self, theta: float, is_left_eye: bool | None) -> float:
        """Longitude to build a crop's rotation matrix from.

        All projections are handled in the eye's own camera frame, so the eye's
        optical axis is subtracted from the frame-level longitude.  For a
        single-view frame the axis is 0° and this is the identity.
        """
        return theta - self.eye_center_theta(is_left_eye)

    # ------------------------------------------------------------------
    # Bounding boxes
    # ------------------------------------------------------------------

    def pixel_to_theta_phi(self, x: float, y: float) -> tuple[float, float]:
        """Direction of a single frame pixel, as (theta, phi) in degrees."""
        is_left_eye = self.eye_of_pixel(x, y)
        cx = self.eye_pixel_center(is_left_eye)
        cy = self.eye_pixel_center_y(is_left_eye)
        du = x - cx
        dv = y - cy

        if not self.is_fisheye:
            # Latitude/longitude grid, measured from this eye's optical axis.
            theta_local = (
                du
                / max(self.eye_pixel_span(is_left_eye) / 2.0, 1e-9)
                * (self.eye_coverage_deg(is_left_eye) / 2.0)
            )
            phi = (
                -dv
                / max(self.eye_pixel_height(is_left_eye) / 2.0, 1e-9)
                * (self.lat_span_deg / 2.0)
            )
            return theta_local + self.eye_center_theta(is_left_eye), phi

        radius = math.hypot(du, dv)
        if radius < 1e-9:
            theta_local, phi = 0.0, 0.0
        else:
            alpha = radius / self.fisheye_pixels_per_radian(is_left_eye)
            sin_a = math.sin(alpha)
            ray_x = math.cos(alpha)
            ray_y = sin_a * (du / radius)
            ray_z = sin_a * (-dv / radius)
            theta_local = math.degrees(math.atan2(ray_y, ray_x))
            phi = math.degrees(math.asin(max(-1.0, min(1.0, ray_z))))
        return theta_local + self.eye_center_theta(is_left_eye), phi

    def bbox_to_theta_phi(self, bbox) -> tuple[float, float]:
        """Direction of a bounding box's centre, as (theta, phi) in degrees."""
        x_center = (float(bbox[0]) + float(bbox[2])) / 2.0
        y_center = (float(bbox[1]) + float(bbox[3])) / 2.0
        return self.pixel_to_theta_phi(x_center, y_center)

    def bbox_angular_size_deg(self, bbox, phi_deg: float) -> tuple[float, float]:
        """Angular width and height a bounding box subtends, in degrees.

        Used to pick a per-face crop FOV, so it wants the *true* angular size
        rather than a naive pixel-to-degree scaling.
        """
        width_px = float(bbox[2]) - float(bbox[0])
        height_px = float(bbox[3]) - float(bbox[1])

        if self.is_fisheye:
            # An equidistant fisheye has a uniform angular scale in every
            # direction, derived from fisheye_pixels_per_radian (which uses
            # min(span_x, span_y) on non-square eyes).
            ppr = self.fisheye_pixels_per_radian(True if self.both_eyes else None)
            deg_per_px = 180.0 / (math.pi * max(ppr, 1e-9))
            return width_px * deg_per_px, height_px * deg_per_px

        width_deg = width_px * self.deg_per_pixel
        eye_h_span = self.eye_pixel_height(True if self.both_eyes else None)
        height_deg = height_px / max(eye_h_span, 1.0) * self.lat_span_deg

        # Equirectangular projection stretches longitude horizontally towards
        # the poles by 1 / cos(latitude): a face of true angular width α spans
        # Δθ = α / cos(phi) degrees of longitude in pixel space.  Multiply by
        # cos(phi) (clamped at 0.15 ≈ 81.4° to avoid collapsing near the pole)
        # to recover the true great-circle angular width.
        cos_phi = math.cos(math.radians(phi_deg))
        width_deg = width_deg * max(cos_phi, 0.15)
        return width_deg, height_deg

    # ------------------------------------------------------------------
    # ROI bounding box in frame pixel coordinates (VR-F4b / VR-Q2)
    # ------------------------------------------------------------------

    def compute_crop_equirect_rois(
        self,
        fov_deg: float,
        theta_deg: float,
        phi_deg: float,
        is_left_eye: bool | None,
        margin_px: int = 4,
        aspect_ratio: float = 1.0,
    ) -> list[tuple[int, int, int, int]]:
        """Compute tight ``(y0, y1, x0, x1)`` ROI slice(s) covering a perspective crop.

        Returns one slice normally, or two slices when a 360° equirectangular
        crop wraps across the ±180° longitude seam.  All slices are clamped to
        the addressed eye's ``[y_min, y_max]`` and ``[x_min, x_max]`` bounds.
        """
        x_min, x_max = self.eye_x_bounds(is_left_eye)
        y_min, y_max = self.eye_y_bounds(is_left_eye)
        ix_min = int(math.floor(x_min))
        ix_max = int(math.ceil(x_max)) + 1
        iy_min = int(math.floor(y_min))
        iy_max = int(math.ceil(y_max)) + 1

        w_fov = max(float(fov_deg), 1e-3)
        h_fov = max(float(aspect_ratio) * w_fov, 1e-3)
        w_len = math.tan(math.radians(min(w_fov, 179.0) / 2.0))
        h_len = math.tan(math.radians(min(h_fov, 179.0) / 2.0))

        # Sample an 11x11 grid across the perspective image plane so curved
        # equirectangular / fisheye boundaries are faithfully enclosed.
        grid_u = torch.linspace(-w_len, w_len, 11, dtype=torch.float32)
        grid_v = torch.linspace(-h_len, h_len, 11, dtype=torch.float32)
        vv, uu = torch.meshgrid(grid_v, grid_u, indexing="ij")
        ones = torch.ones_like(uu)
        rays = torch.stack((ones, uu, -vv), dim=-1)
        rays = rays / rays.norm(dim=-1, keepdim=True)

        # Build R = R2 @ R1 matching Equirec2Perspec_vr (yaw around +Z, then
        # pitch around rotated +Y by -phi).
        rot_theta_rad = math.radians(self.rotation_theta(float(theta_deg), is_left_eye))
        phi_rad = math.radians(float(phi_deg))
        ct, st = math.cos(rot_theta_rad), math.sin(rot_theta_rad)
        cp, sp = math.cos(phi_rad), math.sin(phi_rad)
        # R1 = Rz(theta):
        # [[ct, -st, 0], [st, ct, 0], [0, 0, 1]]
        # R2 = R_{R1*y}(-phi) = R1 @ Ry(-phi) @ R1^T, so R2 @ R1 = R1 @ Ry(-phi).
        # Ry(-phi) = [[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]]
        rot_mat = torch.tensor(
            [
                [ct * cp, -st, -ct * sp],
                [st * cp, ct, -st * sp],
                [sp, 0.0, cp],
            ],
            dtype=torch.float32,
        )
        rotated_rays = torch.matmul(rays, rot_mat.T)
        x_px, y_px = rays_to_frame_pixels(rotated_rays, self, is_left_eye)

        y_vals = y_px.reshape(-1)
        x_vals = x_px.reshape(-1)

        # N-M18: On 8K large-FOV fisheye frames, curved perspective edges can bow
        # outward (arc sagitta) by ~12-16px beyond the 11x11 sample points.
        eff_margin = margin_px
        if self.is_fisheye:
            span_px = max(
                float((y_vals.max() - y_vals.min()).item()),
                float((x_vals.max() - x_vals.min()).item()),
            )
            eff_margin = max(margin_px, int(math.ceil(span_px * 0.02)) + 4)

        y0 = max(iy_min, int(math.floor(float(y_vals.min().item()))) - eff_margin)
        y1 = min(iy_max, int(math.ceil(float(y_vals.max().item()))) + 1 + eff_margin)

        # Check whether the north or south pole lies inside the perspective
        # frustum (equirectangular pole singularity spans all longitudes).
        covers_pole = False
        if not self.is_fisheye:
            for pole_z in (1.0, -1.0):
                # Inverse rotate pole [0, 0, pole_z] by rot_mat^T
                px = float(rot_mat[2, 0].item()) * pole_z
                py = float(rot_mat[2, 1].item()) * pole_z
                pz = float(rot_mat[2, 2].item()) * pole_z
                if px > 1e-5 and abs(py / px) <= w_len and abs(pz / px) <= h_len:
                    covers_pole = True
                    if pole_z > 0.0:
                        y0 = iy_min
                    else:
                        y1 = iy_max

        if y1 <= y0 or ix_max <= ix_min:
            return []

        if covers_pole:
            return [(y0, y1, ix_min, ix_max)]

        if self.wraps_longitude:
            eye_span = x_max - x_min + 1.0
            x_wrapped = torch.remainder(x_vals - x_min, eye_span) + x_min
            x_sorted, _ = torch.sort(x_wrapped)
            diffs = x_sorted[1:] - x_sorted[:-1]
            wrap_gap = (x_sorted[0] + eye_span) - x_sorted[-1]

            max_interior_val, max_interior_idx = (
                (float(diffs.max().item()), int(diffs.argmax().item()))
                if diffs.numel() > 0
                else (0.0, 0)
            )
            if max_interior_val > float(wrap_gap.item()) and max_interior_val > (
                2.0 * eff_margin + 2.0
            ):
                left_x1 = min(
                    ix_max,
                    int(math.ceil(float(x_sorted[max_interior_idx].item())))
                    + 1
                    + eff_margin,
                )
                right_x0 = max(
                    ix_min,
                    int(math.floor(float(x_sorted[max_interior_idx + 1].item())))
                    - eff_margin,
                )
                if left_x1 >= right_x0:
                    return [(y0, y1, ix_min, ix_max)]
                rois: list[tuple[int, int, int, int]] = []
                if left_x1 > ix_min:
                    rois.append((y0, y1, ix_min, left_x1))
                if ix_max > right_x0:
                    rois.append((y0, y1, right_x0, ix_max))
                return rois

            x0 = max(ix_min, int(math.floor(float(x_sorted[0].item()))) - eff_margin)
            x1 = min(
                ix_max, int(math.ceil(float(x_sorted[-1].item()))) + 1 + eff_margin
            )
            return [(y0, y1, x0, x1)] if x1 > x0 else []

        x_clamped = torch.clamp(x_vals, x_min, x_max)
        x0 = max(ix_min, int(math.floor(float(x_clamped.min().item()))) - eff_margin)
        x1 = min(ix_max, int(math.ceil(float(x_clamped.max().item()))) + 1 + eff_margin)
        return [(y0, y1, x0, x1)] if x1 > x0 else []

    # ------------------------------------------------------------------
    # Tiled detection
    # ------------------------------------------------------------------

    def tile_grid(self, tile_fov_deg: float = 90.0) -> list[tuple[float, float]]:
        """(theta, phi) centres for the tiled-detection sweep.

        Tiles are spaced at two thirds of their FOV so neighbours overlap by a
        third, which is enough that a face never falls only on a seam.  Bands
        are placed at the equator, mid-latitude, and near the vertical extremes;
        the outermost bands get fewer tiles because a band of given angular
        radius needs proportionally fewer views to cover it.

        On the default VR180 geometry this yields the same 24 tiles the previous
        hardcoded grid used (the near-pole tiles are spaced slightly differently,
        which the generous 90° tile FOV absorbs).
        """
        lon_span = self.lon_span_deg
        spacing = max(tile_fov_deg * 2.0 / 3.0, 1.0)

        if self.both_eyes:
            eye_lon_span = lon_span / 2.0

            def _per_eye_band_thetas(count_per_eye: int) -> list[float]:
                step = eye_lon_span / count_per_eye
                left = [-eye_lon_span + step * (i + 0.5) for i in range(count_per_eye)]
                right = [step * (i + 0.5) for i in range(count_per_eye)]
                return left + right

            eye_main_count = max(1, math.ceil(eye_lon_span / spacing))
            eye_outer_count = max(1, math.ceil(eye_main_count / 2))
            main_thetas = _per_eye_band_thetas(eye_main_count)
            outer_thetas = _per_eye_band_thetas(eye_outer_count)
        else:

            def _band_thetas(count: int) -> list[float]:
                step = lon_span / count
                return [-lon_span / 2.0 + step * (i + 0.5) for i in range(count)]

            main_count = max(1, math.ceil(lon_span / spacing))
            main_thetas = _band_thetas(main_count)
            outer_thetas = _band_thetas(max(1, main_count // 2))

        lat_half = self.lat_span_deg / 2.0
        grid: list[tuple[float, float]] = []
        for phi_fraction in (0.0, 40.0 / 90.0, -40.0 / 90.0):
            phi = lat_half * phi_fraction
            grid.extend((theta, phi) for theta in main_thetas)
        for phi_fraction in (70.0 / 90.0, -70.0 / 90.0):
            phi = lat_half * phi_fraction
            grid.extend((theta, phi) for theta in outer_thetas)
        return grid


# ----------------------------------------------------------------------
# Torch mappings shared by the forward (equirect→perspective) and inverse
# (perspective→equirect) converters, so the two can never disagree.
# ----------------------------------------------------------------------


def rays_to_frame_pixels(
    rays: torch.Tensor, geometry: VRGeometry, is_left_eye: bool | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map unit direction vectors to frame pixel coordinates.

    ``rays`` is ``(..., 3)``, expressed in the eye's own camera frame — i.e. the
    frame :meth:`VRGeometry.rotation_theta` rotates into.

    Returns ``(x_px, y_px)`` in frame pixel space.  Coordinates outside the eye's
    columns are possible and left for the caller to wrap or clamp.
    """
    eye_center_x = geometry.eye_pixel_center(is_left_eye)
    half_eye_px = geometry.eye_pixel_span(is_left_eye) / 2.0
    center_y = geometry.eye_pixel_center_y(is_left_eye)
    half_eye_y = geometry.eye_pixel_height(is_left_eye) / 2.0

    if not geometry.is_fisheye:
        longitude = torch.atan2(rays[..., 1], rays[..., 0])
        # Clamp before asin: float rounding at the poles can push the component
        # a hair outside [-1, 1] and produce NaN.
        latitude = torch.asin(torch.clamp(rays[..., 2], -1.0, 1.0))
        half_lon_rad = math.radians(geometry.eye_coverage_deg(is_left_eye) / 2.0)
        half_lat_rad = math.radians(geometry.lat_span_deg / 2.0)
        x_px = (longitude / half_lon_rad) * half_eye_px + eye_center_x
        y_px = (-latitude / half_lat_rad) * half_eye_y + center_y
        return x_px, y_px

    # Equidistant fisheye: distance from the optical axis in the image is
    # proportional to the ray's angle away from that axis.
    alpha = torch.acos(torch.clamp(rays[..., 0], -1.0, 1.0))
    radius = alpha * geometry.fisheye_pixels_per_radian(is_left_eye)
    # Length of the ray's projection onto the image plane, used to get its
    # direction there.  Floored so a ray exactly along the axis (where the
    # direction is undefined but the radius is 0) does not divide by zero.
    in_plane = torch.sqrt(rays[..., 1] ** 2 + rays[..., 2] ** 2).clamp(min=1e-12)
    x_px = eye_center_x + radius * (rays[..., 1] / in_plane)
    y_px = center_y - radius * (rays[..., 2] / in_plane)
    return x_px, y_px


def vr_rotation_matrix_np(rot_theta_deg: float, phi_deg: float) -> np.ndarray:
    """Analytical 3x3 orthogonal rotation matrix ``R = Rz(rot_theta) @ Ry(-phi)``.

    Matches ``cv2.Rodrigues(z * rot_theta)`` followed by
    ``cv2.Rodrigues((R1 @ y) * (-phi))`` to machine precision without OpenCV calls.
    """
    t_rad = math.radians(float(rot_theta_deg))
    p_rad = math.radians(float(phi_deg))
    ct, st = math.cos(t_rad), math.sin(t_rad)
    cp, sp = math.cos(p_rad), math.sin(p_rad)
    return np.array(
        [
            [ct * cp, -st, -ct * sp],
            [st * cp, ct, -st * sp],
            [sp, 0.0, cp],
        ],
        dtype=np.float64,
    )


def frame_pixel_rays_roi(
    geometry: VRGeometry,
    is_left_eye: bool | None,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Unit direction for pixels in ROI slice ``[y0:y1, x0:x1]`` computed directly on ``device``.

    Eliminates full-frame 8K CPU ray grid allocation (~436 MB/eye) and PCIe H2D transfer
    while remaining bit-identical to ``frame_pixel_rays(...)[y0:y1, x0:x1]``.
    """
    roi_h = int(y1) - int(y0)
    roi_w = int(x1) - int(x0)

    columns = torch.arange(x0, x1, device=device, dtype=torch.float32).unsqueeze(0)
    rows = torch.arange(y0, y1, device=device, dtype=torch.float32).unsqueeze(1)
    du = columns - geometry.eye_pixel_center(is_left_eye)
    dv = rows - geometry.eye_pixel_center_y(is_left_eye)
    half_eye_px = geometry.eye_pixel_span(is_left_eye) / 2.0
    half_frame_px = max(geometry.eye_pixel_height(is_left_eye) / 2.0, 1e-9)

    eye_coverage = geometry.eye_coverage_deg(is_left_eye)

    if not geometry.is_fisheye:
        lon_rad = torch.deg2rad(du / half_eye_px * (eye_coverage / 2.0))
        lat_rad = torch.deg2rad(-dv / half_frame_px * (geometry.lat_span_deg / 2.0))
        cos_lat = torch.cos(lat_rad)
        rays = torch.stack(
            (
                cos_lat * torch.cos(lon_rad),
                cos_lat * torch.sin(lon_rad),
                torch.sin(lat_rad).expand(roi_h, roi_w),
            ),
            dim=2,
        )
        if is_left_eye is None or not geometry.both_eyes:
            return rays, None
        x_min, x_max = geometry.eye_x_bounds(is_left_eye)
        y_min, y_max = geometry.eye_y_bounds(is_left_eye)
        valid = (
            (columns >= x_min) & (columns <= x_max) & (rows >= y_min) & (rows <= y_max)
        ).expand(roi_h, roi_w)
        return rays, valid

    radius = torch.sqrt(du.square() + dv.square())
    alpha = radius / geometry.fisheye_pixels_per_radian(is_left_eye)

    safe_radius = radius.clamp(min=1e-12)
    sin_a = torch.sin(alpha)
    rays = torch.stack(
        (
            torch.cos(alpha),
            sin_a * (du / safe_radius),
            sin_a * (-dv / safe_radius),
        ),
        dim=2,
    )

    valid = alpha <= math.radians(eye_coverage / 2.0)
    if geometry.both_eyes and is_left_eye is not None:
        x_min, x_max = geometry.eye_x_bounds(is_left_eye)
        y_min, y_max = geometry.eye_y_bounds(is_left_eye)
        valid = (
            valid
            & (columns >= x_min)
            & (columns <= x_max)
            & (rows >= y_min)
            & (rows <= y_max)
        )
    valid = valid.expand(roi_h, roi_w)
    return rays, valid


def frame_pixel_rays(
    geometry: VRGeometry,
    is_left_eye: bool | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Unit direction for every pixel of the frame — the inverse mapping.

    Returns ``(rays, valid)`` where ``rays`` is ``(H, W, 3)`` and ``valid`` is
    ``(H, W)`` bool, or None when every pixel of the frame carries a usable
    direction for this eye.  Directions are expressed in the eye's own camera
    frame, i.e. the frame :meth:`VRGeometry.rotation_theta` rotates out of.
    """
    return frame_pixel_rays_roi(
        geometry,
        is_left_eye,
        0,
        geometry.frame_height,
        0,
        geometry.frame_width,
        device,
    )

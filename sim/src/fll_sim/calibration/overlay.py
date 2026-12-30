"""2D trajectory and Monte Carlo telemetry overlay renderer onto the BIOGLOW mat."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fll_sim.assets import MAT_COLOR_PATH
from fll_sim.engine.scene import MAT_LENGTH_M, MAT_WIDTH_M, MAT_X_MIN_M, MAT_Y_MIN_M

# High-contrast color-blind-friendly RGB palette for multi-run trajectory plots
TRAJECTORY_PALETTE: tuple[tuple[int, int, int], ...] = (
    (0, 229, 255),    # Bright cyan
    (255, 64, 129),   # Vivid magenta
    (118, 255, 3),    # Neon lime
    (255, 171, 0),    # Vivid amber
    (255, 234, 0),    # Bright yellow
    (179, 136, 255),  # Soft violet
)


def world_to_pixel(
    x_m: float,
    y_m: float,
    img_width: int,
    img_height: int,
) -> tuple[float, float]:
    """Maps world table coordinates (meters) to pixel coordinates on the BIOGLOW mat image.

    Matches `MatSampler` in `fll_sim.engine.scene`:
      - X in [MAT_X_MIN_M, MAT_X_MIN_M + MAT_LENGTH_M] -> px in [0, img_width - 1]
      - Y in [MAT_Y_MIN_M, MAT_Y_MIN_M + MAT_WIDTH_M]  -> py in [img_height - 1, 0] (North up)
    """
    u = (float(x_m) - MAT_X_MIN_M) / MAT_LENGTH_M
    v = 1.0 - (float(y_m) - MAT_Y_MIN_M) / MAT_WIDTH_M
    return (u * (img_width - 1), v * (img_height - 1))


def pixel_to_world(
    px: float,
    py: float,
    img_width: int,
    img_height: int,
) -> tuple[float, float]:
    """Inverse of `world_to_pixel`: maps mat pixel coordinates back to world meters."""
    u = float(px) / max(1, img_width - 1)
    v = float(py) / max(1, img_height - 1)
    x_m = MAT_X_MIN_M + u * MAT_LENGTH_M
    y_m = MAT_Y_MIN_M + (1.0 - v) * MAT_WIDTH_M
    return (x_m, y_m)


def _extract_xyh(point: Sequence[Any]) -> tuple[float, float, float | None]:
    if len(point) >= 4:
        # (sim_time_s, x_m, y_m, heading_deg_cw) from FLLScene.trajectory / SimResult.trajectory
        return (float(point[1]), float(point[2]), float(point[3]))
    if len(point) == 3:
        # (x_m, y_m, heading_deg_cw)
        return (float(point[0]), float(point[1]), float(point[2]))
    if len(point) == 2:
        # (x_m, y_m)
        return (float(point[0]), float(point[1]), None)
    raise ValueError(f"Trajectory point must have 2, 3, or 4 elements, got {len(point)}: {point!r}")


def _is_point(item: Any) -> bool:
    if not isinstance(item, (tuple, list, np.ndarray)):
        return False
    if len(item) not in (2, 3, 4):
        return False
    return isinstance(item[0], (int, float, np.number))


def _normalize_trajectories(
    trajectories: Any,
) -> list[tuple[str, list[tuple[float, float, float | None]]]]:
    """Normalizes single trajectory, list of trajectories, or dict[label, trajectory]."""
    if isinstance(trajectories, Mapping):
        out: list[tuple[str, list[tuple[float, float, float | None]]]] = []
        for label, seq in trajectories.items():
            pts = [_extract_xyh(p) for p in seq]
            if pts:
                out.append((str(label), pts))
        return out

    if not trajectories:
        return []

    seq_list = list(trajectories)
    if _is_point(seq_list[0]):
        pts = [_extract_xyh(p) for p in seq_list]
        return [("Run 1", pts)] if pts else []

    out = []
    for idx, traj in enumerate(seq_list):
        pts = [_extract_xyh(p) for p in traj]
        if pts:
            out.append((f"Run {idx + 1}", pts))
    return out


def _estimate_heading_deg(
    pts: list[tuple[float, float, float | None]],
    index: int,
) -> float:
    """Returns heading in SPIKE CW-from-+X degrees, estimating from neighbors if missing."""
    h = pts[index][2]
    if h is not None:
        return h
    if len(pts) < 2:
        return 0.0
    i0 = max(0, index - 1)
    i1 = min(len(pts) - 1, index + 1)
    dx = pts[i1][0] - pts[i0][0]
    dy = pts[i1][1] - pts[i0][1]
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return 0.0
    # World +Y is North -> SPIKE CW heading is -atan2(dy, dx)
    return float(-math.degrees(math.atan2(dy, dx)))


def _draw_arrow(
    draw: ImageDraw.ImageDraw,
    px: float,
    py: float,
    heading_deg_cw: float,
    length_px: float,
    color: tuple[int, int, int, int],
    width: int = 3,
    head_len_px: float = 10.0,
) -> None:
    """Draws a crisp heading arrow in image coordinates (+heading CW => +py South)."""
    rad = math.radians(heading_deg_cw)
    ux = math.cos(rad)
    uy = math.sin(rad)
    ex = px + ux * length_px
    ey = py + uy * length_px

    # Dark halo for readability over bright mat graphics
    halo = (15, 18, 24, min(220, color[3]))
    draw.line([(px, py), (ex, ey)], fill=halo, width=width + 2)
    draw.line([(px, py), (ex, ey)], fill=color, width=width)

    # Filled triangular arrowhead
    perp_x = -uy
    perp_y = ux
    base_x = ex - ux * head_len_px
    base_y = ey - uy * head_len_px
    half_w = head_len_px * 0.48
    tip = (ex, ey)
    left = (base_x + perp_x * half_w, base_y + perp_y * half_w)
    right = (base_x - perp_x * half_w, base_y - perp_y * half_w)
    draw.polygon([tip, left, right], fill=color, outline=halo)


def _draw_start_marker(
    draw: ImageDraw.ImageDraw,
    px: float,
    py: float,
    heading_deg_cw: float,
    radius: float = 7.0,
) -> None:
    _draw_arrow(draw, px, py, heading_deg_cw, length_px=24.0, color=(46, 230, 92, 245), width=3, head_len_px=9.0)
    draw.ellipse(
        (px - radius - 2, py - radius - 2, px + radius + 2, py + radius + 2),
        fill=(18, 24, 20, 235),
    )
    draw.ellipse(
        (px - radius, py - radius, px + radius, py + radius),
        fill=(46, 230, 92, 255),
        outline=(255, 255, 255, 255),
        width=2,
    )


def _draw_end_marker(
    draw: ImageDraw.ImageDraw,
    px: float,
    py: float,
    heading_deg_cw: float,
    rgb: tuple[int, int, int],
    radius: float = 7.5,
) -> None:
    rgba = (rgb[0], rgb[1], rgb[2], 245)
    _draw_arrow(draw, px, py, heading_deg_cw, length_px=26.0, color=rgba, width=3, head_len_px=10.0)
    draw.ellipse(
        (px - radius - 2, py - radius - 2, px + radius + 2, py + radius + 2),
        fill=(18, 20, 26, 235),
    )
    draw.ellipse(
        (px - radius, py - radius, px + radius, py + radius),
        fill=rgba,
        outline=(255, 255, 255, 255),
        width=2,
    )
    inner = max(2.0, radius * 0.35)
    draw.ellipse(
        (px - inner, py - inner, px + inner, py + inner),
        fill=(18, 20, 26, 255),
    )


def _resample_trajectory(
    pts: list[tuple[float, float, float | None]],
    n_samples: int = 120,
) -> np.ndarray:
    """Resamples a trajectory uniformly by normalized arc index into shape (n_samples, 2)."""
    arr = np.array([[p[0], p[1]] for p in pts], dtype=np.float64)
    if len(arr) == 1:
        return np.repeat(arr, n_samples, axis=0)
    seg = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    s = np.concatenate(([0.0], np.cumsum(seg)))
    total = float(s[-1])
    if total < 1e-9:
        u_src = np.linspace(0.0, 1.0, len(arr))
    else:
        u_src = s / total
    u_dst = np.linspace(0.0, 1.0, n_samples)
    xs = np.interp(u_dst, u_src, arr[:, 0])
    ys = np.interp(u_dst, u_src, arr[:, 1])
    return np.column_stack((xs, ys))


def _normalize_mission_points(
    mission_points: Any,
) -> list[tuple[str, float, float, int | None, bool | None]]:
    """Normalizes mission point overlays into (label, x_m, y_m, points, scored)."""
    if not mission_points:
        return []
    out: list[tuple[str, float, float, int | None, bool | None]] = []
    if isinstance(mission_points, Mapping):
        for key, val in mission_points.items():
            label = str(key)
            if isinstance(val, Mapping):
                x = float(val.get("x_m", val.get("x", 0.0)))
                y = float(val.get("y_m", val.get("y", 0.0)))
                pts = val.get("points")
                scored = val.get("scored")
                if scored is None and pts is not None:
                    scored = int(pts) > 0
                out.append((str(val.get("label", label)), x, y, int(pts) if pts is not None else None, scored))
            elif isinstance(val, (tuple, list)) and len(val) >= 2:
                x, y = float(val[0]), float(val[1])
                pts = int(val[2]) if len(val) >= 3 and isinstance(val[2], (int, float)) else None
                scored = (pts > 0) if pts is not None else None
                out.append((label, x, y, pts, scored))
    else:
        for idx, item in enumerate(mission_points):
            if isinstance(item, Mapping):
                x = float(item.get("x_m", item.get("x", 0.0)))
                y = float(item.get("y_m", item.get("y", 0.0)))
                label = str(item.get("label", item.get("mission_id", f"P{idx + 1}")))
                pts = item.get("points")
                scored = item.get("scored")
                if scored is None and pts is not None:
                    scored = int(pts) > 0
                out.append((label, x, y, int(pts) if pts is not None else None, scored))
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                x, y = float(item[0]), float(item[1])
                label = str(item[2]) if len(item) >= 3 else f"P{idx + 1}"
                out.append((label, x, y, None, None))
    return out


def _draw_mission_points(
    draw: ImageDraw.ImageDraw,
    mission_points: Any,
    img_w: int,
    img_h: int,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> None:
    items = _normalize_mission_points(mission_points)
    for label, x_m, y_m, pts, scored in items:
        px, py = world_to_pixel(x_m, y_m, img_w, img_h)
        if scored is True:
            accent = (56, 239, 125, 250)
        elif scored is False:
            accent = (255, 99, 71, 245)
        else:
            accent = (255, 215, 64, 245)

        r = 8.0
        draw.ellipse((px - r - 2, py - r - 2, px + r + 2, py + r + 2), fill=(15, 18, 24, 210))
        draw.ellipse((px - r, py - r, px + r, py + r), outline=accent, width=2)
        draw.line([(px - r - 3, py), (px + r + 3, py)], fill=accent, width=1)
        draw.line([(px, py - r - 3), (px, py + r + 3)], fill=accent, width=1)
        draw.ellipse((px - 2.5, py - 2.5, px + 2.5, py + 2.5), fill=accent)

        text = f"{label} ({pts}pt)" if pts is not None else label
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        tx = min(max(6.0, px + 11.0), img_w - tw - 12.0)
        ty = min(max(6.0, py - th / 2.0 - 2.0), img_h - th - 10.0)
        draw.rounded_rectangle(
            (tx - 4, ty - 2, tx + tw + 4, ty + th + 3),
            radius=4,
            fill=(15, 18, 26, 215),
            outline=accent,
            width=1,
        )
        draw.text((tx, ty), text, fill=(248, 250, 252, 255), font=font)


def _draw_scale_bar(
    draw: ImageDraw.ImageDraw,
    img_w: int,
    img_h: int,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> None:
    """Draws an exact 20 cm (200 mm) scale bar in the bottom-left corner."""
    bar_px = (0.200 / MAT_LENGTH_M) * (img_w - 1)
    x0 = 18.0
    y0 = img_h - 26.0
    draw.rounded_rectangle(
        (x0 - 8, y0 - 18, x0 + bar_px + 14, y0 + 14),
        radius=5,
        fill=(15, 18, 26, 200),
    )
    draw.line([(x0, y0), (x0 + bar_px, y0)], fill=(255, 255, 255, 245), width=3)
    draw.line([(x0, y0 - 5), (x0, y0 + 5)], fill=(255, 255, 255, 245), width=2)
    draw.line([(x0 + bar_px, y0 - 5), (x0 + bar_px, y0 + 5)], fill=(255, 255, 255, 245), width=2)
    draw.text((x0 + 4, y0 - 15), "20 cm (200 mm)", fill=(245, 247, 250, 255), font=font)


def _draw_legend(
    draw: ImageDraw.ImageDraw,
    entries: list[tuple[str, tuple[int, int, int]]],
    title: str | None,
    subtitle: str | None,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> None:
    lines: list[tuple[str, tuple[int, int, int] | None]] = []
    if title:
        lines.append((title, None))
    if subtitle:
        lines.append((subtitle, None))
    for lbl, rgb in entries[:8]:
        lines.append((lbl, rgb))
    if len(entries) > 8:
        lines.append((f"... +{len(entries) - 8} more paths", None))

    if not lines:
        return

    line_h = 16
    max_w = 0
    for txt, col in lines:
        bbox = draw.textbbox((0, 0), txt, font=font)
        w = (bbox[2] - bbox[0]) + (20 if col is not None else 0)
        max_w = max(max_w, w)

    pad = 10
    x0, y0 = 14, 14
    box_w = max_w + pad * 2 + 6
    box_h = len(lines) * line_h + pad * 2
    draw.rounded_rectangle(
        (x0, y0, x0 + box_w, y0 + box_h),
        radius=6,
        fill=(15, 18, 26, 210),
        outline=(210, 220, 235, 150),
        width=1,
    )

    cy = y0 + pad
    for txt, col in lines:
        tx = x0 + pad
        if col is not None:
            draw.rectangle((tx, cy + 3, tx + 12, cy + 11), fill=(*col, 255), outline=(255, 255, 255, 220))
            tx += 18
        draw.text((tx, cy), txt, fill=(248, 250, 252, 255), font=font)
        cy += line_h


def render_trajectory_overlay(
    trajectories: Any,
    out_path: Path | str,
    mat_path: Path | str = MAT_COLOR_PATH,
    mission_points: Any | None = None,
    *,
    title: str | None = None,
    monte_carlo: bool | None = None,
    show_legend: bool = True,
    show_scale_bar: bool = True,
    line_width: int = 3,
) -> Path:
    """Renders one or many simulated robot trajectories directly onto the BIOGLOW mat PNG.

    Uses exact mm-to-pixel alignment (`MAT_X_MIN_M = 0.181`, `MAT_LENGTH_M = 2.000`,
    `MAT_WIDTH_M = 1.143`) and preserves the exact dimensions of `mat_path`.

    Parameters
    ----------
    trajectories:
        A single trajectory (sequence of `(t, x, y, h)`, `(x, y, h)`, or `(x, y)`),
        a sequence of trajectories (e.g. Monte Carlo batch), or a `{label: trajectory}` dict.
    out_path:
        Destination PNG file path.
    mat_path:
        Background BIOGLOW mat image (defaults to `MAT_COLOR_PATH`).
    mission_points:
        Optional mission markers as `{label: (x_m, y_m)}`, `{label: (x_m, y_m, points)}`,
        `{label: {"x_m": ..., "y_m": ..., "points": ...}}`, or list of `(x_m, y_m[, label])`.
    title:
        Optional header title shown in the legend box.
    monte_carlo:
        Force Monte Carlo cloud rendering (semi-transparent paths + highlighted mean path +
        end-pose 1-sigma dispersion ellipse). Auto-enabled when more than 6 trajectories are given.
    """
    base_img = Image.open(Path(mat_path)).convert("RGBA")
    img_w, img_h = base_img.size
    overlay = Image.new("RGBA", (img_w, img_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    font = ImageFont.load_default()

    norm_trajs = _normalize_trajectories(trajectories)
    is_mc = bool(monte_carlo) if monte_carlo is not None else (len(norm_trajs) > 6)

    legend_entries: list[tuple[str, tuple[int, int, int]]] = []
    subtitle: str | None = None

    if is_mc and norm_trajs:
        # Monte Carlo cloud: translucent individual runs + end scatter + bold mean trajectory
        cloud_rgba = (0, 229, 255, 78)
        end_dot_rgba = (255, 110, 160, 155)
        resampled_paths: list[np.ndarray] = []
        end_xy: list[tuple[float, float]] = []

        for _, pts in norm_trajs:
            px_pts = [world_to_pixel(p[0], p[1], img_w, img_h) for p in pts]
            if len(px_pts) >= 2:
                draw.line(px_pts, fill=cloud_rgba, width=max(1, line_width - 1))
            ex, ey = px_pts[-1]
            draw.ellipse((ex - 3.5, ey - 3.5, ex + 3.5, ey + 3.5), fill=end_dot_rgba)
            resampled_paths.append(_resample_trajectory(pts, n_samples=120))
            end_xy.append((pts[-1][0], pts[-1][1]))

        mean_path = np.mean(np.stack(resampled_paths, axis=0), axis=0)
        mean_xyh: list[tuple[float, float, float | None]] = [(float(x), float(y), None) for x, y in mean_path]
        mean_px = [world_to_pixel(x, y, img_w, img_h) for x, y in mean_path]

        if len(mean_px) >= 2:
            draw.line(mean_px, fill=(15, 18, 26, 220), width=line_width + 3)
            draw.line(mean_px, fill=(255, 234, 0, 250), width=line_width + 1)

        # Circular mean start/end headings
        start_hs = np.deg2rad([_estimate_heading_deg(pts, 0) for _, pts in norm_trajs])
        end_hs = np.deg2rad([_estimate_heading_deg(pts, len(pts) - 1) for _, pts in norm_trajs])
        mean_start_h = float(np.rad2deg(np.arctan2(np.sin(start_hs).mean(), np.cos(start_hs).mean())))
        mean_end_h = float(np.rad2deg(np.arctan2(np.sin(end_hs).mean(), np.cos(end_hs).mean())))

        _draw_start_marker(draw, mean_px[0][0], mean_px[0][1], mean_start_h)
        _draw_end_marker(draw, mean_px[-1][0], mean_px[-1][1], mean_end_h, rgb=(255, 234, 0))

        # 1-sigma end dispersion ellipse
        end_arr = np.array(end_xy, dtype=np.float64)
        std_x_m = float(end_arr[:, 0].std())
        std_y_m = float(end_arr[:, 1].std())
        rx_px = max(3.0, (std_x_m / MAT_LENGTH_M) * (img_w - 1))
        ry_px = max(3.0, (std_y_m / MAT_WIDTH_M) * (img_h - 1))
        mx, my = world_to_pixel(float(end_arr[:, 0].mean()), float(end_arr[:, 1].mean()), img_w, img_h)
        if std_x_m > 1e-5 or std_y_m > 1e-5:
            draw.ellipse(
                (mx - rx_px, my - ry_px, mx + rx_px, my + ry_px),
                outline=(255, 110, 160, 235),
                width=2,
            )

        subtitle = f"Monte Carlo cloud ({len(norm_trajs)} runs) | end 1-sigma: ±{std_x_m*1000:.1f}x, ±{std_y_m*1000:.1f}y mm"
        legend_entries = [
            ("Individual paths", (0, 229, 255)),
            ("Mean path", (255, 234, 0)),
            ("Start pose", (46, 230, 92)),
            ("End scatter / 1-sigma", (255, 110, 160)),
        ]
    else:
        for idx, (label, pts) in enumerate(norm_trajs):
            rgb = TRAJECTORY_PALETTE[idx % len(TRAJECTORY_PALETTE)]
            px_pts = [world_to_pixel(p[0], p[1], img_w, img_h) for p in pts]
            if len(px_pts) >= 2:
                # Subtle dark casing + vivid trajectory line
                draw.line(px_pts, fill=(15, 18, 26, 210), width=line_width + 2)
                draw.line(px_pts, fill=(*rgb, 240), width=line_width)

                # Intermediate heading arrows along longer paths
                n_pts = len(pts)
                if n_pts >= 8:
                    stride = max(4, n_pts // 5)
                    for k in range(stride, n_pts - 2, stride):
                        hk = _estimate_heading_deg(pts, k)
                        _draw_arrow(
                            draw,
                            px_pts[k][0],
                            px_pts[k][1],
                            hk,
                            length_px=13.0,
                            color=(*rgb, 225),
                            width=2,
                            head_len_px=7.0,
                        )

            h_start = _estimate_heading_deg(pts, 0)
            h_end = _estimate_heading_deg(pts, len(pts) - 1)
            _draw_start_marker(draw, px_pts[0][0], px_pts[0][1], h_start)
            _draw_end_marker(draw, px_pts[-1][0], px_pts[-1][1], h_end, rgb=rgb)
            legend_entries.append((label, rgb))

    if mission_points is not None:
        _draw_mission_points(draw, mission_points, img_w, img_h, font)

    if show_scale_bar:
        _draw_scale_bar(draw, img_w, img_h, font)

    if show_legend and (legend_entries or title):
        _draw_legend(draw, legend_entries, title=title, subtitle=subtitle, font=font)

    composed = Image.alpha_composite(base_img, overlay).convert("RGB")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    composed.save(out, format="PNG")
    return out

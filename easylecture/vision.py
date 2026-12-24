"""Model-free fixed-camera board measurements. No generated/inpainted pixels."""
from collections import OrderedDict
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import math
import threading

import cv2
import numpy as np

_K3 = np.ones((3, 3), np.uint8)
_K5 = np.ones((5, 5), np.uint8)
_K9 = np.ones((9, 9), np.uint8)
_K13 = np.ones((13, 13), np.uint8)
_K25 = np.ones((25, 25), np.uint8)
_ELLIPSE15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
_THREAD_LOCAL = threading.local()
_ORB_CACHE_LIMIT = 8


def _orb_state():
    state = getattr(_THREAD_LOCAL, "orb_state", None)
    if state is None:
        state = {
            "detector": cv2.ORB_create(nfeatures=1800, fastThreshold=7, edgeThreshold=8, patchSize=21),
            "matcher": cv2.BFMatcher(cv2.NORM_HAMMING),
            "cache": OrderedDict(),
        }
        _THREAD_LOCAL.orb_state = state
    return state


def _channel_max_absdiff(a, b):
    diff = cv2.absdiff(a, b)
    return np.maximum(np.maximum(diff[:, :, 0], diff[:, :, 1]), diff[:, :, 2])


@dataclass
class Config:
    sample_seconds: float = 0.5
    analysis_width: int = 640
    board: str = "auto"
    roi: tuple = (0.0, 0.0, 1.0, 1.0)
    confirm: int = 2
    change_pixels: int = 35
    change_fraction: float = 0.001
    cut_fraction: float = 0.65
    tile_size: int = 32
    reconstruction: bool = True

    def validate(self):
        if not 0.05 <= self.sample_seconds <= 10:
            raise ValueError("sample_seconds 범위는 0.05~10초입니다")
        if not 160 <= self.analysis_width <= 1280 or not 1 <= self.confirm <= 10:
            raise ValueError("분석 해상도 또는 확인 횟수가 범위를 벗어났습니다")
        if self.board not in ("auto", "blackboard", "whiteboard"):
            raise ValueError("board는 auto/blackboard/whiteboard입니다")
        if len(self.roi) != 4:
            raise ValueError("ROI는 정규화된 x,y,w,h이며 영상 안에 있어야 합니다")
        x, y, w, h = self.roi
        if not all(math.isfinite(v) for v in (x, y, w, h)) or x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > 1 or y + h > 1:
            raise ValueError("ROI는 정규화된 x,y,w,h이며 영상 안에 있어야 합니다")
        return self

    def json(self):
        return asdict(self)


def crop(image, roi):
    h, w = image.shape[:2]
    x, y, rw, rh = roi
    return image[int(y*h):max(int((y+rh)*h), int(y*h)+1),
                 int(x*w):max(int((x+rw)*w), int(x*w)+1)]


def small(image, config):
    a = crop(image, config.roi)
    width = min(config.analysis_width, a.shape[1])
    return cv2.resize(a, (width, max(1, round(a.shape[0]*width/a.shape[1]))), interpolation=cv2.INTER_AREA)


@lru_cache(maxsize=8)
def _surface_basis(h, w):
    yy, xx = np.mgrid[:h, :w].astype("float32")
    xx, yy = 2*xx/w-1, 2*yy/h-1
    return np.stack((xx*0+1, xx, yy, xx*yy, xx*xx, yy*yy), axis=-1)


@lru_cache(maxsize=8)
def _tile_geometry(h, w):
    ny, nx = h // 32, w // 32
    points = []
    full_idx, right_idx, bottom_idx, corner_idx = [], [], [], []
    idx = 0
    for y in range(0, h, 32):
        bh = min(32, h - y)
        for x in range(0, w, 32):
            bw = min(32, w - x)
            points.append((2 * (x + bw / 2) / w - 1, 2 * (y + bh / 2) / h - 1))
            if bh == 32 and bw == 32:
                full_idx.append(idx)
            elif bh == 32:
                right_idx.append(idx)
            elif bw == 32:
                bottom_idx.append(idx)
            else:
                corner_idx.append(idx)
            idx += 1
    px, py = np.asarray(points).T
    basis = np.stack((px * 0 + 1, px, py, px * py, px * px, py * py), axis=-1)
    return (
        basis,
        ny,
        nx,
        np.asarray(full_idx, dtype=np.intp) if full_idx else None,
        np.asarray(right_idx, dtype=np.intp) if right_idx else None,
        np.asarray(bottom_idx, dtype=np.intp) if bottom_idx else None,
        np.asarray(corner_idx, dtype=np.intp) if corner_idx else None,
    )


def _batch_tile_colors(rgb_tiles, g_tiles, percentiles):
    lo, hi = np.percentile(g_tiles, percentiles, axis=1)
    mask = (g_tiles >= lo[:, None]) & (g_tiles <= hi[:, None])
    count = mask.sum(axis=1)
    n_tiles = len(count)
    vals = rgb_tiles[mask]
    row_base = np.repeat(np.arange(n_tiles, dtype=np.int32) * 768, count)[:, None] + np.array([0, 256, 512], dtype=np.int32)
    hist = np.bincount((row_base + vals).ravel(), minlength=n_tiles * 768).reshape(n_tiles, 3, 256)
    cdf = np.cumsum(hist, axis=2)
    safe_count = np.maximum(count, 1)
    lo_t = ((safe_count - 1) // 2)[:, None, None] + 1
    hi_t = (safe_count // 2)[:, None, None] + 1
    return 0.5 * (np.argmax(cdf >= lo_t, axis=2) + np.argmax(cdf >= hi_t, axis=2))


def _fit_tile_colors(image, gray, polarity):
    h, w = image.shape[:2]
    basis, ny, nx, full_idx, right_idx, bottom_idx, corner_idx = _tile_geometry(h, w)
    percentiles = (60, 90) if polarity == "whiteboard" else (10, 40)
    colors = np.empty((len(basis), 3), dtype=np.float64)
    yh, xw = ny * 32, nx * 32
    if full_idx is not None:
        rgb_t = image[:yh, :xw].reshape(ny, 32, nx, 32, 3).transpose(0, 2, 1, 3, 4).reshape(ny * nx, 1024, 3)
        g_t = gray[:yh, :xw].reshape(ny, 32, nx, 32).transpose(0, 2, 1, 3).reshape(ny * nx, 1024)
        colors[full_idx] = _batch_tile_colors(rgb_t, g_t, percentiles)
    if right_idx is not None:
        rw = w - xw
        colors[right_idx] = _batch_tile_colors(
            image[:yh, xw:].reshape(ny, 32 * rw, 3),
            gray[:yh, xw:].reshape(ny, 32 * rw),
            percentiles,
        )
    if bottom_idx is not None:
        bh = h - yh
        rgb_t = image[yh:, :xw].reshape(bh, nx, 32, 3).transpose(1, 0, 2, 3).reshape(nx, bh * 32, 3)
        g_t = gray[yh:, :xw].reshape(bh, nx, 32).transpose(1, 0, 2).reshape(nx, bh * 32)
        colors[bottom_idx] = _batch_tile_colors(rgb_t, g_t, percentiles)
    if corner_idx is not None:
        colors[corner_idx] = _batch_tile_colors(
            image[yh:, xw:].reshape(1, -1, 3),
            gray[yh:, xw:].reshape(1, -1),
            percentiles,
        )
    return basis, colors


def _fit_surface_model(image, gray, polarity):
    h, w = image.shape[:2]
    basis, colors = _fit_tile_colors(image, gray, polarity)
    # Board illumination can vary smoothly, but a lecturer's clothing must not
    # become the illumination model. Use robust tile chromaticity and a soft
    # brightness prior before fitting, rather than fitting the actor first.
    chroma = colors - colors.mean(axis=1, keepdims=True)
    dominant_chroma = np.median(chroma, axis=0)
    chroma_distance = np.max(np.abs(chroma - dominant_chroma), axis=1)
    tile_gray = colors.mean(axis=1)
    board_level = np.percentile(tile_gray, 75 if polarity == "whiteboard" else 25)
    brightness_distance = np.abs(tile_gray - board_level)
    prior = np.minimum(1, 8 / np.maximum(chroma_distance, 1)) ** 2
    prior *= np.minimum(1, 30 / np.maximum(brightness_distance, 1)) ** 2
    weights = prior.copy()
    for _ in range(5):
        fit = np.linalg.lstsq(basis * weights[:, None], colors * weights[:, None], rcond=None)[0]
        residual = (colors - basis @ fit).mean(axis=1)
        weights = prior * np.minimum(1, 10 / np.maximum(np.abs(residual), 1))
        weights[residual < -16 if polarity == "whiteboard" else residual > 16] *= .1
    return _surface_basis(h, w) @ fit.astype(np.float32)


def _surface_foreground(image, polarity=None, return_core=False, *, gray=None, dark_total=None, light_total=None, surface=None):
    """Fit a smooth illumination field, not a single board color.

    Robust coarse-cell regression excludes large departures. A color departure
    must contain a thick core: a stroke touching a person cannot flood-fill the
    entire connected writing component into the foreground mask.
    The fitted image is analysis-only and is never used as reconstructed pixels.
    """
    if gray is None:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if polarity is None:
        if dark_total is None or light_total is None:
            gray_f = gray.astype(np.float32)
            detail = gray_f - cv2.GaussianBlur(gray_f, (0, 0), 3)
            dark_total = float(np.maximum(-detail - 8, 0).sum())
            light_total = float(np.maximum(detail - 8, 0).sum())
        polarity = "whiteboard" if dark_total > light_total else "blackboard"
    if surface is None:
        surface = _fit_surface_model(image, gray, polarity)
    delta = cv2.subtract(image.astype(np.float32), surface)
    abs_delta = np.abs(delta)
    max_abs = np.maximum(np.maximum(abs_delta[:, :, 0], abs_delta[:, :, 1]), abs_delta[:, :, 2])
    departure = (max_abs > 35).astype(np.uint8)
    filled = cv2.morphologyEx(departure, cv2.MORPH_CLOSE, _K3)
    core = cv2.morphologyEx(filled, cv2.MORPH_OPEN, _K13)
    foreground = cv2.dilate(core, _K9).astype(bool)
    # A thin forearm can be narrower than the thick foreground core. Extend
    # only substantial skin-colour components connected to existing foreground;
    # this keeps pointed hands out of the confirmed-writing accumulator.
    skin = ((delta[:, :, 2] - delta[:, :, 0] > 12) & (delta[:, :, 2] - delta[:, :, 1] > 4) & (max_abs > 20)).astype(np.uint8)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, _K3)
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, _K3)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(skin)
    skin_core = np.zeros_like(foreground)
    if count > 1:
        neighbourhood = cv2.dilate(foreground.astype(np.uint8), _K25) > 0
        keep = []
        for i in range(1, count):
            if stats[i, cv2.CC_STAT_AREA] >= 20:
                x0, y0, cw, ch, _ = stats[i]
                if np.any(neighbourhood[y0:y0 + ch, x0:x0 + cw] & (labels[y0:y0 + ch, x0:x0 + cw] == i)):
                    keep.append(i)
        if keep:
            lut = np.zeros(count, dtype=bool)
            lut[keep] = True
            skin_core = lut[labels]
            foreground |= cv2.dilate(skin_core.astype(np.uint8), _K5).astype(bool)
    if return_core:
        return foreground, surface, core.astype(bool) | skin_core
    return foreground, surface


def surface_foreground(image, polarity=None, return_core=False):
    return _surface_foreground(image, polarity, return_core)


def measure_features(image, board="auto", *, _context=None):
    if _context is not None and _context.get("exact_match") and _context.get("last_measured") is not None:
        last = _context["last_measured"]
        return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in last.items()}

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float32)
    detail = gray_f - cv2.GaussianBlur(gray_f, (0, 0), 3)
    dark_map = np.maximum(-detail - 8, 0)
    light_map = np.maximum(detail - 8, 0)
    dark_total = light_total = None
    if board == "auto":
        dark_total = float(dark_map.sum())
        light_total = float(light_map.sum())
        polarity = "whiteboard" if dark_total > light_total else "blackboard"
    else:
        polarity = board

    reused_surface = None
    reused_median = None
    if _context is not None:
        bg_mask = _context.get("bg_mask")
        diff_max = _context.get("diff_max")
        if (bg_mask is not None and diff_max is not None
                and _context.get("shape") == image.shape[:2]
                and _context.get("polarity") == polarity
                and _context.get("reuse_streak", 0) < 6
                and _context.get("fg_fraction", 1.0) < 0.45):
            bg_diff = diff_max[bg_mask]
            if bg_diff.size and (bg_diff > 6).mean() < 0.002 and (diff_max > 8).mean() < 0.005:
                bg_gray_mean = float(gray[bg_mask].mean())
                if abs(bg_gray_mean - _context.get("bg_gray_mean", -1e9)) < 0.25:
                    reused_surface = _context["surface"]
                    reused_median = _context["surface_median"]
                    _context["reuse_streak"] = _context.get("reuse_streak", 0) + 1

    foreground, surface, foreground_core = _surface_foreground(
        image,
        polarity,
        return_core=True,
        gray=gray,
        dark_total=dark_total,
        light_total=light_total,
        surface=reused_surface,
    )
    surface_median = reused_median if reused_median is not None else float(np.median(surface))
    # Polarity of thin local detail survives dark exposure. Absolute brightness
    # is only a low-confidence fallback when no useful marks are visible.
    visible = ~foreground
    dark = float(dark_map[visible].sum())
    light = float(light_map[visible].sum())
    confidence = abs(dark - light) / max(1., dark + light)
    if board != "auto":
        kind = board
    elif dark + light > gray.size * .01 and confidence > .12:
        kind = "whiteboard" if dark > light else "blackboard"
    else:
        kind = "whiteboard" if surface_median > 95 else "blackboard"
        confidence = 0.
    op = cv2.MORPH_BLACKHAT if kind == "whiteboard" else cv2.MORPH_TOPHAT
    contrast = cv2.morphologyEx(gray, op, _ELLIPSE15)
    ink = (contrast > 8) & visible
    lap_raw = cv2.Laplacian(gray, cv2.CV_32F)
    lap = np.abs(lap_raw)
    sharpness = float(lap[ink].mean()) if ink.any() else 0.
    result = dict(
        ink=ink, foreground=foreground, foreground_core=foreground_core, board=kind, contrast=contrast,
        board_confidence=confidence, dark_detail=dark, light_detail=light,
        surface_median=surface_median, ink_sharpness=sharpness,
    )
    if _context is not None:
        bg_now = visible
        _context["gray"] = gray
        _context["gray_f"] = gray_f
        _context["lap_var"] = float(lap_raw.var())
        _context["last_measured"] = result
        if reused_surface is None:
            _context.update(
                shape=image.shape[:2],
                polarity=polarity,
                surface=surface,
                surface_median=surface_median,
                reuse_streak=0,
            )
            if bg_now.any():
                _context["bg_mask"] = bg_now
                _context["bg_gray_mean"] = float(gray[bg_now].mean())
                _context["fg_fraction"] = float(foreground.mean())
            else:
                _context["bg_mask"] = None
    return result


def features(image, board="auto"):
    m = measure_features(image, board)
    return m["ink"], m["foreground"], m["board"]


def _cut_score_from_diff(max_diff):
    # Diffuse change across the image; a moving lecturer usually occupies a local region.
    changed = max_diff > 45
    cells = [c.mean() for row in np.array_split(changed, 4) for c in np.array_split(row, 4, axis=1)]
    return float(changed.mean()), sum(x > 0.4 for x in cells) / 16


def cut_score(a, b):
    return _cut_score_from_diff(_channel_max_absdiff(a, b))


def _orb_features(gray_u8, foreground):
    state = _orb_state()
    gray_digest = hashlib.blake2b(np.ascontiguousarray(gray_u8), digest_size=16).digest()
    mask_digest = (
        hashlib.blake2b(np.ascontiguousarray(foreground, dtype=np.uint8), digest_size=16).digest()
        if foreground is not None
        else None
    )
    cache_key = (gray_digest, mask_digest, gray_u8.shape)
    cache = state["cache"]
    cached = cache.get(cache_key)
    if cached is not None:
        cache.move_to_end(cache_key)
        return cached
    mask = None if foreground is None else (~foreground).astype(np.uint8) * 255
    keypoints, descriptors = state["detector"].detectAndCompute(gray_u8, mask)
    pts = np.float32([kp.pt for kp in keypoints]) if keypoints else np.empty((0, 2), dtype=np.float32)
    value = (pts, descriptors)
    cache[cache_key] = value
    if len(cache) > _ORB_CACHE_LIMIT:
        cache.popitem(last=False)
    return value


def camera_evidence(a, b, foreground_a=None, foreground_b=None, *, _gray_a=None, _gray_b=None, _gray_fa=None, _gray_fb=None):
    ga_u8 = _gray_a if _gray_a is not None else cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gb_u8 = _gray_b if _gray_b is not None else cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    ga = _gray_fa if _gray_fa is not None else ga_u8.astype("float32")
    gb = _gray_fb if _gray_fb is not None else gb_u8.astype("float32")
    (dx, dy), response = cv2.phaseCorrelate(ga, gb)
    evidence = dict(phase=[float(dx), float(dy), float(response)], verified=False,
                    background_matches=0, inliers=0, reason="no_large_shift")
    if abs(dx) <= 2 and abs(dy) <= 2:
        return False, evidence
    # A moving lecturer can dominate phase correlation. Confirm a distributed
    # background transform before declaring camera motion.
    pts_a, da = _orb_features(ga_u8, foreground_a)
    pts_b, db = _orb_features(gb_u8, foreground_b)
    evidence["reason"] = "insufficient_background_geometry"
    if da is None or db is None or len(da) < 8 or len(db) < 8:
        return False, evidence
    matches = [pair[0] for pair in _orb_state()["matcher"].knnMatch(da, db, k=2)
               if len(pair) == 2 and pair[0].distance < .72*pair[1].distance]
    evidence["background_matches"] = len(matches)
    if len(matches) < 8:
        return False, evidence
    pa = pts_a[[x.queryIdx for x in matches]]
    pb = pts_b[[x.trainIdx for x in matches]]
    transform, inliers = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC,
                                                   ransacReprojThreshold=1.5, maxIters=1000)
    if transform is None:
        return False, evidence
    good = inliers.ravel().astype(bool)
    spread = np.ptp(pa[good], axis=0)/[a.shape[1], a.shape[0]]
    evidence.update(inliers=int(good.sum()), spread=spread.tolist(), transform=transform.tolist())
    if good.sum() < 10 or good.mean() < .5 or spread[0] < .3 or spread[1] < .2:
        return False, evidence
    tx, ty = transform[:, 2]
    scale = float(np.hypot(*transform[:, 0]))
    angle = float(np.degrees(np.arctan2(transform[1, 0], transform[0, 0])))
    moving = bool(abs(tx) > 2 or abs(ty) > 2 or abs(scale-1) > .01 or abs(angle) > .5)
    evidence.update(verified=True, reason="background_motion" if moving else "foreground_dominated_phase",
                    scale=scale, rotation_degrees=angle)
    return moving, evidence


def camera_shift(a, b):
    moving, evidence = camera_evidence(a, b)
    return moving, evidence["phase"]


def rank_candidates(candidates, observations, shape):
    """Rank observed readable strokes, not a count of arbitrary detected pixels."""
    sample = np.linspace(0, len(candidates)-1, min(96, len(candidates))).astype(int)
    ink_count = np.zeros(shape, np.uint16)
    visible_count = np.zeros(shape, np.uint16)
    def unpack(fid):
        ink, mask = observations[fid]
        return (np.unpackbits(ink, count=int(np.prod(shape))).reshape(shape).astype(bool),
                np.unpackbits(mask, count=int(np.prod(shape))).reshape(shape).astype(bool))
    for idx in sample:
        ink, mask = unpack(candidates[idx]["id"])
        ink_count += ink
        visible_count += ~mask
    support = (ink_count >= min(2, len(sample))) & (ink_count >= .4*visible_count)
    total = int(support.sum())
    ranked = []
    for m in candidates:
        ink, mask = unpack(m["id"])
        near = cv2.dilate(ink.astype("uint8"), _K3).astype(bool)
        readable = float((support & near & ~mask).sum()/max(1, total))
        obscured = float((support & mask).sum()/max(1, total))
        score = readable-.8*m["occlusion"]-.15*m["motion_fraction"]
        score += .005*min(1., m["ink_sharpness"]/80)
        parts = dict(score=score, readable_support_fraction=readable,
                     obscured_support_fraction=obscured, support_pixels=total,
                     foreground_fraction=m["occlusion"], motion_fraction=m["motion_fraction"],
                     ink_sharpness=m["ink_sharpness"])
        m["selection"] = parts
        ranked.append(dict(source_frame_id=m["id"], time=m["time"], **parts))
    ranked.sort(key=lambda x:(-x["score"], -x["time"]))
    return ranked


def analyze(root, frames, config, duration, *, capture_observation=None):
    """Persistent observed stroke changes form state boundaries, with pre-change preservation.

    Occluded pixels never vote for erasure. Unconfirmed transitions still get their own
    conservative state, preventing speculative cross-state compositing.
    """
    states, metrics = [], []
    previous = None
    previous_foreground = None
    previous_gray = None
    previous_gray_f = None
    observations = {}
    shape = None
    known = reference = streak = None
    pending_start = None
    state_start = scene = 0
    current_flags = set()
    feature_context = {}

    def close(end_index, end_time, why):
        nonlocal state_start, current_flags
        if end_index <= state_start:
            return
        ids = [f["id"] for f in frames[state_start:end_index]]
        candidates = metrics[state_start:end_index]
        ranking = rank_candidates(candidates, observations, shape)
        best = ranking[0]
        states.append(dict(id=f"b{len(states):05d}", scene=scene,
                           start=frames[state_start]["time"], end=end_time,
                           source_frame_ids=ids, selected_frame_id=best["source_frame_id"],
                           selection_reason="persistent_visible_strokes_foreground_and_stability",
                           selection_candidates=ranking[:5],
                           boundary_reason=why, quality_flags=sorted(current_flags),
                           transcript_ids=[]))
        for fid in ids:
            observations.pop(fid, None)
        state_start = end_index
        current_flags = set()

    for i, f in enumerate(frames):
        raw = cv2.imread(str(root / f["image"]))
        image = small(raw, config)
        if previous is not None:
            diff_max = _channel_max_absdiff(previous, image)
            exact_match = not diff_max.any()
            cut, distribution = _cut_score_from_diff(diff_max)
            motion = float((diff_max > 20).mean())
            scene_cut = cut > config.cut_fraction and distribution > .7
            feature_context["diff_max"] = diff_max
            feature_context["exact_match"] = exact_match
            if scene_cut:
                feature_context["bg_mask"] = None
        else:
            cut, distribution, motion, scene_cut = 0., 0., 0., False
            feature_context["diff_max"] = None
            feature_context["exact_match"] = False

        measured = measure_features(image, config.board, _context=feature_context)
        ink, foreground, kind = measured["ink"], measured["foreground"], measured["board"]
        gray = feature_context.pop("gray", None)
        gray_f = feature_context.pop("gray_f", None)
        lap_var = feature_context.pop("lap_var", None)
        if gray is None:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            gray_f = gray.astype(np.float32)
        if lap_var is None:
            lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        shape = ink.shape
        observations[f["id"]] = (np.packbits(ink), np.packbits(foreground))
        if capture_observation is not None:
            capture_observation(i, *observations[f["id"]], measured["ink_sharpness"], shape)
        moving, camera = (
            camera_evidence(
                previous, image, previous_foreground, foreground,
                _gray_a=previous_gray, _gray_b=gray, _gray_fa=previous_gray_f, _gray_fb=gray_f,
            )
            if previous is not None
            else (False, dict(phase=[0, 0, 1], verified=True, reason="initial"))
        )
        m = dict(id=f["id"], time=f["time"], occlusion=float(foreground.mean()),
                 sharpness=lap_var,
                 ink_pixels=int(ink.sum()), cut=cut, shift=camera["phase"], camera=camera, board=kind,
                 board_confidence=measured["board_confidence"], dark_detail=measured["dark_detail"],
                 light_detail=measured["light_detail"], surface_median=measured["surface_median"],
                 ink_sharpness=measured["ink_sharpness"], motion_fraction=motion,
                 additions=0, removals=0, event="none")
        metrics.append(m)
        if scene_cut or moving:
            if pending_start is not None and pending_start > state_start:
                close(pending_start, frames[pending_start]["time"], "uncertain_transition")
                current_flags.add("unconfirmed_change")
            close(i, f["time"], "camera_motion" if moving and not scene_cut else "scene_cut")
            scene += 1
            known = reference = streak = None
            pending_start = None
            if moving and not scene_cut:
                current_flags.add("camera_motion_reconstruction_disabled")
            m["event"] = "scene_cut" if scene_cut else "camera_motion"
            feature_context["bg_mask"] = None
        if reference is None:
            reference = ink.copy()
            known = ~foreground
            streak = np.zeros(ink.shape, np.uint16)
        else:
            visible = ~foreground
            newly_known = visible & ~known
            reference[newly_known] = ink[newly_known]
            known |= visible
            # One analysis pixel of edge jitter is common after video compression.
            # Count genuinely new/disappeared strokes, rather than shifted boundaries.
            near_reference = cv2.dilate(reference.astype("uint8"), _K3).astype(bool)
            near_ink = cv2.dilate(ink.astype("uint8"), _K3).astype(bool)
            disagreement = visible & known & ((ink & ~near_reference) | (reference & ~near_ink))
            streak = np.where(disagreement, streak + 1, 0).astype(np.uint16)
            persistent = streak >= config.confirm
            adds = int((persistent & ink).sum())
            removes = int((persistent & ~ink).sum())
            m.update(additions=adds, removals=removes)
            threshold = max(config.change_pixels, int(ink.size * config.change_fraction))
            if disagreement.sum() >= threshold and pending_start is None:
                pending_start = i
            if adds + removes >= threshold:
                # Confirmed pixels have a measured consecutive onset. An old,
                # unrelated pending fluctuation must not backdate this boundary.
                boundary = max(state_start, i-config.confirm+1)
                why = "erasure_or_revision" if removes >= threshold else "writing_progress"
                close(boundary, frames[boundary]["time"], why)
                reference[visible] = ink[visible]
                streak[:] = 0
                pending_start = None
                m["event"] = why
            elif pending_start is not None and not disagreement.any():
                # Short-lived writing is retained even if it never became persistent.
                close(pending_start, frames[pending_start]["time"], "transient_change")
                current_flags.add("unconfirmed_change")
                close(i, f["time"], "transient_return")
                pending_start = None
        if foreground.mean() > .03:
            current_flags.add("foreground_heuristic")
        previous = image
        previous_foreground = foreground
        previous_gray = gray
        previous_gray_f = gray_f
    if pending_start is not None and pending_start > state_start:
        close(pending_start, frames[pending_start]["time"], "unconfirmed_change")
        current_flags.add("unconfirmed_change")
    close(len(frames), duration, "end_of_video")
    return dict(states=states, metrics=metrics)

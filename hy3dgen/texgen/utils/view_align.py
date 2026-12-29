"""Bend a drawn side view so that it lies on the model.

A drawn side view and the generated shape agree on the design, not on the exact proportions: an ear piece
can sit a few percent off. ``align`` first matches the outlines row by row, then looks for the remaining
offset of inner details by matching drawn lines, with their direction, against the edges of the relief.
"""
import cv2
import numpy as np


def _smooth_rows(a, ok, sigma):
    """Gaussian smoothing over rows that ignores missing ones."""
    k = 2 * int(3 * sigma) + 1
    g = cv2.getGaussianKernel(k, sigma).ravel()
    w = np.convolve(np.pad(ok.astype(float), k // 2, mode='edge'), g, 'valid')
    s = np.convolve(np.pad(np.where(ok, a, 0.0), k // 2, mode='edge'), g, 'valid')
    return s / np.maximum(w, 1e-6)


def _outline(mask):
    ok = mask.any(1)
    return np.where(ok, mask.argmax(1), 0), np.where(ok, mask.shape[1] - 1 - mask[:, ::-1].argmax(1), 0), ok


def _lines(img, mask):
    """Line strength inside the figure as two maps, cos and sin of twice the line angle."""
    s = mask.shape[0] / 1600
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.5 * s)
    gx, gy = cv2.Sobel(img, cv2.CV_32F, 1, 0), cv2.Sobel(img, cv2.CV_32F, 0, 1)
    a, b, c = (gx ** 2).sum(2), (gy ** 2).sum(2), (gx * gy).sum(2)
    # the outline itself is matched already
    core = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8), borderValue=0) > 0
    m = np.sqrt(a + b) * core
    top = max(float(np.percentile(m[core], 92)), 1e-6) if core.any() else 1.0
    g = np.clip(m / top, 0, 1) / np.maximum(a + b, 1e-9)
    return [cv2.GaussianBlur(q * g, (0, 0), 5 * s) for q in (a - b, 2 * c)]


def _offset(art, relief, box, r):
    """Shift (dx, dy) from the relief to the drawing inside ``box``, its score and the score of no shift."""
    x0, y0, x1, y1 = box
    num = energy = own = 0
    for p, q in zip(art, relief):
        p, q = p[y0 - r:y1 + r, x0 - r:x1 + r], q[y0:y1, x0:x1]
        num = num + cv2.matchTemplate(p, q, cv2.TM_CCORR)
        energy = energy + cv2.matchTemplate(p * p, np.ones_like(q), cv2.TM_CCORR)
        own += float((q * q).sum())
    score = num / np.sqrt(np.maximum(energy * own, 1e-9))
    y, x = np.unravel_index(score.argmax(), score.shape)
    return int(x) - r, int(y) - r, float(score[y, x]), float(score[r, r])


def align(rgba, normals, mask, boxes=(), reach=0.0275, rows=None):
    """Resample map (map_x, map_y), float32: model pixel -> picture pixel, both on the model's pixel grid.

    ``rgba`` is the picture stretched to the model's bounding box, ``normals`` (H,W,3) and ``mask`` a render of
    the model from the same side. ``boxes``: (x0, y0, x1, y1) of details to fit on their own. ``rows`` (H,) says
    how far each row may follow the outline: arms and hair hide the body's own outline, so only the head should.
    """
    h, w = mask.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    al, ar, aok = _outline(rgba[..., 3] > 128)
    ml, mr, mok = _outline(mask)
    ok = aok & mok & (ar - al > 4) & (mr - ml > 4)
    if ok.sum() < 0.5 * h:
        return xx, yy
    cap = 0.04 * h  # a strand present in only one of the two must not drag the rest along
    dl, dr = (_smooth_rows(np.clip(a - m, -cap, cap), ok, 0.012 * h) for a, m in ((al, ml), (ar, mr)))
    if rows is not None:
        dl, dr = dl * rows, dr * rows
    t = np.clip((xx - ml[:, None]) / np.maximum(mr - ml, 1)[:, None], 0, 1)
    map_x, map_y = (xx + (1 - t) * dl[:, None] + t * dr[:, None]).astype(np.float32), yy.copy()

    r = int(round(reach * h))
    drawn = cv2.remap(rgba, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    art, relief = _lines(drawn[..., :3], mask), _lines(normals, mask)
    for x0, y0, x1, y1 in boxes:
        x0, y0, x1, y1 = max(int(x0), r), max(int(y0), r), min(int(x1), w - r), min(int(y1), h - r)
        if x1 - x0 < r or y1 - y0 < r:
            continue
        dx, dy, best, now = _offset(art, relief, (x0, y0, x1, y1), r)
        # unclear, no better than leaving it, or still rising at the end of the reach: no reason to move
        if best < 0.35 or best < now + 0.05 or max(abs(dx), abs(dy)) >= r:
            continue
        # full shift on the detail, fading to nothing around it
        ex = np.maximum(np.maximum(x0 - xx, xx - x1), 0) / (0.6 * (x1 - x0))
        ey = np.maximum(np.maximum(y0 - yy, yy - y1), 0) / (0.6 * (y1 - y0))
        fade = np.clip(1 - np.hypot(ex, ey), 0, 1)
        fade = fade * fade * (3 - 2 * fade)
        sx, sy = (xx + fade * dx).astype(np.float32), (yy + fade * dy).astype(np.float32)
        map_x, map_y = (cv2.remap(m, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                        for m in (map_x, map_y))
    return map_x, map_y


def fit_side_view(rgba, verts, faces, normals, region=None, height=1600):
    """The picture, cropped to the figure, bent onto the model. ``verts`` and ``normals`` are turned to the view.

    ``region``: (centre, radius) of the face, turned as well; the piece over the ear is fitted on its own.
    """
    import custom_rasterizer as cr
    import torch
    lo, hi = verts.min(0), verts.max(0)
    size = np.maximum(hi - lo, 1e-6)
    h, w = height, int(np.clip(round(height * size[0] / size[1]), 8, 4 * height))
    p = (verts - (lo + hi) / 2) / (size / 2)
    pos = torch.from_numpy(np.c_[p[:, 0], -p[:, 1], -p[:, 2] * 0.9, np.ones(len(p))].astype(np.float32))[None]
    tri = torch.from_numpy(faces.astype(np.int32))
    idx, bary = cr.rasterize(pos, tri, (h, w))
    relief = cr.interpolate(torch.from_numpy(normals.astype(np.float32))[None], idx, bary, tri)[0].numpy()
    boxes, rows = [], None
    if region is not None:
        c, rad = region
        k = h / size[1]
        x, y, q = (c[0] - lo[0]) * k, (hi[1] - c[1]) * k, rad * k
        rows = np.clip((y + 1.1 * q - np.arange(h)) / (0.4 * q), 0, 1)  # down to the chin
        # left and right pictures face opposite edges; the ear is on the far side of the face centre
        ear = x + q if c[0] < (lo[0] + hi[0]) / 2 else x - q
        boxes.append((ear - 0.45 * q, y - 0.42 * q, ear + 0.45 * q, y + 0.42 * q))
    flat = cv2.resize(rgba, (w, h), interpolation=cv2.INTER_AREA)
    mx, my = align(flat, relief, idx.numpy() > 0, boxes, rows=rows)
    oh, ow = rgba.shape[:2]
    mx, my = (cv2.resize(m, (ow, oh), interpolation=cv2.INTER_LINEAR) * s for m, s in ((mx, ow / w), (my, oh / h)))
    return cv2.remap(rgba, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)

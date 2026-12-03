"""Prefix-only, color-aware feedback for protected MPM scene refinement.

Color masks are approximate observations, not instance segmentation. Contact
feedback is a bounding-box proximity surrogate, not measured contact force.
"""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import numpy as np
import feedback
from PIL import Image


def color_masks(frames, colors):
    rgb = frames.astype(np.float32)
    palette = np.array([tuple(int(c[i:i+2], 16) for i in (1, 3, 5)) for c in colors], dtype=np.float32)
    if not len(palette):
        return np.zeros((len(frames), 0, *frames.shape[1:3]), dtype=bool)
    # Uniquely assign only pixels reasonably close to a given public color.
    distances = ((rgb[:, :, :, None, :] - palette[None, None, None, :, :]) ** 2).sum(axis=-1)
    closest = distances.argmin(axis=-1)
    distance = distances.min(axis=-1)
    foreground = rgb.max(axis=-1) > 45
    return np.stack([(closest == k) & (distance < 110 ** 2) & foreground for k in range(len(colors))], axis=1)


def bbox_gap(a, b):
    ay, ax = np.nonzero(a)
    by, bx = np.nonzero(b)
    if len(ax) < 8 or len(bx) < 8:
        return None
    # Robust bounds reduce JPEG artifacts and isolated scattered particles.
    ax0, ax1 = np.percentile(ax, [2, 98]); ay0, ay1 = np.percentile(ay, [2, 98])
    bx0, bx1 = np.percentile(bx, [2, 98]); by0, by1 = np.percentile(by, [2, 98])
    dx = max(0.0, ax0 - bx1, bx0 - ax1)
    dy = max(0.0, ay0 - by1, by0 - ay1)
    return float(np.hypot(dx / a.shape[1], dy / a.shape[0]))


def paired_iou(a, b):
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / union) if union else None


@dataclass
class Comparison:
    base: object
    colors: list
    obs_masks: np.ndarray
    sim_masks: np.ndarray

    @property
    def iou(self):
        return self.base.iou

    def object_losses(self, positions):
        out = []
        for k, color in enumerate(self.colors):
            scores = [paired_iou(self.obs_masks[p, k], self.sim_masks[p, k]) for p in positions]
            scores = [s for s in scores if s is not None]
            if scores:
                out.append((color, 1.0 - float(np.mean(scores))))
        return out

    def contact_loss(self, positions):
        errors = []
        for p in positions:
            for a, b in itertools.combinations(range(len(self.colors)), 2):
                observed = bbox_gap(self.obs_masks[p, a], self.obs_masks[p, b])
                simulated = bbox_gap(self.sim_masks[p, a], self.sim_masks[p, b])
                if observed is not None:
                    # A visible observed pair must not disappear from the score
                    # just because either simulated object is absent.
                    errors.append(1.0 if simulated is None else min(1.0, abs(observed - simulated) / 0.2))
        return float(np.mean(errors)) if errors else None

    def loss(self, stage):
        foreground = self.base.loss(stage)
        objects = self.object_losses(stage.positions)
        if not objects:
            return foreground
        color_loss = float(np.mean([item[1] for item in objects]))
        contact = self.contact_loss(stage.positions) if stage.name in ("contact", "dynamics") else None
        if contact is None:
            return 0.5 * foreground + 0.5 * color_loss
        return 0.35 * foreground + 0.45 * color_loss + 0.20 * contact


def compare(observed, simulated, indices, colors):
    unique = list(dict.fromkeys(c.lower() for c in colors))
    return Comparison(feedback.compare(observed, simulated, indices), unique,
                      color_masks(observed, unique), color_masks(simulated[indices], unique))


def interaction_crop(observed, simulated, colors, label):
    """Zoom the shared region containing the observed/simulated colored bodies."""
    if len(set(colors)) < 2:
        return None
    masks = color_masks(np.stack([observed, simulated]), list(dict.fromkeys(colors)))
    ys, xs = np.nonzero(masks.any(axis=(0, 1)))
    if len(xs) < 16:
        return None
    h, w = observed.shape[:2]
    x0, x1 = max(0, int(xs.min()) - 12), min(w, int(xs.max()) + 13)
    y0, y1 = max(0, int(ys.min()) - 12), min(h, int(ys.max()) + 13)
    if x1 - x0 >= w * .95 and y1 - y0 >= h * .95:
        return None
    def resized(frame):
        return np.asarray(Image.fromarray(frame[y0:y1, x0:x1]).resize((w, h), Image.Resampling.NEAREST))
    return feedback.composite(resized(observed), resized(simulated), label + " zoom")


def stages(comparison):
    n = len(comparison.iou)
    first = tuple(range(min(3, n)))
    early = tuple(range(max(2, n // 2)))
    all_frames = tuple(range(n))
    close = []
    for p in all_frames:
        gaps = [bbox_gap(comparison.obs_masks[p, a], comparison.obs_masks[p, b])
                for a, b in itertools.combinations(range(len(comparison.colors)), 2)]
        gaps = [x for x in gaps if x is not None]
        if gaps and min(gaps) <= 0.06:
            close.extend([max(0, p - 1), p, min(n - 1, p + 1)])
    contact = tuple(sorted(set(close))) if close else all_frames
    def panels(indices):
        return tuple(sorted(set(indices[i] for i in np.linspace(0, len(indices) - 1, min(4, len(indices)), dtype=int))))
    return (
        feedback.Stage("scene", first, panels(first), "Fit each object's position, size, shape and static obstacles using the initial frames."),
        feedback.Stage("motion", early, panels(early), "Fit each object's initial velocity and early trajectory, keeping public material labels."),
        feedback.Stage("contact", contact, panels(contact), "Fit contact timing and near-contact behavior jointly using object geometry, relative velocities and gravity; preserve public material labels."),
        feedback.Stage("dynamics", all_frames, panels(all_frames), "Fit the trajectories and deformation after contact across the entire observed prefix; revise coupled geometry, velocities and physical parameters if needed."),
    )


def stage_text(comparison, stage, times):
    details = feedback.stage_text(comparison.base, stage, times)
    object_scores = comparison.object_losses(stage.positions)
    object_text = ", ".join(f"{c}: loss {v:.3f}" for c, v in object_scores) or "unavailable"
    gap = comparison.contact_loss(stage.positions)
    contact_text = "unavailable" if gap is None else f"{gap:.3f}"
    movements = []
    indices = sorted(set((stage.positions[0], stage.positions[len(stage.positions)//2], stage.positions[-1])))
    for k, color in enumerate(comparison.colors):
        for p in indices:
            obs = feedback.shape_stats(comparison.obs_masks[p, k])
            sim = feedback.shape_stats(comparison.sim_masks[p, k])
            def fmt(stats):
                return "not visible" if stats is None else f"center=({stats[0]:.2f},{stats[1]:.2f}), extent=({stats[2]:.2f},{stats[3]:.2f})"
            movements.append(f"- {color} frame {p+1} ({times[p]}): observed {fmt(obs)}; simulated {fmt(sim)}")
    return (details + f"\nColor-group losses (approximate, lower is better): {object_text}."
            + f"\nBounding-box proximity mismatch (surrogate, lower is better): {contact_text}."
            + f"\nCombined stage loss: {comparison.loss(stage):.3f}."
            + "\nPer-color approximate positions and sizes before/during/after contact:\n" + "\n".join(movements)
            + "\nColor groups are not instance masks; similarly colored objects are merged."
            + " Proximity is not a contact-force measurement.")

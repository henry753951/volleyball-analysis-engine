"""Find the body that a person can have and that the film shows, for a whole track at once.

Every joint wants to lie on its line of sight, at about the depth the model gave it, and to move
without more force than its limb has. Every frame wants bones of one length and joints that bend the
way they do. The first is a small banded system for each joint, the second a projection of each
frame; a few rounds of both agree. All arrays are [frames, 17 joints, 3]; z points up and forward is
right cross up, because the court coordinates are left-handed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solveh_banded  # pyright: ignore[reportUnknownVariableType]
from scipy.ndimage import (  # pyright: ignore[reportMissingTypeStubs]
    gaussian_filter1d,  # pyright: ignore[reportUnknownVariableType]
)

type Array = NDArray[np.float64]
type Bones = dict[tuple[int, int], float]

LIMBS = ((5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16))
"""From the trunk outwards; the pairs of the left and the right side follow each other."""
MIRRORED = {(5, 7): (6, 8), (7, 9): (8, 10), (11, 13): (12, 14), (13, 15): (14, 16)}
LEFT = np.array([5, 11])
ARM_SHARE = 0.75

ROUNDS = (0.0, 0.5, 1.5, 4.0)
"""How much the possible body counts against the seen one, round by round."""
SIGHT_M, DEPTH_M = 0.03, 0.12
"""How far a joint may be off its line of sight, and off the depth that the model gave it."""
FAR_OFF = 3.0
DEPTH_CALM = 4.0
"""Depth is the uncertain direction and has to move this much more quietly."""

# Usual acceleration of a joint in m/s2, the one from which on it is a stroke and not noise, and how
# much freer the joint is then.
_TRUNK, _HEAD, _LEG, _FOOT = (
    (7.0, 50.0, 4.0),
    (9.0, 60.0, 4.0),
    (14.0, 90.0, 3.0),
    (20.0, 120.0, 3.0),
)
_ELBOW, _HAND = (24.0, 90.0, 6.0), (50.0, 140.0, 10.0)
FORCE = (
    *[_HEAD] * 5,
    *[_TRUNK] * 2,
    *[_ELBOW] * 2,
    *[_HAND] * 2,
    *[_TRUNK] * 2,
    *[_LEG] * 2,
    *[_FOOT] * 2,
)
REST_FORCE = 0.7
REST_SPEED, BUSY_SPEED = 0.15, 0.6

SWEEPS = 5
EASY = 16.0
HEAVY = 0.15
STRETCH_M = 0.1

FOLDED = np.cos(np.radians(32))
"""An elbow or a knee closes to this angle and no further."""
KNEE_AHEAD = 0.15
TWIST = np.cos(np.radians(60))
NOD = np.cos(np.radians(60))
BEHIND_OUT, BEHIND = (-0.25, 0.0, 0.5), (-0.15, -0.55, -0.8)
"""How far an upper arm goes back: across the back hardly, away from it more."""
HAND_BACK_M, HAND_FREE_M = -0.08, 0.15
THIGH_BACK, THIGH_UP = -0.65, 0.5


@dataclass(frozen=True, slots=True)
class Sight:
    """Where the film shows the joints: a point on each line of sight and how sure it is."""

    points: Array
    away: Array
    """Unit vector away from the camera, one for the whole track."""
    trust: Array
    """[frames, joints]; 1 for a joint that is seen, less for one that is hidden or guessed."""


def smooth(values: Array, sigma: float) -> Array:
    """Weighted mean over time."""
    return cast("Array", gaussian_filter1d(values, max(sigma, 1e-3), axis=0, mode="nearest"))


def unit(vector: Array) -> Array:
    """Direction of the last axis."""
    return vector / np.maximum(1e-6, np.linalg.norm(vector, axis=-1, keepdims=True))


def dot(first: Array, second: Array) -> Array:
    """Scalar product that keeps its axis."""
    return (first * second).sum(-1, keepdims=True)


def follow(values: Array, weights: Array, stiffness: Array) -> Array:
    """Path with the least bend that still follows the weighted samples.

    `stiffness` [frames - 2] is the price of each second difference.
    """
    count = len(values)
    bands = np.zeros((3, count))
    bands[2] = weights
    bands[2, :-2] += stiffness
    bands[2, 1:-1] += 4 * stiffness
    bands[2, 2:] += stiffness
    bands[1, 1:-1] -= 2 * stiffness
    bands[1, 2:] -= 2 * stiffness
    bands[0, 2:] = stiffness
    return cast("Array", solveh_banded(bands, weights[:, None] * values, check_finite=False))


# --- one possible body in every frame ---------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Frame:
    """Axes of the trunk; forward and side belong to the shoulders or to the hips."""

    up: Array
    side: Array
    ahead: Array


def trunk_axes(body: Array, left: int) -> Frame:
    """Axes at the shoulders (`left` 5) or at the hips (`left` 11)."""
    up = unit((body[:, 5] + body[:, 6] - body[:, 11] - body[:, 12]) / 2)
    side = body[:, left + 1] - body[:, left]
    side = unit(side - dot(side, up) * up)
    return Frame(up, side, np.cross(side, up))


def bone_lengths(body: Array) -> Bones:
    """One length for every bone of the track, equal on both sides."""

    def length(first: int, second: int, share: float = 0.5) -> float:
        return float(np.quantile(np.linalg.norm(body[:, first] - body[:, second], axis=1), share))

    lengths = {(5, 6): length(5, 6), (11, 12): length(11, 12)}
    for left, right in MIRRORED.items():
        # A bent arm looks too short; a stretched one shows how long it is.
        share = ARM_SHARE if left[0] < LEFT[1] else 0.5
        lengths[left] = lengths[right] = (length(*left, share) + length(*right, share)) / 2
    neck, hips = (body[:, 5] + body[:, 6]) / 2, (body[:, 11] + body[:, 12]) / 2
    lengths[5, 11] = float(np.median(np.linalg.norm(neck - hips, axis=1)))
    for joint in range(5):
        lengths[0, joint] = float(np.median(np.linalg.norm(body[:, joint] - neck, axis=1)))
    return lengths


def _trunk(body: Array, lengths: Bones) -> Array:
    """Hips, shoulders and head of one size; what hangs on them moves along."""
    result = body.copy()
    hips, neck = (body[:, 11] + body[:, 12]) / 2, (body[:, 5] + body[:, 6]) / 2
    # Both ends give way, or an error of the neck would only show at the neck.
    middle, along = (hips + neck) / 2, unit(neck - hips)
    half = along * lengths[5, 11] / 2
    pelvis, girdle = unit(body[:, 12] - body[:, 11]), unit(body[:, 6] - body[:, 5])
    # Shoulders that turn too far against the hips turn back.
    flat = girdle - dot(girdle, along) * along
    base = unit(pelvis - dot(pelvis, along) * along)
    turned = dot(unit(flat), base)
    limit = TWIST * base + np.sqrt(1 - TWIST**2) * unit(flat - dot(flat, base) * base)
    girdle = np.where(turned < TWIST, limit, girdle)
    for left, centre, line in ((11, middle - half, pelvis), (5, middle + half, girdle)):
        reach = line * lengths[left, left + 1] / 2
        result[:, left], result[:, left + 1] = centre - reach, centre + reach
    top = middle + half
    face = body[:, :5] + (top - neck)[:, None]
    skull = unit(face.mean(axis=1) - top)
    bent = dot(skull, along)
    if (bent < NOD).any():
        off = unit(skull - bent * along)
        back = np.where(bent < NOD, NOD * along + np.sqrt(1 - NOD**2) * off - skull, 0)
        face = face + back[:, None] * lengths[0, 0]
    sizes = np.array([lengths[0, joint] for joint in range(5)])[None, :, None]
    result[:, :5] = top[:, None] + unit(face - top[:, None]) * sizes
    for left in (5, 11):
        for side in (0, 1):
            move = result[:, left + side] - body[:, left + side]
            result[:, left + 2 + side] += move / 2
    return result


def _bend(root: Array, tip: Array, pole: Array, bones: tuple[float, float]) -> tuple[Array, Array]:
    """Put the middle joint where both bones fit, towards `pole`; return it and the tip."""
    upper, lower = bones
    way = tip - root
    closed = np.sqrt(upper**2 + lower**2 - 2 * upper * lower * FOLDED)
    along = unit(way)
    far = np.clip(np.linalg.norm(way, axis=1, keepdims=True), closed, upper + lower - 1e-4)
    share = (far**2 + upper**2 - lower**2) / (2 * far)
    out = np.sqrt(np.maximum(0, upper**2 - share**2))
    aside = unit(pole - dot(pole, along) * along)
    return root + along * share + aside * out, root + along * far


def _arm(body: Array, side: int, axes: Frame, bones: tuple[float, float], sigma: float) -> None:
    """Keep an arm out of the back and bend it at the elbow, in place."""
    shoulder, elbow, wrist = body[:, 5 + side], body[:, 7 + side], body[:, 9 + side]
    away = axes.side * (1 if side else -1)
    upper = unit(elbow - shoulder)
    out, back = dot(upper, away), dot(upper, axes.ahead)
    limit = np.interp(out, BEHIND_OUT, BEHIND)
    if (back < limit).any():
        level = unit(upper - back * axes.ahead)
        held = limit * axes.ahead + np.sqrt(1 - limit**2) * level
        elbow = np.where(back < limit, shoulder + held * bones[0], elbow)
    hand = wrist - shoulder
    out, back, high = dot(hand, away), dot(hand, axes.ahead), dot(hand, axes.up)
    # A hand below the shoulder can be behind the body only beside it.
    room = np.interp(out, (-HAND_FREE_M, HAND_FREE_M), (0.0, 1.0)) + np.clip(high * 5, 0, 1)
    limit = HAND_BACK_M - room * 1.0
    wrist = wrist + np.maximum(0, limit - back) * axes.ahead
    middle = (shoulder + wrist) / 2
    natural = 0.02 * (0.5 * away - 0.6 * axes.up - 0.6 * axes.ahead)
    pole = smooth(elbow - middle, sigma) + natural
    body[:, 7 + side], body[:, 9 + side] = _bend(shoulder, wrist, pole, bones)


def bend_leg(body: Array, side: int, axes: Frame, bones: tuple[float, float], sigma: float) -> None:
    """Bend a leg at the knee, which points ahead, in place."""
    hip, knee, ankle = body[:, 11 + side], body[:, 13 + side], body[:, 15 + side]
    thigh = unit(knee - hip)
    ahead, up = dot(thigh, axes.ahead), dot(thigh, axes.up)
    wrong = np.maximum(0, THIGH_BACK - ahead) * axes.ahead
    wrong = wrong - np.maximum(0, up - THIGH_UP) * axes.up
    knee, ankle = knee + wrong * bones[0], ankle + wrong * bones[0]
    along = unit(ankle - hip)
    front = unit(axes.ahead - dot(axes.ahead, along) * along)
    pole = smooth(knee - (hip + ankle) / 2, sigma)
    pole = pole - dot(pole, along) * along + 0.015 * front
    ahead = dot(unit(pole), front)
    aside = unit(pole - dot(pole, front) * front)
    least = KNEE_AHEAD * front + np.sqrt(1 - KNEE_AHEAD**2) * aside
    pole = np.where(ahead < KNEE_AHEAD, least, pole)
    body[:, 13 + side], body[:, 15 + side] = _bend(hip, ankle, pole, bones)


def _stretch(body: Array, lengths: Bones, away: Array | None) -> None:
    """Move the ends of the limbs towards one length, in place and rather in depth than in sight."""
    for _ in range(SWEEPS):
        for first, second in LIMBS:
            way = body[:, second] - body[:, first]
            size = np.maximum(1e-6, np.linalg.norm(way, axis=1, keepdims=True))
            along = way / size
            # The joints give way easily along the line of sight, and the trunk hardly at all.
            free = along if away is None else along + (EASY - 1) * dot(along, away) * away
            root = HEAVY if first in (5, 6, 11, 12) else 1.0
            move = (size - lengths[first, second]) / (dot(along, free) * (1 + root)) * free
            # Bones that point at the camera would move without end.
            much = np.linalg.norm(move, axis=1, keepdims=True)
            move = move * np.minimum(1, STRETCH_M / np.maximum(1e-6, much))
            body[:, first] += root * move
            body[:, second] -= move


def possible(body: Array, lengths: Bones, fps: float, away: Array | None = None) -> Array:
    """Return the nearest body with these bones whose joints bend the way they do."""
    result = body.copy()
    _stretch(result, lengths, away)
    result = _trunk(result, lengths)
    shoulders, hips = trunk_axes(result, 5), trunk_axes(result, 11)
    sigma = fps / 60
    for side in (0, 1):
        arm = lengths[5 + side, 7 + side], lengths[7 + side, 9 + side]
        leg = lengths[11 + side, 13 + side], lengths[13 + side, 15 + side]
        _arm(result, side, shoulders, arm, sigma)
        bend_leg(result, side, hips, leg, 2 * sigma)
    return result


# --- the whole track ----------------------------------------------------------------------------


def _stiffness(body: Array, trust: Array, fps: float) -> Array:
    """Price of the second differences, [frames - 2, joints], in units of 1/m2."""
    calm = smooth(body, 4 * fps / 60)
    speed = np.linalg.norm(np.gradient(calm, axis=0), axis=-1) * fps
    speed = smooth(speed, 6 * fps / 60)
    busy = np.clip((speed - REST_SPEED) / (BUSY_SPEED - REST_SPEED), 0, 1)
    busy = busy * busy * (3 - 2 * busy)
    # What is hidden jumps as well, but that is no stroke.
    sure = smooth(trust, 3 * fps / 60)[1:-1] ** 2
    usual, stroke, free = np.array(FORCE).T
    # A stroke shows in a path that is only just smooth enough to have an acceleration.
    path = smooth(body, 2.2 * fps / 60)
    force = np.linalg.norm(np.diff(path, 2, axis=0), axis=-1) * fps**2
    force = smooth(force, 1.5 * fps / 60)
    allowed = usual * (1 + (force / stroke) ** 2 * free * sure)
    allowed = np.exp(np.log(REST_FORCE) * (1 - busy[1:-1]) + np.log(allowed) * busy[1:-1])
    return (fps**2 / allowed) ** 2


def solve_body(
    body: Array, sight: Sight | None, fps: float, bones: Bones | None = None
) -> tuple[Array, Bones]:
    """Return the joints of one track and the bones it was solved with.

    `body` holds the joints of the model relative to where the person stands, and `sight` where the
    film shows them, in the same coordinates. Known `bones` are kept.
    """
    count, joints, _ = body.shape
    if sight is None:
        axes, away = np.eye(3), None
        seen, trust = body, np.ones((count, joints))
        sigmas = np.array([SIGHT_M, SIGHT_M, SIGHT_M]) * 1.5
        calm = np.ones(3)
    else:
        third = away = sight.away
        first = np.cross(third, (0.0, 0.0, 1.0))
        first = first / np.linalg.norm(first)
        axes = np.stack([first, np.cross(first, third), third])
        seen, trust = sight.points, sight.trust
        sigmas = np.array([SIGHT_M, SIGHT_M, DEPTH_M])
        calm = np.array([1.0, 1.0, DEPTH_CALM])
    target = seen @ axes.T
    prior = body @ axes.T
    target[..., 2] = prior[..., 2]
    path = target.copy()
    lengths = bones or bone_lengths(smooth(target, 2 * fps / 60) @ axes)
    if count < 5:  # noqa: PLR2004
        return possible(target @ axes, lengths, fps, away), lengths
    stiffness = _stiffness(target, trust, fps)
    whole = target
    for pull in ROUNDS:
        for joint in range(joints):
            for part in (slice(0, 2), slice(2, 3)):
                sigma = sigmas[part.start]
                off = np.linalg.norm(path[:, joint, part] - target[:, joint, part], axis=1)
                weights = trust[:, joint] / sigma**2 / (1 + (off / (FAR_OFF * sigma)) ** 2)
                body_weight = pull / sigma**2
                total = weights + body_weight
                mixed = weights[:, None] * target[:, joint, part]
                mixed = mixed + body_weight * whole[:, joint, part]
                path[:, joint, part] = follow(
                    mixed / total[:, None], total, stiffness[:, joint] * calm[part.start] ** 2
                )
        if pull == ROUNDS[0] and bones is None:
            lengths = bone_lengths(path @ axes)
        whole = possible(path @ axes, lengths, fps, away) @ axes.T
    return whole @ axes, lengths

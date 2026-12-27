"""Tag vocabularies and automatic rig/motion/joint-role taggers.

Single source of truth shared across pack_uniml3d.py, augment.py, model.py, train.py, and infer.py.
"""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np
import torch
from torch import Tensor

# ---------------------------------------------------------------------------
# Strict Tag Vocabularies (per AGENTS.md)
# ---------------------------------------------------------------------------

MORPHOLOGY_NAMES: tuple[str, ...] = (
    "none",        # 0
    "biped",       # 1
    "quadruped",   # 2
    "avian",       # 3
    "multi_limb",  # 4
    "serpentine",  # 5
    "other",       # 6
)
NUM_MORPHOLOGIES = len(MORPHOLOGY_NAMES)
MORPHOLOGY_TO_ID = {name: i for i, name in enumerate(MORPHOLOGY_NAMES)}

BUILD_NAMES: tuple[str, ...] = (
    "none",    # 0
    "light",   # 1
    "medium",  # 2
    "heavy",   # 3
)
NUM_BUILDS = len(BUILD_NAMES)
BUILD_TO_ID = {name: i for i, name in enumerate(BUILD_NAMES)}

ACTION_TAG_NAMES: tuple[str, ...] = (
    "idle",    # 0
    "walk",    # 1
    "run",     # 2
    "sprint",  # 3
    "jump",    # 4
    "sneak",   # 5
    "attack",  # 6
    "hit",     # 7
    "fly",     # 8
    "swim",    # 9
    "turn",    # 10
    "crouch",  # 11
)
STYLE_TAG_NAMES: tuple[str, ...] = (
    "realistic",  # 12
    "stylized",   # 13
    "heavy",      # 14
    "injured",    # 15
)
ANIM_TAG_NAMES: tuple[str, ...] = ACTION_TAG_NAMES + STYLE_TAG_NAMES
NUM_ANIM_TAGS = len(ANIM_TAG_NAMES)
ANIM_TAG_TO_ID = {name: i for i, name in enumerate(ANIM_TAG_NAMES)}

JOINT_ROLE_NAMES: tuple[str, ...] = (
    "unknown",  # 0
    "root",     # 1
    "spine",    # 2
    "head",     # 3
    "arm",      # 4
    "hand",     # 5
    "leg",      # 6
    "foot",     # 7
    "tail",     # 8
    "wing",     # 9
    "ear",      # 10
    "prop",     # 11
)
NUM_JOINT_ROLES = len(JOINT_ROLE_NAMES)
JOINT_ROLE_TO_ID = {name: i for i, name in enumerate(JOINT_ROLE_NAMES)}

# ---------------------------------------------------------------------------
# Mapping helpers & regex auto-taggers
# ---------------------------------------------------------------------------

_UNIML3D_CAT_TO_MORPH: dict[str, int] = {
    "biped": 1,
    "bipedal": 1,
    "humanoid": 1,
    "human": 1,
    "quadruped": 2,
    "quadrupedal": 2,
    "avian": 3,
    "bird": 3,
    "winged": 3,
    "flying": 3,
    "multi_limb": 4,
    "insectoid": 4,
    "arachnid": 4,
    "spider": 4,
    "serpentine": 5,
    "snake": 5,
    "worm": 5,
    "marine": 6,
    "aquatic": 6,
    "fish": 6,
    "articulated_rigid": 6,
    "other": 6,
    "uncertain": 6,
}

# Ordered carefully so more specific roles (hand/foot/wing/tail/ear/prop) match before broader arm/leg/spine
_JOINT_ROLE_PATTERNS: tuple[tuple[int, re.Pattern[str]], ...] = (
    (11, re.compile(r"(prop|weapon|sword|gun|rifle|shield|briefcase|staff|item|attach|bag|tool|bow|axe)", re.I)),
    (9, re.compile(r"(wing|feather|pinion)", re.I)),
    (8, re.compile(r"(tail|caudal)", re.I)),
    (10, re.compile(r"(ear|horn|antenna|antler)", re.I)),
    (5, re.compile(r"(hand|wrist|finger|thumb|index|middle|ring|pinky|little|palm|knuckle|metacarp|carpal|claw)", re.I)),
    (7, re.compile(r"(foot|feet|ankle|toe|heel|paw|hoof|ball|metatars|tarsal)", re.I)),
    (4, re.compile(r"(arm|shoulder|clavicle|collar|elbow|bicep|tricep|forearm|humerus|radius|ulna|scapula|deltoid)", re.I)),
    (6, re.compile(r"(leg|thigh|knee|shin|calf|femur|tibia|fibula|hock|upleg|lowleg|hip)", re.I)),
    (3, re.compile(r"(head|neck|jaw|skull|snout|muzzle|beak|face|eye|brow|mouth|chin|tongue|nose|cheek|lip)", re.I)),
    (2, re.compile(r"(spine|chest|torso|waist|rib|back|lumbar|thorax|abdomen|belly|sternum|body)", re.I)),
    (1, re.compile(r"(root|pelvis|hips|cog|center|com|origin|base)", re.I)),
)

_ANIM_TAG_PATTERNS: tuple[tuple[int, re.Pattern[str]], ...] = (
    (0, re.compile(r"\b(idle|stand|standing|wait|waiting|breath|breathing|rest|resting|pose|static)\b", re.I)),
    (1, re.compile(r"\b(walk|walking|stroll|strut|march|catwalk|patrol|pace|trot|step|stepping)\b", re.I)),
    (2, re.compile(r"\b(run|running|jog|jogging|gallop|canter|charge|charging)\b", re.I)),
    (3, re.compile(r"\b(sprint|sprinting|dash|dashing|bolt|fast\s+run)\b", re.I)),
    (4, re.compile(r"\b(jump|jumping|leap|leaping|hop|hopping|vault|flip|dive|diving|landing)\b", re.I)),
    (5, re.compile(r"\b(sneak|sneaking|stealth|creep|creeping|tiptoe|prowl)\b", re.I)),
    (6, re.compile(r"\b(attack|attacking|punch|kick|slash|stab|swing|bite|biting|strike|jab|cross|shoot|fire|cast|throw|combo|fight|sword)\b", re.I)),
    (7, re.compile(r"\b(hit|impact|hurt|damage|stagger|flinch|death|die|dying|fall|falling|knockback|knocked)\b", re.I)),
    (8, re.compile(r"\b(fly|flying|flap|flapping|glide|gliding|hover|hovering|soar)\b", re.I)),
    (9, re.compile(r"\b(swim|swimming|paddle|stroke|underwater)\b", re.I)),
    (10, re.compile(r"\b(turn|turning|spin|spinning|pivot|rotate|180|90|twist)\b", re.I)),
    (11, re.compile(r"\b(crouch|crouching|crawl|crawling|squat|kneel|kneeling|duck|prone|pushup)\b", re.I)),
    # 4 styles
    (12, re.compile(r"\b(realistic|natural|mocap|mixamo|normal)\b", re.I)),
    (13, re.compile(r"\b(stylized|cartoon|toon|dance|breakdance|catwalk|exaggerat|zombie|monster|hero|swagger)\b", re.I)),
    (14, re.compile(r"\b(heavy|brute|giant|slow|stomp|carrying|briefcase|rifle|great\s*sword|lumber)\b", re.I)),
    (15, re.compile(r"\b(injured|limp|limping|wounded|drunk|hurt|exhaust|tired|dying|pain)\b", re.I)),
)

_BUILD_HEAVY_RE = re.compile(r"(heavy|giant|ogre|brute|golem|bear|elephant|rhino|hippo|dino|t-?rex|boss|tank|dwarf|fat|hulking|gorilla|bison)", re.I)
_BUILD_LIGHT_RE = re.compile(r"(light|slim|thin|agile|fairy|cat|fox|bird|bat|insect|ant|spider|mouse|rabbit|deer|sprite|ninja|small)", re.I)


def infer_joint_role_ids(
    joint_names: Sequence[str] | None,
    parents: Sequence[int] | np.ndarray | Tensor,
) -> np.ndarray:
    """Map joint names via regex to 12 canonical role IDs (0=unknown fallback)."""
    p_arr = np.asarray(parents, dtype=np.int64)
    J = len(p_arr)
    roles = np.zeros((J,), dtype=np.int64)

    if joint_names is None or len(joint_names) != J:
        roots = np.where(p_arr == -1)[0]
        if len(roots) > 0:
            roles[int(roots[0])] = 1
        return roles

    for j, name in enumerate(joint_names):
        if p_arr[j] == -1:
            roles[j] = 1  # root is always role 1
            continue
        clean = str(name)
        matched = 0
        for role_id, pat in _JOINT_ROLE_PATTERNS:
            if pat.search(clean):
                matched = role_id
                break
        roles[j] = matched
    return roles


def infer_rig_morphology_id(
    category: str | None = None,
    source: str | None = None,
    joint_names: Sequence[str] | None = None,
    parents: Sequence[int] | np.ndarray | None = None,
    rest_pos: np.ndarray | None = None,
) -> int:
    """Infer rig_morphology_id in {0..6} from metadata CSV category, names, or tree geometry."""
    if category:
        cat_clean = category.strip().lower()
        if cat_clean in _UNIML3D_CAT_TO_MORPH:
            return _UNIML3D_CAT_TO_MORPH[cat_clean]

    if source and source.strip().lower() == "mixamo":
        return 1  # biped

    # Name heuristics
    if joint_names:
        joined = " ".join(str(n) for n in joint_names).lower()
        if "wing" in joined or "pinion" in joined:
            return 3  # avian
        if "mixamorig" in joined:
            return 1  # biped

    # Geometric / tree heuristics fallback
    if parents is not None and rest_pos is not None:
        p_arr = np.asarray(parents, dtype=np.int64)
        J = len(p_arr)
        children = [[] for _ in range(J)]
        for j, p in enumerate(p_arr):
            if p >= 0:
                children[int(p)].append(j)
        branch_nodes = sum(1 for ch in children if len(ch) >= 2)
        if branch_nodes == 0 and J >= 4:
            return 5  # serpentine (single unbranched chain)
        leaf_count = sum(1 for ch in children if len(ch) == 0)
        if leaf_count >= 12 and branch_nodes >= 4 and (not joint_names or "finger" not in " ".join(joint_names).lower()):
            return 4  # multi_limb
        pos = np.asarray(rest_pos, dtype=np.float64)
        span = pos.max(axis=0) - pos.min(axis=0)
        if span[1] > 1.25 * max(span[2], 1e-6):
            return 1  # tall vertical silhouette -> biped
        if span[2] > 1.2 * max(span[1], 1e-6) and leaf_count >= 4:
            return 2  # horizontal elongated with limbs -> quadruped
        return 6  # other

    return 0  # none


def infer_rig_build_id(
    morphology_id: int,
    text_hints: str = "",
    rest_pos: np.ndarray | None = None,
) -> int:
    """Infer rig_build_id in {0=none, 1=light, 2=medium, 3=heavy}."""
    if text_hints:
        if _BUILD_HEAVY_RE.search(text_hints):
            return 3
        if _BUILD_LIGHT_RE.search(text_hints):
            return 1

    if rest_pos is not None and len(rest_pos) >= 4:
        pos = np.asarray(rest_pos, dtype=np.float64)
        span = pos.max(axis=0) - pos.min(axis=0)
        height = max(span[1], 1e-6)
        width_ratio = span[0] / height
        if morphology_id == 1:  # biped
            if width_ratio > 1.35:
                return 3
            if width_ratio < 0.70:
                return 1
            return 2
        if morphology_id in (3, 5):  # avian / serpentine default light
            return 1
        if morphology_id in (2, 4, 6):
            return 2

    return 2 if morphology_id != 0 else 0


def infer_anim_tags(
    text_hints: str = "",
    source: str = "",
    root_pos_norm: np.ndarray | None = None,
    fps: float = 30.0,
) -> np.ndarray:
    """Infer 16-dim multi-hot anim_tags (12 actions + 4 styles) from text and motion kinematics."""
    tags = np.zeros((NUM_ANIM_TAGS,), dtype=np.float32)

    # Normalize underscores/hyphens so regex word boundaries match clip names like "Jog_Forward_Diagonal_2"
    clean_text = re.sub(r"[_\-/]+", " ", text_hints or "")
    for idx, pat in _ANIM_TAG_PATTERNS:
        if pat.search(clean_text):
            tags[idx] = 1.0

    # Source style hint: Mixamo mocap defaults to realistic unless stylized matched
    if source.lower() == "mixamo" and tags[13] < 0.5:
        tags[12] = 1.0

    # Kinematic fallback heuristics when no action tag matched from text
    if root_pos_norm is not None and len(root_pos_norm) >= 2:
        rp = np.asarray(root_pos_norm, dtype=np.float64)
        disp = rp[1:] - rp[:-1]
        horiz_speed = np.linalg.norm(disp[:, [0, 2]], axis=-1) * fps
        mean_h = float(horiz_speed.mean())
        vert_range = float(rp[:, 1].max() - rp[:, 1].min())
        if vert_range > 0.18:
            tags[4] = 1.0  # jump
        if tags[:12].sum() == 0:
            if mean_h < 0.08:
                tags[0] = 1.0  # idle
            elif mean_h < 0.65:
                tags[1] = 1.0  # walk
            elif mean_h < 1.30:
                tags[2] = 1.0  # run
            else:
                tags[3] = 1.0  # sprint

    return tags

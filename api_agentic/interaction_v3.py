#!/usr/bin/env python3
"""Pure API-agentic scene fitting on a fixed, executable MPM solver scaffold.

Unlike ``run.py``, the VLM never rewrites an MLS-MPM kernel. It edits only a
bounded ``SCENE_CONFIG`` JSON block. The harness materializes that block into a
complete, standalone Taichi program using a versioned generic solver scaffold,
runs it locally, and feeds observed-prefix feedback back to the same API model.
This isolates visual/physical inference from Taichi syntax recall.
"""

from __future__ import annotations

import argparse
import base64
import html
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "agentic")]

import feedback  # noqa: E402
import interaction_feedback_v3 as interaction_feedback  # noqa: E402
try:
    import report  # noqa: E402
except ModuleNotFoundError as error:
    if error.name != "report":
        raise
    report = None
import runner  # noqa: E402
import run as core  # noqa: E402
from interaction_solver import validate_scene  # noqa: E402


SOLVER_SOURCE_PATH = HERE / "interaction_solver.py"
SCHEMA = {
    "gravity": [0.0, -9.8],
    "background": "#000000",
    "bodies": [{
        "shape": "box",
        "geometry": [0.20, 0.20, 0.55, 0.55],
        "material": "water",
        "color": "#00bfff",
        "velocity": [0.0, 0.0],
        "stiffness": 1800.0,
        "density": 1.0,
    }],
    "obstacles": [{
        "shape": "segment",
        "geometry": [0.10, 0.10, 0.90, 0.10, 0.015],
        "color": "#777777",
    }],
}
CONFIG_RULES = """You control only SCENE_CONFIG in a fixed, already-tested MPM solver. Return exactly one JSON
object and no Markdown or Python. Its required keys are gravity, background, bodies, obstacles. Bodies: 1-6 items;
each needs shape (box/circle), geometry ([xmin,ymin,xmax,ymax] for box or [x,y,r] for circle), material
(elastic/water/snow/jelly), color (#RRGGBB), velocity ([vx,vy]), stiffness (a number in [50,20000]), density
(a number in [0.1,20]). Obstacles: 0-12 segments or
circles; each segment geometry is [x1,y1,x2,y2,radius], each circle is [x,y,radius]. Obstacles may additionally
specify velocity ([vx,vy]) for a translating kinematic collider. Coordinates are in [0,1].
Do not write solver code, imports, a diff, or prose. The harness inserts your JSON into the fixed Taichi program."""

PATCH_RULES = """For this refinement turn return ONLY JSON in this exact format:
{"patches": [{"path": "/bodies/0/geometry", "value": [0.2,0.2,0.6,0.6]}]}.
Paths are JSON pointers. Editable fields: /gravity; /bodies/INDEX/geometry, /velocity, /stiffness, /density;
/obstacles/INDEX/geometry, /velocity, /shape, /color; or /obstacles to replace the entire obstacle list.
Every replacement obstacle must have shape, geometry, and color; use circle geometry [x,y,r] for circles,
and segment geometry [x1,y1,x2,y2,r] with distinct endpoints for segments. Add a collider by replacing
the full obstacles list. Keep changes small and grounded in the current feedback. Do not return unchanged fields,
do not change bodies' material/color, and do not remove or add bodies.
"""


@dataclass
class Candidate:
    raw: str
    scene: dict[str, Any] | None
    program: str | None
    rollout: runner.Rollout
    comparison: feedback.Comparison | None
    error: str = ""
    request_id: str | None = None
    usage: dict[str, Any] | None = None

    @property
    def runs(self) -> bool:
        return self.comparison is not None

    def loss(self, stage: feedback.Stage) -> float:
        return self.comparison.loss(stage) if self.comparison else 1.0

    def diagnostic(self) -> str:
        return self.error or self.rollout.detail or self.rollout.error or "The scaffold did not render the required frames."


@dataclass
class Scene:
    sid: str
    parent_id: str
    row: dict[str, Any]
    meta: dict[str, Any]
    observed: np.ndarray
    out: Path
    incumbent: Candidate | None = None
    trace: list[dict[str, Any]] = field(default_factory=list)
    stages: tuple = field(default_factory=tuple)
    last_feedback: str = ""

    @property
    def indices(self) -> list[int]:
        return self.meta["frame_indices"]

    @property
    def obs_end(self) -> int:
        return max(self.indices) + 1

    def times(self) -> list[str]:
        seconds = self.meta["seconds_per_frame"]
        return [f"t = {frame * seconds:.3g} s" for frame in self.indices]


def solver_source() -> str:
    return SOLVER_SOURCE_PATH.read_text(encoding="utf-8")


def solver_digest() -> str:
    return hashlib.sha256(solver_source().encode("utf-8")).hexdigest()


def public_objects(scene: Scene) -> list[dict[str, Any]]:
    """Extract only the public object specifications embedded in the C4 prompt."""
    user = next(message["content"] for message in scene.row["messages"] if message["role"] == "user")
    section = user.split("Objects with given material properties:", 1)[-1]
    section = section.split("Infer the geometry, motion properties", 1)[0]
    decoder = json.JSONDecoder()
    objects: list[dict[str, Any]] = []
    for index, character in enumerate(section):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(section[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and isinstance(value.get("id"), str):
            objects.append(value)
    return objects


def color_hex(value: Any, fallback: str) -> str:
    if isinstance(value, str) and value.startswith("0x") and len(value) == 8:
        return "#" + value[2:].lower()
    if isinstance(value, str) and len(value) == 7 and value.startswith("#"):
        return value.lower()
    return fallback


def material_name(spec: dict[str, Any]) -> str:
    material = spec.get("material", {})
    model = str(material.get("physics_properties.constitutive_model", "")).lower()
    if "snow" in model or "plastic" in model:
        return "snow"
    if "liquid" in model or "water" in model:
        return "water"
    if "jelly" in model:
        return "jelly"
    return "elastic"


def public_baseline_config(scene: Scene) -> dict[str, Any]:
    """Create a neutral config from public object/material facts only.

    Hidden positions, velocities, gravity, divider location, and slot width
    remain neutral guesses for the API agent to infer from images.
    """
    dynamic = [item for item in public_objects(scene) if item.get("role") in {"dynamic_body", "emitter"}]
    bodies: list[dict[str, Any]] = []
    count = max(1, len(dynamic))
    for index, spec in enumerate(dynamic):
        structure = spec.get("structure", {})
        render = spec.get("render", {})
        material = spec.get("material", {})
        shape = structure.get("initial_state.shape", "box")
        shape = shape if shape in {"box", "circle"} else "box"
        # Stack public bodies in the upper half without claiming their hidden
        # geometry. This keeps every supplied object visible to the VLM.
        center_y = 0.55 + (index + 0.5) * (0.38 / count)
        geometry: list[float]
        if shape == "circle":
            geometry = [0.5, min(0.90, center_y), min(0.12, 0.32 / count)]
        else:
            height = min(0.20, 0.34 / count)
            geometry = [0.25, max(0.05, center_y - height / 2), 0.75, min(0.95, center_y + height / 2)]
        young = material.get("physics_properties.youngs_modulus", 1800.0)
        try:
            stiffness = float(young)
        except (TypeError, ValueError):
            stiffness = 1800.0
        density = material.get("physics_properties.density", 1.0)
        try:
            density = float(density)
        except (TypeError, ValueError):
            density = 1.0
        bodies.append({
            "shape": shape,
            "geometry": geometry,
            "material": material_name(spec),
            "color": color_hex(render.get("visualization.color"), "#cccccc"),
            "velocity": [0.0, 0.0],
            "stiffness": min(20000.0, max(50.0, stiffness)),
            "density": min(20.0, max(0.1, density)),
        })
    if not bodies:
        bodies = SCHEMA["bodies"]

    static = [item for item in public_objects(scene) if item.get("role") == "static_collider"]
    has_plate = any(item.get("structure", {}).get("shape.type") == "horizontal_plate" for item in static)
    obstacles = []
    if has_plate:
        # A neutral centred slot. The hidden y-location and width remain
        # editable scene parameters.
        obstacles = [
            {"shape": "segment", "geometry": [0.03, 0.50, 0.35, 0.50, 0.015], "color": "#777777"},
            {"shape": "segment", "geometry": [0.65, 0.50, 0.97, 0.50, 0.015], "color": "#777777"},
        ]
    kinematic = [item for item in public_objects(scene) if item.get("role") == "kinematic_collider"]
    for index, spec in enumerate(kinematic):
        # Public role information establishes that a moving collider exists;
        # pose and velocity are hidden and begin as neutral guesses.
        y = 0.34 + 0.14 * (index % 3)
        color = color_hex(spec.get("render", {}).get("visualization.color"), "#888888")
        obstacles.append({"shape": "segment", "geometry": [0.35, y, 0.65, y, 0.015],
                          "color": color, "velocity": [0.0, 0.0]})
    return validate_scene({"gravity": [0.0, -9.8], "background": "#000000", "bodies": bodies,
                           "obstacles": obstacles})


def frame_data_uri(frame: np.ndarray) -> str:
    buffer = BytesIO()
    Image.fromarray(frame).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def materialize(scene: dict[str, Any], frame_dt: float) -> str:
    """Insert only a validated configuration into a complete standalone program."""
    encoded = json.dumps(scene, indent=2, sort_keys=True)
    return f'''# Generated by api_agentic/scaffold_loop.py. The solver below is fixed; only SCENE_CONFIG changes.
{solver_source()}

# === EDITABLE SCENE CONFIG: model-produced, schema-validated ===
SCENE_CONFIG = {encoded}

if __name__ == "__main__":
    max_frames = int(os.environ.get("P2P_MAX_FRAMES", "204"))
    simulate(
        SCENE_CONFIG,
        tuple(range(max_frames)),
        frame_dt={frame_dt!r},
        resolution=256,
        seed=17,
        frames_dir="frames",
    )
'''


def extract_scene(raw: str) -> tuple[dict[str, Any] | None, str]:
    """Parse the first valid scene object even if the API adds an explanation."""
    decoder = json.JSONDecoder()
    errors: list[str] = []
    for index, char in enumerate(raw):
        if char != "{":
            continue
        try:
            payload, _ = decoder.raw_decode(raw[index:])
            candidate = payload.get("scene", payload) if isinstance(payload, dict) else None
            if isinstance(candidate, dict):
                # The first decoded mapping is the model's complete response.
                # Do not continue scanning into nested body/obstacle dictionaries:
                # a nested object naturally fails the top-level schema and used to
                # overwrite the useful validation message for the real response.
                try:
                    return validate_scene(candidate), ""
                except ValueError as error:
                    return None, f"Invalid SCENE_CONFIG: {str(error)[:600]}"
        except (json.JSONDecodeError, ValueError) as error:
            errors.append(str(error))
    detail = errors[-1] if errors else "No JSON object was found in the response."
    return None, f"Invalid SCENE_CONFIG: {detail[:600]}"


def apply_patches(raw: str, incumbent: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """Apply only documented field replacements, retaining every other field."""
    try:
        text = raw.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0]
        obj = json.loads(text)
        if not isinstance(obj, dict) or set(obj) != {"patches"} or not isinstance(obj["patches"], list):
            raise ValueError('return an object with a "patches" array')
        if not 1 <= len(obj["patches"]) <= 20:
            raise ValueError("provide between 1 and 20 patches")
        config = json.loads(json.dumps(incumbent))
        for i, patch in enumerate(obj["patches"]):
            if not isinstance(patch, dict) or set(patch) != {"path", "value"}:
                raise ValueError(f"patch {i}: expected exactly path and value")
            path = patch["path"]
            if not isinstance(path, str):
                raise ValueError(f"patch {i}: path must be a string")
            parts = path.split("/")
            if parts in (["", "gravity"], ["", "obstacles"]):
                config[parts[1]] = patch["value"]
            elif (len(parts) == 4 and parts[1] in ("bodies", "obstacles") and parts[2].isdigit()
                  and parts[3] in ({"geometry", "velocity", "stiffness", "density"} if parts[1] == "bodies"
                                   else {"geometry", "velocity", "shape", "color"})):
                index = int(parts[2])
                if index >= len(config[parts[1]]):
                    raise ValueError(f"patch {i}: {parts[1]} index {index} is out of bounds")
                config[parts[1]][index][parts[3]] = patch["value"]
            else:
                raise ValueError(f"patch {i}: path {path!r} is not editable")
        for i, obstacle in enumerate(config["obstacles"]):
            if not isinstance(obstacle, dict):
                raise ValueError(f"obstacles[{i}]: must be an object")
            missing = {"shape", "geometry", "color"} - obstacle.keys()
            extra = obstacle.keys() - {"shape", "geometry", "color", "velocity"}
            if missing or extra:
                raise ValueError(f"obstacles[{i}]: missing {sorted(missing)}, unsupported {sorted(extra)}")
            if obstacle.get("shape") == "segment" and obstacle.get("geometry", [])[:2] == obstacle.get("geometry", [])[2:4]:
                raise ValueError(f"obstacles[{i}]: segment endpoints must differ; use a circle for a round collider")
        return validate_scene(config), ""
    except (ValueError, TypeError, IndexError, KeyError, json.JSONDecodeError) as error:
        return None, f"Invalid patch: {error}"


def simulate(scene: Scene, raw: str, timeout: int) -> Candidate:
    config, config_error = (apply_patches(raw, scene.incumbent.scene)
                            if scene.incumbent is not None and scene.incumbent.scene is not None
                            else extract_scene(raw))
    if config is None:
        return Candidate(raw, None, None, runner.Rollout(None, "invalid scene config", config_error), None, config_error)
    expected = sorted((b["material"], b["color"]) for b in public_baseline_config(scene)["bodies"])
    received = sorted((b["material"], b["color"]) for b in config["bodies"])
    if received != expected:
        error = f"Preserve all public body material/color pairs: expected {expected}, received {received}."
        return Candidate(raw, config, None, runner.Rollout(None, "public body mismatch", error), None, error)
    program = materialize(config, float(scene.meta["seconds_per_frame"]))
    rollout = runner.run(program, scene.obs_end, timeout)
    if rollout.frames is None or rollout.error:
        error = rollout.error or "Scaffold did not produce the required frames."
        return Candidate(raw, config, program, rollout, None, error)
    colors = [b["color"] for b in public_baseline_config(scene)["bodies"]]
    comparison = interaction_feedback.compare(scene.observed, rollout.frames, scene.indices, colors)
    return Candidate(raw, config, program, rollout, comparison)


def framework_baseline(scene: Scene, timeout: int) -> Candidate:
    """Run a fixed, neutral configuration before any API edit.

    This makes the protected-framework condition executable by construction:
    the VLM starts from a scored simulation and can only replace its validated
    SCENE_CONFIG, never the MPM kernel.  The values below are generic defaults,
    not inferred target values.
    """
    config = public_baseline_config(scene)
    raw = json.dumps(config, indent=2, sort_keys=True)
    program = materialize(config, float(scene.meta["seconds_per_frame"]))
    rollout = runner.run(program, scene.obs_end, timeout)
    if rollout.frames is None or rollout.error:
        error = rollout.error or "Protected framework did not produce the required frames."
        return Candidate(raw, config, program, rollout, None, error)
    return Candidate(raw, config, program, rollout,
                     interaction_feedback.compare(scene.observed, rollout.frames, scene.indices,
                                                  [b["color"] for b in config["bodies"]]))


def base_messages(scene: Scene) -> list[dict[str, Any]]:
    source = [message for message in scene.row["messages"] if message["role"] != "assistant"]
    if len(source) != 2 or source[0]["role"] != "system" or source[1]["role"] != "user":
        raise ValueError(f"Unexpected prompt record for {scene.sid}.")
    # Retain public context/material descriptions while replacing the original
    # 16-image C4 prompt with the configured, prefix-only observed frame set.
    original = source[1]["content"]
    context = original.split("The frames are evenly spaced", 1)[-1]
    context = context.split("Infer the geometry, motion properties", 1)[0]
    content: list[dict[str, Any]] = [{"type": "text", "text": (
        f"You receive {len(scene.indices)} observed frames sampled evenly from the first 70% of the simulation. "
        "The held-out suffix is unavailable and must not be inferred from any external source.\n\n"
    )}]
    for number, (frame, timestamp) in enumerate(zip(scene.observed, scene.times()), start=1):
        content.append({"type": "text", "text": f"Observed frame {number} ({timestamp}):"})
        content.append({"type": "image_url", "image_url": {"url": frame_data_uri(frame)}})
    initial = public_baseline_config(scene)
    content.append({"type": "text", "text": (
        context + "\n\n" + CONFIG_RULES +
        "\nEvery public object whose role is `dynamic_body` or `emitter` must appear as exactly one entry in `bodies`; "
        "do not omit an object merely because its initial geometry is hidden.\n"
        "Represent each public `kinematic_collider` as an obstacle with a velocity entry; only its pose and velocity are hidden.\n"
        "Neutral starting configuration (derived only from public object/material facts; hidden values are guesses):\n" +
        json.dumps(initial, indent=2)
    )})
    return [
        {"role": "system", "content": "You are a computational physicist fitting a 2-D MPM scene from observed video frames. " + CONFIG_RULES},
        {"role": "user", "content": content},
    ]


def revision_messages(scene: Scene, stage: feedback.Stage | None, attempt: int) -> list[dict[str, Any]]:
    if scene.incumbent is None:
        raise RuntimeError("Cannot revise without an incumbent.")
    messages = base_messages(scene)
    messages.append({"role": "assistant", "content": json.dumps(scene.incumbent.scene, ensure_ascii=False)})
    if stage is None:
        text = (
            f"Your previous SCENE_CONFIG was invalid or the fixed scaffold did not render {scene.obs_end} frames.\n"
            f"Diagnostic:\n```\n{(scene.last_feedback or scene.incumbent.diagnostic())[:4000]}\n```\n"
            f"Correct only the necessary fields. {PATCH_RULES}"
        )
        messages.append({"role": "user", "content": text})
        return messages
    if scene.incumbent.comparison is None or scene.incumbent.rollout.frames is None:
        raise RuntimeError("A scored stage needs a runnable incumbent.")
    parts: list[dict[str, Any]] = [{"type": "text", "text": "\n\n".join([
        f"Refinement attempt {attempt}, active stage: {stage.name}.",
        interaction_feedback.stage_text(scene.incumbent.comparison, stage, scene.times()),
        "Each image is observed | current simulation | overlay (red=missing simulation, green=extra simulation, yellow=overlap).",
        stage.focus,
        PATCH_RULES,
        f"Previous candidate feedback: {scene.last_feedback}" if scene.last_feedback else "This is the first candidate for this stage.",
    ])}]
    for panel in stage.panels:
        composite = feedback.composite(scene.observed[panel], scene.incumbent.rollout.frames[scene.indices[panel]], f"frame {panel + 1}")
        path = scene.out / "feedback" / f"{stage.name}_attempt{attempt}_frame{panel + 1}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        composite.save(path)
        parts.append({"type": "image_url", "image_url": {"url": core.image_data_uri(path)}})
        if stage.name in ("contact", "dynamics") and panel in (stage.panels[0], stage.panels[-1]):
            zoom = interaction_feedback.interaction_crop(scene.observed[panel],
                scene.incumbent.rollout.frames[scene.indices[panel]], scene.incumbent.comparison.colors,
                f"frame {panel + 1}")
            if zoom is not None:
                zoom_path = scene.out / "feedback" / f"{stage.name}_attempt{attempt}_frame{panel + 1}_zoom.png"
                zoom.save(zoom_path)
                parts.append({"type": "image_url", "image_url": {"url": core.image_data_uri(zoom_path)}})
    messages.append({"role": "user", "content": parts})
    return messages


def call(client: core.QwenClient, scene: Scene, messages: list[dict[str, Any]], args) -> Candidate:
    raw, request_id, usage = client.complete(messages, max_tokens=args.max_tokens, temperature=args.temperature)
    candidate = simulate(scene, raw, args.sim_timeout)
    candidate.request_id, candidate.usage = request_id, usage
    return candidate


def trace_entry(scene: Scene, candidate: Candidate, stage: feedback.Stage | str | None, attempt: int, accepted: bool | None) -> dict[str, Any]:
    row: dict[str, Any] = {
        "stage": "scaffold" if stage is None else (stage if isinstance(stage, str) else stage.name),
        "attempt": attempt,
        "accepted": accepted,
        "runnable": candidate.runs,
        "error": candidate.diagnostic() if not candidate.runs else "",
        "request_id": candidate.request_id,
        "usage": candidate.usage,
    }
    if candidate.comparison is not None:
        row["losses"] = {item.name: candidate.loss(item) for item in scene.stages}
    return row


def save_candidate(scene: Scene, label: str, candidate: Candidate, stage: str, attempt: int, accepted: bool | None) -> None:
    where = scene.out / label
    where.mkdir(parents=True, exist_ok=True)
    (where / "response.md").write_text(candidate.raw, encoding="utf-8")
    if candidate.scene is not None:
        core.write_json(where / "scene_config.json", candidate.scene)
    if candidate.program is not None:
        (where / "program.py").write_text(candidate.program, encoding="utf-8")
    payload: dict[str, Any] = {
        "stage": stage, "attempt": attempt, "accepted": accepted, "runnable": candidate.runs,
        "error": candidate.diagnostic() if not candidate.runs else "", "request_id": candidate.request_id,
        "usage": candidate.usage,
    }
    if candidate.comparison is not None:
        payload["losses"] = {item.name: candidate.loss(item) for item in scene.stages}
        payload["iou_by_observed_frame"] = candidate.comparison.iou.tolist()
        payload["color_losses_full_prefix"] = dict(candidate.comparison.object_losses(tuple(range(len(scene.indices)))))
        payload["contact_proximity_loss_full_prefix"] = candidate.comparison.contact_loss(tuple(range(len(scene.indices))))
    core.write_json(where / "result.json", payload)


def guard_ok(candidate: Candidate, incumbent: Candidate, previous: tuple[feedback.Stage, ...], guard: float) -> bool:
    return candidate.runs and all(candidate.loss(stage) <= incumbent.loss(stage) + guard for stage in previous)


def run_scene(scene: Scene, client: core.QwenClient, args) -> None:
    if args.protected_baseline:
        initial = framework_baseline(scene, args.sim_timeout)
        initial_stage, initial_label = "framework", "00_framework"
    else:
        initial = call(client, scene, base_messages(scene), args)
        initial_stage, initial_label = "initial", "00_initial"
    scene.incumbent = initial
    if initial.runs:
        scene.stages = interaction_feedback.stages(initial.comparison)
    initial_accepted = initial.runs
    scene.trace.append(trace_entry(scene, initial, initial_stage, 0, initial_accepted))
    save_candidate(scene, initial_label, initial, initial_stage, 0, initial_accepted)

    for attempt in range(1, args.scaffold_rounds + 1):
        if scene.incumbent.runs:
            break
        candidate = call(client, scene, revision_messages(scene, None, attempt), args)
        accepted = candidate.runs
        if accepted:
            scene.incumbent = candidate
            scene.stages = interaction_feedback.stages(candidate.comparison)
            scene.last_feedback = ""
        else:
            scene.last_feedback = candidate.diagnostic()
        scene.trace.append(trace_entry(scene, candidate, None, attempt, accepted))
        save_candidate(scene, f"01_scaffold_attempt{attempt}", candidate, "scaffold", attempt, accepted)

    if not scene.incumbent.runs:
        core.write_json(scene.out / "trace.json", scene.trace)
        return

    for stage_index, stage in enumerate(scene.stages):
        previous = scene.stages[:stage_index]
        for attempt in range(1, args.stage_rounds + 1):
            messages = revision_messages(scene, stage, attempt)
            candidate = call(client, scene, messages, args)
            for repair in range(1, args.repair_rounds + 1):
                if candidate.runs:
                    break
                print(f"  {stage.name} {attempt}: invalid; repair {repair}/{args.repair_rounds}: {candidate.diagnostic()[:120]}", flush=True)
                label = f"{stage_index + 2:02d}_{stage.name}_attempt{attempt}_invalid{repair}"
                scene.trace.append({**trace_entry(scene, candidate, stage, attempt, False), "repair_index": repair - 1})
                save_candidate(scene, label, candidate, stage.name, attempt, False)
                messages.append({"role": "assistant", "content": candidate.raw})
                messages.append({"role": "user", "content": (
                    "Your last candidate failed. Correct it using the exact diagnostic below. "
                    "Do not change valid fields, and return a complete patch list relative to the accepted configuration.\n"
                    f"Diagnostic: {candidate.diagnostic()[:1500]}\n\n{PATCH_RULES}"
                )})
                candidate = call(client, scene, messages, args)
            incumbent = scene.incumbent
            accepted = bool(candidate.runs and guard_ok(candidate, incumbent, previous, args.guard)
                            and candidate.loss(stage) < incumbent.loss(stage) - args.min_improvement)
            if accepted:
                scene.incumbent = candidate
                scene.last_feedback = f"Accepted: {stage.name} loss improved to {candidate.loss(stage):.4f}."
            elif not candidate.runs:
                scene.last_feedback = f"Rejected: {candidate.diagnostic()[:700]}"
            elif not guard_ok(candidate, incumbent, previous, args.guard):
                scene.last_feedback = "Rejected because the combined loss for an earlier stage regressed beyond the guard."
            else:
                scene.last_feedback = (f"Rejected: {stage.name} loss {candidate.loss(stage):.4f} did not improve "
                                       f"on accepted {incumbent.loss(stage):.4f} by {args.min_improvement:.4f}.")
            scene.trace.append(trace_entry(scene, candidate, stage, attempt, accepted))
            save_candidate(scene, f"{stage_index + 2:02d}_{stage.name}_attempt{attempt}", candidate,
                           stage.name, attempt, accepted)
            print(f"  {stage.name} {attempt}/{args.stage_rounds}: "
                  f"{'accepted' if accepted else 'rejected'}; "
                  f"{'loss='+format(candidate.loss(stage), '.4f') if candidate.runs else candidate.diagnostic()[:120]}", flush=True)
    core.write_json(scene.out / "trace.json", scene.trace)


def observed_indices(meta: dict[str, Any], count: int) -> list[int]:
    """Densely resample only the pre-declared observed prefix interval."""
    original = [int(value) for value in meta["frame_indices"]]
    if count < 2:
        raise ValueError("--observed-frame-count must be at least 2.")
    if count == len(original):
        return original
    values = np.rint(np.linspace(original[0], original[-1], count)).astype(int).tolist()
    if len(set(values)) != count:
        raise ValueError("--observed-frame-count is too large for the observed-prefix interval.")
    return values


def load_scenes(args, out: Path) -> list[Scene]:
    metas = core.read_jsonl(args.data / "meta" / "test.jsonl")
    rows = {row["scene_id"]: row for row in core.read_jsonl(args.data / "swift" / "c4_scaffold" / "test.jsonl")}
    chosen = core.select_scenes(metas, args.scene_count, args.seed, args.scenes)
    scenes = []
    for meta in chosen:
        video = runner.decode_video(Path(meta["video_path"]))
        sid = meta["scene_id"]
        indices = observed_indices(meta, args.observed_frame_count)
        scene_meta = {**meta, "frame_indices": indices}
        scenes.append(Scene(sid, scene_meta["parent_id"], rows[sid], scene_meta, video[indices], out / "scenes" / sid))
    return scenes


def public_config(args) -> dict[str, Any]:
    config = vars(args).copy()
    config.pop("scenes", None)
    config["solver_scaffold"] = str(SOLVER_SOURCE_PATH.relative_to(ROOT))
    config["solver_scaffold_sha256"] = solver_digest()
    config["agent_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    config["feedback_sha256"] = hashlib.sha256(Path(interaction_feedback.__file__).read_bytes()).hexdigest()
    return {key: str(value) if isinstance(value, Path) else value for key, value in config.items()}


def write_summary(out: Path, scenes: list[Scene], args) -> None:
    records, predictions = [], []
    for scene in scenes:
        incumbent = scene.incumbent
        record = {"scene_id": scene.sid, "parent_id": scene.parent_id, "runnable": bool(incumbent and incumbent.runs),
                  "calls": sum(row.get("request_id") is not None for row in scene.trace), "trace": scene.trace}
        if incumbent and incumbent.comparison is not None:
            record["final_prefix_losses"] = {stage.name: incumbent.loss(stage) for stage in scene.stages}
        records.append(record)
        if incumbent and incumbent.program:
            predictions.append({"scene_id": scene.sid, "response": "<physics>\n[]\n</physics>\n```python\n" + incumbent.program + "\n```"})
    core.write_json(out / "summary.json", {"config": public_config(args), "scenes": records})
    core.write_jsonl(out / "pred.jsonl", predictions)
    if report is not None:
        report.write_report(out)


def evaluate_heldout(out: Path, scenes: list[Scene], args) -> None:
    """Only after all choices, run each selected program on the held-out suffix."""
    import evaluate

    results = []
    old_limit = os.environ.get("P2P_MAX_FRAMES")
    secrets = {key: os.environ.pop(key) for key in ("QWEN_API_KEY", "DASHSCOPE_API_KEY") if key in os.environ}
    try:
        for number, scene in enumerate(scenes, 1):
            print(f"[IoU {number}/{len(scenes)}] {scene.sid}", flush=True)
            if scene.incumbent is None or scene.incumbent.program is None or not scene.incumbent.runs:
                result = {**evaluate.FAILED_ROLLOUT, "sim_success": 0.0, "sim_error": "no_runnable_candidate"}
            else:
                # The training loop only rendered the visible prefix. Extend the
                # chosen, unchanged program to the original full video length.
                count = len(evaluate.decode_gray(Path(scene.meta["video_path"])))
                os.environ["P2P_MAX_FRAMES"] = str(count)
                result = evaluate.simulate(scene.meta, scene.incumbent.program, args.eval_timeout, out / "iou_videos")
            results.append({"scene_id": scene.sid, "parent_id": scene.parent_id,
                            "heldout_start_frame": scene.meta["heldout_start_frame"], **result})
            core.write_json(out / "iou_results.json", {"complete": number == len(scenes), "scenes": results,
                "mean_iou_observed": sum(row["iou_observed"] for row in results) / len(results),
                "mean_iou_heldout": sum(row["iou_heldout"] for row in results) / len(results),
                "failed_rollouts_count_as_zero": True})
            write_iou_report(out)
    finally:
        if old_limit is None:
            os.environ.pop("P2P_MAX_FRAMES", None)
        else:
            os.environ["P2P_MAX_FRAMES"] = old_limit
        os.environ.update(secrets)


def write_iou_report(out: Path) -> None:
    if report is None:
        return
    data = json.loads((out / "iou_results.json").read_text(encoding="utf-8"))
    rows = "".join(f'<tr><td>{html.escape(s["scene_id"])}</td>'
                   f'<td>{s["iou_observed"]:.4f}</td><td>{s["iou_heldout"]:.4f}</td>'
                   f'<td>{"成功" if s["sim_success"] else html.escape(s.get("sim_error", "失败"))}</td></tr>'
                   for s in data["scenes"])
    section = ('<section class="iou-summary"><h2>整体前景 Occupancy IoU</h2>'
               '<p>每隔三帧计算整体前景占据 IoU；保留后缀未用于迭代选择。失败 rollout 记为 0。'
               '此指标不能单独证明多材料接触正确。</p>'
               f'<p>观测前缀平均：{data["mean_iou_observed"]:.4f}　'
               f'保留后缀平均：{data["mean_iou_heldout"]:.4f}　'
               f'已评估：{len(data["scenes"])}</p>'
               '<table><thead><tr><th>场景</th><th>前缀 IoU</th><th>后缀 IoU</th><th>完整运行</th></tr></thead>'
               f'<tbody>{rows}</tbody></table></section>')
    page = report.build_html(out)
    (out / "report.html").write_text(page.replace('<section class="scene-grid">', section + '<section class="scene-grid">', 1), encoding="utf-8")


def dry_run(scenes: list[Scene], args, out: Path) -> None:
    details = []
    for scene in scenes:
        content = base_messages(scene)[1]["content"]
        details.append({"scene_id": scene.sid, "parent_id": scene.parent_id,
                        "image_parts": sum(part["type"] == "image_url" for part in content),
                        "required_rollout_frames": scene.obs_end})
    core.write_json(out / "dry_run.json", {"config": public_config(args), "requests": details})
    print(f"Dry run validated {len(scenes)} scaffold-agent scenes. No API request was made.")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "sft_v1")
    parser.add_argument("--out-root", type=Path, default=HERE / "runs")
    parser.add_argument("--name", default="scaffold_pilot8_r3")
    parser.add_argument("--scene-count", type=int, default=16)
    parser.add_argument("--observed-frame-count", type=int, default=32,
                        help="Number of evenly resampled frames from the original observed 70%% prefix.")
    parser.add_argument("--scenes", nargs="*")
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--base-url", default=os.environ.get("QWEN_API_BASE_URL", core.DEFAULT_BASE_URL))
    parser.add_argument("--model", default=os.environ.get("QWEN_MODEL", core.DEFAULT_MODEL))
    parser.add_argument("--max-tokens", type=int, default=4000)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--request-timeout", type=int, default=600)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--sim-timeout", type=int, default=120)
    parser.add_argument("--eval-timeout", type=int, default=300)
    parser.add_argument("--protected-baseline", action="store_true",
                        help="Start from a verified neutral MPM rollout, then let the API edit only SCENE_CONFIG.")
    parser.add_argument("--scaffold-rounds", type=int, default=3)
    parser.add_argument("--stage-rounds", type=int, default=3)
    parser.add_argument("--repair-rounds", type=int, default=1,
                        help="Additional API repair attempts per invalid candidate; these may incur extra cost.")
    parser.add_argument("--guard", type=float, default=0.02)
    parser.add_argument("--min-improvement", type=float, default=0.005)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.scene_count < 1:
        raise ValueError("--scene-count must be positive.")
    args.protected_baseline = True
    # Fail before creating a run directory if the caller forgot credentials.
    client = None if args.dry_run else core.QwenClient(args.base_url, args.model,
                   timeout=args.request_timeout, retries=args.retries, thinking=args.thinking)
    out = args.out_root / args.name
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing run: {out}")
    out.mkdir(parents=True, exist_ok=False)
    scenes = load_scenes(args, out)
    core.write_json(out / "manifest.json", {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": ("pure API protected-framework MPM agent; starts from a verified neutral rollout and the VLM edits only SCENE_CONFIG"
                    if args.protected_baseline else
                    "pure API scaffolded MPM agent; the VLM edits only SCENE_CONFIG, not the fixed solver kernel"),
        "selection": [{"scene_id": item.sid, "parent_id": item.parent_id, "variant": item.meta["variant"]} for item in scenes],
        "config": public_config(args),
    })
    if args.dry_run:
        dry_run(scenes, args, out)
        return
    assert client is not None
    for number, scene in enumerate(scenes, 1):
        print(f"[{number}/{len(scenes)}] {scene.sid}", flush=True)
        run_scene(scene, client, args)
        write_summary(out, scenes[:number], args)
    write_summary(out, scenes, args)
    evaluate_heldout(out, scenes, args)
    print(f"Finished. Results: {out}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (core.ApiError, FileExistsError, FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error

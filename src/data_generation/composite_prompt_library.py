"""Prompt libraries for composite recipe generation and held-out evaluation."""

from __future__ import annotations

import random


COMPOSITE_PROMPT_LIBRARY = {
    "stacked_tower": {
        "train": [
            "stacked tower",
            "tower with sphere top",
            "cylinder on base with ball top",
            "pillar tower with round top",
            "tower with a ball on top",
            "base with center pillar and sphere",
            "round cap tower on square base",
        ],
        "heldout": [
            "base block with central pillar and round top",
            "tower pedestal with a sphere cap",
            "square base with a tall center pillar and sphere",
            "block pedestal topped by a cylinder and round cap",
            "square platform carrying a center post and top sphere",
            "broad base with one pillar rising to a round cap",
        ],
    },
    "dual_cylinders": {
        "train": [
            "double post base",
            "two cylinders on a base",
            "dual pillars on platform",
            "platform with two posts",
            "double tower base",
            "paired cylinders on a pedestal",
            "two round pillars on one base",
        ],
        "heldout": [
            "platform carrying two round posts",
            "base with twin cylinders",
            "wide base with two matching vertical cylinders",
            "pedestal holding a pair of upright posts",
            "single platform supporting two equal cylinders",
            "broad block base with twin round pillars",
        ],
    },
    "sphere_on_base": {
        "train": [
            "sphere on platform",
            "ball on wide base",
            "display stand with sphere",
            "round top on broad base",
            "wide pedestal with sphere",
            "single sphere on pedestal",
            "one ball resting on a square base",
        ],
        "heldout": [
            "broad pedestal with a ball on top",
            "wide stand supporting one sphere",
            "rectangular base with a centered sphere above it",
            "broad block stand topped by one sphere",
            "single round cap sitting above a broad base",
            "flat pedestal carrying one centered ball",
        ],
    },
    "dual_spheres_base": {
        "train": [
            "double sphere pedestal",
            "two spheres on a base",
            "twin balls on platform",
            "base with two spheres",
            "paired spheres on one stand",
        ],
        "heldout": [
            "rectangular base supporting two spheres",
            "platform carrying a pair of balls",
            "wide base with twin round spheres",
            "single pedestal with one sphere on each side",
            "broad block stand topped by two matching balls",
        ],
    },
    "offset_blocks": {
        "train": [
            "offset stacked blocks",
            "shifted cubes",
            "stepped block shape",
            "staggered two block stack",
            "offset upper block",
            "two blocks with shifted top",
            "side-shifted upper cube",
        ],
        "heldout": [
            "lower block with an upper block shifted to one side",
            "two stacked blocks with the top one offset",
            "two-level block stack with the top shifted sideways",
            "base block carrying an offset upper cube",
            "bottom block with a laterally shifted top block",
            "stacked cubes where the upper one is pushed aside",
        ],
    },
    "sphere_bridge": {
        "train": [
            "two spheres with bridge",
            "paired balls on a bar",
            "bridge over two spheres",
            "bar across two balls",
            "two round supports with top bar",
            "bridge block over twin spheres",
            "top beam over two balls",
        ],
        "heldout": [
            "bridge bar resting across two spheres",
            "two round supports with a block bridge above",
            "top beam spanning two spheres",
            "horizontal block bridge supported by two balls",
            "raised bridge block carried by a pair of spheres",
            "two spheres holding up a straight beam",
        ],
    },
    "arch_posts": {
        "train": [
            "archway shape",
            "two posts with top beam",
            "bridge-like block frame",
            "block arch with two supports",
            "frame with top cross beam",
            "two upright blocks with top bar",
            "rectangular frame on two posts",
        ],
        "heldout": [
            "two upright posts joined by a top beam",
            "rectangular arch frame",
            "two vertical supports connected by a cross beam",
            "block frame shaped like an archway",
            "double post frame with a beam across the top",
            "two square supports holding an overhead block",
        ],
    },
    "ramp_tower": {
        "train": [
            "ramp with cylinder tower",
            "sloped base and pillar",
            "wedge base with post",
            "sloped stand with tower",
            "ramp base with round pillar",
            "wedge platform with round post",
            "slanted base with center tower",
        ],
        "heldout": [
            "sloped base with a vertical cylinder and sphere",
            "wedge stand holding a round pillar and top ball",
            "ramp-like base with a center post and round top",
            "slanted pedestal carrying a cylinder topped by a sphere",
            "angled base supporting a tall round post and cap sphere",
            "wedge pedestal with a centered cylinder and top ball",
        ],
    },
    "pyramid_platform": {
        "train": [
            "pyramid on platform",
            "raised pyramid base",
            "pyramid display stand",
            "platform with pyramid top",
            "pyramid sitting on a base",
            "single pyramid on block platform",
            "rectangular base with center pyramid",
        ],
        "heldout": [
            "rectangular platform with a pyramid on top",
            "raised base supporting a centered pyramid",
            "flat base with one pyramid rising from the center",
            "block platform carrying a single pyramid",
            "wide base with one pyramid placed in the middle",
            "pedestal block topped by one centered pyramid",
        ],
    },
    "side_spheres_bar": {
        "train": [
            "bar with side spheres",
            "horizontal beam and side balls",
            "crossbar with spheres",
            "beam with round ends",
            "post with side spheres",
            "single post with round-ended bar",
            "center post and side balls",
        ],
        "heldout": [
            "upright post with a side-to-side bar and spheres at the ends",
            "center post with a crossbar capped by side spheres",
            "vertical support with a beam and spheres on both ends",
            "single post holding a horizontal bar with round tips",
            "one center support carrying a beam with balls on the ends",
            "vertical post with a horizontal bar and round end caps",
        ],
    },
    "stepped_platform": {
        "train": [
            "three-step platform",
            "stacked stepped base",
            "tiered block platform",
            "three level block base",
            "stepped pedestal",
            "three rising block levels",
            "tiered three-layer base",
        ],
        "heldout": [
            "three stacked rectangular platform levels",
            "tiered three-step pedestal",
            "three rising rectangular steps",
            "stacked base with three platform tiers",
            "three block tiers rising upward from one base",
            "layered pedestal made from three stacked platforms",
        ],
    },
    "stepped_pyramid": {
        "train": [
            "stepped pyramid pedestal",
            "tiered base with pyramid top",
            "three-step base with pyramid",
            "pyramid on stepped platform",
            "layered pedestal with one pyramid",
        ],
        "heldout": [
            "three platform levels supporting a centered pyramid",
            "tiered pedestal topped by a pyramid",
            "stepped base carrying one pyramid in the middle",
            "layered block base with a pyramid at the top",
            "three-step platform rising to a single pyramid",
        ],
    },
    "stepped_pyramid_pair": {
        "train": [
            "stepped twin pyramids",
            "tiered base with two pyramids",
            "double pyramid on stepped platform",
            "stepped pedestal with twin pyramids",
            "layered base carrying two pyramids",
        ],
        "heldout": [
            "three platform levels supporting two pyramids",
            "tiered pedestal topped by a pair of pyramids",
            "stepped base carrying twin pyramids",
            "layered block base with two pyramids at the top",
            "three-step platform rising to matching pyramids",
        ],
    },
    "pyramid_pair": {
        "train": [
            "paired pyramids",
            "offset double pyramids",
            "two pyramids on base",
            "double pyramid platform",
            "base with twin pyramids",
            "twin pyramids on one platform",
            "pair of pyramids on a block base",
        ],
        "heldout": [
            "rectangular base with two pyramids",
            "platform carrying twin pyramids",
            "block base supporting a pair of pyramids",
            "two pyramids standing on one rectangular platform",
            "single platform topped by two matching pyramids",
            "broad rectangular base with a pyramid on each side",
        ],
    },
    "cylinder_bridge": {
        "train": [
            "two cylinders with top beam",
            "cylinder bridge frame",
            "beam across two round posts",
            "top bar on twin cylinders",
            "cylinders supporting bridge block",
        ],
        "heldout": [
            "two round pillars carrying a block bridge",
            "paired cylinders holding up a straight beam",
            "bridge bar resting on two upright cylinders",
            "two cylinder posts connected by a top block",
            "round post frame with a beam across the top",
        ],
    },
    "pyramid_tower": {
        "train": [
            "pyramid tower with sphere cap",
            "base with pyramid and top sphere",
            "pyramid pedestal with round cap",
            "pyramid topped by a sphere on base",
            "block base with pyramid tower",
        ],
        "heldout": [
            "square base carrying a pyramid with a sphere on top",
            "pyramid rise from base capped by a round ball",
            "block platform with centered pyramid and top sphere",
            "one pyramid tower on a base with a sphere cap",
            "pedestal base supporting a pyramid and round topper",
        ],
    },
    "stepped_tower": {
        "train": [
            "stepped tower",
            "tiered base with center pillar",
            "tower on stepped pedestal",
            "three-step tower with sphere",
            "stacked steps with cylinder top",
        ],
        "heldout": [
            "three platform levels supporting a central cylinder and sphere",
            "tiered pedestal with tower and round top",
            "stepped base carrying a tall pillar and ball",
            "layered block base with a center post and sphere cap",
            "three-step pedestal topped by a cylinder and sphere",
        ],
    },
    "pyramid_bridge": {
        "train": [
            "bridge over two pyramids",
            "beam on twin pyramids",
            "two pyramids with top bar",
            "pyramid supports with beam",
            "top block across paired pyramids",
        ],
        "heldout": [
            "rectangular base with two pyramids supporting a beam",
            "pair of pyramids carrying a top block",
            "two pyramid supports joined by a beam",
            "broad base with a pyramid on each side and a top bar",
            "twin pyramids holding up a straight bridge block",
        ],
    },
    "tower_bridge": {
        "train": [
            "double tower bridge",
            "two capped pillars with beam",
            "twin tower posts joined by a beam",
            "bridge across two sphere-topped pillars",
            "paired towers with round caps and beam",
        ],
        "heldout": [
            "two sphere-capped pillars connected by a top beam",
            "twin tower posts with round caps and a bridge block",
            "double pillar towers joined across the top",
            "two vertical towers with spheres and a beam between them",
            "paired round-capped posts carrying an overhead beam",
        ],
    },
    "capped_arch_posts": {
        "train": [
            "capped arch frame",
            "two square towers with round caps and beam",
            "block arch with capped posts",
            "two block posts with top caps and beam",
            "arched block frame with round caps",
        ],
        "heldout": [
            "two square supports with round tops and a beam",
            "double block pillars capped with spheres and joined by a beam",
            "rectangular arch frame with rounded caps",
            "two upright block posts with round caps and top bar",
            "capped block arch with two round tops",
        ],
    },
    "stepped_pyramid_bridge": {
        "train": [
            "stepped pyramid bridge",
            "tiered base with twin pyramids and beam",
            "three-step pyramid bridge",
            "beam over twin pyramids on stepped base",
            "layered pyramid bridge stand",
        ],
        "heldout": [
            "three platform levels supporting two pyramids and a beam",
            "tiered pedestal with paired pyramids carrying a top block",
            "stepped base with twin pyramids under a bridge beam",
            "layered block base with two pyramids and an overhead bar",
            "three-step platform rising to matching pyramids and a beam",
        ],
    },
}


def sample_composite_prompt(
    recipe_name: str,
    *,
    include_heldout: bool = True,
    heldout_probability: float = 0.2,
) -> tuple[str, str]:
    prompt_groups = COMPOSITE_PROMPT_LIBRARY[recipe_name]
    if include_heldout and prompt_groups["heldout"] and random.random() < heldout_probability:
        return random.choice(prompt_groups["heldout"]), "heldout"
    return random.choice(prompt_groups["train"]), "train"


def classify_composite_prompt(recipe_name: str, prompt: str) -> str:
    prompt_groups = COMPOSITE_PROMPT_LIBRARY.get(recipe_name, {})
    if prompt in prompt_groups.get("heldout", []):
        return "heldout"
    return "train"


def heldout_prompt_cases() -> list[dict]:
    cases: list[dict] = []
    for recipe_name, prompt_groups in COMPOSITE_PROMPT_LIBRARY.items():
        for prompt in prompt_groups["heldout"]:
            cases.append({"prompt": prompt, "expected_recipe": recipe_name})
    return cases

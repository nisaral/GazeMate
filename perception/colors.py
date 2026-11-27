"""HSV colour presets for ColorDetector, plus a tiny instruction parser.

parse_instruction("find the blue bottle") -> "blue"
Upgrade path (Phase 9): replace parse_instruction with an LLM / open-vocabulary detector
(e.g. OWL-ViT / Grounding-DINO) that returns the same (u, v, visible) interface.
"""
import re

COLORS = {
    "red":    [((0, 120, 70), (10, 255, 255)), ((170, 120, 70), (180, 255, 255))],
    "orange": [((10, 120, 90), (22, 255, 255))],
    "yellow": [((22, 100, 100), (35, 255, 255))],
    "green":  [((40, 70, 50), (85, 255, 255))],
    "blue":   [((95, 120, 50), (130, 255, 255))],
    "purple": [((130, 70, 50), (165, 255, 255))],
}

# RGBA used by the mock robot / sim for each colour's target ball
SIM_RGBA = {
    "red": (1, .1, .1, 1), "orange": (1, .5, 0, 1), "yellow": (1, .9, .1, 1),
    "green": (.1, .9, .1, 1), "blue": (.1, .3, 1, 1), "purple": (.6, .1, .9, 1),
}


def parse_instruction(text):
    """Return the first known colour mentioned in a natural-language instruction, else None."""
    for word in re.findall(r"[a-z]+", text.lower()):
        if word in COLORS:
            return word
    return None

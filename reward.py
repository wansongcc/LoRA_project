"""Programmatic reward for SVG logo generation.

The public entry point is ``reward(prompt, model_output) -> float``.  The
implementation is intentionally dependency-free so it can be imported by
training and evaluation scripts in minimal environments.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import xml.etree.ElementTree as ET
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


GRAPHIC_TAGS = {
    "path",
    "circle",
    "rect",
    "ellipse",
    "polygon",
    "polyline",
    "line",
    "text",
    "g",
}

LEAF_GRAPHIC_TAGS = GRAPHIC_TAGS - {"g"}

DANGEROUS_TAGS = {
    "script",
    "iframe",
    "foreignobject",
    "image",
    "video",
    "audio",
    "animate",
    "animatetransform",
    "animatemotion",
    "set",
}

COLOR_NAMES = {
    "black": "#000000",
    "white": "#ffffff",
    "red": "#d62828",
    "blue": "#2563eb",
    "green": "#2e7d32",
    "yellow": "#facc15",
    "orange": "#f97316",
    "purple": "#7e22ce",
    "gray": "#808080",
    "grey": "#808080",
    "gold": "#d4af37",
    "silver": "#c0c0c0",
    "pink": "#ec4899",
    "cyan": "#06b6d4",
    "teal": "#14b8a6",
    "navy": "#001f3f",
    "brown": "#7c4a2d",
    "cream": "#f5e6c8",
    "tan": "#d2b48c",
    "amber": "#f59e0b",
    "coral": "#ef7f68",
    "mustard": "#d4a017",
    "olive": "#808000",
    "sage": "#87a96b",
    "forest": "#14532d",
    "mint": "#98ff98",
    "violet": "#8b5cf6",
    "indigo": "#4f46e5",
    "magenta": "#d946ef",
}

COLOR_ALIASES = {
    "grey": "gray",
    "golden": "gold",
    "walnut": "brown",
    "wooden": "brown",
    "off-white": "white",
    "off white": "white",
    "gray-blue": "blue",
    "grey-blue": "blue",
    "pale gray": "gray",
    "pale grey": "gray",
    "deep navy": "navy",
    "forest green": "forest",
}

SVG_RE = re.compile(r"<svg\b[\s\S]*?</svg\s*>", re.IGNORECASE)
FLOAT_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
HEX_RE = re.compile(r"#[0-9a-fA-F]{3,8}\b")
RGB_RE = re.compile(r"rgba?\(([^)]*)\)", re.IGNORECASE)
NAN_INF_RE = re.compile(r"\b(?:nan|inf|infinity)\b", re.IGNORECASE)


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def _local_name(tag: str) -> str:
    if "}" in tag:
        tag = tag.rsplit("}", 1)[-1]
    return tag.lower()


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3:
            return "\n".join(lines[1:-1]).strip()
    return text


def extract_svg(text: Any) -> str:
    """Return the first complete SVG fragment found in text, or an empty string."""
    if text is None:
        return ""
    raw = _strip_code_fence(str(text))
    matches = list(SVG_RE.finditer(raw))
    if matches:
        # Prefer the longest complete SVG if a model emitted multiple fragments.
        match = max(matches, key=lambda m: m.end() - m.start())
        return raw[match.start() : match.end()].strip()
    start = raw.lower().find("<svg")
    if start >= 0:
        return raw[start:].strip()
    return ""


def _extraction_stats(text: Any, svg_text: str) -> Dict[str, Any]:
    raw = "" if text is None else _strip_code_fence(str(text))
    if not svg_text:
        return {"has_svg_fragment": False, "extra_text_ratio": 1.0}
    start = raw.find(svg_text)
    if start < 0:
        return {"has_svg_fragment": True, "extra_text_ratio": 0.0}
    extra = raw[:start].strip() + raw[start + len(svg_text) :].strip()
    return {
        "has_svg_fragment": True,
        "extra_text_ratio": len(extra) / max(1, len(raw)),
        "has_markdown_fence": "```" in raw,
    }


def parse_svg_root(svg_text: str) -> Tuple[Optional[ET.Element], List[str]]:
    errors: List[str] = []
    if not svg_text:
        return None, ["missing_svg"]
    if "<!doctype" in svg_text.lower() or "<!entity" in svg_text.lower():
        errors.append("doctype_or_entity_not_allowed")
    try:
        root = ET.fromstring(svg_text)
    except ET.ParseError as exc:
        return None, errors + [f"xml_parse_error:{exc}"]
    if _local_name(root.tag) != "svg":
        errors.append("root_is_not_svg")
    return root, errors


def collect_elements(root: Optional[ET.Element]) -> List[ET.Element]:
    if root is None:
        return []
    return list(root.iter())


def _style_dict(elem: ET.Element) -> Dict[str, str]:
    style = elem.attrib.get("style", "")
    result: Dict[str, str] = {}
    for part in style.split(";"):
        if ":" not in part:
            continue
        key, value = part.split(":", 1)
        result[key.strip().lower()] = value.strip()
    return result


def _get_attr(elem: ET.Element, name: str, default: Optional[str] = None) -> Optional[str]:
    if name in elem.attrib:
        return elem.attrib.get(name)
    return _style_dict(elem).get(name, default)


def _parse_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    if value is None:
        return default
    match = FLOAT_RE.search(str(value))
    if not match:
        return default
    try:
        number = float(match.group(0))
    except ValueError:
        return default
    if not math.isfinite(number):
        return default
    return number


def _parse_float_list(value: Any) -> List[float]:
    if value is None:
        return []
    nums: List[float] = []
    for match in FLOAT_RE.finditer(str(value)):
        try:
            number = float(match.group(0))
        except ValueError:
            continue
        if math.isfinite(number):
            nums.append(number)
    return nums


def _normalize_hex(value: str) -> Optional[str]:
    value = value.strip().lower()
    if not value.startswith("#"):
        return None
    raw = value[1:]
    if len(raw) == 3:
        raw = "".join(ch * 2 for ch in raw)
    elif len(raw) == 4:
        raw = "".join(ch * 2 for ch in raw[:3])
    elif len(raw) in (6, 8):
        raw = raw[:6]
    else:
        return None
    if not re.fullmatch(r"[0-9a-f]{6}", raw):
        return None
    return f"#{raw}"


def _rgb_to_hex(parts: str) -> Optional[str]:
    values = [p.strip() for p in parts.split(",")]
    if len(values) < 3:
        return None
    rgb: List[int] = []
    for value in values[:3]:
        try:
            if value.endswith("%"):
                channel = round(float(value[:-1]) * 2.55)
            else:
                channel = round(float(value))
        except ValueError:
            return None
        rgb.append(max(0, min(255, channel)))
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def _hex_to_rgb(value: str) -> Optional[Tuple[int, int, int]]:
    value = _normalize_hex(value) or COLOR_NAMES.get(value.lower())
    if not value:
        return None
    raw = value[1:]
    return int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)


def _extract_css_colors(value: Any) -> List[str]:
    if value is None:
        return []
    text = str(value).lower()
    colors: List[str] = []
    for match in HEX_RE.finditer(text):
        normalized = _normalize_hex(match.group(0))
        if normalized:
            colors.append(normalized)
    for match in RGB_RE.finditer(text):
        normalized = _rgb_to_hex(match.group(1))
        if normalized:
            colors.append(normalized)
    words = re.findall(r"[a-z]+(?:-[a-z]+)?", text)
    for word in words:
        mapped = COLOR_ALIASES.get(word, word)
        if mapped in COLOR_NAMES:
            colors.append(COLOR_NAMES[mapped])
    return colors


def extract_colors(root: Optional[ET.Element]) -> List[str]:
    """Extract normalized fill/stroke/style/gradient colors from the SVG tree."""
    if root is None:
        return []
    colors: List[str] = []
    for elem in root.iter():
        for key, value in elem.attrib.items():
            key_l = key.lower()
            if key_l in {"fill", "stroke", "stop-color", "color"} or key_l == "style":
                colors.extend(_extract_css_colors(value))
        style = _style_dict(elem)
        for key in ("fill", "stroke", "stop-color", "color"):
            colors.extend(_extract_css_colors(style.get(key)))
    return sorted(set(colors))


def _paint_visible(value: Optional[str]) -> bool:
    if value is None:
        return False
    low = value.strip().lower()
    if not low or low in {"none", "transparent"}:
        return False
    if low.startswith("rgba"):
        parts = [p.strip() for p in low[low.find("(") + 1 : low.rfind(")")].split(",")]
        if len(parts) >= 4:
            try:
                return float(parts[3]) > 0.02
            except ValueError:
                return True
    return True


def _opacity(elem: ET.Element, name: str = "opacity", default: float = 1.0) -> float:
    value = _get_attr(elem, name)
    parsed = _parse_float(value, default)
    if parsed is None:
        return default
    return clamp(parsed)


def _is_hidden(elem: ET.Element) -> bool:
    display = (_get_attr(elem, "display") or "").strip().lower()
    visibility = (_get_attr(elem, "visibility") or "").strip().lower()
    return display == "none" or visibility in {"hidden", "collapse"} or _opacity(elem) <= 0.02


def _stroke_width(elem: ET.Element) -> float:
    width = _parse_float(_get_attr(elem, "stroke-width"), 1.0)
    return 1.0 if width is None else max(0.0, width)


def _is_visible_graphic(elem: ET.Element) -> bool:
    tag = _local_name(elem.tag)
    if tag not in LEAF_GRAPHIC_TAGS or _is_hidden(elem):
        return False
    fill_default = "none" if tag in {"line", "polyline"} else "black"
    fill = _get_attr(elem, "fill", fill_default)
    stroke = _get_attr(elem, "stroke", "none")
    fill_visible = _paint_visible(fill) and _opacity(elem, "fill-opacity", 1.0) > 0.02
    stroke_visible = (
        _paint_visible(stroke)
        and _stroke_width(elem) > 0.0
        and _opacity(elem, "stroke-opacity", 1.0) > 0.02
    )
    if tag == "text":
        return bool("".join(elem.itertext()).strip()) and (fill_visible or stroke_visible)
    return fill_visible or stroke_visible


def _parse_viewbox(root: Optional[ET.Element]) -> Optional[Tuple[float, float, float, float]]:
    if root is None:
        return None
    nums = _parse_float_list(root.attrib.get("viewBox") or root.attrib.get("viewbox"))
    if len(nums) != 4:
        return None
    x, y, width, height = nums
    if width <= 0 or height <= 0:
        return None
    return x, y, width, height


def _parse_canvas_size(root: Optional[ET.Element]) -> Optional[Tuple[float, float]]:
    if root is None:
        return None
    width = _parse_float(root.attrib.get("width"))
    height = _parse_float(root.attrib.get("height"))
    if width is not None and height is not None and width > 0 and height > 0:
        return width, height
    viewbox = _parse_viewbox(root)
    if viewbox is not None:
        return viewbox[2], viewbox[3]
    return None


BBox = Tuple[float, float, float, float]


def _bbox_union(boxes: Sequence[BBox]) -> Optional[BBox]:
    if not boxes:
        return None
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def _bbox_area(box: BBox) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _clip_bbox(box: BBox, viewbox: Tuple[float, float, float, float]) -> Optional[BBox]:
    vx, vy, vw, vh = viewbox
    clipped = (max(box[0], vx), max(box[1], vy), min(box[2], vx + vw), min(box[3], vy + vh))
    if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
        return None
    return clipped


def _pairs_bbox(nums: Sequence[float]) -> Optional[BBox]:
    if len(nums) < 2:
        return None
    xs = nums[0::2]
    ys = nums[1::2]
    if not xs or not ys:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def _element_bbox(elem: ET.Element) -> Optional[BBox]:
    tag = _local_name(elem.tag)
    if tag == "circle":
        cx = _parse_float(elem.attrib.get("cx"), 0.0)
        cy = _parse_float(elem.attrib.get("cy"), 0.0)
        r = _parse_float(elem.attrib.get("r"), 0.0)
        if cx is None or cy is None or r is None or r <= 0:
            return None
        return cx - r, cy - r, cx + r, cy + r
    if tag == "ellipse":
        cx = _parse_float(elem.attrib.get("cx"), 0.0)
        cy = _parse_float(elem.attrib.get("cy"), 0.0)
        rx = _parse_float(elem.attrib.get("rx"), 0.0)
        ry = _parse_float(elem.attrib.get("ry"), 0.0)
        if None in (cx, cy, rx, ry) or rx <= 0 or ry <= 0:
            return None
        return cx - rx, cy - ry, cx + rx, cy + ry
    if tag == "rect":
        x = _parse_float(elem.attrib.get("x"), 0.0)
        y = _parse_float(elem.attrib.get("y"), 0.0)
        width = _parse_float(elem.attrib.get("width"))
        height = _parse_float(elem.attrib.get("height"))
        if x is None or y is None or width is None or height is None or width <= 0 or height <= 0:
            return None
        return x, y, x + width, y + height
    if tag == "line":
        nums = [
            _parse_float(elem.attrib.get("x1"), 0.0),
            _parse_float(elem.attrib.get("y1"), 0.0),
            _parse_float(elem.attrib.get("x2"), 0.0),
            _parse_float(elem.attrib.get("y2"), 0.0),
        ]
        if any(v is None for v in nums):
            return None
        x1, y1, x2, y2 = [float(v) for v in nums]
        pad = max(1.0, _stroke_width(elem) / 2.0)
        return min(x1, x2) - pad, min(y1, y2) - pad, max(x1, x2) + pad, max(y1, y2) + pad
    if tag in {"polygon", "polyline"}:
        return _pairs_bbox(_parse_float_list(elem.attrib.get("points")))
    if tag == "path":
        return _pairs_bbox(_parse_float_list(elem.attrib.get("d")))
    if tag == "text":
        text = "".join(elem.itertext()).strip()
        x = _parse_float(elem.attrib.get("x"), 0.0)
        y = _parse_float(elem.attrib.get("y"), 0.0)
        font_size = _parse_float(_get_attr(elem, "font-size"), 16.0) or 16.0
        if x is None or y is None:
            return None
        return x, y - font_size, x + max(1, len(text)) * font_size * 0.6, y
    return None


def _all_numbers(svg_text: str) -> List[float]:
    return _parse_float_list(svg_text)


def _tag_counts(elements: Iterable[ET.Element]) -> Counter:
    return Counter(_local_name(elem.tag) for elem in elements)


def _analysis(prompt: Any, model_output: Any) -> Dict[str, Any]:
    svg_text = extract_svg(model_output)
    extraction = _extraction_stats(model_output, svg_text)
    root, errors = parse_svg_root(svg_text)
    elements = collect_elements(root)
    tag_counts = _tag_counts(elements)
    leaf_graphics = [e for e in elements if _local_name(e.tag) in LEAF_GRAPHIC_TAGS]
    visible_leaf_graphics = [e for e in leaf_graphics if _is_visible_graphic(e)]
    graphic_elements = [e for e in elements if _local_name(e.tag) in GRAPHIC_TAGS]
    dangerous = [e for e in elements if _local_name(e.tag) in DANGEROUS_TAGS]
    colors = extract_colors(root)
    viewbox = _parse_viewbox(root)
    size = _parse_canvas_size(root)
    bboxes = [(e, _element_bbox(e)) for e in visible_leaf_graphics]
    bboxes = [(e, b) for e, b in bboxes if b is not None]
    numbers = _all_numbers(svg_text)
    return {
        "prompt": "" if prompt is None else str(prompt),
        "output": "" if model_output is None else str(model_output),
        "svg_text": svg_text,
        "root": root,
        "errors": errors,
        "extraction": extraction,
        "elements": elements,
        "tag_counts": tag_counts,
        "graphic_elements": graphic_elements,
        "leaf_graphics": leaf_graphics,
        "visible_leaf_graphics": visible_leaf_graphics,
        "dangerous": dangerous,
        "colors": colors,
        "viewbox": viewbox,
        "size": size,
        "bboxes": bboxes,
        "numbers": numbers,
        "contains_nan_inf": bool(NAN_INF_RE.search(svg_text)),
        "contains_external": bool(re.search(r"https?://|data:|base64", svg_text, re.IGNORECASE)),
    }


def score_validity(ctx: Dict[str, Any]) -> float:
    if not ctx["svg_text"]:
        return 0.0
    score = 0.0
    score += 0.18 if ctx["extraction"].get("has_svg_fragment") else 0.0
    score += 0.27 if ctx["root"] is not None and not any(e.startswith("xml_parse_error") for e in ctx["errors"]) else 0.0
    score += 0.15 if ctx["root"] is not None and _local_name(ctx["root"].tag) == "svg" else 0.0
    score += 0.15 if ctx["viewbox"] is not None or ctx["size"] is not None else 0.0
    score += 0.15 if ctx["leaf_graphics"] else 0.0
    score += 0.10 if not ctx["dangerous"] and "doctype_or_entity_not_allowed" not in ctx["errors"] else 0.0
    extra = ctx["extraction"].get("extra_text_ratio", 0.0)
    if extra > 0.0:
        score -= min(0.20, extra * 0.60)
    if ctx["extraction"].get("has_markdown_fence"):
        score -= 0.05
    return clamp(score)


def _coordinate_sanity(ctx: Dict[str, Any]) -> float:
    if ctx["contains_nan_inf"]:
        return 0.0
    numbers = ctx["numbers"]
    if not numbers:
        return 0.3
    max_abs = max(abs(n) for n in numbers)
    if max_abs > 1e6:
        return 0.0
    reference = 256.0
    if ctx["viewbox"] is not None:
        vx, vy, vw, vh = ctx["viewbox"]
        reference = max(abs(vx), abs(vy), vw, vh, 1.0)
    extreme = sum(1 for n in numbers if abs(n) > reference * 20.0 and abs(n) > 1000.0)
    mild = sum(1 for n in numbers if abs(n) > reference * 5.0 and abs(n) > 500.0)
    ratio = (extreme * 1.0 + mild * 0.35) / max(1, len(numbers))
    return clamp(1.0 - ratio * 4.0)


def _foreground_bboxes(ctx: Dict[str, Any]) -> List[BBox]:
    boxes: List[BBox] = []
    viewbox = ctx["viewbox"]
    all_boxes = [b for _, b in ctx["bboxes"]]
    for _elem, box in ctx["bboxes"]:
        if viewbox is not None:
            clipped = _clip_bbox(box, viewbox)
            if clipped is None:
                continue
            view_area = viewbox[2] * viewbox[3]
            if len(all_boxes) > 1 and _bbox_area(clipped) / max(1.0, view_area) > 0.92:
                # Treat full-canvas backplates as background, not content coverage.
                continue
            boxes.append(clipped)
        else:
            boxes.append(box)
    return boxes or all_boxes


def _bbox_coverage_score(ctx: Dict[str, Any]) -> float:
    boxes = _foreground_bboxes(ctx)
    if not boxes:
        return 0.0
    union = _bbox_union(boxes)
    if union is None:
        return 0.0
    if ctx["viewbox"] is None:
        area = _bbox_area(union)
        return 0.6 if area > 10 else 0.2
    view_area = ctx["viewbox"][2] * ctx["viewbox"][3]
    coverage = _bbox_area(union) / max(1.0, view_area)
    if coverage < 0.002:
        return 0.1
    if coverage < 0.02:
        return 0.45
    if coverage <= 0.75:
        return 1.0
    if coverage <= 1.0:
        return 0.75
    return 0.45


def _path_closure_score(ctx: Dict[str, Any]) -> float:
    filled_paths = []
    for elem in ctx["visible_leaf_graphics"]:
        if _local_name(elem.tag) != "path":
            continue
        fill = _get_attr(elem, "fill", "black")
        if _paint_visible(fill) and _opacity(elem, "fill-opacity", 1.0) > 0.02:
            filled_paths.append(elem)
    if not filled_paths:
        return 1.0
    closed = sum(1 for elem in filled_paths if re.search(r"[zZ]\s*$|[zZ]\b", elem.attrib.get("d", "")))
    return clamp(closed / max(1, len(filled_paths)))


def score_geometry(ctx: Dict[str, Any]) -> float:
    if ctx["root"] is None or not ctx["leaf_graphics"]:
        return 0.0
    viewbox_score = 1.0 if ctx["viewbox"] is not None else 0.35
    dimension_score = 1.0 if ctx["size"] is not None else 0.35
    if ctx["viewbox"] is not None:
        ratio = ctx["viewbox"][2] / ctx["viewbox"][3]
    elif ctx["size"] is not None:
        ratio = ctx["size"][0] / ctx["size"][1]
    else:
        ratio = 1.0
    if 0.5 <= ratio <= 2.0:
        ratio_score = 1.0
    elif 0.25 <= ratio <= 4.0:
        ratio_score = 0.65
    else:
        ratio_score = 0.25
    score = (
        0.20 * viewbox_score
        + 0.12 * dimension_score
        + 0.15 * ratio_score
        + 0.23 * _coordinate_sanity(ctx)
        + 0.20 * _bbox_coverage_score(ctx)
        + 0.10 * _path_closure_score(ctx)
    )
    return clamp(score)


def _element_count_score(count: int) -> float:
    if count <= 0:
        return 0.0
    if count == 1:
        return 0.25
    if count == 2:
        return 0.45
    if 3 <= count <= 6:
        return 0.85
    if 7 <= count <= 30:
        return 1.0
    if 31 <= count <= 40:
        return 0.85
    if 41 <= count <= 80:
        return 0.55
    return 0.25


def _color_count_score(count: int) -> float:
    if count <= 0:
        return 0.15
    if count == 1:
        return 0.55
    if 2 <= count <= 6:
        return 1.0
    if 7 <= count <= 10:
        return 0.75
    return 0.45


def score_visual_structure(ctx: Dict[str, Any]) -> float:
    if ctx["root"] is None or not ctx["leaf_graphics"]:
        return 0.0
    visible_count = len(ctx["visible_leaf_graphics"])
    total_count = len(ctx["leaf_graphics"])
    visible_ratio = visible_count / max(1, total_count)
    visible_score = clamp(visible_ratio)
    tag_types = {_local_name(elem.tag) for elem in ctx["visible_leaf_graphics"]}
    diversity_score = clamp(len(tag_types) / 3.0)
    if visible_count >= 3 and "path" in tag_types:
        diversity_score = max(diversity_score, 0.8)
    score = (
        0.35 * _element_count_score(visible_count)
        + 0.25 * _color_count_score(len(ctx["colors"]))
        + 0.25 * visible_score
        + 0.15 * diversity_score
    )
    return clamp(score)


def _prompt_hex_colors(prompt: str) -> List[str]:
    return [c for c in (_normalize_hex(m.group(0)) for m in HEX_RE.finditer(prompt)) if c]


def _prompt_color_words(prompt: str) -> List[str]:
    lower = prompt.lower()
    found: List[str] = []
    for phrase, mapped in COLOR_ALIASES.items():
        if re.search(rf"\b{re.escape(phrase)}\b", lower):
            found.append(mapped)
    for name in COLOR_NAMES:
        if re.search(rf"\b{re.escape(name)}\b", lower):
            found.append(name)
    return sorted(set(found))


def _color_distance(a: str, b: str) -> float:
    ar = _hex_to_rgb(a)
    br = _hex_to_rgb(b)
    if ar is None or br is None:
        return 999.0
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(ar, br)))


def _score_prompt_colors(prompt: str, svg_colors: Sequence[str]) -> float:
    expected = _prompt_hex_colors(prompt)
    expected.extend(COLOR_NAMES[name] for name in _prompt_color_words(prompt) if name in COLOR_NAMES)
    expected = sorted(set(expected))
    if not expected:
        return 0.60
    if not svg_colors:
        return 0.0
    matched = 0
    for exp in expected:
        if any(_color_distance(exp, actual) <= 90.0 for actual in svg_colors):
            matched += 1
    return clamp(matched / len(expected))


def _path_feature(ctx: Dict[str, Any], pattern: str) -> bool:
    regex = re.compile(pattern)
    return any(
        _local_name(elem.tag) == "path" and regex.search(elem.attrib.get("d", ""))
        for elem in ctx["visible_leaf_graphics"]
    )


def _has_rect_with_rounding(ctx: Dict[str, Any]) -> bool:
    for elem in ctx["visible_leaf_graphics"]:
        if _local_name(elem.tag) == "rect" and (
            (_parse_float(elem.attrib.get("rx"), 0.0) or 0.0) > 0
            or (_parse_float(elem.attrib.get("ry"), 0.0) or 0.0) > 0
        ):
            return True
    return False


def _shape_expectations(prompt: str) -> List[Tuple[str, bool]]:
    lower = prompt.lower()
    return [
        (
            "circle",
            bool(re.search(r"\b(circle|circular|round|ring|disc|coin|medallion|seal)\b", lower)),
        ),
        ("rect", bool(re.search(r"\b(square|box|rectangle|rounded-square|badge|frame)\b", lower))),
        ("triangle", bool(re.search(r"\b(triangle|triangular|mountain|peak|roof)\b", lower))),
        ("star", bool(re.search(r"\b(star|sparkle|burst)\b", lower))),
        ("shield", bool(re.search(r"\b(shield|crest|badge)\b", lower))),
        ("leaf", bool(re.search(r"\b(leaf|leaves|sprout|eco|nature|botanical|plant)\b", lower))),
        ("wave", bool(re.search(r"\b(wave|ocean|water|swirl|curl|ribbon)\b", lower))),
        ("flame", bool(re.search(r"\b(flame|fire)\b", lower))),
        ("heart", bool(re.search(r"\bheart\b", lower))),
        ("arrow", bool(re.search(r"\barrow\b", lower))),
        ("letter", bool(re.search(r"\b(letter|monogram|typography|text|wordmark)\b", lower))),
        ("sun", bool(re.search(r"\b(sun|ray|rays)\b", lower))),
        ("linework", bool(re.search(r"\b(line|stroke|outline|staff|tick)\b", lower))),
    ]


def _shape_matches(ctx: Dict[str, Any]) -> Dict[str, bool]:
    tags = {_local_name(elem.tag) for elem in ctx["visible_leaf_graphics"]}
    curved_path = _path_feature(ctx, r"[CcQqSsTt]")
    angular_path = _path_feature(ctx, r"[LlHhVv]")
    closed_path = _path_feature(ctx, r"[Zz]")
    stroke_shapes = any(
        _paint_visible(_get_attr(elem, "stroke", "none")) for elem in ctx["visible_leaf_graphics"]
    )
    return {
        "circle": "circle" in tags or "ellipse" in tags,
        "rect": "rect" in tags,
        "triangle": "polygon" in tags or (angular_path and closed_path),
        "star": "polygon" in tags or (angular_path and closed_path),
        "shield": "polygon" in tags or ("path" in tags and closed_path),
        "leaf": curved_path and "path" in tags,
        "wave": curved_path,
        "flame": curved_path and "path" in tags,
        "heart": curved_path and "path" in tags,
        "arrow": bool(tags & {"line", "polyline", "polygon"}) or angular_path,
        "letter": "text" in tags or "path" in tags,
        "sun": "circle" in tags or bool(tags & {"line", "polygon"}),
        "linework": stroke_shapes or bool(tags & {"line", "polyline"}),
        "rounded_rect": _has_rect_with_rounding(ctx),
    }


def _score_prompt_shapes(prompt: str, ctx: Dict[str, Any]) -> float:
    expected = [name for name, present in _shape_expectations(prompt) if present]
    if not expected:
        return 0.55
    matches = _shape_matches(ctx)
    matched = sum(1 for name in expected if matches.get(name, False))
    return clamp(matched / len(expected))


def _score_prompt_style(prompt: str, ctx: Dict[str, Any]) -> float:
    lower = prompt.lower()
    visible = len(ctx["visible_leaf_graphics"])
    colors = len(ctx["colors"])
    tags = [_local_name(elem.tag) for elem in ctx["visible_leaf_graphics"]]
    geom_count = sum(1 for t in tags if t in {"circle", "ellipse", "rect", "polygon", "polyline", "line"})
    has_filter = any(_local_name(e.tag) == "filter" or "filter" in e.attrib for e in ctx["elements"])
    has_gradient = any(_local_name(e.tag) in {"lineargradient", "radialgradient"} for e in ctx["elements"])
    expectations: List[bool] = []
    if re.search(r"\b(minimal|minimalist|simple|reduced)\b", lower):
        expectations.append(visible <= 14 and colors <= 5)
    if re.search(r"\b(geometric|crisp|angular)\b", lower):
        expectations.append(geom_count / max(1, visible) >= 0.35 or _path_feature(ctx, r"[LlHhVv]"))
    if re.search(r"\b(flat|gradient-free|no gradient)\b", lower):
        expectations.append(not has_filter and not has_gradient)
    if re.search(r"\b(colorful|multi-color|multicolor)\b", lower):
        expectations.append(colors >= 4)
    if re.search(r"\b(monochrome|single-color|one-color)\b", lower):
        expectations.append(colors <= 2)
    if re.search(r"\b(futuristic|tech|digital)\b", lower):
        cool = any(_color_distance(c, COLOR_NAMES["blue"]) <= 100 or _color_distance(c, COLOR_NAMES["cyan"]) <= 100 for c in ctx["colors"])
        expectations.append(cool or geom_count >= max(1, visible // 2))
    if re.search(r"\b(hand-drawn|hand drawn|wobbly|organic|rounded)\b", lower):
        rounded = any((_get_attr(e, "stroke-linecap") or "").lower() == "round" for e in ctx["visible_leaf_graphics"])
        expectations.append(_path_feature(ctx, r"[CcQqSsTt]") or _has_rect_with_rounding(ctx) or rounded)
    if not expectations:
        return 0.55
    return clamp(sum(1 for ok in expectations if ok) / len(expectations))


def score_prompt_alignment(ctx: Dict[str, Any]) -> float:
    if ctx["root"] is None or not ctx["leaf_graphics"]:
        return 0.0
    prompt = ctx["prompt"]
    color_score = _score_prompt_colors(prompt, ctx["colors"])
    shape_score = _score_prompt_shapes(prompt, ctx)
    style_score = _score_prompt_style(prompt, ctx)
    return clamp(0.45 * color_score + 0.40 * shape_score + 0.15 * style_score)


def _duplicate_ratio(ctx: Dict[str, Any]) -> float:
    serials: List[str] = []
    for elem in ctx["visible_leaf_graphics"]:
        try:
            serial = ET.tostring(elem, encoding="unicode")
        except Exception:
            continue
        serial = re.sub(r"\s+", " ", serial.strip())
        serials.append(serial)
    if len(serials) <= 1:
        return 0.0
    counts = Counter(serials)
    duplicate_count = sum(count - 1 for count in counts.values() if count > 1)
    return duplicate_count / len(serials)


def score_degeneration(ctx: Dict[str, Any]) -> float:
    if not ctx["svg_text"]:
        return 0.0
    score = 1.0
    length = len(ctx["svg_text"])
    if length < 80:
        score -= 0.45
    elif length < 180:
        score -= 0.20
    if length > 20000:
        score -= 0.35
    elif length > 12000:
        score -= 0.15
    if ctx["root"] is None:
        score -= 0.60
    if ctx["dangerous"]:
        score -= 0.45
    if ctx["contains_external"]:
        score -= 0.30
    if ctx["contains_nan_inf"] or _coordinate_sanity(ctx) < 0.2:
        score -= 0.25
    extra = ctx["extraction"].get("extra_text_ratio", 0.0)
    if extra > 0.20:
        score -= 0.30
    elif extra > 0.05:
        score -= 0.15
    visible = len(ctx["visible_leaf_graphics"])
    if visible <= 1:
        score -= 0.25
    elif visible == 2:
        score -= 0.12
    if ctx["leaf_graphics"]:
        invisible_ratio = 1.0 - visible / max(1, len(ctx["leaf_graphics"]))
        if invisible_ratio > 0.5:
            score -= 0.20
    duplicates = _duplicate_ratio(ctx)
    if duplicates > 0.7:
        score -= 0.30
    elif duplicates > 0.35:
        score -= 0.15
    if visible == 1:
        only_tag = _local_name(ctx["visible_leaf_graphics"][0].tag)
        if only_tag in {"circle", "rect", "ellipse"}:
            score -= 0.15
    return clamp(score)


def reward_with_details(prompt: Any, model_output: Any) -> Dict[str, Any]:
    ctx = _analysis(prompt, model_output)
    validity = score_validity(ctx)
    geometry = score_geometry(ctx)
    visual = score_visual_structure(ctx)
    prompt_score = score_prompt_alignment(ctx)
    degeneration = score_degeneration(ctx)
    total = (
        0.25 * validity
        + 0.20 * geometry
        + 0.20 * visual
        + 0.20 * prompt_score
        + 0.15 * degeneration
    )
    visible = ctx["visible_leaf_graphics"]
    if len(visible) == 1:
        only_tag = _local_name(visible[0].tag)
        total = min(total, 0.52 if only_tag in {"circle", "rect", "ellipse", "line"} else 0.62)
    elif len(visible) == 2 and len(ctx["colors"]) <= 1:
        total = min(total, 0.68)
    return {
        "score": round(clamp(total), 6),
        "validity": round(validity, 6),
        "geometry": round(geometry, 6),
        "visual": round(visual, 6),
        "prompt": round(prompt_score, 6),
        "degeneration": round(degeneration, 6),
        "errors": list(ctx["errors"]),
        "stats": {
            "svg_length": len(ctx["svg_text"]),
            "element_count": len(ctx["leaf_graphics"]),
            "visible_element_count": len(ctx["visible_leaf_graphics"]),
            "color_count": len(ctx["colors"]),
            "colors": ctx["colors"],
            "extra_text_ratio": round(ctx["extraction"].get("extra_text_ratio", 0.0), 6),
            "dangerous_tag_count": len(ctx["dangerous"]),
            "has_viewbox": ctx["viewbox"] is not None,
            "duplicate_ratio": round(_duplicate_ratio(ctx), 6),
        },
    }


def score_svg(prompt: Any, model_output: Any) -> float:
    return float(reward_with_details(prompt, model_output)["score"])


def reward(prompt: Any, model_output: Any) -> float:
    return score_svg(prompt, model_output)


def compute_reward(prompt: Any, output: Any) -> float:
    return score_svg(prompt, output)


def compute_score(completions: Any = None, **kwargs: Any) -> Any:
    """Compatibility helper for reward runners that call ``compute_score``.

    If ``completions`` is a list, a list of floats is returned.  Otherwise a
    single float is returned.  The prompt can be passed as ``prompt``, ``query``,
    or ``problem``.
    """

    prompt = kwargs.get("prompt") or kwargs.get("query") or kwargs.get("problem") or ""
    if completions is None:
        completions = kwargs.get("output") or kwargs.get("response") or kwargs.get("completion") or ""
    if isinstance(completions, list):
        return [score_svg(prompt, item) for item in completions]
    return score_svg(prompt, completions)


def reward_func(completions: Any = None, **kwargs: Any) -> Any:
    return compute_score(completions, **kwargs)


__all__ = [
    "extract_svg",
    "parse_svg_root",
    "collect_elements",
    "extract_colors",
    "score_validity",
    "score_geometry",
    "score_visual_structure",
    "score_prompt_alignment",
    "score_degeneration",
    "score_svg",
    "reward",
    "compute_reward",
    "compute_score",
    "reward_func",
    "reward_with_details",
]


def _main() -> None:
    parser = argparse.ArgumentParser(description="Score one SVG logo output.")
    parser.add_argument("--prompt", default="", help="Prompt text.")
    parser.add_argument("--output", default="", help="Model output or SVG text.")
    parser.add_argument("--json", action="store_true", help="Print detailed JSON.")
    args = parser.parse_args()
    details = reward_with_details(args.prompt, args.output)
    if args.json:
        print(json.dumps(details, ensure_ascii=False, indent=2))
    else:
        print(details["score"])


if __name__ == "__main__":
    _main()

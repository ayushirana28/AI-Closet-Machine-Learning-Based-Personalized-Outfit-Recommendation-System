from itertools import product
import re

def _value(item, key, default=""):
    try:
        value = item[key]
    except (KeyError, TypeError, IndexError):
        value = getattr(item, key, default)
    return str(value or default).strip()

def _kind(item):
    category = _value(item, "category").lower()
    # Support both broad labels and the detailed fashion labels in the dataset.
    if any(word in category for word in (
        "dress", "jumpsuit", "romper"
    )):
        return "dress"
    if any(word in category for word in (
        "footwear", "shoe", "sneaker", "boot", "sandal", "heel", "slipper"
    )):
        return "footwear"
    if any(word in category for word in (
        "bottom", "trouser", "pant", "jean", "short", "skirt", "legging"
    )):
        return "bottom"
    if any(word in category for word in (
        "outerwear", "jacket", "coat", "blazer", "cardigan", "vest"
    )):
        return "outerwear"
    if any(word in category for word in (
        "top", "shirt", "blouse", "t-shirt", "tee", "sweater", "sweatshirt"
    )):
        return "top"
    # Broad project labels are also supported.
    if category in {"top", "tops"}:
        return "top"
    if category in {"bottom", "bottoms"}:
        return "bottom"
    if category in {"outerwear"}:
        return "outerwear"
    if category in {"footwear"}:
        return "footwear"
    return "other"

def _color_group(color):
    c = color.lower().strip()
    if not c:
        return "unknown"
    if any(x in c for x in ("black", "white", "grey", "gray", "beige", "cream", "ivory", "navy")):
        return "neutral"
    if any(x in c for x in ("red", "pink", "orange", "yellow")):
        return "warm"
    if any(x in c for x in ("blue", "green", "purple")):
        return "cool"
    if any(x in c for x in ("brown", "tan", "camel")):
        return "earth"
    return c

def _color_score(items):
    colors = [_value(x, "color") for x in items]
    known = [c for c in colors if c and c.lower() not in {"unknown", "none"}]
    if len(known) < 2:
        return 12
    groups = [_color_group(c) for c in known]
    unique = set(groups)
    if len(unique) == 1:
        return 25
    if "neutral" in unique:
        return 23
    if len(unique) == 2 and {"warm", "cool"} == unique:
        return 17
    return 14

def _occasion_score(items, occasion):
    text = " ".join(
        (_value(x, "category") + " " + _value(x, "pattern"))
        for x in items
    ).lower()
    occasion = occasion.lower()
    score = 18
    if occasion in {"formal", "office", "meeting"}:
        if any(w in text for w in ("blazer", "trouser", "shirt", "formal")):
            score += 7
        if any(w in text for w in ("shorts", "sweatshirt", "sneaker")):
            score -= 5
    elif occasion in {"party", "date night", "wedding"}:
        if any(w in text for w in ("dress", "heel", "skirt", "blazer")):
            score += 6
    elif occasion in {"college", "casual"}:
        if any(w in text for w in ("jean", "sneaker", "t-shirt", "top")):
            score += 5
    return max(0, min(25, score))

def _weather_score(items, weather):
    weather = weather.lower()
    categories = " ".join(_value(x, "category").lower() for x in items)
    if weather in {"any", "", "all"}:
        return 20
    if weather in {"cold", "winter"}:
        return 22 if any(w in categories for w in ("coat", "jacket", "sweater", "cardigan", "outerwear")) else 12
    if weather in {"rainy", "rain"}:
        return 18 if any(w in categories for w in ("boot", "jacket", "coat")) else 14
    if weather in {"hot", "summer"}:
        return 22 if not any(w in categories for w in ("coat", "jacket", "sweater", "cardigan")) else 10
    return 16

def _style_score(items, style):
    if style.lower() in {"any", "", "all"}:
        return 20
    patterns = " ".join(_value(x, "pattern").lower() for x in items)
    colors = " ".join(_value(x, "color").lower() for x in items)
    style = style.lower()
    score = 15
    if style in {"minimal", "minimalist"}:
        if "plain" in patterns:
            score += 5
        if any(c in colors for c in ("black", "white", "grey", "gray", "beige", "navy")):
            score += 5
    elif style == "trendy":
        if "patterned" in patterns:
            score += 5
    elif style == "classic":
        if "plain" in patterns:
            score += 4
    elif style == "streetwear":
        if any(w in " ".join(_value(x, "category").lower() for x in items)
               for w in ("sneaker", "hoodie", "jogger", "t-shirt")):
            score += 5
    return min(25, score)

def _make_outfit(parts, occasion, weather, style):
    items = [x for x in parts if x is not None]
    score = (
        _color_score(items)
        + _occasion_score(items, occasion)
        + _weather_score(items, weather)
        + _style_score(items, style)
    )
    # Normalize the heuristic components to a 0–100 display score.
    score = round(max(0, min(100, score)))
    reasons = []
    if _color_score(items) >= 22:
        reasons.append("The saved colours work well together.")
    if _occasion_score(items, occasion) >= 20:
        reasons.append(f"The combination suits a {occasion.lower()} setting.")
    if _weather_score(items, weather) >= 18:
        reasons.append(f"The selected pieces fit the {weather.lower()} weather choice.")
    if not reasons:
        reasons.append("This is a wardrobe-based combination; review it to confirm your personal preference.")
    return {
        "items": items,
        "score": score,
        "reasons": reasons
    }

def recommend_outfits(wardrobe, occasion="Casual", weather="Any",
                      style="Any", limit=12):
    wardrobe = list(wardrobe or [])
    groups = {"top": [], "bottom": [], "dress": [], "footwear": [], "outerwear": []}
    for item in wardrobe:
        kind = _kind(item)
        if kind in groups:
            groups[kind].append(item)

    shoes = groups["footwear"] or [None]
    layers = groups["outerwear"] or [None]
    candidates = []

    # Two-piece dress outfits or top + bottom outfits; footwear/layer are optional.
    for dress, shoe, layer in product(groups["dress"], shoes, layers):
        candidates.append(_make_outfit((dress, shoe, layer), occasion, weather, style))
    for top, bottom, shoe, layer in product(
        groups["top"], groups["bottom"], shoes, layers
    ):
        candidates.append(_make_outfit((top, bottom, shoe, layer), occasion, weather, style))

    # Deduplicate outfits by their saved clothing IDs.
    unique = {}
    for outfit in candidates:
        key = tuple(sorted(_value(x, "cloth_id", str(id(x))) for x in outfit["items"]))
        if key not in unique:
            unique[key] = outfit
    ranked = sorted(unique.values(), key=lambda x: x["score"], reverse=True)
    return ranked[:max(1, int(limit))]
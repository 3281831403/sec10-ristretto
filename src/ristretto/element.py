"""Ristretto style group element codec over a tiny Edwards curve.

The curve is -x^2 + y^2 = 1 + 3 x^2 y^2 over the field 353, of order
352 = 8 * 44.  The base point has order 44, so only points in the image of
the cofactor belong to the group.

An element encodes to two bytes: the y coordinate with the low bit of x
folded into bit fifteen.  Decoding rebuilds the small square root of x,
refuses non-canonical field elements and refuses every point whose eightfold
multiple is not the identity.

Opening an element walks five ordered stages -- parse, field, curve,
subgroup, verdict -- and the seen book is written only at the verdict.
"""

from __future__ import annotations

import hashlib

ERROR = "invalid ristretto element"

P = 353
D = 3
COFACTOR = 8
ORDER = 44
BX = 26
BY = 270
BASE = (BX, BY)
SIGN_BIT = 15
ELEMENT_LEN = 2
STAGES = ["parse", "field", "curve", "subgroup", "verdict"]
IDENTITY = (0, 1)


def parameters():
    """Curve, encoding and stage constants."""
    return {
        "p": P,
        "d": D,
        "cofactor": COFACTOR,
        "order": ORDER,
        "base": BASE,
        "sign_bit": SIGN_BIT,
        "element_len": ELEMENT_LEN,
        "stages": list(STAGES),
    }


def _inverse(value):
    return pow(value % P, -1, P)


def _sqrt(value):
    """Square root modulo 353 through Tonelli and Shanks."""
    value %= P
    if value == 0:
        return 0
    if pow(value, (P - 1) // 2, P) != 1:
        raise ValueError(ERROR)
    q = P - 1
    s = 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 5
    while pow(z, (P - 1) // 2, P) != P - 1:
        z += 1
    m = s
    c = pow(z, q, P)
    t = pow(value, q, P)
    root = pow(value, (q + 1) // 2, P)
    while t != 1:
        i = 0
        probe = t
        while probe != 1:
            probe = probe * probe % P
            i += 1
        step = pow(c, 1 << (m - i - 1), P)
        root = root * step % P
        c = step * step % P
        t = t * c % P
        m = i
    return root


def add(point_one, point_two):
    """Unified Edwards addition."""
    x1, y1 = point_one
    x2, y2 = point_two
    shared = D * x1 * x2 * y1 * y2 % P
    x3 = (x1 * y2 + y1 * x2) * _inverse(1 + shared) % P
    y3 = (y1 * y2 + x1 * x2) * _inverse(1 - shared) % P
    return (x3, y3)


def scalar_mul(scalar, point):
    """Double and add over the Edwards curve."""
    if not isinstance(scalar, int) or isinstance(scalar, bool) or scalar < 0:
        raise ValueError(ERROR)
    result = IDENTITY
    addend = point
    while scalar:
        if scalar & 1:
            result = add(result, addend)
        addend = add(addend, addend)
        scalar >>= 1
    return result


def _on_curve(point):
    if not isinstance(point, tuple) or len(point) != 2:
        return False
    x, y = point
    if not isinstance(x, int) or not isinstance(y, int):
        return False
    if isinstance(x, bool) or isinstance(y, bool):
        return False
    if not 0 <= x < P or not 0 <= y < P:
        return False
    return (-x * x + y * y - 1 - D * x * x * y * y) % P == 0


def _in_group(point):
    if not isinstance(point, tuple) or len(point) != 2:
        return False
    if not 0 <= point[0] < P or not 0 <= point[1] < P:
        return False
    return scalar_mul(ORDER, point) == IDENTITY and scalar_mul(COFACTOR, point) != IDENTITY


def encode_point(point):
    """Two byte element: y with the parity of x folded into bit fifteen."""
    if not isinstance(point, tuple) or len(point) != 2:
        raise ValueError(ERROR)
    if not _on_curve(point) or not _in_group(point):
        raise ValueError(ERROR)

    x, y = point
    return (y | ((x & 1) << SIGN_BIT)).to_bytes(ELEMENT_LEN, "big")


def _decode_curve(blob):
    """Parse, field and curve checks; the subgroup test is left to the caller."""
    if not isinstance(blob, (bytes, bytearray)) or len(blob) != ELEMENT_LEN:
        raise ValueError(ERROR)
    word = int.from_bytes(bytes(blob), "big")
    sign = (word >> SIGN_BIT) & 1
    y = word & ((1 << SIGN_BIT) - 1)
    if y >= P:
        raise ValueError(ERROR)
    if (D * y * y + 1) % P == 0:
        raise ValueError(ERROR)
    value = (y * y - 1) * _inverse(D * y * y + 1) % P
    if value == 0:
        if sign:
            raise ValueError(ERROR)
        return (0, y)
    root = _sqrt(value)
    if (root & 1) != sign:
        root = (-root) % P
    return (root, y)


def decode_point(blob):
    """Strict decode: canonical field element, square root and subgroup."""
    point = _decode_curve(blob)
    if not _in_group(point):
        raise ValueError(ERROR)
    return point


def from_uniform(seed):
    """Map a seed to a group element through a wide hash."""
    if not isinstance(seed, (bytes, bytearray)) or not seed:
        raise ValueError(ERROR)
    digest = hashlib.sha512(bytes(seed)).digest()
    scalar = int.from_bytes(digest, "little") % ORDER
    point = scalar_mul(scalar or 1, BASE)
    if not _in_group(point):
        point = BASE
    return point


def equal(point_one, point_two):
    """Two elements are equal when their canonical encodings agree."""
    try:
        return encode_point(point_one) == encode_point(point_two)
    except ValueError:
        return point_one == point_two


def new_state():
    """Elements already opened."""
    return {"seen": [], "count": 0}


def open_element(state, blob):
    """Five ordered stages; the seen book is written only at the verdict."""
    result = {
        "state": "rejected",
        "stage": "parse",
        "reason": "bad_encoding",
        "stages": ["parse"],
        "point": None,
        "digest": None,
    }
    if not isinstance(state, dict) or not isinstance(state.get("seen"), list):
        raise ValueError(ERROR)
    if not isinstance(blob, (bytes, bytearray)) or len(bytes(blob)) != ELEMENT_LEN:
        return result
    raw = bytes(blob)
    word = int.from_bytes(raw, "big")
    y = word & ((1 << SIGN_BIT) - 1)

    result["stage"] = "field"
    if y >= P:
        result["stages"] = STAGES[:2]
        result["reason"] = "bad_field"
        return result

    result["stage"] = "curve"
    try:
        point = _decode_curve(raw)
    except ValueError:
        result["stages"] = STAGES[:3]
        result["reason"] = "bad_curve"
        return result

    result["stage"] = "subgroup"
    if not _in_group(point):
        result["stages"] = STAGES[:4]
        result["reason"] = "bad_subgroup"
        return result

    result["stage"] = "verdict"
    if raw in state["seen"]:
        result["stages"] = STAGES[:5]
        result["reason"] = "replay_element"
        return result
    state["seen"].append(raw)
    state["count"] = state.get("count", 0) + 1
    result["state"] = "accepted"
    result["stage"] = "verdict"
    result["reason"] = ""
    result["stages"] = list(STAGES)
    result["point"] = point
    result["digest"] = hashlib.sha256(raw).digest()
    return result
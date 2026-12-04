"""Public smoke tests for the ristretto style element codec."""

from __future__ import annotations

import hashlib

import pytest

from ristretto import (
    BASE,
    COFACTOR,
    D,
    ELEMENT_LEN,
    IDENTITY,
    ORDER,
    P,
    SIGN_BIT,
    STAGES,
    add,
    decode_point,
    encode_point,
    equal,
    from_uniform,
    new_state,
    open_element,
    parameters,
    scalar_mul,
)


def test_encoding_and_canonical_form() -> None:
    assert parameters()["p"] == P == 353
    assert parameters()["order"] == ORDER == 44
    assert parameters()["cofactor"] == COFACTOR == 8
    assert parameters()["element_len"] == ELEMENT_LEN == 2
    assert ELEMENT_LEN == 2 and SIGN_BIT == 15
    assert encode_point(BASE).hex() == "010e"
    assert encode_point(scalar_mul(2, BASE)).hex() == "0006"
    assert encode_point(scalar_mul(3, BASE)).hex() == "8091"
    assert encode_point(scalar_mul(43, BASE)).hex() == "810e"
    for scalar in (1, 2, 3, 5, 7, 43):
        point = scalar_mul(scalar, BASE)
        assert decode_point(encode_point(point)) == point
    with pytest.raises(ValueError):
        decode_point(b"\x01\x61")
    with pytest.raises(ValueError):
        decode_point(b"\x80\x01")
    with pytest.raises(ValueError):
        decode_point(b"\x01")
    with pytest.raises(ValueError):
        encode_point((0, 352))


def test_group_arithmetic() -> None:
    assert scalar_mul(ORDER, BASE) == IDENTITY
    assert scalar_mul(0, BASE) == IDENTITY
    assert add(IDENTITY, BASE) == BASE and add(BASE, IDENTITY) == BASE
    assert add(BASE, scalar_mul(43, BASE)) == IDENTITY
    for left in (1, 2, 5):
        for right in (3, 7, 11):
            assert add(scalar_mul(left, BASE), scalar_mul(right, BASE)) == scalar_mul(
                (left + right) % ORDER, BASE
            )
    assert scalar_mul(2, scalar_mul(3, BASE)) == scalar_mul(6, BASE)
    assert scalar_mul(COFACTOR, BASE) != IDENTITY
    assert scalar_mul(COFACTOR, (0, 352)) == IDENTITY
    assert encode_point(scalar_mul(13, BASE)).hex() == "80d1"
    assert decode_point(bytes.fromhex("80d1")) == scalar_mul(13, BASE)


def test_uniform_mapping() -> None:
    first = from_uniform(b"seed-one")
    assert first == (89, 190)
    assert encode_point(first).hex() == "80be"
    assert encode_point(from_uniform(b"seed-two")).hex() == "8058"
    assert from_uniform(b"seed-one") == first
    assert from_uniform(b"seed-two") != first
    for seed in (b"a", b"uniform", b"\x00\x01"):
        digest = hashlib.sha512(seed).digest()
        scalar = int.from_bytes(digest, "little") % ORDER
        assert from_uniform(seed) == scalar_mul(scalar or 1, BASE)
    with pytest.raises(ValueError):
        from_uniform(b"")


def test_open_element_stages() -> None:
    state = new_state()
    accepted = open_element(state, encode_point(BASE))
    assert accepted["state"] == "accepted" and accepted["stage"] == "verdict"
    assert accepted["stages"] == STAGES and accepted["point"] == BASE
    assert state["count"] == 1
    assert open_element(new_state(), b"")["stage"] == "parse"
    assert open_element(new_state(), b"\x01\x61")["stage"] == "field"
    subgroup = open_element(new_state(), b"\x01\x60")
    assert (subgroup["stage"], subgroup["reason"]) == ("subgroup", "bad_subgroup")
    assert subgroup["stages"] == STAGES[:4]
    assert parameters()["stages"] == ["parse", "field", "curve", "subgroup", "verdict"]


def test_replay_and_equality() -> None:
    assert equal(BASE, scalar_mul(1, BASE))
    assert equal(BASE, scalar_mul(45, BASE))
    assert not equal(BASE, scalar_mul(2, BASE))
    state = new_state()
    blob = encode_point(BASE)
    assert open_element(state, blob)["state"] == "accepted"
    replay = open_element(state, blob)
    assert (replay["stage"], replay["reason"]) == ("verdict", "replay_element")
    assert state["count"] == 1 and len(state["seen"]) == 1
    fresh = new_state()
    assert open_element(fresh, b"\x01\x60")["reason"] == "bad_subgroup"
    assert fresh["seen"] == [] and fresh["count"] == 0
    assert open_element(fresh, encode_point(scalar_mul(2, BASE)))["state"] == "accepted"
"""The tenancy filter invariant: personal targets are always pinned to the caller."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from src.app.domain import filters as f
from src.app.domain.models import Criteria, Owner, Target
from src.app.domain.naming import resolve
from src.app.domain.shared import SharedCatalog, SharedCollectionSpec

ALICE = Owner("alice", "icicleai")
SPEC = SharedCollectionSpec(dimension=4, embedding_model="m", editors=("amit",))
CATALOG = SharedCatalog({"shared_icicle": SPEC})

scalars = st.one_of(st.text(max_size=10), st.integers(), st.booleans())
metadata = st.dictionaries(st.text(min_size=1, max_size=12), st.one_of(scalars, st.lists(scalars, max_size=3)), max_size=4)
criteria = st.builds(Criteria, topic=st.one_of(st.none(), st.text(max_size=8)), metadata=metadata)


def personal(name: str = "biology") -> Target:
    return resolve(ALICE, name, CATALOG)


@given(criteria)
def test_personal_filters_always_start_with_the_owner(crit):
    flt = f.for_target(personal(), ALICE, crit)
    assert flt.must[0] == f.Eq(f.USER_ID_FIELD, "alice")


@given(metadata)
def test_metadata_can_never_address_top_level_fields(meta):
    flt = f.for_target(personal(), ALICE, Criteria(metadata=meta))
    owner_conditions = [c for c in flt.must if getattr(c, "key", None) == f.USER_ID_FIELD]
    assert owner_conditions == [f.Eq(f.USER_ID_FIELD, "alice")]
    assert all(c.key.startswith("metadata.") for c in flt.must[1:] if hasattr(c, "key"))


def test_user_id_in_metadata_is_namespaced():
    flt = f.for_target(personal(), ALICE, Criteria(metadata={"user_id": "bob"}))
    assert flt.must == (f.Eq("user_id", "alice"), f.Eq("metadata.user_id", "bob"))


def test_shared_target_has_no_owner_pin():
    target = resolve(ALICE, "shared_icicle", CATALOG)
    assert target.shared
    assert f.for_target(target, ALICE).must == ()


def test_shared_resolution_is_slug_insensitive():
    assert resolve(ALICE, "Shared-Icicle", CATALOG).shared


def test_ids_are_anded_with_ownership():
    flt = f.for_target(personal(), ALICE, ids=["a", "b"])
    assert flt.must == (f.Eq("user_id", "alice"), f.HasIds(("a", "b")))


def test_list_values_become_any_of():
    flt = f.for_target(personal(), ALICE, Criteria(metadata={"source": ["a", "b"]}))
    assert f.AnyOf("metadata.source", ("a", "b")) in flt.must


def test_text_and_time_criteria():
    crit = Criteria(text_contains="gene", created_after="2026-01-01T00:00:00Z")
    flt = f.for_target(personal(), ALICE, crit)
    assert f.TextMatch(f.TEXT_FIELD, "gene") in flt.must
    assert any(isinstance(c, f.TimeRange) for c in flt.must)


@pytest.mark.parametrize("ids", [[]])
def test_empty_id_list_is_refused(ids):
    with pytest.raises(ValueError):
        f.for_target(personal(), ALICE, ids=ids)


def test_empty_user_is_refused():
    with pytest.raises(ValueError):
        f.owner_condition("")


@given(st.text(min_size=1, max_size=20), st.text(min_size=1, max_size=20))
def test_distinct_users_never_share_a_filter(a, b):
    if a == b:
        return
    ta, tb = Owner(a, "t"), Owner(b, "t")
    assert f.for_target(personal(), ta) != f.for_target(personal(), tb)

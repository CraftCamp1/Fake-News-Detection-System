import pytest

from fnd.audit import AuditStore


@pytest.mark.parametrize("persistent", [False, True])
def test_audit_listing_uses_newest_first_and_respects_limit(tmp_path, persistent):
    store = AuditStore(str(tmp_path / "audits.db") if persistent else "")
    for record_id, day in [("newest", 3), ("oldest", 1), ("middle", 2)]:
        store.save({"id": record_id, "created_at": f"2026-01-0{day}T00:00:00Z"})

    assert store.list(-1) == []
    assert store.list(0) == []
    assert [row["id"] for row in store.list(1)] == ["newest"]
    assert [row["id"] for row in store.list(2)] == ["newest", "middle"]
    assert [row["id"] for row in store.list(10)] == ["newest", "middle", "oldest"]

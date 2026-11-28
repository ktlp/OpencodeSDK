import threading

import pytest

from opencode_client.queue import InjectQueue, InjectItem, find_marker_ids, format_marker


def test_enqueue_then_claim_returns_items_in_order(tmp_path):
    q = InjectQueue(tmp_path)
    a = q.enqueue("ses_1", "first")
    b = q.enqueue("ses_1", "second", wake=True)
    c = q.enqueue("ses_1", "third")

    claimed = q.claim_all("ses_1")

    assert [i.id for i in claimed] == [a.id, b.id, c.id]
    assert [i.text for i in claimed] == ["first", "second", "third"]
    assert claimed[1].wake is True
    assert q.pending("ses_1") == 0
    assert q.claim_all("ses_1") == []


def test_claim_is_exactly_once_under_concurrency(tmp_path):
    q = InjectQueue(tmp_path)
    ids = {q.enqueue("ses_1", f"item {n}").id for n in range(200)}
    results: list[list[InjectItem]] = []
    lock = threading.Lock()

    def worker():
        got = q.claim_all("ses_1")
        with lock:
            results.append(got)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    claimed = [i.id for batch in results for i in batch]
    assert len(claimed) == len(set(claimed))
    assert set(claimed) == ids


def test_claim_ignores_tmp_files(tmp_path):
    q = InjectQueue(tmp_path)
    (tmp_path / "ses_1").mkdir()
    (tmp_path / "ses_1" / "000_inj_stray.tmp").write_text('{"id": "x"}')
    assert q.claim_all("ses_1") == []


@pytest.mark.parametrize("text", ["", "   \n"])
def test_enqueue_rejects_empty_text(tmp_path, text):
    with pytest.raises(ValueError):
        InjectQueue(tmp_path).enqueue("ses_1", text)


def test_marker_roundtrip(tmp_path):
    q = InjectQueue(tmp_path)
    a = q.enqueue("ses_1", "alpha")
    b = q.enqueue("ses_1", "beta")

    assert format_marker(a) == (
        f"\n\n[External update received while you were working | id={a.id}]\nalpha"
    )
    assert find_marker_ids("tool output" + format_marker(a) + format_marker(b)) == [a.id, b.id]
    assert a.id.startswith("inj_") and len(a.id) == len("inj_") + 12


def test_claim_keep_then_release_or_ack(tmp_path):
    q = InjectQueue(tmp_path)
    a = q.enqueue("ses_1", "a")
    claimed = q.claim_all("ses_1", keep=True)
    assert [i.id for i in claimed] == [a.id] and q.pending("ses_1") == 0

    q.release("ses_1", claimed)
    assert q.pending("ses_1") == 1

    claimed = q.claim_all("ses_1", keep=True)
    q.ack("ses_1", claimed)
    assert q.pending("ses_1") == 0 and list((tmp_path / "ses_1").iterdir()) == []

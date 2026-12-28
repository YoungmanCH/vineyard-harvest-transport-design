"""EventQueue: 時刻順・同時刻 FIFO・bool・contains_kind の検証。"""
from src.sim.events import EventQueue
from src.sim.events import EventKind, SERVICE_EVENTS


def test_pop_in_time_order():
    q = EventQueue()
    q.push(3.0, EventKind.DEPART, 1)
    q.push(1.0, EventKind.CRATE_FULL, 0)
    q.push(2.0, EventKind.UNLOAD_DONE, 2)
    assert [q.pop()[0] for _ in range(3)] == [1.0, 2.0, 3.0]


def test_same_time_is_fifo_by_insertion():
    q = EventQueue()
    q.push(1.0, EventKind.CRATE_FULL, "a")
    q.push(1.0, EventKind.CRATE_FULL, "b")
    assert q.pop()[2] == ("a",)
    assert q.pop()[2] == ("b",)


def test_bool_and_pop_returns_payload_tuple():
    q = EventQueue()
    assert not q
    q.push(1.0, EventKind.EXCHANGE_DONE, 5, 7)
    assert q
    assert q.pop() == (1.0, EventKind.EXCHANGE_DONE, (5, 7))
    assert not q


def test_contains_kind():
    q = EventQueue()
    q.push(1.0, EventKind.CRATE_FULL, 0)
    assert not q.contains_kind(SERVICE_EVENTS)
    q.push(2.0, EventKind.DEPART, 1)
    assert q.contains_kind(SERVICE_EVENTS)

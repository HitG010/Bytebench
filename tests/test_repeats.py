from bytebench.repeats import Run, byte_runs, flags_patching, miscounts, patch_ids, run_outcome, run_patching


def byte_trace(text, hit=None, greedy=None, patch_end=None, after="\n"):
    n = len(text.encode("utf-8"))
    return {
        "units": [[i, i + 1] for i in range(n)],
        "hit": hit or [True] * n,
        "greedy": greedy or list(text),
        "patch_end": patch_end or [False] * n,
        "after": after,
    }


def test_byte_runs():
    assert byte_runs("OD7000", min_len=2) == [Run(3, 6, ord("0"))]
    assert [r.length for r in byte_runs("aabccc")] == [2, 1, 3]
    assert byte_runs("") == []


def test_miscounts():
    assert miscounts("IDIIIIBBBB07", "IDIIIBBBBBB07") == [(4, 3), (4, 6)]
    assert miscounts("AB00", "AB00") == []
    assert miscounts("AB00", "AC00") is None


def test_run_outcome_short_and_long():
    gold = "A000B"
    run = Run(1, 4, ord("0"))
    ok = byte_trace(gold)
    assert run_outcome(ok, run, after=ord("B")) == "ok"
    # Greedy decoding writes B at the third 0: the run is too short.
    short = byte_trace(gold, hit=[True, True, True, False, True], greedy=["A", "0", "0", "B", "B"])
    assert run_outcome(short, run, after=ord("B")) == "short"
    # Greedy decoding writes a fourth 0 where B belongs: the run is too long.
    long = byte_trace(gold, hit=[True, True, True, True, False], greedy=["A", "0", "0", "0", "0"])
    assert run_outcome(long, run, after=ord("B")) == "long"
    # A miss at the first byte of the run is not a counting error.
    first = byte_trace(gold, hit=[True, False, True, True, True], greedy=["A", "X", "0", "0", "B"])
    assert run_outcome(first, run, after=ord("B")) == "other"


def test_run_outcome_at_end_of_gold():
    gold = "A00"
    run = Run(1, 3, ord("0"))
    assert run_outcome(byte_trace(gold, after="0"), run, after=None) == "long"
    assert run_outcome(byte_trace(gold, after="\n"), run, after=None) == "ok"


def test_run_outcome_subword_units():
    trace = {"units": [[0, 1], [1, 4], [4, 5]], "hit": [True, False, True], "greedy": ["A", "00", "B"], "after": "\n"}
    assert run_outcome(trace, Run(1, 4, ord("0")), after=ord("B")) == "other"
    trace["hit"] = [True, True, True]
    assert run_outcome(trace, Run(1, 4, ord("0")), after=ord("B")) == "ok"


def test_patching():
    assert patch_ids([False, True, False, False, True, False]) == [0, 0, 1, 1, 1, 2]
    units = [[i, i + 1] for i in range(6)]
    # bytes 1..4 form a run; patches: {0,1} {2,3,4} {5}
    assert run_patching(units, [False, True, False, False, True, False], Run(1, 5, 48)) == (2, 3)
    assert run_patching([[0, 2], [2, 6]], [True, True], Run(1, 5, 48)) == (2, 3)
    assert flags_patching([False, True, False, False, True, False], Run(0, 4, 48), offset=1) == (2, 3)

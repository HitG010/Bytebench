from bytebench.data import generate_identifiers
from bytebench.perturb import PerturbSpec, perturb_dataset
from bytebench.prompts import build_prompt, select_matched_shots, shots_label
from bytebench.runner import _jobs

POOL = generate_identifiers(90, seed=13)
REPEAT = PerturbSpec("repeat", 0.1, "answer")


def test_matched_shots_show_the_noise():
    ex = POOL[0]
    shots = select_matched_shots(POOL, ex, 4, 13, REPEAT)
    assert len(shots) == 4
    assert all(s.slot == ex.slot and s.id != ex.id for s in shots)
    assert all(s.span != s.canonical and s.perturbation == "repeat" for s in shots)
    assert shots == select_matched_shots(POOL, ex, 4, 13, REPEAT)  # fixed per (item, seed, noise)


def test_clean_and_noisy_item_get_the_same_shots():
    (noisy,), _ = perturb_dataset([POOL[0]], [REPEAT], [0])
    a = select_matched_shots(POOL, POOL[0], 4, 13, REPEAT)
    b = select_matched_shots(POOL, noisy, 4, 13, REPEAT)
    assert a == b
    canon = build_prompt(noisy, b, "canonical")
    assert all(f"Answer: {s.canonical}\n" in canon for s in b)  # clean answers in canonical mode
    copy = build_prompt(noisy, b, "copy")
    assert all(f"Answer: {s.span}\n" in copy for s in b)  # answers as written in copy mode


def test_jobs_run_clean_items_once_per_noise_block():
    items = POOL[:3]
    noisy, _ = perturb_dataset(items, [REPEAT, PerturbSpec("antspeak", 1.0, "answer")], [0])
    jobs = _jobs(items + noisy, ["canonical"], "matched")
    clean_jobs = [(ex.id, shots_label(sp)) for ex, _, sp in jobs if ex.perturbation == "clean"]
    expected = {(ex.id, shots_label(PerturbSpec(n.perturbation, n.rate, n.target))) for n in noisy for ex in items if ex.id == n.id}
    assert sorted(clean_jobs) == sorted(expected)
    assert len(_jobs(items + noisy, ["copy", "canonical"], "clean")) == 2 * len(items + noisy)


def test_half_noisy_shots():
    ex = POOL[0]
    all_noisy = select_matched_shots(POOL, ex, 4, 13, REPEAT)
    half = select_matched_shots(POOL, ex, 4, 13, REPEAT, n_noisy=2)
    assert sum(s.perturbation == "repeat" for s in half) == 2
    assert sorted(s.id for s in half) == sorted(s.id for s in all_noisy)  # the same items, two shown clean
    assert all(s.span == s.canonical for s in half if s.perturbation == "clean")
    assert half == select_matched_shots(POOL, ex, 4, 13, REPEAT, n_noisy=2)
    assert select_matched_shots(POOL, ex, 4, 13, REPEAT, n_noisy=4) == all_noisy

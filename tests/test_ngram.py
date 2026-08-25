import math

from hld_detector.ngram import PairedNGram


def test_ngram_prefers_the_longest_available_context():
    model = PairedNGram.fit(
        [["a", "b", "x"], ["a", "b", "x"]],
        [["a", "b", "y"], ["a", "b", "y"]],
        order=3, smoothing=1e-6, vocabulary={"a", "b", "x", "y"},
    )
    human, machine = model.log_probabilities(["a", "b", "x"])
    assert len(human) == len(machine) == 1
    assert human[0] > machine[0]


def test_ngram_falls_back_to_unigram():
    model = PairedNGram.fit([["seen"]], [["other"]], 2, 1e-6, {"seen", "other"})
    human, _ = model.log_probabilities(["missing-context", "seen"])
    assert math.isfinite(human[0])

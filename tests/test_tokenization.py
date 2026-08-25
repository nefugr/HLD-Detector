from hld_detector.tokenization import subword_tokens


class _Tokenizer:
    deprecation_warnings = {}

    def tokenize(self, text):
        assert text == "long input"
        assert self.deprecation_warnings[
            "sequence-length-is-longer-than-the-specified-maximum"
        ] is True
        return ["complete", "token", "stream"]


def test_subword_tokenization_uses_original_tokenizer_and_suppresses_length_warning():
    tokenizer = _Tokenizer()
    assert subword_tokens("long input", tokenizer) == ["complete", "token", "stream"]

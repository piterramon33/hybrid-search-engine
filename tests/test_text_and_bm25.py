from hybridsearch.bm25 import BM25Index
from hybridsearch.text import fold, tokenize


def test_codes_stay_whole():
    tokens = tokenize("What is the maximum head of the HX-65S pump?")
    assert "hx-65s" in tokens
    assert tokens.count("hx-65s") == 1


def test_compound_tokens_also_yield_their_parts():
    assert tokenize("HX-65S") == ["hx-65s", "hx", "65s"]


def test_versions_and_slashed_codes_stay_whole():
    assert "2.4.1" in tokenize("HC firmware 2.4.1.")
    assert "fe-025-m20" in tokenize("FE-025-M20, 20 inch")
    assert "ethernet/ip" in tokenize("EtherNet/IP adapter")


def test_sentence_punctuation_is_not_part_of_a_code():
    assert tokenize("Is it the E-2042?") == ["e-2042", "2042"]
    assert tokenize("It shows E-2042.") == ["shows", "e-2042", "2042"]


def test_accents_are_folded():
    assert fold("Ilieșcu") == "iliescu"
    assert tokenize("Maëlle Kerbrat") == ["maelle", "kerbrat"]


def test_stopwords_and_single_letters_are_dropped():
    assert tokenize("What is the head of a pump") == ["head", "pump"]
    # The trailing "a" of a code part is dropped; the digits are kept.
    assert tokenize("PT-040-A") == ["pt-040-a", "pt", "040"]


def test_bm25_puts_the_exact_code_first(passages):
    index = BM25Index([p.indexed_text for p in passages])
    hits = index.search("flow of the HX-40S", limit=5)
    assert passages[hits[0][0]].id == "prod:HX-40S"


def test_bm25_returns_only_matching_passages(passages):
    index = BM25Index([p.indexed_text for p in passages])
    hits = index.search("warranty", limit=5)
    assert [passages[i].id for i, _ in hits] == ["kb:warranty"]
    assert all(score > 0 for _, score in hits)


def test_bm25_zero_results_when_no_term_is_known(passages):
    index = BM25Index([p.indexed_text for p in passages])
    assert index.search("zeppelin xylophone", limit=5) == []
    assert index.search("the of and", limit=5) == []

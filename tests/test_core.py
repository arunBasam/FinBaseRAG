"""Unit tests for the parsing, merging and citation logic. No API key needed."""
from types import SimpleNamespace

from answer import Assistant, clean_citations, flag_misprints, with_history
from ingest import clean_faq, row_groups, split


def test_faq_boilerplate_is_removed():
    lines = ["Q001: What is the fee? (Operational case 11)", "It is ₹500.",
             "[Reference Policy Section: 5.2].", "Verification note: repeated text"]
    assert clean_faq(lines) == "What is the fee? It is ₹500."


def test_rows_with_the_same_name_are_grouped():
    table = "Fee: Late (low); x: 1\nFee: Late (high); x: 2\nFee: Annual; x: 3"
    assert row_groups(table) == [table.split("\n")[:2]]


def test_long_blocks_are_split():
    assert len(list(split(["a" * 800, "b" * 800]))) == 2


def test_only_broken_amounts_are_flagged():
    assert "misprinted" in flag_misprints("₹1,00,0")
    assert flag_misprints("₹1,00,000 and ₹500") == "₹1,00,000 and ₹500"


def test_citation_formats_are_normalised():
    text = "a [2†L1-L2] b [Citation: 1] c [1, 3] d 【2】 e [9]"
    assert clean_citations(text, 3) == "a [2] b [1] c [1][3] d [2] e "


def test_rewritten_queries_only_add_results():
    results = {"q": range(8), "p": range(6, 14)}
    assistant = Assistant.__new__(Assistant)
    assistant.retriever = SimpleNamespace(
        search=lambda query, k: [{"id": i} for i in results[query]])
    ids = [c["id"] for c in assistant.retrieve(["q", "p"])]
    assert ids[:8] == list(range(8)) and ids[8:] == [8, 9, 10, 11]


def test_new_question_is_kept_separate_from_history():
    assert with_history("Who won?", []) == "Who won?"
    asked = with_history("Who won?", [("Loan charges?", "3%")])
    assert asked.startswith("Who won?\n") and "Answer only the question above" in asked
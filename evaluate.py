"""Retrieval evaluation: Hit@5 and MRR@10 for BM25, dense and hybrid search."""
from retrieve import Retriever

# (question, source PDF number, text a relevant chunk must contain)
# Questions are worded differently from the FAQs, so they are not trivially easy.
TESTS = [
    ("I want to shut my loan a year and a half in. What will it cost?", 5, "3% of the outstanding principal"),
    ("Charge for closing a personal loan after three years?", 5, "1.5% of the outstanding principal"),
    ("Lowest CIBIL score to get a personal loan?", 5, "720"),
    ("How much must a salaried person earn to borrow?", 5, "25,000"),
    ("What do I pay if my EMI auto-debit bounces?", 5, "500"),
    ("How much do I lose for breaking an FD early?", 1, "1.00%"),
    ("Extra FD rate for people over 60?", 1, "0.50%"),
    ("Is my deposit money insured, and up to how much?", 1, "DICGC insurance scheme"),
    ("Can I buy bitcoin here?", 1, "cryptocurrency"),
    ("Money got debited but the UPI payment failed. How long for a refund?", 2, "T+2"),
    ("What does error U69 mean?", 2, "U69 indicates"),
    ("I just reset my UPI PIN. How much can I send today?", 2, "cooling"),
    ("Is the Neo card really free?", 3, "Lifetime Free"),
    ("Monthly interest on an unpaid card bill?", 3, "3.49%"),
    ("How is the minimum due on my card worked out?", 3, "5% of"),
    ("Do I need to keep a minimum balance in savings?", 4, "zero-balance"),
    ("When does savings interest get paid into my account?", 4, "quarterly"),
    ("Price of a physical debit card?", 4, "199"),
    ("When can video KYC be done?", 6, "9:00 AM"),
    ("Which number do I call to report fraud?", 6, "1800-346-2273"),
    ("After how long without transactions is an account inactive?", 6, "12 continuous months"),
]


def relevant(chunk, pdf, evidence):
    text = " ".join(chunk["text"].split()).lower()
    return chunk["file"] == f"sample_{pdf}.pdf" and evidence.lower() in text


def score(retriever, mode, keep=lambda chunk: True):
    hits, reciprocal, missed = 0, 0.0, []
    for question, pdf, evidence in TESTS:
        results = [c for c in retriever.search(question, k=30, mode=mode) if keep(c)][:10]
        rank = next((i for i, c in enumerate(results, 1) if relevant(c, pdf, evidence)), None)
        if rank:
            reciprocal += 1 / rank
        if rank and rank <= 5:
            hits += 1
        else:
            missed.append(question)
    return hits / len(TESTS), reciprocal / len(TESTS), missed


if __name__ == "__main__":
    retriever = Retriever()
    for label, keep in (("All chunks", lambda c: True),
                        ("FAQ chunks ignored", lambda c: c["type"] != "faq")):
        print(f"\n{label}\n{'mode':8} {'Hit@5':>6} {'MRR@10':>7}")
        for mode in ("bm25", "dense", "hybrid"):
            hit, mrr, missed = score(retriever, mode, keep)
            print(f"{mode:8} {hit:6.2f} {mrr:7.2f}")
        print("Hybrid missed:", missed or "nothing")
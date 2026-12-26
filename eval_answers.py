"""End-to-end evaluation: correctness, citations, groundedness and refusals."""
import csv
import re
import time
import unicodedata

from answer import NOT_FOUND, Assistant

# (question, source PDF number, facts the answer must contain; "a|b" accepts either)
ANSWERABLE = [
    ("I want to close my personal loan after 18 months. What is the charge?", 5, ["3%", "gst"]),
    ("What is the foreclosure charge after 30 months?", 5, ["1.5%"]),
    ("Can I foreclose my loan in the third month?", 5, ["6 months|six months"]),
    ("Lowest credit score accepted for a personal loan?", 5, ["720"]),
    ("Penalty for breaking a fixed deposit early?", 1, ["1.00%|1%"]),
    ("Can I buy bitcoin on FinBase?", 1, ["not|no,"]),
    ("UPI failed but my money was debited. When is it refunded?", 2, ["t+2|2 business days"]),
    ("Is there an annual fee on the Neo card?", 3, ["no |free|zero"]),
    ("What interest is charged on unpaid card bills?", 3, ["3.49%"]),
    ("Do savings accounts need a minimum balance?", 4, ["no |zero"]),
    ("What is the fraud helpline number?", 6, ["1800-346-2273|1800-fin-base"]),
    ("When are video KYC agents available?", 6, ["9:00", "8:00"]),
    ("Can I borrow 2 lakh rupees for 60 months?", 5, ["no|cannot|can't", "48"]),
    ("I am self-employed and earn 30,000 a month. Am I eligible?", 5, ["35,000"]),
    ("I am 59. Can I apply for a personal loan?", 5, ["58"]),
    ("After 8 EMIs I want to prepay 40% of my balance. What is the charge?", 5, ["1%", "gst"]),
]
UNANSWERABLE = [
    "Do you offer home loans in Dubai?",
    "What is the interest rate on a FinBase car loan?",
    "Who is the CEO of FinBase?",
    "What was FinBase's profit last year?",
    "Do you offer travel insurance?",
]
JUDGE = ("You check a support answer against its sources. Reply with one word: "
         "SUPPORTED if every claim is stated in the sources, otherwise UNSUPPORTED.")


def normalize(text):
    text = unicodedata.normalize("NFKC", text).lower().replace("**", "")
    for dash in "\u2010\u2011\u2012\u2013":
        text = text.replace(dash, "-")
    text = " ".join(text.split()).replace(" %", "%")
    return re.sub(r"(\d)\.0+%", r"\1%", text)  # "3.0%" and "3%" are the same


def main():
    assistant = Assistant()
    assistant.client = assistant.client.with_options(max_retries=8)  # ride out rate limits
    assistant.fallback = None  # every score must come from the same model
    rows = []
    cases = ANSWERABLE + [(q, None, None) for q in UNANSWERABLE]
    for question, pdf, facts in cases:
        result = assistant.ask(question)
        answer = normalize(result["answer"])
        refused = normalize(NOT_FOUND) in answer
        row = {"question": question, "answerable": bool(pdf), "answer": result["answer"]}
        if pdf:
            row["correct"] = not refused and all(
                any(option in answer for option in fact.split("|")) for fact in facts)
            sources = result["sources"]
            row["citation_ok"] = bool(sources) and all(
                s["file"] == f"sample_{pdf}.pdf" for s in sources)
            cited = "\n\n".join(s["text"] for s in sources)
            row["grounded"] = bool(sources) and assistant._chat(
                JUDGE, f"Sources:\n{cited}\n\nAnswer:\n{result['answer']}").upper().startswith("SUPPORTED")
        else:
            row["correct"] = refused
        rows.append(row)
        print("PASS" if row["correct"] else "FAIL", question)
        with open("eval_results.csv", "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, ["question", "answerable", "correct",
                                        "citation_ok", "grounded", "answer"])
            writer.writeheader()
            writer.writerows(rows)
        time.sleep(10)

    def rate(key, answerable):
        values = [r[key] for r in rows if r["answerable"] == answerable]
        return f"{sum(values)}/{len(values)}"

    print("\nAnswer correctness:", rate("correct", True))
    print("Citation accuracy: ", rate("citation_ok", True))
    print("Groundedness:      ", rate("grounded", True))
    print("Correct refusals:  ", rate("correct", False))


if __name__ == "__main__":
    main()
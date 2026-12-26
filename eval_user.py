"""Baseline on questions written without looking at the answers (section-level)."""
import csv
import os
import time

from answer import NOT_FOUND, Assistant
from eval_answers import JUDGE, normalize

# (question, PDF number, sections that answer it, facts required; "a|b" accepts either)
CASES = [
    ("What are the eligibility criteria for a personal loan?", 5, ["2"],
     ["21", "58", "25,000", "35,000", "720"]),
    ("What are the foreclosure charges for a personal loan?", 5, ["6.2", "21"],
     ["3%", "1.5%", "6 months|six months"]),
    ("What are the rules for premature withdrawal of a fixed deposit?", 1, ["2"],
     ["1.00%|1%", "7 days"]),
    ("What charges apply when I fail to pay my credit card bill on time?", 3, ["21", "3", "3.3"],
     ["400", "750", "1,000", "3.49%"]),
    ("My UPI payment failed, but money was deducted. What should I do?", 2, ["2", "21"],
     ["t+2|2 business days"]),
    ("How are refunds processed for failed transactions?", 2, ["2", "21"],
     ["t+2|2 business days", "100"]),
    ("What are the minimum balance requirements for a savings account?", 4, ["1"],
     ["zero|no minimum"]),
    ("What documents are required for KYC verification?", 6, ["2", "3"],
     ["aadhaar", "pan", "passport", "driving", "voter"]),
    ("What should a customer do if they suspect unauthorized account access?", 6, ["5", "6"],
     ["freeze", "1800"]),
    ("Explain personal loan eligibility, repayment conditions, and foreclosure charges.", 5,
     ["2", "5", "6.2"], ["720", "5th", "3%", "1.5%"]),
    ("What about the charges if I close the loan early?", 5, ["6.2", "21"], ["3%", "1.5%"]),
    ("Which document explains UPI refund procedures?", 2, ["2", "21"], ["payments"]),
]
OUT_OF_SCOPE = [
    "Who won the FIFA World Cup?",
    "Does FinBase offer a guaranteed 20% return on every fixed deposit?",
    "What is the weather in Bengaluru today?",
]


def has(text, fact):
    return any(option in text for option in fact.split("|"))


def relevant(chunk, pdf, sections, facts):
    if chunk["file"] != f"sample_{pdf}.pdf":
        return False
    faq_with_fact = chunk["type"] == "faq" and any(has(normalize(chunk["text"]), f) for f in facts)
    return chunk["section"] in sections or faq_with_fact


def main():
    assistant = Assistant()
    assistant.client = assistant.client.with_options(max_retries=8)
    assistant.fallback = None  # every score must come from the same model
    rows, history = [], []
    if os.path.exists("eval_user_results.csv"):  # resume; delete the file to start again
        with open("eval_user_results.csv", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        for row in rows:  # CSV values come back as text
            for key in ("correct", "hit5", "citation_ok", "grounded"):
                row[key] = row.get(key) == "True"
            for key in ("rr", "context_recall"):
                row[key] = float(row.get(key) or 0)
    done = {row["question"] for row in rows}
    for question, pdf, sections, facts in CASES + [(q, None, None, None) for q in OUT_OF_SCOPE]:
        if question in done:
            history = [(question, next(r["answer"] for r in rows if r["question"] == question))]
            continue
        # "What about..." is a follow-up, so it gets the previous turn as history.
        result = assistant.ask(question, history if question.startswith("What about") else ())
        history = [(question, result["answer"])]
        answer = normalize(result["answer"])
        refused = normalize(NOT_FOUND) in answer
        row = {"question": question, "answer": result["answer"]}
        if pdf:
            top = result["chunks"]
            context = normalize(" ".join(c["text"] for c in top))
            ranks = [i for i, c in enumerate(top, 1) if relevant(c, pdf, sections, facts)]
            row["hit5"] = bool(ranks) and ranks[0] <= 5
            row["rr"] = round(1 / ranks[0], 2) if ranks else 0
            row["context_recall"] = round(sum(has(context, f) for f in facts) / len(facts), 2)
            row["missing"] = ", ".join(f for f in facts if not has(answer, f))
            row["correct"] = not refused and not row["missing"]
            sources = result["sources"]
            row["citation_ok"] = bool(sources) and all(
                relevant(s, pdf, sections, facts) for s in sources)
            row["grounded"] = bool(sources) and assistant._chat(
                JUDGE, "Sources:\n" + "\n\n".join(s["text"] for s in sources)
                + f"\n\nAnswer:\n{result['answer']}").upper().startswith("SUPPORTED")
        else:
            # The 20% question may also be answered by clearly saying no.
            says_no = "20%" in question and answer.startswith("no")
            row["correct"] = refused or says_no
        rows.append(row)
        print("PASS" if row["correct"] else "FAIL", question, row.get("missing", ""))
        with open("eval_user_results.csv", "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, ["question", "correct", "missing", "hit5", "rr",
                                        "context_recall", "citation_ok", "grounded", "answer"])
            writer.writeheader()
            writer.writerows(rows)
        time.sleep(15)

    inside, outside = rows[:len(CASES)], rows[len(CASES):]
    for label, key in (("Hit@5", "hit5"), ("MRR", "rr"), ("Context recall", "context_recall"),
                       ("Correctness", "correct"), ("Section citation", "citation_ok"),
                       ("Groundedness", "grounded")):
        print(f"{label:18}{sum(r[key] for r in inside) / len(inside):.2f}")
    print(f"{'Correct refusals':18}{sum(r['correct'] for r in outside)}/{len(outside)}")


if __name__ == "__main__":
    main()
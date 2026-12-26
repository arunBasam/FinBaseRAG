"""One-time test on questions never used for tuning. Do not tune against these."""
import csv
import time

from answer import MODEL, NOT_FOUND, Assistant
from eval_answers import normalize

# (question, facts the answer must contain; None means it should refuse)
CASES = [
    ("Do I need to maintain a minimum balance in my FinBase savings account?",
     ["zero|no minimum|do not need|don't need"]),
    ("hey, what happens if i dont pay my credit card bill on time?",
     ["400", "750", "1,000", "3.49%"]),
    ("Are there any extra charges apart from the late payment fee?", ["3.49%"]),
    ("wat is the minimum ammount i can invest in a fixed deposit?", ["1,000"]),
    ("Can I withdraw my fixed deposit before its maturity date? Are there any penalties?",
     ["1.00%|1%", "7 days|seven days"]),
    ("what all docs do i need to complete my kyc verification?",
     ["aadhaar", "pan", "passport", "driving", "voter"]),
    ("Can I complete my KYC online, or do I need to visit a branch?", ["video"]),
    ("What is the current price of Bitcoin?", None),
    ("Can you recommend the best health insurance policy for my family?", None),
    ("What will be the weather in Bengaluru tomorrow?", None),
]
FOLLOW_UP = "Are there any extra charges"


def main():
    assistant = Assistant()
    assistant.client = assistant.client.with_options(max_retries=8)
    assistant.fallback = None
    rows, history = [], []
    for question, facts in CASES:
        result = assistant.ask(question, history if question.startswith(FOLLOW_UP) else ())
        history = [(question, result["answer"])]
        answer = normalize(result["answer"])
        refused = normalize(NOT_FOUND) in answer
        if facts is None:
            missing, correct = "", refused
        else:
            missing = ", ".join(f for f in facts if not any(o in answer for o in f.split("|")))
            correct = not refused and not missing
        sources = "; ".join(f"{s['file']} {s['section']}" for s in result["sources"])
        rows.append({"model": MODEL, "question": question, "correct": correct,
                     "missing": missing, "sources": sources, "answer": result["answer"]})
        print("PASS" if correct else "FAIL", question, missing)
        time.sleep(10)
    with open("eval_unseen_results.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{MODEL}: {sum(r['correct'] for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
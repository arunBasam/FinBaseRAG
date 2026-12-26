"""Grounded answers: retrieve chunks, ask the LLM, return the answer with sources."""
import logging
import os
import re

from dotenv import load_dotenv
import groq
import openai

from retrieve import Retriever

load_dotenv()
# LLM_PROVIDER picks the service. Gemini is reached through its OpenAI-compatible endpoint.
PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
if PROVIDER == "gemini":
    MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
    FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.8-flash")
    PLANNER_MODEL = MODEL  # rewrites queries
else:
    MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b")
    PLANNER_MODEL = FALLBACK_MODEL  # the small model rewrites queries
# Errors worth retrying on another model: rate limits and provider server errors.
UNAVAILABLE = (groq.RateLimitError, groq.InternalServerError,
               openai.RateLimitError, openai.InternalServerError)
TOP_K = 8
EXTRA_K = 4
NOT_FOUND = "I couldn't find that in the FinBase knowledge base."

PLANNER = """Write search queries for a finance company's policy documents.
Give 1 to 3 short queries, one per line and nothing else. Use one query per topic asked.
Use formal policy wording, such as the likely name of a fee, penalty or rule.
Include the product (loan, card, UPI and so on), taking it from the conversation if needed.
Use the conversation only when the new question refers back to it. If the new question is
about something else, or is not about finance, output it unchanged."""

SYSTEM = f"""You are FinBase's customer support assistant.
Rules:
1. Use ONLY the numbered context. Never use outside knowledge or guess.
2. After each claim, cite the context number in square brackets, like [2].
3. Do not mention section numbers written inside the context; some are wrong.
4. Include conditions, taxes and fees that apply. If sources disagree, say so.
5. If the question depends on a detail the customer has not given (such as months
   completed), explain each case.
6. If the context answers only part of the question, answer that part and say which
   part you could not find. If it answers none of it, reply exactly: {NOT_FOUND}
7. Copy amounts and percentages exactly as written. Never correct or complete them.
   If the context marks an amount as misprinted, tell the customer to confirm it with support.
8. Before saying "only", "all" or "none" about a table, check every row of it.
9. Do not apply a rule for one situation (such as merchant disputes) to a different one.
10. Answer only what was asked. Start with the direct answer. Do not add fees,
    eligibility or penalties that the question did not ask about.
11. Include a lock-in or waiting period when it affects that answer.
12. If the question could cover several cases (such as closing a loan "early"),
    give the rule for every case.
13. Quote table conditions as written. Do not interpret what they permit.
Keep the answer short and clear."""


def flag_misprints(text):
    """Mark rupee amounts with broken comma grouping, such as ₹1,00,0."""
    def check(m):
        groups = m[0].split(",")
        if len(groups) > 1 and len(groups[-1]) != 3:
            return f"{m[0]} (misprinted in the document)"
        return m[0]
    return re.sub(r"₹\d+(?:,\d+)*", check, text)


def clean_citations(answer, count):
    """Normalise [2†L2], [Citation: 2] and [1, 2] to [n]; drop numbers with no chunk."""
    answer = answer.replace("【", "[").replace("】", "]")
    answer = re.sub(r"\[(\d+)†[^\]]*\]", r"[\1]", answer)
    answer = re.sub(r"\[(?:citations?:?\s*)?(\d+(?:\s*,\s*\d+)*)\]",
                    lambda m: "".join(f"[{n}]" for n in re.findall(r"\d+", m[1])),
                    answer, flags=re.IGNORECASE)
    return re.sub(r"\[(\d+)\]", lambda m: m[0] if 1 <= int(m[1]) <= count else "", answer)


def make_client():
    if PROVIDER == "gemini":
        return openai.OpenAI(api_key=os.getenv("GEMINI_API_KEY"),
                             base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
    return groq.Groq()  # reads GROQ_API_KEY


def with_history(question, history):
    """Show earlier questions for references only, without merging them into the new one."""
    if not history:
        return question
    earlier = " | ".join(q for q, _ in list(history)[-2:])
    return (f"{question}\n\nEarlier questions, to be used only if the question above "
            f"refers back to them: {earlier}\nAnswer only the question above.")


class Assistant:
    def __init__(self):
        self.client = make_client()
        self.retriever = Retriever()

    fallback = FALLBACK_MODEL  # set to None to stop model switching

    def _chat(self, system, user):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        options = {"temperature": 0, "reasoning_effort": "low", "messages": messages}
        try:
            response = self.client.chat.completions.create(model=MODEL, **options)
        except UNAVAILABLE:
            if not self.fallback:
                raise
            logging.warning("%s is unavailable, using %s", MODEL, self.fallback)
            response = self.client.chat.completions.create(model=self.fallback, **options)
        return (response.choices[0].message.content or "").strip()

    def plan(self, question, history):
        """Turn a question into up to three search queries (also resolves follow-ups)."""
        past = "\n".join(f"Customer: {q}\nAssistant: {a}" for q, a in history[-3:])
        try:
            reply = self.client.chat.completions.create(
                model=PLANNER_MODEL, temperature=0, reasoning_effort="low",
                messages=[{"role": "system", "content": PLANNER},
                          {"role": "user", "content": f"{past}\nQuestion: {question}"}])
        except UNAVAILABLE:
            logging.warning("Query rewriting is unavailable; searching the question as typed")
            return []
        lines = (reply.choices[0].message.content or "").splitlines()
        return [l.strip(" -*0123456789.") for l in lines if l.strip()][:3]

    def retrieve(self, queries):
        """Keep the first query's best results, then add new ones from the others."""
        first, *others = [self.retriever.search(q, k=TOP_K) for q in queries]
        merged = {c["id"]: c for c in first}
        for chunk in (r[i] for i in range(TOP_K) for r in others if i < len(r)):
            if len(merged) >= TOP_K + EXTRA_K:
                break
            merged.setdefault(chunk["id"], chunk)
        return list(merged.values())

    def ask(self, question, history=()):
        planned = self.plan(question, list(history))
        # A follow-up such as "and after 3 years?" means little on its own, so the
        # rewritten queries lead. The question as typed is always searched too.
        queries = [*planned, question] if history and planned else [question, *planned]
        chunks = self.retrieve(queries)
        asked = with_history(question, history)
        context = "\n\n".join(f"[{n}] {flag_misprints(c['text'])}" for n, c in enumerate(chunks, 1))
        answer = self._chat(SYSTEM, f"Context:\n{context}\n\nQuestion: {asked}")
        answer = clean_citations(answer, len(chunks))
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})
        # Citations come from chunk metadata, never from text the model wrote.
        sources = [{"n": n, **chunks[n - 1]} for n in cited]
        return {"answer": answer or NOT_FOUND, "sources": sources, "chunks": chunks}


if __name__ == "__main__":
    assistant, history = Assistant(), []
    while question := input("\nYou (blank to quit): ").strip():
        result = assistant.ask(question, history)
        print("\n" + result["answer"])
        for s in result["sources"]:
            print(f"  [{s['n']}] {s['doc']}, Section {s['section']}: {s['title']} (page {s['page']})")
        history.append((question, result["answer"]))
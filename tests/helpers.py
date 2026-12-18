"""Offline stand-ins for the LLM and the search sources, so tests need no keys or network."""
import re

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda


class FakeLLM:
    """Routes by system prompt (planner, writer, fact-checker, editor) and records every call."""

    def __init__(self, verify=("NONE",), repair=None, writer=None):
        self.verify, self.repair, self.writer = list(verify), repair, writer
        self.calls, self.rounds, self._v, self.last_writer_prompt = [], 0, 0, ""

    def __call__(self, msgs):
        system, user = msgs[0].content, msgs[1].content
        if "search queries" in system:
            self.rounds += 1
            self.calls.append("plan")
            return AIMessage(content="\n".join(f"r{self.rounds} {w}" for w in ("one", "two", "three")))
        if "strict fact-checker" in system:
            self.calls.append("verify")
            out = self.verify[min(self._v, len(self.verify) - 1)]
            self._v += 1
            return AIMessage(content=out)
        if "careful editor" in system:
            self.calls.append("repair")
            return AIMessage(content=self.repair or "# Repaired\n\nClaim [1].")
        self.calls.append("write")
        self.last_writer_prompt = user
        topic = re.search(r"Topic: (.*)", user).group(1)
        if self.writer:
            return AIMessage(content=self.writer(user))
        revised = " Revised." if "Reviewer feedback" in user else ""
        return AIMessage(content=f"# Report on {topic}\n\n**Introduction**\nClaim [1][2].{revised}")

    @property
    def runnable(self):
        return RunnableLambda(self)


class Sources:
    """Stub search functions that record how often each source was used."""

    def __init__(self):
        self.web_calls, self.paper_calls, self.scholar_calls = [], [], []

    def web(self, q):
        self.web_calls.append(q)
        return [{"title": f"Web {q}", "url": f"http://w/{q.replace(' ', '_')}", "snippet": "web snippet"}]

    def paper(self, q):
        self.paper_calls.append(q)
        return [{"title": f"Preprint {q}", "url": f"http://arxiv.org/abs/{q.replace(' ', '')}v1", "snippet": "preprint abstract",
                 "kind": "Preprint (arXiv, not peer reviewed)", "venue": "arXiv", "year": "2025", "authors": ["Wu, Li"]}]

    def scholar(self, q, n=3, work_type=None):
        self.scholar_calls.append(work_type)
        return [{"title": f"Conference paper {q} {work_type}", "url": f"https://doi.org/10.1/{q.replace(' ', '')}.{work_type}",
                 "snippet": "Abstract text.", "kind": "Conference paper", "venue": "Proc. X", "year": "2024",
                 "authors": ["Okafor, Ngozi", "Park, Jun"]}]

    def kwargs(self, fake, **over):
        base = dict(llm=fake.runnable, search_fn=self.web, paper_fn=self.paper, scholar_fn=self.scholar, abstract_fn=None)
        base.update(over)
        return base

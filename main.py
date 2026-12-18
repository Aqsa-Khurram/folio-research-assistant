"""Command-line version of the research assistant (sessions are not saved; use the web app for that)."""
import sys
import uuid

from dotenv import load_dotenv
from langgraph.types import Command

from graph import MAX_REVISIONS, build_graph

load_dotenv(override=True)  # .env wins over any stale system variable


def run(topic: str) -> None:
    try:
        app = build_graph()
    except Exception as e:  # usually a missing or invalid API key
        sys.exit(f"Could not start: {e}\nCheck your .env (API key and MODEL).")
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    print(f"\nResearching: {topic}\n")
    result = app.invoke({"topic": topic}, config)

    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        print("=" * 70)
        print(payload["draft"])
        print("=" * 70)
        print(f"Revision {payload['revisions']}/{MAX_REVISIONS}")
        if payload["revisions"] >= MAX_REVISIONS:
            input("Revision limit reached. Press Enter to save this version: ")
            reply = ""
        else:
            reply = input("Press Enter to approve, or type feedback (it will trigger new searches): ")
            if reply.strip():
                print("\nSearching again and revising...\n")
        result = app.invoke(Command(resume=reply), config)

    print(f"\nSaved to {result['saved_to']}")


if __name__ == "__main__":
    run(" ".join(sys.argv[1:]) or input("Topic: ").strip())

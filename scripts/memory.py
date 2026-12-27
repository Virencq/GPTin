"""Review local examples, request teacher drafts or follow public research topics."""
import argparse
from datetime import date
import hashlib
import json
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from nanochat import memory
from nanochat.releases import home, save, settings


def draft(row_id):
    """Send only the explicitly selected question to the configured teacher."""
    from scripts.learn import teacher_request
    with memory.database() as db:
        row = db.execute("SELECT question FROM turns WHERE id=?", (row_id,)).fetchone()
    if not row or not settings().get("teacher"):
        raise ValueError("Select an existing ID and configure a teacher first")
    question = row["question"]
    answer = teacher_request(question, settings()["teacher"],
                             "Answer this question concisely. State uncertainty explicitly.")
    return memory.record(question, answer, "teacher")


def research():
    """Refresh explicitly selected public topics daily. Keep drafts pending review."""
    topics = home() / "topics.txt"
    if not topics.exists():
        return
    from scripts.learn import teacher
    model = settings().get("teacher")
    for title in dict.fromkeys(topics.read_text(encoding="utf-8-sig").splitlines()):
        title = title.strip()
        if not title or title.startswith("#") or len(title) > 150 or memory.SECRET.search(title):
            continue
        key = hashlib.sha256(json.dumps([title, model]).encode()).hexdigest()
        path = home() / "research" / (key + ".json")
        previous = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
        today = date.today().isoformat()
        if previous.get("date") == today:
            continue
        try:
            params = urlencode(dict(action="query", format="json", formatversion=2,
                                    prop="extracts|info", exintro=1, explaintext=1,
                                    redirects=1, titles=title))
            req = Request("https://en.wikipedia.org/w/api.php?" + params,
                          headers={"User-Agent": "GPTin/1.0 (https://github.com/Virencq/GPTin)"})
            with urlopen(req, timeout=20) as response:
                page = json.loads(response.read(512000))["query"]["pages"][0]
            text = page["extract"].strip()[:12000]
            if not text:
                raise ValueError("Missing introduction")
            url = "https://en.wikipedia.org/w/index.php?oldid=" + str(int(page["lastrevid"]))
            if text != previous.get("text"):
                if model:
                    rows = teacher(text, model)
                else:
                    rows = [{"question": "What is " + title + "?", "answer": text.split("\n")[0]}]
                for row in rows:
                    memory.record(row["question"], row["answer"], url)
            save(path, dict(text=text, date=today, source=url))
        except (OSError, KeyError, ValueError, IndexError, TypeError) as exc:
            print("Research skipped for", title, type(exc).__name__)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", nargs="?", default="list",
                   choices=["list", "approve", "correct", "forget", "draft", "research", "remember"])
    p.add_argument("values", nargs="*")
    args = p.parse_args()
    action, values = args.action, args.values
    if action == "list":
        for row in memory.recent(1000 if values == ["all"] else 20):
            print(row["id"], "approved" if row["approved"] else "pending", row["source"],
                  json.dumps([row["question"], row["answer"]], ensure_ascii=False))
        return
    if action == "research":
        return research()
    if action == "remember" and len(values) == 2:
        result = memory.record(*values, source="manual", approved=True)
        if not result:
            p.error("Invalid or potentially sensitive example")
        print("Saved", result)
        return
    if len(values) != (2 if action == "correct" else 1) or not values[0].isdigit():
        p.error("Use an ID for review, or remember with a quoted question and answer")
    row_id = int(values[0])
    if action == "draft":
        print("Pending teacher draft ID", draft(row_id))
    elif action == "forget":
        memory.forget(row_id)
    elif action in ("approve", "correct"):
        memory.approve(row_id, *values[1:])
    else:
        p.error("Expected a quoted question and answer")


if __name__ == "__main__":
    main()

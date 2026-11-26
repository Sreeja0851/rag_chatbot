"""Command-line interface. Every chat has its own files.

  python cli.py new "Resume review"            -> prints the chat id
  python cli.py chats
  python cli.py ingest <chat_id> resume.pdf other.docx
  python cli.py ask <chat_id> "Is this resume good?"
  python cli.py delete <chat_id>
"""
import argparse
import sys

from app import chat_store
from app.rag_pipeline import ChatNotFound, get_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Document QA Bot CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_new = sub.add_parser("new", help="Create a chat")
    p_new.add_argument("title", nargs="?", default=chat_store.DEFAULT_TITLE)
    sub.add_parser("chats", help="List chats")
    p_ingest = sub.add_parser("ingest", help="Add files to a chat")
    p_ingest.add_argument("chat_id")
    p_ingest.add_argument("files", nargs="+")
    p_ask = sub.add_parser("ask", help="Ask a question in a chat")
    p_ask.add_argument("chat_id")
    p_ask.add_argument("question")
    p_del = sub.add_parser("delete", help="Delete a chat and its files")
    p_del.add_argument("chat_id")
    args = parser.parse_args()

    try:
        if args.cmd == "new":
            print(chat_store.create_chat(args.title)["id"])
        elif args.cmd == "chats":
            for c in chat_store.list_chats():
                print(f"{c['id']}\t{c['title']}")
        elif args.cmd == "ingest":
            for f in args.files:
                r = get_pipeline().ingest(args.chat_id, f)
                verb = "Replaced" if r["replaced"] else "Added"
                print(f"{verb} {r['source']}: {r['chunks']} chunks from {r['pages']} page(s)")
        elif args.cmd == "ask":
            result = get_pipeline().ask(args.chat_id, args.question)
            print("\n" + result["answer"] + "\n")
            for c in result["citations"]:
                where = f"{c['source']}, page {c['page']}" if c["page"] else c["source"]
                print(f"  [{c['n']}] {where}")
        elif args.cmd == "delete":
            get_pipeline().delete_chat(args.chat_id)
            print("Deleted.")
    except ChatNotFound:
        print(f"No chat with id '{args.chat_id}'. Run: python cli.py chats", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

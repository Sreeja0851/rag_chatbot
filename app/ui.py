"""Web UI (Gradio): chats on the left, each chat with its own files and conversation.

Each browser remembers only its own chat ids (gr.BrowserState), so visitors of a
public URL don't see each other's chats. This is not real authentication.

The sidebar chat rows and the file rows are a fixed pool of pre-built components
that are shown/hidden, not created on the fly. Their click handlers therefore exist
from startup and keep working after a server restart, even in a tab left open.
"""
from pathlib import Path

import gradio as gr

from app import chat_store, config
from app.api import save_upload
from app.rag_pipeline import get_pipeline

EMPTY_HINT = "### New chat"

# Shown inside the empty chat box (like the start screen of ChatGPT / Gemini).
WELCOME = """
<div style="max-width: 640px; margin: 0 auto; text-align: left;">

## 👋 Chat with your documents

Upload a file and ask questions about it. Answers come **only from your files**, with sources you can check.

**1. Upload.** Drop a PDF, Word (.docx), TXT or Markdown file in the box above. It is indexed automatically.

**2. Ask.** Type a question below, for example *"What is the notice period?"* or *"Is this resume good?"*

**3. Check.** Numbers like **[1]** show which passage the answer came from. Open **Sources** under the chat to read it.

💡 Each chat keeps its own files. Use **➕ New chat** for a different topic, or upload several files to one chat to compare them.
</div>
"""

READY = """
<div style="max-width: 640px; margin: 0 auto;">

## ✅ Ready
Ask anything about **{files}**. Pick a suggestion below or type your own question.
</div>
"""

SINGLE_FILE_EXAMPLES = ["Summarize this document", "What are the key points?", "Is this document good? How can it be improved?"]
MULTI_FILE_EXAMPLES = ["Summarize each file", "Compare the files", "What are the main differences between them?"]


def _welcome(docs: list[str]):
    """Placeholder text and clickable example questions for an empty chat."""
    if not docs:
        return WELCOME, None
    names = ", ".join(docs[:3]) + (f" and {len(docs) - 3} more" if len(docs) > 3 else "")
    examples = MULTI_FILE_EXAMPLES if len(docs) > 1 else SINGLE_FILE_EXAMPLES
    return READY.format(files=names), [{"text": q} for q in examples]
MAX_CHAT_ROWS = 30  # most recent chats shown in the sidebar
MAX_FILE_ROWS = 15  # files shown per chat


# ---------- helpers ----------
def _owned(owned) -> list[str]:
    """Chat ids this browser owns that still exist."""
    ids = [i for i in (owned or []) if isinstance(i, str)]
    existing = {c["id"] for c in chat_store.list_chats(ids)}
    return [i for i in ids if i in existing]


def _chats(owned: list[str]) -> list[dict]:
    """Sidebar chats, most recent first (same order as the rows on screen)."""
    return chat_store.list_chats(owned)[:MAX_CHAT_ROWS]


def _docs(chat_id: str | None) -> list[tuple[str, int]]:
    if not chat_id or chat_store.get_chat(chat_id) is None:
        return []
    return list(get_pipeline().documents(chat_id).items())[:MAX_FILE_ROWS]


def _format_citations(citations: list[dict]) -> str:
    parts = []
    for c in citations or []:
        where = f"{c['source']} · page {c['page']}" if c.get("page") else c["source"]
        snippet = c["snippet"].replace("\n", " ")
        parts.append(f"**[{c['n']}] {where}**\n> {snippet}…")
    return "\n\n".join(parts)


def _sources_label(citations: list[dict], mode: str | None) -> str:
    label = f"Sources ({len(citations)})" if citations else "Sources"
    if mode == "full_document":
        label += " · read the full file(s)"
    return label


def _chat_view(chat_id: str | None):
    """Title, messages, citations and sources box for one chat."""
    chat = chat_store.get_chat(chat_id) if chat_id else None
    if chat is None:
        placeholder, examples = _welcome([])
        return EMPTY_HINT, gr.Chatbot(value=[], placeholder=placeholder, examples=examples), "", gr.Accordion(label="Sources")
    messages = chat_store.get_messages(chat_id)
    history = [{"role": m["role"], "content": m["content"]} for m in messages]
    last = next((m for m in reversed(messages) if m["role"] == "assistant"), None)
    cites = last["citations"] if last else []
    docs = list(get_pipeline().documents(chat_id))
    title = f"### {chat['title']}" if docs or messages else EMPTY_HINT
    placeholder, examples = _welcome(docs)
    return (
        title,
        gr.Chatbot(value=history, placeholder=placeholder, examples=examples),
        _format_citations(cites),
        gr.Accordion(label=_sources_label(cites, last["mode"] if last else None)),
    )


def _sidebar_updates(owned: list[str], selected: str | None) -> list:
    chats = _chats(owned)
    updates = [gr.Markdown(visible=not chats)]
    for i in range(MAX_CHAT_ROWS):
        if i < len(chats):
            c = chats[i]
            updates += [
                gr.Row(visible=True),
                gr.Button(value=c["title"], variant="primary" if c["id"] == selected else "secondary"),
            ]
        else:
            updates += [gr.Row(visible=False), gr.Button()]
    return updates


def _file_updates(chat_id: str | None) -> list:
    docs = _docs(chat_id)
    updates = [gr.Markdown(visible=not docs)]
    for i in range(MAX_FILE_ROWS):
        if i < len(docs):
            name, n = docs[i]
            updates += [gr.Row(visible=True), gr.Markdown(f"📄 {name}  <small>({n} chunk{'' if n == 1 else 's'})</small>")]
        else:
            updates += [gr.Row(visible=False), gr.Markdown()]
    return updates


def _is_empty(chat_id: str) -> bool:
    return not chat_store.get_messages(chat_id) and not get_pipeline().documents(chat_id)


def _current(chat_id, owned: list[str]) -> str | None:
    """The selected chat if this browser still owns it, else the most recent one."""
    if chat_id in owned:
        return chat_id
    chats = chat_store.list_chats(owned)
    return chats[0]["id"] if chats else None


def _ensure_chat(chat_id: str | None, owned: list[str]) -> tuple[str, list[str]]:
    """Return the selected chat id, creating a new chat if none is selected."""
    owned = _owned(owned)
    if chat_id and chat_id in owned:
        return chat_id, owned
    chat = chat_store.create_chat()
    return chat["id"], [chat["id"], *owned]


def _all(chat_id, owned, status=gr.skip()):
    """Standard outputs: browser state, current chat, status, chat view, sidebar rows, file rows."""
    return owned, chat_id, status, *_chat_view(chat_id), *_sidebar_updates(owned, chat_id), *_file_updates(chat_id)


# ---------- event handlers ----------
def on_load(owned, chat_id):
    owned = _owned(owned)
    return _all(_current(chat_id, owned), owned, "")


def new_chat(chat_id, owned):
    owned = _owned(owned)
    # Reuse an empty chat instead of piling up "New chat" entries.
    for cid in [chat_id, *owned]:
        if cid in owned and _is_empty(cid):
            return _all(cid, owned, "")
    chat = chat_store.create_chat()
    return _all(chat["id"], [chat["id"], *owned], "")


def open_chat_row(i, chat_id, owned):
    owned = _owned(owned)
    chats = _chats(owned)
    if i < len(chats):
        chat_id = chats[i]["id"]
    return _all(_current(chat_id, owned), owned, "")


def delete_chat_row(i, chat_id, owned):
    """Delete a chat from the sidebar; stay on the current chat unless it was the one deleted."""
    owned = _owned(owned)
    chats = _chats(owned)
    status = ""
    if i < len(chats):
        target = chats[i]["id"]
        get_pipeline().delete_chat(target)
        owned.remove(target)
        status = f"🗑️ Deleted chat **{chats[i]['title']}**"
    return _all(_current(chat_id, owned), owned, status)


def remove_file_row(i, chat_id, owned):
    owned = _owned(owned)
    chat_id = _current(chat_id, owned)
    docs = _docs(chat_id)
    status = ""
    if i < len(docs):
        name = docs[i][0]
        get_pipeline().delete_document(chat_id, name)
        status = f"🗑️ Removed **{name}**"
    return _all(chat_id, owned, status)


def index_files(files, chat_id, owned):
    if not files:
        owned = _owned(owned)
        return *_all(_current(chat_id, owned), owned, "Select one or more files first."), gr.skip()
    chat_id, owned = _ensure_chat(chat_id, owned)
    pipeline = get_pipeline()
    lines = []
    for f in files:
        path = Path(f if isinstance(f, str) else f.name)
        try:
            with open(path, "rb") as src:
                dest = save_upload(path.name, src, pipeline.upload_dir(chat_id))
            r = pipeline.ingest(chat_id, dest)
            icon = "🔁 Replaced" if r["replaced"] else "✅"
            lines.append(f"{icon} **{r['source']}** indexed ({r['chunks']} chunk{'' if r['chunks'] == 1 else 's'}, {r['pages']} page(s))")
        except Exception as e:
            lines.append(f"❌ **{path.name}**: {e}")
    return *_all(chat_id, owned, "\n\n".join(lines)), None


def respond(message, chat_id, owned):
    if not message or not message.strip():
        owned = _owned(owned)
        return *_all(_current(chat_id, owned), owned), gr.skip()
    chat_id, owned = _ensure_chat(chat_id, owned)
    try:
        get_pipeline().ask(chat_id, message)
        status = "" if get_pipeline().documents(chat_id) else "⬆️ Upload a file to this chat first."
    except Exception as e:
        status = f"⚠️ Error: {e}"
    return *_all(chat_id, owned, status), ""


def ask_example(chat_id, owned, evt: gr.SelectData):
    """A suggested question in the empty chat was clicked."""
    return respond(evt.value["text"], chat_id, owned)


# ---------- layout ----------
def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Document QA Bot") as demo:
        # Both live in the browser (encrypted with a fixed key), so they survive server restarts.
        secret = chat_store.browser_secret()
        owned = gr.BrowserState([], storage_key="docqa_chat_ids", secret=secret)
        current = gr.BrowserState(None, storage_key="docqa_current_chat", secret=secret)

        chat_rows, chat_open, chat_del = [], [], []
        file_rows, file_names, file_del = [], [], []

        with gr.Row():
            # Sidebar: chats, each with its own delete button
            with gr.Column(scale=1, min_width=220):
                gr.Markdown("## 📄 Document QA")
                new_btn = gr.Button("➕ New chat", variant="primary")
                gr.Markdown("**Your chats**")
                no_chats = gr.Markdown("<small>No chats yet.</small>")
                for _ in range(MAX_CHAT_ROWS):
                    with gr.Row(equal_height=True, visible=False) as row:
                        chat_open.append(gr.Button("", variant="secondary", size="sm", scale=1))
                        chat_del.append(gr.Button("🗑", size="sm", variant="secondary", scale=0, min_width=44))
                    chat_rows.append(row)

            # Main area: files strip on top, chat below
            with gr.Column(scale=4):
                title = gr.Markdown(EMPTY_HINT)
                with gr.Row():
                    files = gr.File(
                        label="Upload documents (indexed automatically)",
                        file_count="multiple",
                        file_types=sorted(config.SUPPORTED_EXTENSIONS),
                        type="filepath",
                        height=150,
                        scale=3,
                    )
                    with gr.Column(scale=2):
                        status = gr.Markdown()
                        no_files = gr.Markdown("<small>No files in this chat yet.</small>")
                        for _ in range(MAX_FILE_ROWS):
                            with gr.Row(equal_height=True, visible=False) as row:
                                file_names.append(gr.Markdown())
                                file_del.append(gr.Button("🗑", size="sm", variant="secondary", scale=0, min_width=44))
                            file_rows.append(row)

                chatbot = gr.Chatbot(label="Chat", height=480, placeholder=WELCOME)
                with gr.Row():
                    question = gr.Textbox(
                        placeholder="Ask a question about this chat's files…", show_label=False, scale=5
                    )
                    ask_btn = gr.Button("Ask", variant="primary", scale=1)
                with gr.Accordion("Sources", open=False) as sources_box:
                    citations = gr.Markdown()

        # Output order must match _all().
        common = [owned, current, status, title, chatbot, citations, sources_box, no_chats]
        for row, btn in zip(chat_rows, chat_open):
            common += [row, btn]
        common.append(no_files)
        for row, name in zip(file_rows, file_names):
            common += [row, name]

        demo.load(on_load, [owned, current], common)
        new_btn.click(new_chat, [current, owned], common)
        for i in range(MAX_CHAT_ROWS):
            chat_open[i].click(lambda cur, own, i=i: open_chat_row(i, cur, own), [current, owned], common)
            chat_del[i].click(lambda cur, own, i=i: delete_chat_row(i, cur, own), [current, owned], common)
        for i in range(MAX_FILE_ROWS):
            file_del[i].click(lambda cur, own, i=i: remove_file_row(i, cur, own), [current, owned], common)
        # Index as soon as files are uploaded, then clear the upload box.
        files.upload(index_files, [files, current, owned], [*common, files])
        ask_btn.click(respond, [question, current, owned], [*common, question])
        question.submit(respond, [question, current, owned], [*common, question])
        chatbot.example_select(ask_example, [current, owned], [*common, question])
    return demo

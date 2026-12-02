# Chat

The Chat module is the heart of **Vesper**. It's where you have conversations with AI models — either free local GGUF models running on your hardware or BYOK cloud models (Anthropic, OpenAI, Google, AWS Bedrock, Ollama).

- **Chat Projects & Tags**: Group discussions into color-coded **Projects** directly from the header (**`Add to Project`** → **`New Project` / `Create & Assign`**) or filter and organize chats by Project and `#tags` in the **Chats** drawer.
- **Live & Persisted `tok/s` Telemetry**: Watch live generation speed (`~tok/s`) and token count while streaming, then see exact inference engine speed, output token count, and Time-to-First-Token (`TTFT`) saved right on each response.
- **Built-in Memory Drawer**: Click **Memory** in the chat header to view, add, pin, search, and toggle local auto-recall facts without leaving Chat.
- **Attachments & RAG**: Drag and drop files or use the paperclip button — files that fit inside the model's context window use Smart Context Bypass, while larger folders in **Local Docs** return hybrid BM25 + vector answers with clickable citations.

![Chat](../screenshots/001-dashboard-chat.png)

![Chat Projects, Tags & Speed Telemetry Demo](../gif-chat-projects-tps.gif)

---

## Getting Started

1. Open the app — you land on the Chat page by default.
2. Select an AI model from the dropdown in the input area.
3. Type your message and press **Enter** to send.
4. The AI responds in real-time with streaming text and live `tok/s` metrics.

## Sending Messages

- **Enter** sends your message.
- **Shift + Enter** adds a new line without sending.
- The send button is disabled when the input is empty or whitespace-only.
- Long messages (1000+ characters) are handled gracefully.

## AI Model Selection

The model dropdown in the input area lets you choose which AI model to use. You'll see:

- **Model name** (e.g., Claude Sonnet, GPT-4o, Qwen 3.5 9B)
- **Provider** (Anthropic, OpenAI, Google, Local)
- **AI Mode badge** — shows whether you're in **Local** (green) or **Cloud** (blue) mode

Use the **"All models"** toggle to see models from all providers, regardless of your current AI mode.

## Tools & MCP (Connectors)

Attach a connector from **Tools & MCP** (MCP servers, REST APIs, A2A agents, OpenAPI/GraphQL endpoints, web search, databases, or custom assistant prompts) directly from the connector dropdown in the input area.

- Each connector shows its name and description so you can pick the right toolset.
- Select **"None (default)"** to chat without an attached connector.
- Connector selection and its configured Allow/Block tool & HTTP method policy are enforced at runtime.

See the [Tools & MCP guide](03-personas.md) for configuring MCP servers and custom connectors.

## Chat Projects & Discussion Tags

![Chat Projects Popover](../screenshots/006-ChatProjects.png)

### Creating & Assigning Projects Inline
- Click **`Add to Project`** (or the current project pill) next to the chat title in the header.
- Choose an existing project to move the active chat into it immediately, select **`No Project`** to unassign, or click **`New Project`**, pick a color, and click **`Create & Assign`** in one step.

### Adding `#tags`
- Click **`Tag`** in the header to open the **Discussion Tags** popover, add comma-free `#tags`, or remove tags on the active chat.

### Organizing in the Chats Drawer
- Click **`Chats`** in the top-left of the header to open the history drawer.
- Filter across **All**, **Unassigned**, specific **Projects**, or `#tag` pills, start a new chat pre-assigned to the selected project, or use a chat row's **`•••`** menu to **Move to Project** or **Edit Tags**.

## Generation Speed (`tok/s`) & Telemetry

- **While streaming:** Vesper shows a live speed estimate (`⚡ ~XX.X tok/s · ~N tokens · X.Xs TTFT`) below the active response.
- **When complete (persisted):** Local GGUF (`llama-server`) and Ollama report exact engine `predicted_per_second` and token counts; other providers report exact usage counts when returned or wall-clock estimates prefixed with `~`. Stats persist in SQLite so you can compare models across past chats.

## Chat Sessions

### Creating Sessions

- Click **New Chat** in the sidebar, or press **Ctrl + N** (Cmd + N on Mac).
- A session is automatically created when you send your first message.
- The session title is auto-generated from your first message.

### Switching Sessions

- Open **Chats** in the header and click any session in the drawer to load it.
- Your messages, project assignment, tags, and speed metrics are preserved when switching.

### Renaming Sessions

Click the session title in the chat header to enter edit mode. Press **Enter** to save or **Escape** to cancel.

### Archiving and Deleting

Hover over a session in the **Chats** drawer to reveal the menu (**`•••`**):

- **Move to Project** / **Edit Tags** — group or tag any existing conversation.
- **Archive** — removes the session from the active list but keeps the data.
- **Delete** — permanently removes the session.

### Searching Sessions

Use the search box at the top of the **Chats** drawer to filter sessions by title, project name, or `#tag`.

## Streaming Responses

AI responses stream in real-time — you see the text appear word by word as the model generates it.

- A **stop button** (red square) appears during generation. Click it to cancel.
- A **"Thinking..."** indicator shows while the AI processes your request.

## Markdown and Code

AI responses support rich formatting:

- **Bold**, *italic*, ~~strikethrough~~, headers, lists, blockquotes, links
- Code blocks with **syntax highlighting** and a **copy button**
- If the model supports it, a collapsible **"Thinking"** section shows the AI's reasoning process.

## Dark / Light Mode

Toggle between dark and light themes using the sun/moon icon in the chat header. Your preference persists across sessions.

## Keyboard Shortcuts

| Shortcut | Action |
|----------|--------|
| Enter | Send message |
| Shift + Enter | New line |
| Ctrl + N | New chat session |

## Tips

- **Start with a clear first message** — it becomes the session title and sets the context for the conversation.
- **Use personas** for specialized tasks — a "Financial Analyst" persona will give more structured financial advice than the default.
- **Switch models mid-conversation** if you want a different perspective — your history stays intact.
- **Archive old sessions** instead of deleting them, in case you need to reference them later.

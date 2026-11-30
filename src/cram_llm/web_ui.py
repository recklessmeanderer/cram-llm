"""Built-in Web Chat UI for CRAM-Grafted Local Server (served at GET /)."""

from __future__ import annotations

WEB_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <title>CRAM-LLM Local Web Chat</title>
  <style>
    :root {
      --bg-light: #f6f7f9;
      --bg-dark: #0f1117;
      --surface-light: #ffffff;
      --surface-dark: #181c25;
      --border-light: #dcdfe6;
      --border-dark: #2a3140;
      --text-light: #181c25;
      --text-dark: #e6ebf5;
      --muted-light: #5c667a;
      --muted-dark: #96a1b5;
      --accent-light: #2563eb;
      --accent-dark: #60a5fa;
      --user-bg-light: #e8f0fe;
      --user-bg-dark: #1e2a42;

      --bg: var(--bg-light);
      --surface: var(--surface-light);
      --border: var(--border-light);
      --text: var(--text-light);
      --muted: var(--muted-light);
      --accent: var(--accent-light);
      --user-bg: var(--user-bg-light);

      @media (prefers-color-scheme: dark) {
        --bg: var(--bg-dark);
        --surface: var(--surface-dark);
        --border: var(--border-dark);
        --text: var(--text-dark);
        --muted: var(--muted-dark);
        --accent: var(--accent-dark);
        --user-bg: var(--user-bg-dark);
      }

      @supports (color: light-dark(white, black)) {
        --bg: light-dark(var(--bg-light), var(--bg-dark));
        --surface: light-dark(var(--surface-light), var(--surface-dark));
        --border: light-dark(var(--border-light), var(--border-dark));
        --text: light-dark(var(--text-light), var(--text-dark));
        --muted: light-dark(var(--muted-light), var(--muted-dark));
        --accent: light-dark(var(--accent-light), var(--accent-dark));
        --user-bg: light-dark(var(--user-bg-light), var(--user-bg-dark));
      }

      color-scheme: light dark;
      accent-color: var(--accent);
    }

    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      height: 100dvh;
      display: flex;
      flex-direction: column;
    }

    header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 0.75rem;
      padding: 0.75rem 1.25rem;
      background: var(--surface);
      border-bottom: 1px solid var(--border);
    }
    .title { font-weight: 600; font-size: 1rem; }
    .badges { display: flex; flex-wrap: wrap; gap: 0.5rem; align-items: center; font-size: 0.82rem; color: var(--muted); }
    .badge {
      padding: 0.2rem 0.55rem;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--bg);
    }
    .controls { display: flex; gap: 0.5rem; align-items: center; font-size: 0.85rem; }
    .controls select, .controls button {
      padding: 0.3rem 0.6rem;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--text);
      cursor: pointer;
    }

    #messages {
      flex: 1;
      overflow-y: auto;
      padding: 1.25rem;
      display: flex;
      flex-direction: column;
      gap: 1rem;
      max-width: 920px;
      width: 100%;
      margin: 0 auto;
    }
    .msg {
      padding: 0.85rem 1rem;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: var(--surface);
      white-space: pre-wrap;
      line-height: 1.5;
      overflow-wrap: anywhere;
    }
    .msg.user {
      align-self: flex-end;
      max-width: 85%;
      background: var(--user-bg);
    }
    .msg.assistant {
      align-self: flex-start;
      max-width: 95%;
    }
    .msg-role {
      font-size: 0.75rem;
      font-weight: 600;
      color: var(--muted);
      margin-bottom: 0.35rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    .msg pre {
      margin: 0.5rem 0;
      padding: 0.75rem;
      border-radius: 8px;
      background: #11151d;
      color: #e6ebf5;
      color-scheme: dark;
      overflow-x: auto;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.88rem;
    }
    .msg-actions {
      margin-top: 0.5rem;
      display: flex;
      gap: 0.5rem;
      align-items: center;
      font-size: 0.78rem;
      color: var(--muted);
    }
    .learn-btn {
      padding: 0.22rem 0.55rem;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--text);
      cursor: pointer;
      font-size: 0.78rem;
    }
    .learn-btn:disabled { opacity: 0.6; cursor: default; }

    footer {
      background: var(--surface);
      border-top: 1px solid var(--border);
      padding: 0.85rem 1.25rem;
    }
    #chat-form {
      max-width: 920px;
      margin: 0 auto;
      display: flex;
      gap: 0.65rem;
      align-items: flex-end;
    }
    .visually-hidden {
      position: absolute;
      width: 1px;
      height: 1px;
      padding: 0;
      margin: -1px;
      overflow: hidden;
      clip: rect(0, 0, 0, 0);
      border: 0;
    }
    #chat-input {
      field-sizing: content;
      height: auto;
      width: 100%;
      min-block-size: 2.5lh;
      max-block-size: 10lh;
      padding: 0.65rem 0.85rem;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--text);
      font: inherit;
      resize: none;
    }
    #send-btn {
      padding: 0.65rem 1.15rem;
      border-radius: 10px;
      border: none;
      background: var(--accent);
      color: #ffffff;
      font-weight: 600;
      cursor: pointer;
    }
    #send-btn:disabled { opacity: 0.55; cursor: not-allowed; }
  </style>
</head>
<body>
  <header>
    <div>
      <div class="title" id="model-title">CRAM-LLM Local Chat</div>
      <div class="badges" id="status-badges">
        <span class="badge" id="badge-books">Books: ...</span>
        <span class="badge" id="badge-mcp">MCP Tools: ...</span>
        <span class="badge" id="badge-learn">Online Updates: 0</span>
      </div>
    </div>
    <div class="controls">
      <label for="use-mcp-cb" style="display:flex;align-items:center;gap:0.3rem;cursor:pointer;">
        <input type="checkbox" id="use-mcp-cb"> MCP Tools
      </label>
      <label for="auto-learn-cb" style="display:flex;align-items:center;gap:0.3rem;cursor:pointer;">
        <input type="checkbox" id="auto-learn-cb"> Auto-Learn
      </label>
      <label for="cram-steps">CRAM Steps:</label>
      <select id="cram-steps">
        <option value="2">2 (Fast)</option>
        <option value="4" selected>4 (Default)</option>
        <option value="6">6 (Deep)</option>
        <option value="8">8 (Max)</option>
      </select>
      <button type="button" id="clear-btn">Clear</button>
    </div>
  </header>

  <main id="messages" aria-live="polite"></main>

  <footer>
    <form id="chat-form">
      <label for="chat-input" class="visually-hidden">Message</label>
      <textarea id="chat-input" placeholder="Ask a coding or research question (Enter to send, Shift+Enter for newline)..."></textarea>
      <button type="submit" id="send-btn">Send</button>
    </form>
  </footer>

  <script>
    const messagesEl = document.getElementById("messages");
    const formEl = document.getElementById("chat-form");
    const inputEl = document.getElementById("chat-input");
    const sendBtn = document.getElementById("send-btn");
    const clearBtn = document.getElementById("clear-btn");
    const cramStepsEl = document.getElementById("cram-steps");
    const useMcpEl = document.getElementById("use-mcp-cb");
    const autoLearnEl = document.getElementById("auto-learn-cb");
    const badgeLearnEl = document.getElementById("badge-learn");

    let history = [];

    async function loadInfo() {
      try {
        const res = await fetch("/api/info");
        const info = await res.json();
        document.getElementById("model-title").textContent = info.model || "CRAM-LLM Local Chat";
        document.getElementById("badge-books").textContent = `Books: ${info.book_chunks} chunks`;
        document.getElementById("badge-mcp").textContent = `MCP Tools: ${info.mcp_tools.length}`;
        badgeLearnEl.textContent = `Online Updates: ${info.online_updates || 0} (replay ${info.replay_size || 0})`;
        if (info.auto_learn) autoLearnEl.checked = true;
        if (info.mcp_tools.length) {
          document.getElementById("badge-mcp").title = info.mcp_tools.join(", ");
        }
      } catch (_) {}
    }

    function appendMessage(role, text, userPromptForLearn = null) {
      const box = document.createElement("div");
      box.className = `msg ${role}`;
      const label = document.createElement("div");
      label.className = "msg-role";
      label.textContent = role === "user" ? "You" : "CRAM Model";
      box.appendChild(label);

      const parts = text.split(/```(?:\\w+)?\\n([\\s\\S]*?)```/g);
      parts.forEach((part, idx) => {
        if (idx % 2 === 1) {
          const pre = document.createElement("pre");
          pre.textContent = part;
          box.appendChild(pre);
        } else if (part) {
          const span = document.createElement("span");
          span.textContent = part;
          box.appendChild(span);
        }
      });

      if (role === "assistant" && userPromptForLearn) {
        const actions = document.createElement("div");
        actions.className = "msg-actions";
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "learn-btn";
        btn.textContent = "Learn This (Update Weights)";
        const status = document.createElement("span");
        btn.addEventListener("click", async () => {
          btn.disabled = true;
          status.textContent = "Updating CRAM+LoRA weights...";
          try {
            const r = await fetch("/api/learn", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ prompt: userPromptForLearn, response: text, steps: 2 }),
            });
            const d = await r.json();
            if (d.ok) {
              status.textContent = `Learned! loss ${d.loss_start} -> ${d.loss_end} (${d.elapsed_s}s)`;
              badgeLearnEl.textContent = `Online Updates: ${d.total_updates} (replay ${d.replay_size})`;
            } else {
              status.textContent = `Error: ${d.error}`;
              btn.disabled = false;
            }
          } catch (e) {
            status.textContent = `Error: ${e.message}`;
            btn.disabled = false;
          }
        });
        actions.appendChild(btn);
        actions.appendChild(status);
        box.appendChild(actions);
      }

      messagesEl.appendChild(box);
      messagesEl.scrollTop = messagesEl.scrollHeight;
      return box;
    }

    inputEl.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        if (event.isComposing || event.keyCode === 229) {
          return;
        }
        formEl.requestSubmit();
      }
    });

    clearBtn.addEventListener("click", () => {
      history = [];
      messagesEl.innerHTML = "";
    });

    formEl.addEventListener("submit", async (event) => {
      event.preventDefault();
      const text = inputEl.value.trim();
      if (!text || sendBtn.disabled) return;

      inputEl.value = "";
      appendMessage("user", text);
      history.push({ role: "user", content: text });

      sendBtn.disabled = true;
      const pending = appendMessage("assistant", "Thinking...");

      try {
        const res = await fetch("/v1/chat/completions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            messages: history.slice(-10),
            max_tokens: 512,
            temperature: 0.3,
            cram_steps: Number(cramStepsEl.value),
            use_mcp: useMcpEl.checked,
            auto_learn: autoLearnEl.checked,
          }),
        });
        const data = await res.json();
        const reply = data?.choices?.[0]?.message?.content || data?.error || "(empty response)";
        pending.remove();
        appendMessage("assistant", reply, text);
        history.push({ role: "assistant", content: reply });
        if (autoLearnEl.checked) setTimeout(loadInfo, 1500);
      } catch (err) {
        pending.remove();
        appendMessage("assistant", `Error: ${err.message}`);
      } finally {
        sendBtn.disabled = false;
        inputEl.focus();
      }
    });

    loadInfo();
  </script>
</body>
</html>
"""

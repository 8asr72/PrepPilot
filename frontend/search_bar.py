"""Streamlit Custom Component v2 search bar with live suggestions and Enter-to-send."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import streamlit as st

_SEARCH_BAR_HTML = """
<div class="pp-wrap">
  <div id="pp-suggestions" class="pp-suggestions" role="listbox" aria-label="Search suggestions" hidden></div>
  <div id="pp-error" class="pp-error" hidden></div>
  <div class="pp-row">
    <input
      id="pp-input"
      class="pp-input"
      type="text"
      autocomplete="off"
      spellcheck="true"
      aria-label="Ask a technical interview question"
    />
    <button id="pp-send" class="pp-send" type="button" aria-label="Send question">
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
        <path d="M22 2 11 13"></path>
        <path d="m22 2-7 20-4-9-9-4Z"></path>
      </svg>
      <span>Send</span>
    </button>
  </div>
</div>
"""

_SEARCH_BAR_CSS = """
:host {
  display: block;
  width: 100%;
  font-family: var(--st-font, system-ui, -apple-system, sans-serif);
  font-size: var(--st-base-font-size, 14px);
  color: var(--st-text-color, inherit);
}

.pp-wrap {
  box-sizing: border-box;
  width: 100%;
  background: var(--st-secondary-background-color, transparent);
  border: 1px solid var(--st-border-color, rgba(128, 128, 128, 0.35));
  border-radius: var(--st-base-radius, 10px);
  padding: 10px 12px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.pp-suggestions {
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.pp-suggestions[hidden],
.pp-error[hidden] {
  display: none;
}

.pp-sug-header {
  font-size: 12px;
  opacity: 0.7;
  padding: 0 2px 2px 2px;
}

.pp-sug-btn {
  box-sizing: border-box;
  width: 100%;
  display: flex;
  align-items: center;
  gap: 8px;
  text-align: left;
  background: var(--st-background-color, transparent);
  color: var(--st-text-color, inherit);
  border: 1px solid var(--st-border-color, rgba(128, 128, 128, 0.28));
  border-radius: var(--st-button-radius, 8px);
  padding: 8px 10px;
  font-family: inherit;
  font-size: 13px;
  line-height: 1.3;
  cursor: pointer;
  transition: border-color 120ms ease, background 120ms ease;
}

.pp-sug-btn:hover,
.pp-sug-btn.is-active {
  border-color: var(--st-primary-color, #4f46e5);
  background: var(--st-secondary-background-color, rgba(128, 128, 128, 0.08));
}

.pp-sug-tag {
  font-size: 11px;
  font-weight: 600;
  opacity: 0.8;
  white-space: nowrap;
}

.pp-sug-text {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.pp-sug-icon {
  flex-shrink: 0;
  opacity: 0.75;
}

.pp-error {
  font-size: 12px;
  color: var(--st-orange-text-color, var(--st-text-color, inherit));
  padding: 0 2px;
}

.pp-row {
  display: flex;
  align-items: center;
  gap: 8px;
  width: 100%;
}

.pp-input {
  box-sizing: border-box;
  flex: 1 1 auto;
  min-width: 0;
  height: 40px;
  padding: 0 12px;
  font-family: inherit;
  font-size: 14px;
  color: var(--st-text-color, inherit);
  background: var(--st-background-color, transparent);
  border: 1px solid var(--st-widget-border-color, var(--st-border-color, rgba(128, 128, 128, 0.4)));
  border-radius: var(--st-base-radius, 8px);
  outline: none;
  transition: border-color 120ms ease;
}

.pp-input:focus {
  border-color: var(--st-primary-color, #4f46e5);
}

.pp-input:disabled {
  opacity: 0.6;
  cursor: not-allowed;
}

.pp-send {
  box-sizing: border-box;
  flex: 0 0 auto;
  height: 40px;
  padding: 0 18px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 7px;
  font-family: inherit;
  font-size: 14px;
  font-weight: 500;
  color: #ffffff;
  background: var(--st-primary-color, #4f46e5);
  border: 1px solid transparent;
  border-radius: var(--st-button-radius, 8px);
  cursor: pointer;
  white-space: nowrap;
  transition: filter 120ms ease, opacity 120ms ease;
}

.pp-send:hover:not(:disabled) {
  filter: brightness(1.08);
}

.pp-send:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}
"""

_SEARCH_BAR_JS = """
const instances = new WeakMap();

function makeIcon(isHistory) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("width", "14");
  svg.setAttribute("height", "14");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "2");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.classList.add("pp-sug-icon");
  svg.setAttribute("aria-hidden", "true");

  if (isHistory) {
    const circle = document.createElementNS(ns, "circle");
    circle.setAttribute("cx", "12");
    circle.setAttribute("cy", "12");
    circle.setAttribute("r", "9");
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", "M12 7v5l3 2");
    svg.appendChild(circle);
    svg.appendChild(path);
  } else {
    const circle = document.createElementNS(ns, "circle");
    circle.setAttribute("cx", "11");
    circle.setAttribute("cy", "11");
    circle.setAttribute("r", "7");
    const line = document.createElementNS(ns, "path");
    line.setAttribute("d", "m20 20-3.5-3.5");
    svg.appendChild(circle);
    svg.appendChild(line);
  }
  return svg;
}

export default function (component) {
  const { data, parentElement, setStateValue, setTriggerValue } = component;
  const input = parentElement.querySelector("#pp-input");
  const sendBtn = parentElement.querySelector("#pp-send");
  const sugBox = parentElement.querySelector("#pp-suggestions");
  const errBox = parentElement.querySelector("#pp-error");
  if (!input || !sendBtn || !sugBox || !errBox) return;

  const cfg = data || {};
  let state = instances.get(parentElement);
  if (!state) {
    state = {
      timer: null,
      lastClearSeq: Number(cfg.clear_seq ?? 0),
      activeIdx: -1,
      dismissed: false,
      items: [],
      lastSentQuery: "",
    };
    instances.set(parentElement, state);
  }

  input.placeholder = cfg.placeholder || "Type a question, e.g. explain python";
  const isDisabled = Boolean(cfg.disabled);
  input.disabled = isDisabled;
  sendBtn.disabled = isDisabled;

  const nextClearSeq = Number(cfg.clear_seq ?? 0);
  if (nextClearSeq !== state.lastClearSeq) {
    state.lastClearSeq = nextClearSeq;
    state.dismissed = false;
    state.activeIdx = -1;
    state.items = [];
    state.lastSentQuery = "";
    if (state.timer) {
      clearTimeout(state.timer);
      state.timer = null;
    }
    input.value = "";
  }

  function clearSuggestions() {
    while (sugBox.firstChild) {
      sugBox.removeChild(sugBox.firstChild);
    }
    sugBox.hidden = true;
    state.items = [];
    state.activeIdx = -1;
  }

  function fillSuggestion(text) {
    if (state.timer) {
      clearTimeout(state.timer);
      state.timer = null;
    }
    input.value = text;
    state.dismissed = true;
    state.lastSentQuery = text;
    clearSuggestions();
    input.focus();
    const len = text.length;
    input.setSelectionRange(len, len);
    setStateValue("query", text);
  }

  function updateActiveHighlight() {
    const buttons = sugBox.querySelectorAll(".pp-sug-btn");
    buttons.forEach((btn, idx) => {
      if (idx === state.activeIdx) {
        btn.classList.add("is-active");
      } else {
        btn.classList.remove("is-active");
      }
    });
  }

  function renderSuggestions(items) {
    while (sugBox.firstChild) {
      sugBox.removeChild(sugBox.firstChild);
    }
    const trimmed = input.value.trim();
    if (state.dismissed || trimmed.length < 2 || !Array.isArray(items) || items.length === 0) {
      sugBox.hidden = true;
      state.items = [];
      state.activeIdx = -1;
      return;
    }

    state.items = items;
    state.activeIdx = -1;

    const header = document.createElement("div");
    header.className = "pp-sug-header";
    header.textContent = "Suggestions (click to fill the search box)";
    sugBox.appendChild(header);

    items.forEach((item) => {
      const isHist = item && item.source === "history";
      const text = String((item && item.text) || "");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "pp-sug-btn";
      btn.setAttribute("role", "option");

      const icon = makeIcon(isHist);
      const tag = document.createElement("span");
      tag.className = "pp-sug-tag";
      tag.textContent = isHist ? "History:" : "Suggested:";
      const label = document.createElement("span");
      label.className = "pp-sug-text";
      label.textContent = text;

      btn.appendChild(icon);
      btn.appendChild(tag);
      btn.appendChild(label);

      btn.onmousedown = (e) => {
        e.preventDefault();
      };
      btn.onclick = () => {
        fillSuggestion(text);
      };
      sugBox.appendChild(btn);
    });

    sugBox.hidden = false;
  }

  function submitQuery() {
    if (isDisabled) return;
    const text = input.value.trim();
    if (!text) return;
    if (state.timer) {
      clearTimeout(state.timer);
      state.timer = null;
    }
    state.dismissed = true;
    state.lastSentQuery = "";
    clearSuggestions();
    input.value = "";
    setTriggerValue("submitted", text);
  }

  const errText = String(cfg.error || "").trim();
  if (errText && !state.dismissed && input.value.trim().length >= 2) {
    errBox.textContent = "Suggestions unavailable: " + errText;
    errBox.hidden = false;
  } else {
    errBox.textContent = "";
    errBox.hidden = true;
  }

  renderSuggestions(cfg.suggestions || []);

  input.oninput = () => {
    state.dismissed = false;
    state.activeIdx = -1;
    if (state.timer) {
      clearTimeout(state.timer);
      state.timer = null;
    }
    const val = input.value;
    const trimmed = val.trim();
    if (trimmed.length < 2) {
      clearSuggestions();
      if (state.lastSentQuery !== "") {
        state.lastSentQuery = "";
        setStateValue("query", "");
      }
      return;
    }
    state.timer = setTimeout(() => {
      state.timer = null;
      if (val !== state.lastSentQuery) {
        state.lastSentQuery = val;
        setStateValue("query", val);
      }
    }, 300);
  };

  input.onkeydown = (e) => {
    if (e.isComposing) return;
    if (e.key === "ArrowDown" && state.items.length > 0 && !state.dismissed) {
      e.preventDefault();
      state.activeIdx = (state.activeIdx + 1) % state.items.length;
      updateActiveHighlight();
      return;
    }
    if (e.key === "ArrowUp" && state.items.length > 0 && !state.dismissed) {
      e.preventDefault();
      state.activeIdx =
        state.activeIdx <= 0 ? state.items.length - 1 : state.activeIdx - 1;
      updateActiveHighlight();
      return;
    }
    if (e.key === "Escape") {
      state.dismissed = true;
      clearSuggestions();
      return;
    }
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (state.activeIdx >= 0 && state.items[state.activeIdx]) {
        fillSuggestion(String(state.items[state.activeIdx].text || ""));
        return;
      }
      submitQuery();
    }
  };

  sendBtn.onclick = () => {
    submitQuery();
  };

  return () => {
    if (state.timer) {
      clearTimeout(state.timer);
      state.timer = null;
    }
  };
}
"""

_STUDY_SEARCH_BAR = st.components.v2.component(
    "preppilot_study_search_bar",
    html=_SEARCH_BAR_HTML,
    css=_SEARCH_BAR_CSS,
    js=_SEARCH_BAR_JS,
    isolate_styles=True,
)


def read_component_field(state_obj: Any, field: str) -> Any:
    """Read a state or trigger field from a CCv2 session_state entry safely."""
    if state_obj is None:
        return None
    if isinstance(state_obj, dict):
        return state_obj.get(field)
    return getattr(state_obj, field, None)


def study_search_bar(
    *,
    placeholder: str,
    suggestions: list[dict[str, Any]],
    error: str = "",
    clear_seq: int = 0,
    disabled: bool = False,
    key: str = "study_search_bar",
    on_query_change: Callable[[], None] | None = None,
    on_submitted_change: Callable[[], None] | None = None,
) -> Any:
    """Mount the Study chat search bar component."""
    return _STUDY_SEARCH_BAR(
        data={
            "placeholder": placeholder,
            "suggestions": suggestions,
            "error": error,
            "clear_seq": int(clear_seq),
            "disabled": bool(disabled),
        },
        key=key,
        on_query_change=on_query_change or (lambda: None),
        on_submitted_change=on_submitted_change or (lambda: None),
    )

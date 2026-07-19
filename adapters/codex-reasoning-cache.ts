// Per-session cache of Codex Responses-API encrypted reasoning blobs.
//
// Codex returns Reasoning items with an opaque `encrypted_content` field. When you echo
// the same blob back on the next turn, the server unpacks it and gets the model's prior
// chain-of-thought "for free" — no extra latency, better quality on multi-step tasks.
//
// Claude Code is unaware of these blobs. We key the cache by a stable conversation hash
// derived from the user-turn texts so the same Claude conversation maps to the same cache
// slot across turns. Cache entries expire after 30 minutes of inactivity.

import { createHash } from "crypto";
import type { AnthropicMessage } from "./types.js";

export type ReasoningItem = {
  type: "reasoning";
  summary: Array<{ type: "summary_text"; text: string }>;
  encrypted_content?: string | null;
};

export type ReasoningAnchor =
  | {
      kind: "tool_calls";
      assistantOrdinal: number;
      callIds: string[];
    }
  | {
      kind: "assistant_text";
      assistantOrdinal: number;
      textHash: string;
      textLength?: number;
    };

export type ReasoningTurn = {
  anchor: ReasoningAnchor;
  items: ReasoningItem[];
};

type Entry = {
  turns: ReasoningTurn[];
  threadId: string;
  lastAccess: number;
};

const TTL_MS = 30 * 60 * 1000;
const MAX_TURNS_PER_ENTRY = 200;
const cache = new Map<string, Entry>();

function userTextOf(m: AnthropicMessage): string {
  if (m.role !== "user") return "";
  if (typeof m.content === "string") return m.content;
  return m.content
    .map((b) => {
      if (b.type === "text") return b.text;
      if (b.type === "tool_result") {
        return typeof b.content === "string" ? b.content : JSON.stringify(b.content);
      }
      return "";
    })
    .join("\n");
}

function cloneAnchor(anchor: ReasoningAnchor): ReasoningAnchor {
  if (anchor.kind === "tool_calls") {
    return {
      kind: "tool_calls",
      assistantOrdinal: anchor.assistantOrdinal,
      callIds: [...anchor.callIds],
    };
  }
  return {
    kind: "assistant_text",
    assistantOrdinal: anchor.assistantOrdinal,
    textHash: anchor.textHash,
    ...(anchor.textLength === undefined ? {} : { textLength: anchor.textLength }),
  };
}

function cloneItem(item: ReasoningItem): ReasoningItem {
  return {
    type: "reasoning",
    summary: item.summary.map((summary) => ({ ...summary })),
    ...(item.encrypted_content === undefined ? {} : { encrypted_content: item.encrypted_content }),
  };
}

function cloneTurn(turn: ReasoningTurn): ReasoningTurn {
  return {
    anchor: cloneAnchor(turn.anchor),
    items: turn.items.map(cloneItem),
  };
}

function isExactTurnDuplicate(a: ReasoningTurn, b: ReasoningTurn): boolean {
  return JSON.stringify(a.anchor) === JSON.stringify(b.anchor) && JSON.stringify(a.items) === JSON.stringify(b.items);
}

/** Stable key from the conversation prefix. The first user turn determines the session. */
export function conversationKey(messages: AnthropicMessage[]): string {
  const firstUserIdx = messages.findIndex((m) => m.role === "user");
  if (firstUserIdx === -1) return "anon";
  const first = userTextOf(messages[firstUserIdx]);
  return createHash("sha256").update(first).digest("hex").slice(0, 24);
}

/** Hash exact historical assistant output text for a text-based reasoning anchor. */
export function assistantTextHash(text: string): string {
  return createHash("sha256").update(text).digest("hex");
}

/** Returns the conversation's prompt_cache_key (UUID-shaped from the hash). */
export function threadIdFor(key: string): string {
  if (!cache.has(key)) {
    cache.set(key, {
      turns: [],
      threadId: `${key.slice(0, 8)}-${key.slice(8, 12)}-${key.slice(12, 16)}-${key.slice(16, 20)}-${key.slice(20, 24).padEnd(12, "0")}`,
      lastAccess: Date.now(),
    });
  }
  return cache.get(key)!.threadId;
}

/** All cached reasoning turns for this conversation, in arrival order. */
export function reasoningTurns(key: string): ReasoningTurn[] {
  reap();
  const entry = cache.get(key);
  if (!entry) return [];
  entry.lastAccess = Date.now();
  return entry.turns.map(cloneTurn);
}

/** Append a completed response's reasoning at its historical assistant-turn anchor. */
export function appendReasoningTurn(key: string, turn: ReasoningTurn) {
  reap();
  const entry = cache.get(key) ?? {
    turns: [],
    threadId: threadIdFor(key),
    lastAccess: Date.now(),
  };
  const next = cloneTurn(turn);
  const last = entry.turns.at(-1);
  if (!last || !isExactTurnDuplicate(last, next)) {
    entry.turns.push(next);
    if (entry.turns.length > MAX_TURNS_PER_ENTRY) {
      entry.turns.splice(0, entry.turns.length - MAX_TURNS_PER_ENTRY);
    }
  }
  entry.lastAccess = Date.now();
  cache.set(key, entry);
}

/** Replace turns only after transcript-rewrite reconciliation has retained/rebased matches. */
export function replaceReasoningTurns(key: string, turns: ReasoningTurn[]) {
  reap();
  const entry = cache.get(key) ?? {
    turns: [],
    threadId: threadIdFor(key),
    lastAccess: Date.now(),
  };
  entry.turns = turns.slice(-MAX_TURNS_PER_ENTRY).map(cloneTurn);
  entry.lastAccess = Date.now();
  cache.set(key, entry);
}

function reap() {
  const cutoff = Date.now() - TTL_MS;
  for (const [key, entry] of cache) if (entry.lastAccess < cutoff) cache.delete(key);
}

import { afterEach, describe, expect, it, vi } from "vitest";
import {
  buildResponsesInput,
  chatCodexOAuth,
  toResponsesTools,
  toResponsesToolChoice,
  toResponsesInput,
  textFromResponsesMessageItem,
  normalizeMessagesForResponses,
  splitInputTokenUsage,
  isClaudeCompactionRequest,
  effectiveReasoningEffort,
} from "../adapters/providers/codex-oauth.js";
import { parseProviderModel } from "../adapters/map.js";
import {
  appendReasoningTurn,
  assistantTextHash,
  conversationKey,
  reasoningTurns,
  replaceReasoningTurns,
  threadIdFor,
} from "../adapters/codex-reasoning-cache.js";
import type { AnthropicMessage, AnthropicTool } from "../adapters/types.js";

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
});

describe("toResponsesTools", () => {
  it("converts Anthropic tools to Responses API function tools and appends web_search", () => {
    const tools: AnthropicTool[] = [
      {
        name: "Bash",
        description: "Run a shell command",
        input_schema: {
          type: "object",
          properties: { command: { type: "string" } },
          required: ["command"],
        },
      },
    ];
    const out = toResponsesTools(tools);
    expect(out).toEqual([
      {
        type: "function",
        name: "Bash",
        description: "Run a shell command",
        strict: false,
        parameters: {
          type: "object",
          properties: { command: { type: "string" } },
          required: ["command"],
        },
      },
      { type: "web_search" },
    ]);
  });

  it("provides a default empty parameters object when input_schema is missing", () => {
    const out = toResponsesTools([{ name: "NoSchema" }]);
    expect(out[0]).toMatchObject({
      type: "function",
      name: "NoSchema",
      parameters: { type: "object", properties: {} },
    });
  });

  it("returns just web_search when no tools provided", () => {
    expect(toResponsesTools(undefined)).toEqual([{ type: "web_search" }]);
  });
});

describe("toResponsesToolChoice", () => {
  it("maps Anthropic tool_choice to Responses API tool_choice", () => {
    expect(toResponsesToolChoice(undefined)).toBe("auto");
    expect(toResponsesToolChoice({ type: "auto" })).toBe("auto");
    expect(toResponsesToolChoice({ type: "any" })).toBe("required");
    expect(toResponsesToolChoice({ type: "none" })).toBe("none");
    expect(toResponsesToolChoice({ type: "tool", name: "Bash" })).toEqual({
      type: "function",
      name: "Bash",
    });
  });
});

describe("toResponsesInput", () => {
  it("converts a plain user message into an input_text message item", () => {
    const messages: AnthropicMessage[] = [{ role: "user", content: "hello" }];
    expect(toResponsesInput(messages)).toEqual([
      {
        type: "message",
        role: "user",
        content: [{ type: "input_text", text: "hello" }],
      },
    ]);
  });

  it("converts assistant text to output_text", () => {
    const messages: AnthropicMessage[] = [
      { role: "user", content: "hi" },
      { role: "assistant", content: "hello back" },
    ];
    const out = toResponsesInput(messages);
    expect(out[1]).toEqual({
      type: "message",
      role: "assistant",
      content: [{ type: "output_text", text: "hello back" }],
    });
  });

  it("emits tool_use as a top-level function_call item with the same call_id", () => {
    const messages: AnthropicMessage[] = [
      {
        role: "assistant",
        content: [
          { type: "text", text: "Let me run that." },
          {
            type: "tool_use",
            id: "toolu_abc123",
            name: "Bash",
            input: { command: "ls" },
          },
        ],
      },
    ];
    const out = toResponsesInput(messages);
    expect(out).toEqual([
      {
        type: "message",
        role: "assistant",
        content: [{ type: "output_text", text: "Let me run that." }],
      },
      {
        type: "function_call",
        call_id: "toolu_abc123",
        name: "Bash",
        arguments: '{"command":"ls"}',
      },
    ]);
  });

  it("emits tool_result as a top-level function_call_output keyed by tool_use_id", () => {
    const messages: AnthropicMessage[] = [
      {
        role: "user",
        content: [
          {
            type: "tool_result",
            tool_use_id: "toolu_abc123",
            content: "total 24\ndrwxr-xr-x ...",
          },
        ],
      },
    ];
    const out = toResponsesInput(messages);
    expect(out).toEqual([
      {
        type: "function_call_output",
        call_id: "toolu_abc123",
        output: "total 24\ndrwxr-xr-x ...",
      },
    ]);
  });

  it("encodes a base64 image as input_image with a data URL", () => {
    const messages: AnthropicMessage[] = [
      {
        role: "user",
        content: [
          { type: "text", text: "What's in this?" },
          {
            type: "image",
            source: { type: "base64", media_type: "image/png", data: "AAAA" },
          },
        ],
      },
    ];
    const out = toResponsesInput(messages);
    expect(out[0]).toEqual({
      type: "message",
      role: "user",
      content: [
        { type: "input_text", text: "What's in this?" },
        { type: "input_image", image_url: "data:image/png;base64,AAAA" },
      ],
    });
  });

  it("passes through a URL image as input_image with the original URL", () => {
    const messages: AnthropicMessage[] = [
      {
        role: "user",
        content: [
          {
            type: "image",
            source: { type: "url", url: "https://example.com/x.png", media_type: "image/png" },
          },
        ],
      },
    ];
    const out = toResponsesInput(messages);
    expect(out[0]).toMatchObject({
      content: [{ type: "input_image", image_url: "https://example.com/x.png" }],
    });
  });

  it("drops replayed Anthropic thinking blocks instead of converting them to Codex reasoning", () => {
    const messages: AnthropicMessage[] = [
      {
        role: "assistant",
        content: [
          { type: "thinking", thinking: "Let me consider...", signature: "sig" },
          { type: "text", text: "answer" },
        ],
      },
    ];
    const out = toResponsesInput(messages);
    expect(out).toEqual([
      {
        type: "message",
        role: "assistant",
        content: [{ type: "output_text", text: "answer" }],
      },
    ]);
  });

  it("interleaves cached text reasoning immediately before its historical assistant message", () => {
    const turn = {
      anchor: {
        kind: "assistant_text" as const,
        assistantOrdinal: 0,
        textHash: assistantTextHash("first answer"),
      },
      items: [cachedReasoning("enc-1")],
    };
    const messages: AnthropicMessage[] = [
      { role: "user", content: "start" },
      { role: "assistant", content: "first answer" },
      { role: "user", content: "continue" },
    ];

    const result = buildResponsesInput(messages, [turn]);

    expect(result.input).toEqual([
      {
        type: "message",
        role: "user",
        content: [{ type: "input_text", text: "start" }],
      },
      cachedReasoning("enc-1"),
      {
        type: "message",
        role: "assistant",
        content: [{ type: "output_text", text: "first answer" }],
      },
      {
        type: "message",
        role: "user",
        content: [{ type: "input_text", text: "continue" }],
      },
    ]);
    expect(result.matchedTurns).toEqual([turn]);
    expect(result.droppedTurns).toEqual([]);
  });

  it("interleaves tool-call reasoning before assistant text and function calls", () => {
    const turn = {
      anchor: {
        kind: "tool_calls" as const,
        assistantOrdinal: 0,
        callIds: ["toolu_1", "toolu_2"],
      },
      items: [cachedReasoning("enc-tools")],
    };
    const messages: AnthropicMessage[] = [
      { role: "user", content: "start" },
      {
        role: "assistant",
        content: [
          { type: "text", text: "I will run both." },
          { type: "tool_use", id: "toolu_1", name: "First", input: {} },
          { type: "tool_use", id: "toolu_2", name: "Second", input: {} },
        ],
      },
    ];

    const result = buildResponsesInput(messages, [turn]);

    expect(result.input.slice(1)).toEqual([
      cachedReasoning("enc-tools"),
      {
        type: "message",
        role: "assistant",
        content: [{ type: "output_text", text: "I will run both." }],
      },
      { type: "function_call", call_id: "toolu_1", name: "First", arguments: "{}" },
      { type: "function_call", call_id: "toolu_2", name: "Second", arguments: "{}" },
    ]);
  });

  it("drops an unmatched reasoning anchor rather than relocating it", () => {
    const turn = {
      anchor: {
        kind: "assistant_text" as const,
        assistantOrdinal: 0,
        textHash: assistantTextHash("not in history"),
      },
      items: [cachedReasoning("enc-stale")],
    };

    const result = buildResponsesInput([{ role: "user", content: "start" }], [turn]);

    expect(result.input).toEqual(toResponsesInput([{ role: "user", content: "start" }]));
    expect(result.matchedTurns).toEqual([]);
    expect(result.droppedTurns).toEqual([turn]);
  });

  it("rebases a validated reasoning turn after a history rewrite changes its assistant ordinal", () => {
    const turn = {
      anchor: {
        kind: "assistant_text" as const,
        assistantOrdinal: 2,
        textHash: assistantTextHash("retained answer"),
      },
      items: [cachedReasoning("enc-retained")],
    };

    const result = buildResponsesInput(
      [
        { role: "user", content: "rewritten start" },
        { role: "assistant", content: "retained answer" },
      ],
      [turn],
    );

    expect(result.matchedTurns).toEqual([
      {
        ...turn,
        anchor: { ...turn.anchor, assistantOrdinal: 0 },
      },
    ]);
    expect(result.droppedTurns).toEqual([]);
    expect(result.input[1]).toEqual(cachedReasoning("enc-retained"));
  });

  it("rejects a tool-call anchor when historical call IDs have a different order", () => {
    const turn = {
      anchor: { kind: "tool_calls" as const, assistantOrdinal: 0, callIds: ["toolu_2", "toolu_1"] },
      items: [cachedReasoning("enc-wrong-order")],
    };

    const result = buildResponsesInput(
      [
        { role: "user", content: "start" },
        {
          role: "assistant",
          content: [
            { type: "tool_use", id: "toolu_1", name: "First", input: {} },
            { type: "tool_use", id: "toolu_2", name: "Second", input: {} },
          ],
        },
      ],
      [turn],
    );

    expect(result.matchedTurns).toEqual([]);
    expect(result.droppedTurns).toEqual([turn]);
    expect(result.input.some((item) => item.type === "reasoning")).toBe(false);
  });

  it("keeps identical assistant text distinct by ordinal", () => {
    const sharedHash = assistantTextHash("same");
    const turns = [
      {
        anchor: { kind: "assistant_text" as const, assistantOrdinal: 0, textHash: sharedHash },
        items: [cachedReasoning("enc-first")],
      },
      {
        anchor: { kind: "assistant_text" as const, assistantOrdinal: 1, textHash: sharedHash },
        items: [cachedReasoning("enc-second")],
      },
    ];
    const messages: AnthropicMessage[] = [
      { role: "user", content: "start" },
      { role: "assistant", content: "same" },
      { role: "user", content: "continue" },
      { role: "assistant", content: "same" },
    ];

    expect(buildResponsesInput(messages, turns).input.filter((item) => item.type === "reasoning")).toEqual([
      cachedReasoning("enc-first"),
      cachedReasoning("enc-second"),
    ]);
  });

  it("strict prefix-extension preserves every prior serialized input item", () => {
    const first = buildResponsesInput([{ role: "user", content: "start" }], []);
    const second = buildResponsesInput(
      [
        { role: "user", content: "start" },
        { role: "assistant", content: "first answer" },
        { role: "user", content: "continue" },
      ],
      [
        {
          anchor: {
            kind: "assistant_text",
            assistantOrdinal: 0,
            textHash: assistantTextHash("first answer"),
          },
          items: [cachedReasoning("enc-1")],
        },
      ],
    );
    const third = buildResponsesInput(
      [
        { role: "user", content: "start" },
        { role: "assistant", content: "first answer" },
        { role: "user", content: "continue" },
        {
          role: "assistant",
          content: [{ type: "tool_use", id: "toolu_1", name: "Bash", input: { command: "ls" } }],
        },
        {
          role: "user",
          content: [{ type: "tool_result", tool_use_id: "toolu_1", content: "output" }],
        },
      ],
      [
        {
          anchor: {
            kind: "assistant_text",
            assistantOrdinal: 0,
            textHash: assistantTextHash("first answer"),
          },
          items: [cachedReasoning("enc-1")],
        },
        {
          anchor: { kind: "tool_calls", assistantOrdinal: 1, callIds: ["toolu_1"] },
          items: [cachedReasoning("enc-2")],
        },
      ],
    );

    expect(second.input.slice(0, first.input.length)).toEqual(first.input);
    expect(JSON.stringify(second.input.slice(0, first.input.length))).toBe(JSON.stringify(first.input));
    expect(third.input.slice(0, second.input.length)).toEqual(second.input);
    expect(JSON.stringify(third.input.slice(0, second.input.length))).toBe(JSON.stringify(second.input));
  });

  it("flattens structured tool_result content into a string", () => {
    const messages: AnthropicMessage[] = [
      {
        role: "user",
        content: [
          {
            type: "tool_result",
            tool_use_id: "toolu_x",
            content: [
              { type: "text", text: "line 1" },
              { type: "text", text: "line 2" },
            ],
          },
        ],
      },
    ];
    const out = toResponsesInput(messages);
    expect(out[0]).toEqual({
      type: "function_call_output",
      call_id: "toolu_x",
      output: "line 1\nline 2",
    });
  });
});

describe("textFromResponsesMessageItem", () => {
  it("extracts output_text content from a completed Responses message item", () => {
    expect(
      textFromResponsesMessageItem({
        type: "message",
        content: [
          { type: "output_text", text: "hel" },
          { type: "output_text", text: "lo" },
        ],
      }),
    ).toBe("hello");
  });

  it("ignores non-message items", () => {
    expect(textFromResponsesMessageItem({ type: "reasoning", content: [] })).toBe("");
  });
});

describe("normalizeMessagesForResponses", () => {
  it("moves trailing developer context before the final user prompt", () => {
    const messages: AnthropicMessage[] = [
      { role: "user", content: "previous" },
      { role: "assistant", content: "ok" },
      { role: "user", content: "answer this" },
      { role: "system", content: "ambient MCP status" },
      { role: "developer", content: "skill listing" },
    ];

    expect(normalizeMessagesForResponses(messages).map((m) => m.content)).toEqual([
      "previous",
      "ok",
      "ambient MCP status",
      "skill listing",
      "answer this",
    ]);
  });

  it("leaves already-actionable tails untouched", () => {
    const messages: AnthropicMessage[] = [
      { role: "developer", content: "instructions" },
      { role: "user", content: "answer this" },
    ];

    expect(normalizeMessagesForResponses(messages)).toBe(messages);
  });

  it("keeps historical input byte-identical when trailing developer messages move into the new suffix", () => {
    const prior = [
      { role: "user", content: "start" },
      { role: "assistant", content: "first answer" },
      { role: "user", content: "continue" },
    ] satisfies AnthropicMessage[];
    const priorTurns = [
      {
        anchor: {
          kind: "assistant_text" as const,
          assistantOrdinal: 0,
          textHash: assistantTextHash("first answer"),
        },
        items: [cachedReasoning("enc-1")],
      },
    ];
    const priorInput = buildResponsesInput(prior, priorTurns).input;
    const turns = [
      ...priorTurns,
      {
        anchor: {
          kind: "assistant_text" as const,
          assistantOrdinal: 1,
          textHash: assistantTextHash("second answer"),
        },
        items: [cachedReasoning("enc-2")],
      },
    ];
    const normalized = normalizeMessagesForResponses([
      ...prior,
      { role: "assistant", content: "second answer" },
      { role: "user", content: "latest question" },
      { role: "system", content: "ambient MCP status" },
      { role: "developer", content: "skill listing" },
    ]);
    const nextInput = buildResponsesInput(normalized, turns).input;

    expect(JSON.stringify(nextInput.slice(0, priorInput.length))).toBe(JSON.stringify(priorInput));
    expect(nextInput.slice(priorInput.length)).toEqual([
      cachedReasoning("enc-2"),
      {
        type: "message",
        role: "assistant",
        content: [{ type: "output_text", text: "second answer" }],
      },
      {
        type: "message",
        role: "developer",
        content: [{ type: "input_text", text: "ambient MCP status" }],
      },
      {
        type: "message",
        role: "developer",
        content: [{ type: "input_text", text: "skill listing" }],
      },
      {
        type: "message",
        role: "user",
        content: [{ type: "input_text", text: "latest question" }],
      },
    ]);
  });
});

describe("splitInputTokenUsage", () => {
  it("converts OpenAI's overlapping cached count into additive Anthropic buckets", () => {
    const usage = splitInputTokenUsage(167_111, 166_528);

    expect(usage).toEqual({
      inputTokens: 583,
      cacheReadInputTokens: 166_528,
    });
    expect(usage.inputTokens + usage.cacheReadInputTokens).toBe(167_111);
  });

  it("clamps malformed cached counts so emitted usage stays non-negative", () => {
    expect(splitInputTokenUsage(100, 120)).toEqual({
      inputTokens: 0,
      cacheReadInputTokens: 100,
    });
  });
});

describe("Claude Code compaction detection", () => {
  const compactionPrompt = `CRITICAL: Respond with TEXT ONLY. Do NOT call any tools.
Your task is to create a detailed summary of the conversation so far.`;

  it("caps generated compaction turns at medium reasoning", () => {
    const body: import("../adapters/types.js").AnthropicRequest = {
      model: "codex",
      messages: [
        {
          role: "user",
          content: [
            { type: "text", text: compactionPrompt },
            { type: "tool_result", tool_use_id: "call_1", content: "done" },
          ],
        },
      ],
    };

    expect(isClaudeCompactionRequest(body)).toBe(true);
    expect(effectiveReasoningEffort(body, "xhigh")).toBe("medium");
    expect(effectiveReasoningEffort(body, "max")).toBe("medium");
    expect(effectiveReasoningEffort(body, "low")).toBe("low");
  });

  it("does not alter ordinary requests or generic summary requests", () => {
    const body: import("../adapters/types.js").AnthropicRequest = {
      model: "codex",
      messages: [
        { role: "user", content: compactionPrompt },
        { role: "assistant", content: "Previous summary." },
        { role: "user", content: "Please create a detailed summary of this file." },
      ],
    };

    expect(isClaudeCompactionRequest(body)).toBe(false);
    expect(effectiveReasoningEffort(body, "xhigh")).toBe("xhigh");
  });
});

describe("parseProviderModel — codex tier shortcuts", () => {
  it("expands codex to gpt-5.6-sol at High by default", () => {
    expect(parseProviderModel("codex")).toEqual({
      provider: "codex-oauth",
      model: "gpt-5.6-sol",
      reasoning: "high",
    });
  });

  it("expands the GPT-5.6 family shortcuts (Sol defaults to High)", () => {
    expect(parseProviderModel("sol")).toEqual({
      provider: "codex-oauth",
      model: "gpt-5.6-sol",
      reasoning: "high",
    });
    expect(parseProviderModel("terra")).toEqual({
      provider: "codex-oauth",
      model: "gpt-5.6-terra",
      reasoning: undefined,
    });
    expect(parseProviderModel("luna")).toEqual({
      provider: "codex-oauth",
      model: "gpt-5.6-luna",
      reasoning: undefined,
    });
    expect(parseProviderModel("gpt55")).toEqual({
      provider: "codex-oauth",
      model: "gpt-5.5",
      reasoning: undefined,
    });
  });

  it("expands tier shortcuts to gpt-5.6-sol plus a baked-in reasoning level", () => {
    expect(parseProviderModel("fast")).toEqual({
      provider: "codex-oauth",
      model: "gpt-5.6-sol",
      reasoning: "low",
    });
    expect(parseProviderModel("smart")).toEqual({
      provider: "codex-oauth",
      model: "gpt-5.6-sol",
      reasoning: "medium",
    });
    expect(parseProviderModel("deep")).toEqual({
      provider: "codex-oauth",
      model: "gpt-5.6-sol",
      reasoning: "high",
    });
    expect(parseProviderModel("xhigh")).toEqual({
      provider: "codex-oauth",
      model: "gpt-5.6-sol",
      reasoning: "xhigh",
    });
    expect(parseProviderModel("max")).toEqual({
      provider: "codex-oauth",
      model: "gpt-5.6-sol",
      reasoning: "max",
    });
    expect(parseProviderModel("think")).toEqual({
      provider: "codex-oauth",
      model: "gpt-5.6-sol",
      reasoning: "max",
    });
  });

  it("lets an explicit @level override the level baked into a shortcut", () => {
    expect(parseProviderModel("fast@xhigh")).toEqual({
      provider: "codex-oauth",
      model: "gpt-5.6-sol",
      reasoning: "xhigh",
    });
  });

  it("supports verbatim model@level syntax across the family", () => {
    expect(parseProviderModel("codex@xhigh")).toEqual({
      provider: "codex-oauth",
      model: "gpt-5.6-sol",
      reasoning: "xhigh",
    });
    expect(parseProviderModel("codex@low")).toEqual({
      provider: "codex-oauth",
      model: "gpt-5.6-sol",
      reasoning: "low",
    });
    expect(parseProviderModel("terra@max")).toEqual({
      provider: "codex-oauth",
      model: "gpt-5.6-terra",
      reasoning: "max",
    });
    expect(parseProviderModel("luna@high")).toEqual({
      provider: "codex-oauth",
      model: "gpt-5.6-luna",
      reasoning: "high",
    });
  });
});

describe("SSE aggregator", () => {
  it("collapses a streamed message into a non-streaming Anthropic Messages response", async () => {
    const { withAggregatedReply } = await import("../adapters/sse-aggregator.js");
    let captured = "";
    const fakeReply = {
      raw: {
        setHeader: () => {},
        end: (body: string) => {
          captured = body;
        },
      },
    } as unknown as import("fastify").FastifyReply;

    await withAggregatedReply(fakeReply, async (bufRes) => {
      const w = (event: string, data: unknown) => {
        bufRes.raw.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
      };
      w("message_start", {
        type: "message_start",
        message: {
          id: "msg_test",
          type: "message",
          role: "assistant",
          model: "gpt-5.5",
          content: [],
          stop_reason: null,
          stop_sequence: null,
          usage: { input_tokens: 100, output_tokens: 0 },
        },
      });
      w("content_block_start", {
        type: "content_block_start",
        index: 0,
        content_block: { type: "text", text: "" },
      });
      w("content_block_delta", {
        type: "content_block_delta",
        index: 0,
        delta: { type: "text_delta", text: "Hello" },
      });
      w("content_block_delta", {
        type: "content_block_delta",
        index: 0,
        delta: { type: "text_delta", text: " world" },
      });
      w("content_block_stop", { type: "content_block_stop", index: 0 });
      w("message_delta", {
        type: "message_delta",
        delta: { stop_reason: "end_turn", stop_sequence: null },
        usage: { input_tokens: 100, output_tokens: 2 },
      });
      w("message_stop", { type: "message_stop" });
      bufRes.raw.end();
    });

    const parsed = JSON.parse(captured);
    expect(parsed).toMatchObject({
      id: "msg_test",
      type: "message",
      role: "assistant",
      model: "gpt-5.5",
      content: [{ type: "text", text: "Hello world" }],
      stop_reason: "end_turn",
      usage: { input_tokens: 100, output_tokens: 2 },
    });
  });

  it("aggregates a tool_use block from streamed input_json_delta chunks", async () => {
    const { withAggregatedReply } = await import("../adapters/sse-aggregator.js");
    let captured = "";
    const fakeReply = {
      raw: { setHeader: () => {}, end: (b: string) => { captured = b; } },
    } as unknown as import("fastify").FastifyReply;

    await withAggregatedReply(fakeReply, async (bufRes) => {
      const w = (event: string, data: unknown) => {
        bufRes.raw.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
      };
      w("message_start", {
        type: "message_start",
        message: {
          id: "msg_x",
          type: "message",
          role: "assistant",
          model: "gpt-5.5",
          content: [],
          stop_reason: null,
          stop_sequence: null,
          usage: { input_tokens: 0, output_tokens: 0 },
        },
      });
      w("content_block_start", {
        type: "content_block_start",
        index: 0,
        content_block: { type: "tool_use", id: "toolu_1", name: "Bash", input: {} },
      });
      w("content_block_delta", {
        type: "content_block_delta",
        index: 0,
        delta: { type: "input_json_delta", partial_json: '{"cmd":' },
      });
      w("content_block_delta", {
        type: "content_block_delta",
        index: 0,
        delta: { type: "input_json_delta", partial_json: '"ls"}' },
      });
      w("content_block_stop", { type: "content_block_stop", index: 0 });
      w("message_delta", {
        type: "message_delta",
        delta: { stop_reason: "tool_use", stop_sequence: null },
        usage: { input_tokens: 5, output_tokens: 3 },
      });
      bufRes.raw.end();
    });

    const parsed = JSON.parse(captured);
    expect(parsed.content[0]).toEqual({
      type: "tool_use",
      id: "toolu_1",
      name: "Bash",
      input: { cmd: "ls" },
    });
    expect(parsed.stop_reason).toBe("tool_use");
  });
});

describe("conversationKey + threadIdFor", () => {
  it("returns the same key for the same first user turn", () => {
    const a = conversationKey([{ role: "user", content: "hello world" }]);
    const b = conversationKey([
      { role: "user", content: "hello world" },
      { role: "assistant", content: "hi" },
      { role: "user", content: "different follow-up" },
    ]);
    expect(a).toBe(b);
  });

  it("returns different keys when first user turns differ after 4096 characters", () => {
    const sharedPrefix = "shared session boilerplate".padEnd(4096, "x");
    const a = conversationKey([{ role: "user", content: `${sharedPrefix}alpha` }]);
    const b = conversationKey([{ role: "user", content: `${sharedPrefix}beta` }]);
    expect(a).not.toBe(b);
  });

  it("returns different keys for different first user turns", () => {
    const a = conversationKey([{ role: "user", content: "alpha" }]);
    const b = conversationKey([{ role: "user", content: "beta" }]);
    expect(a).not.toBe(b);
  });

  it("produces a UUID-shaped thread ID from a key", () => {
    const k = conversationKey([{ role: "user", content: "x" }]);
    const t = threadIdFor(k);
    expect(t).toMatch(/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/);
  });
});

let reasoningTestSequence = 0;

function uniqueReasoningKey(label: string): string {
  reasoningTestSequence += 1;
  return conversationKey([
    { role: "user", content: `reasoning turns ${label} ${process.pid} ${reasoningTestSequence}` },
  ]);
}

function cachedReasoning(encryptedContent: string) {
  return {
    type: "reasoning" as const,
    summary: [],
    encrypted_content: encryptedContent,
  };
}

function responsesSse(events: Array<Record<string, unknown>>): Response {
  return new Response(events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(""), {
    status: 200,
    headers: { "content-type": "text/event-stream" },
  });
}

function textReasoningResponse(text: string, encryptedContent: string): Response {
  return responsesSse([
    { type: "response.output_text.delta", delta: text },
    {
      type: "response.output_item.done",
      item: { type: "reasoning", summary: [], encrypted_content: encryptedContent },
    },
    { type: "response.completed", response: { usage: { input_tokens: 1, output_tokens: 1 } } },
  ]);
}

function streamReply() {
  const chunks: string[] = [];
  const raw = {
    writableEnded: false,
    write(chunk: string) {
      chunks.push(chunk);
      return true;
    },
    end() {
      raw.writableEnded = true;
    },
  };
  return {
    reply: { raw } as unknown as import("fastify").FastifyReply,
    output: () => chunks.join(""),
  };
}

describe("reasoning cache stream anchoring", () => {
  it("captures a text anchor and replays it at its original historical position", async () => {
    const requests: Array<{ input: unknown[]; prompt_cache_key: string }> = [];
    const upstreamResponses = [
      responsesSse([
        { type: "response.output_text.delta", delta: "first answer" },
        {
          type: "response.output_item.done",
          item: { type: "reasoning", summary: [], encrypted_content: "enc-first" },
        },
        { type: "response.completed", response: { usage: { input_tokens: 1, output_tokens: 1 } } },
      ]),
      responsesSse([
        { type: "response.completed", response: { usage: { input_tokens: 1, output_tokens: 1 } } },
      ]),
    ];
    vi.stubGlobal("fetch", vi.fn(async (_url: string | URL | Request, init?: RequestInit) => {
      requests.push(JSON.parse(String(init?.body)));
      return upstreamResponses.shift()!;
    }));
    const first = streamReply();
    const firstBody = {
      model: "codex",
      messages: [{ role: "user", content: "stream text anchor start" }],
    } as const;

    await chatCodexOAuth(first.reply, firstBody, "gpt-5.6-sol", "test-key");

    const key = conversationKey(firstBody.messages);
    expect(reasoningTurns(key)).toEqual([
      {
        anchor: {
          kind: "assistant_text",
          assistantOrdinal: 0,
          textHash: assistantTextHash("first answer"),
          textLength: "first answer".length,
        },
        items: [cachedReasoning("enc-first")],
      },
    ]);

    const second = streamReply();
    await chatCodexOAuth(
      second.reply,
      {
        model: "codex",
        messages: [
          { role: "user", content: "stream text anchor start" },
          { role: "assistant", content: "first answer" },
          { role: "user", content: "continue" },
        ],
      },
      "gpt-5.6-sol",
      "test-key",
    );

    expect(requests[1].input).toEqual([
      {
        type: "message",
        role: "user",
        content: [{ type: "input_text", text: "stream text anchor start" }],
      },
      cachedReasoning("enc-first"),
      {
        type: "message",
        role: "assistant",
        content: [{ type: "output_text", text: "first answer" }],
      },
      {
        type: "message",
        role: "user",
        content: [{ type: "input_text", text: "continue" }],
      },
    ]);
    expect(requests[1].prompt_cache_key).toBe(requests[0].prompt_cache_key);
    expect(first.output()).not.toContain("[codex proxy error]");
  });

  it("captures ordered tool call IDs and replays reasoning before the whole assistant group", async () => {
    const requests: Array<{ input: unknown[] }> = [];
    const upstreamResponses = [
      responsesSse([
        {
          type: "response.output_item.added",
          item: { type: "function_call", id: "item_1", call_id: "toolu_1", name: "First" },
        },
        { type: "response.output_item.done", item: { type: "function_call", id: "item_1" } },
        {
          type: "response.output_item.added",
          item: { type: "function_call", id: "item_2", call_id: "toolu_2", name: "Second" },
        },
        { type: "response.output_item.done", item: { type: "function_call", id: "item_2" } },
        {
          type: "response.output_item.done",
          item: { type: "reasoning", summary: [], encrypted_content: "enc-tools" },
        },
      ]),
      responsesSse([]),
    ];
    vi.stubGlobal("fetch", vi.fn(async (_url: string | URL | Request, init?: RequestInit) => {
      requests.push(JSON.parse(String(init?.body)));
      return upstreamResponses.shift()!;
    }));
    const first = streamReply();
    const firstBody = {
      model: "codex",
      messages: [{ role: "user", content: "stream tool anchor start" }],
    } as const;

    await chatCodexOAuth(first.reply, firstBody, "gpt-5.6-sol", "test-key");

    const key = conversationKey(firstBody.messages);
    expect(reasoningTurns(key)).toEqual([
      {
        anchor: { kind: "tool_calls", assistantOrdinal: 0, callIds: ["toolu_1", "toolu_2"] },
        items: [cachedReasoning("enc-tools")],
      },
    ]);

    const second = streamReply();
    await chatCodexOAuth(
      second.reply,
      {
        model: "codex",
        messages: [
          { role: "user", content: "stream tool anchor start" },
          {
            role: "assistant",
            content: [
              { type: "text", text: "I will run both." },
              { type: "tool_use", id: "toolu_1", name: "First", input: {} },
              { type: "tool_use", id: "toolu_2", name: "Second", input: {} },
            ],
          },
          { role: "user", content: "continue" },
        ],
      },
      "gpt-5.6-sol",
      "test-key",
    );

    expect(requests[1].input).toEqual([
      {
        type: "message",
        role: "user",
        content: [{ type: "input_text", text: "stream tool anchor start" }],
      },
      cachedReasoning("enc-tools"),
      {
        type: "message",
        role: "assistant",
        content: [{ type: "output_text", text: "I will run both." }],
      },
      { type: "function_call", call_id: "toolu_1", name: "First", arguments: "{}" },
      { type: "function_call", call_id: "toolu_2", name: "Second", arguments: "{}" },
      {
        type: "message",
        role: "user",
        content: [{ type: "input_text", text: "continue" }],
      },
    ]);
    expect(first.output()).not.toContain("[codex proxy error]");
  });

  it("does not replay, reconcile, or append reasoning when the cache is disabled", async () => {
    const firstUser = "disabled cache stream anchor";
    const key = conversationKey([{ role: "user", content: firstUser }]);
    appendReasoningTurn(key, {
      anchor: {
        kind: "assistant_text",
        assistantOrdinal: 0,
        textHash: assistantTextHash("prior answer"),
      },
      items: [cachedReasoning("enc-existing")],
    });
    vi.stubEnv("CCX_DISABLE_REASONING_CACHE", "1");
    const requests: Array<{ input: unknown[] }> = [];
    vi.stubGlobal("fetch", vi.fn(async (_url: string | URL | Request, init?: RequestInit) => {
      requests.push(JSON.parse(String(init?.body)));
      return responsesSse([
        { type: "response.output_text.delta", delta: "new answer" },
        {
          type: "response.output_item.done",
          item: { type: "reasoning", summary: [], encrypted_content: "enc-new" },
        },
      ]);
    }));
    const reply = streamReply();
    const error = vi.spyOn(console, "error").mockImplementation(() => {});

    await chatCodexOAuth(
      reply.reply,
      {
        model: "codex",
        messages: [
          { role: "user", content: firstUser },
          { role: "assistant", content: "prior answer" },
          { role: "user", content: "continue" },
        ],
      },
      "gpt-5.6-sol",
      "test-key",
    );

    expect(requests[0].input.filter((item) => (item as { type?: string }).type === "reasoning")).toEqual([]);
    expect(reasoningTurns(key)).toEqual([
      {
        anchor: {
          kind: "assistant_text",
          assistantOrdinal: 0,
          textHash: assistantTextHash("prior answer"),
        },
        items: [cachedReasoning("enc-existing")],
      },
    ]);
    expect(error).not.toHaveBeenCalled();
  });

  it("does not append the generated Claude Code compaction response", async () => {
    const firstUser = "compaction stream anchor";
    const key = conversationKey([{ role: "user", content: firstUser }]);
    appendReasoningTurn(key, {
      anchor: {
        kind: "assistant_text",
        assistantOrdinal: 0,
        textHash: assistantTextHash("prior answer"),
      },
      items: [cachedReasoning("enc-existing")],
    });
    vi.stubGlobal("fetch", vi.fn(async () =>
      responsesSse([
        { type: "response.output_text.delta", delta: "compaction summary" },
        {
          type: "response.output_item.done",
          item: { type: "reasoning", summary: [], encrypted_content: "enc-compaction" },
        },
      ]),
    ));
    const reply = streamReply();
    const error = vi.spyOn(console, "error").mockImplementation(() => {});

    await chatCodexOAuth(
      reply.reply,
      {
        model: "codex",
        messages: [
          { role: "user", content: firstUser },
          { role: "assistant", content: "prior answer" },
          {
            role: "user",
            content: [
              {
                type: "text",
                text: "CRITICAL: Respond with TEXT ONLY. Do NOT call any tools.\nYour task is to create a detailed summary of the conversation so far.",
              },
              { type: "tool_result", tool_use_id: "call_1", content: "done" },
            ],
          },
        ],
      },
      "gpt-5.6-sol",
      "test-key",
    );

    expect(reasoningTurns(key)).toEqual([
      {
        anchor: {
          kind: "assistant_text",
          assistantOrdinal: 0,
          textHash: assistantTextHash("prior answer"),
        },
        items: [cachedReasoning("enc-existing")],
      },
    ]);
    expect(error).not.toHaveBeenCalled();
  });

  it("keeps a non-empty reasoning cache intact on a total mismatch", async () => {
    const firstUser = `total mismatch ${process.pid} ${reasoningTestSequence += 1}`;
    const key = conversationKey([{ role: "user", content: firstUser }]);
    const cachedTurn = {
      anchor: {
        kind: "assistant_text" as const,
        assistantOrdinal: 0,
        textHash: assistantTextHash("foreign answer"),
      },
      items: [cachedReasoning("enc-foreign")],
    };
    appendReasoningTurn(key, cachedTurn);
    vi.stubGlobal("fetch", vi.fn(async () => responsesSse([])));
    const log = vi.spyOn(console, "log").mockImplementation(() => {});

    await chatCodexOAuth(
      streamReply().reply,
      {
        model: "codex",
        messages: [
          { role: "user", content: firstUser },
          { role: "assistant", content: "local answer" },
          { role: "user", content: "continue" },
        ],
      },
      "gpt-5.6-sol",
      "test-key",
    );

    expect(reasoningTurns(key)).toEqual([cachedTurn]);
    expect(log).toHaveBeenCalledWith(
      "[codex] reasoning cache mismatch cachedTurns=1 cachedItems=1 matchedTurns=0 droppedTurns=1",
    );
  });

  it("logs a metadata-only diagnostic when fallback recovers a direct anchor miss", async () => {
    const firstUser = `fallback diagnostics ${process.pid} ${reasoningTestSequence += 1}`;
    const key = conversationKey([{ role: "user", content: firstUser }]);
    appendReasoningTurn(key, {
      anchor: {
        kind: "assistant_text",
        assistantOrdinal: 2,
        textHash: assistantTextHash("retained private answer"),
        textLength: "retained private answer".length,
      },
      items: [cachedReasoning("enc-retained-private")],
    });
    vi.stubGlobal("fetch", vi.fn(async () => responsesSse([])));
    const log = vi.spyOn(console, "log").mockImplementation(() => {});

    await chatCodexOAuth(
      streamReply().reply,
      {
        model: "codex",
        messages: [
          { role: "user", content: firstUser },
          { role: "assistant", content: "retained private answer" },
          { role: "user", content: "continue" },
        ],
      },
      "gpt-5.6-sol",
      "test-key",
    );

    const diagnostic = log.mock.calls
      .map(([line]) => String(line))
      .find((line) => line.startsWith("[codex] reasoning anchor mismatch"));
    expect(diagnostic).toMatch(
      /^\[codex\] reasoning anchor mismatch kind=assistant_text assistantOrdinal=2 items=1 storedLength=23 candidateLength=0 storedHash=[0-9a-f]{8} candidateHash=none$/,
    );
    expect(diagnostic).not.toContain("retained private answer");
    expect(diagnostic).not.toContain("enc-retained-private");
  });

  it("logs metadata-only diagnostics for fallback anchor failures", async () => {
    const firstUser = `anchor diagnostics ${process.pid} ${reasoningTestSequence += 1}`;
    const key = conversationKey([{ role: "user", content: firstUser }]);
    appendReasoningTurn(key, {
      anchor: {
        kind: "assistant_text",
        assistantOrdinal: 0,
        textHash: assistantTextHash("private stored answer"),
        textLength: "private stored answer".length,
      },
      items: [cachedReasoning("enc-private")],
    });
    vi.stubGlobal("fetch", vi.fn(async () => responsesSse([])));
    const log = vi.spyOn(console, "log").mockImplementation(() => {});

    await chatCodexOAuth(
      streamReply().reply,
      {
        model: "codex",
        messages: [
          { role: "user", content: firstUser },
          { role: "assistant", content: "private candidate answer" },
          { role: "user", content: "continue" },
        ],
      },
      "gpt-5.6-sol",
      "test-key",
    );

    const diagnostic = log.mock.calls
      .map(([line]) => String(line))
      .find((line) => line.startsWith("[codex] reasoning anchor mismatch"));
    expect(diagnostic).toMatch(
      /^\[codex\] reasoning anchor mismatch kind=assistant_text assistantOrdinal=0 items=1 storedLength=21 candidateLength=24 storedHash=[0-9a-f]{8} candidateHash=[0-9a-f]{8}$/,
    );
    expect(diagnostic).not.toContain("private stored answer");
    expect(diagnostic).not.toContain("private candidate answer");
    expect(diagnostic).not.toContain("enc-private");
  });

  it("keeps interleaved colliding conversations as strict prefix extensions", async () => {
    const firstUser = `interleaved collision ${process.pid} ${reasoningTestSequence += 1}`;
    const requests: Array<{ input: unknown[] }> = [];
    const upstreamResponses = [
      textReasoningResponse("A answer 1", "enc-a-1"),
      textReasoningResponse("B answer 1", "enc-b-1"),
      textReasoningResponse("A answer 2", "enc-a-2"),
      textReasoningResponse("B answer 2", "enc-b-2"),
      responsesSse([]),
      responsesSse([]),
    ];
    vi.stubGlobal("fetch", vi.fn(async (_url: string | URL | Request, init?: RequestInit) => {
      requests.push(JSON.parse(String(init?.body)));
      return upstreamResponses.shift()!;
    }));
    vi.spyOn(console, "log").mockImplementation(() => {});

    const send = async (messages: AnthropicMessage[]) => {
      await chatCodexOAuth(
        streamReply().reply,
        { model: "codex", messages },
        "gpt-5.6-sol",
        "test-key",
      );
    };

    const a0 = [{ role: "user", content: firstUser }] satisfies AnthropicMessage[];
    const b0 = [{ role: "user", content: firstUser }] satisfies AnthropicMessage[];
    const a1 = [
      ...a0,
      { role: "assistant", content: "A answer 1" },
      { role: "user", content: "A follow-up 1" },
    ] satisfies AnthropicMessage[];
    const b1 = [
      ...b0,
      { role: "assistant", content: "B answer 1" },
      { role: "user", content: "B follow-up 1" },
    ] satisfies AnthropicMessage[];
    const a2 = [
      ...a1,
      { role: "assistant", content: "A answer 2" },
      { role: "user", content: "A follow-up 2" },
    ] satisfies AnthropicMessage[];
    const b2 = [
      ...b1,
      { role: "assistant", content: "B answer 2" },
      { role: "user", content: "B follow-up 2" },
    ] satisfies AnthropicMessage[];

    await send(a0);
    await send(b0);
    await send(a1);
    await send(b1);
    await send(a2);
    await send(b2);

    for (const [priorIndex, nextIndex] of [[0, 2], [2, 4], [1, 3], [3, 5]]) {
      const prior = requests[priorIndex].input;
      const next = requests[nextIndex].input;
      expect(next.length).toBeGreaterThan(prior.length);
      expect(JSON.stringify(next.slice(0, prior.length))).toBe(JSON.stringify(prior));
    }
    const encryptedContents = (index: number) => requests[index].input
      .filter((item) => (item as { type?: string }).type === "reasoning")
      .map((item) => (item as { encrypted_content?: string }).encrypted_content);
    expect(encryptedContents(4)).toEqual(["enc-a-1", "enc-a-2"]);
    expect(encryptedContents(5)).toEqual(["enc-b-1", "enc-b-2"]);
  });
});

describe("reasoning turns", () => {
  it("appends reasoning turns without replacing earlier turns", () => {
    const key = uniqueReasoningKey("append-only");
    appendReasoningTurn(key, {
      anchor: { kind: "assistant_text", assistantOrdinal: 0, textHash: assistantTextHash("first") },
      items: [cachedReasoning("enc-1")],
    });
    appendReasoningTurn(key, {
      anchor: { kind: "assistant_text", assistantOrdinal: 1, textHash: assistantTextHash("second") },
      items: [cachedReasoning("enc-2")],
    });

    expect(reasoningTurns(key).map((turn) => turn.items[0].encrypted_content)).toEqual([
      "enc-1",
      "enc-2",
    ]);
  });

  it("ignores an exact duplicate of the final reasoning turn", () => {
    const key = uniqueReasoningKey("idempotent-finalize");
    const turn = {
      anchor: { kind: "assistant_text" as const, assistantOrdinal: 0, textHash: assistantTextHash("first") },
      items: [cachedReasoning("enc-1")],
    };

    appendReasoningTurn(key, turn);
    appendReasoningTurn(key, turn);

    expect(reasoningTurns(key)).toHaveLength(1);
  });

  it("keeps identical text on different assistant ordinals as distinct turns", () => {
    const key = uniqueReasoningKey("repeated-text");
    const textHash = assistantTextHash("same response");
    appendReasoningTurn(key, {
      anchor: { kind: "assistant_text", assistantOrdinal: 0, textHash },
      items: [cachedReasoning("enc-1")],
    });
    appendReasoningTurn(key, {
      anchor: { kind: "assistant_text", assistantOrdinal: 1, textHash },
      items: [cachedReasoning("enc-2")],
    });

    expect(reasoningTurns(key).map((turn) => turn.anchor.assistantOrdinal)).toEqual([0, 1]);
  });

  it("replaces reasoning turns with retained and rebased turns after a history rewrite", () => {
    const key = uniqueReasoningKey("rebase");
    appendReasoningTurn(key, {
      anchor: { kind: "assistant_text", assistantOrdinal: 2, textHash: assistantTextHash("retained") },
      items: [cachedReasoning("enc-retained")],
    });

    replaceReasoningTurns(key, [
      {
        anchor: { kind: "assistant_text", assistantOrdinal: 0, textHash: assistantTextHash("retained") },
        items: [cachedReasoning("enc-retained")],
      },
    ]);

    expect(reasoningTurns(key)).toEqual([
      {
        anchor: { kind: "assistant_text", assistantOrdinal: 0, textHash: assistantTextHash("retained") },
        items: [cachedReasoning("enc-retained")],
      },
    ]);
  });

  it("reaps reasoning turns after thirty minutes of inactivity", () => {
    const now = vi.spyOn(Date, "now").mockReturnValue(10_000);
    const key = uniqueReasoningKey("ttl");
    appendReasoningTurn(key, {
      anchor: { kind: "assistant_text", assistantOrdinal: 0, textHash: assistantTextHash("first") },
      items: [cachedReasoning("enc-1")],
    });

    now.mockReturnValue(10_000 + 30 * 60 * 1000 + 1);

    expect(reasoningTurns(key)).toEqual([]);
  });

  it("keeps the prompt cache thread ID stable after appending turns", () => {
    const key = uniqueReasoningKey("thread-id");
    const before = threadIdFor(key);
    appendReasoningTurn(key, {
      anchor: { kind: "assistant_text", assistantOrdinal: 0, textHash: assistantTextHash("first") },
      items: [cachedReasoning("enc-1")],
    });

    expect(threadIdFor(key)).toBe(before);
  });

  it("caps stored reasoning turns at the most recent 200", () => {
    const key = uniqueReasoningKey("turn-cap");
    for (let assistantOrdinal = 0; assistantOrdinal < 205; assistantOrdinal += 1) {
      appendReasoningTurn(key, {
        anchor: {
          kind: "assistant_text",
          assistantOrdinal,
          textHash: assistantTextHash(`answer ${assistantOrdinal}`),
        },
        items: [cachedReasoning(`enc-${assistantOrdinal}`)],
      });
    }

    const turns = reasoningTurns(key);
    expect(turns).toHaveLength(200);
    expect(turns[0].items[0].encrypted_content).toBe("enc-5");
    expect(turns.at(-1)?.items[0].encrypted_content).toBe("enc-204");
  });
});

import Fastify from "fastify";
import { describe, expect, it } from "vitest";
import {
  estimateAnthropicInputTokens,
  registerAnthropicTokenCountRoute,
} from "../adapters/anthropic-token-count.js";
import type { AnthropicRequest } from "../adapters/types.js";

const baseRequest: AnthropicRequest = {
  model: "codex",
  system: "stable instructions",
  messages: [{ role: "user", content: "hello" }],
  tools: [
    {
      name: "lookup",
      description: "Look up a value.",
      input_schema: { type: "object", properties: { key: { type: "string" } } },
    },
  ],
  tool_choice: { type: "tool", name: "lookup" },
};

describe("estimateAnthropicInputTokens", () => {
  it("is deterministic and ignores transport-only request fields", () => {
    const withTransportFields: AnthropicRequest = {
      ...baseRequest,
      max_tokens: 4096,
      stream: true,
      temperature: 0.4,
    };

    expect(estimateAnthropicInputTokens(baseRequest)).toBe(estimateAnthropicInputTokens(baseRequest));
    expect(estimateAnthropicInputTokens(withTransportFields)).toBe(
      estimateAnthropicInputTokens(baseRequest),
    );
  });

  it("includes system, messages, tools, and tool choice", () => {
    const withoutSystem = { ...baseRequest, system: undefined };
    const withoutMessages = { ...baseRequest, messages: [] };
    const withoutTools = { ...baseRequest, tools: [], tool_choice: undefined };

    const complete = estimateAnthropicInputTokens(baseRequest);
    expect(complete).toBeGreaterThan(estimateAnthropicInputTokens(withoutSystem));
    expect(complete).toBeGreaterThan(estimateAnthropicInputTokens(withoutMessages));
    expect(complete).toBeGreaterThan(estimateAnthropicInputTokens(withoutTools));
  });

  it("grows with prompt-bearing content and uses UTF-8 bytes", () => {
    const short = estimateAnthropicInputTokens({
      model: "codex",
      messages: [{ role: "user", content: "a" }],
    });
    const long = estimateAnthropicInputTokens({
      model: "codex",
      messages: [{ role: "user", content: "a longer prompt with more content" }],
    });
    const nonAscii: AnthropicRequest = {
      model: "codex",
      messages: [{ role: "user", content: "é".repeat(3) }],
    };
    const shape = {
      system: nonAscii.system ?? "",
      messages: nonAscii.messages ?? [],
      tools: nonAscii.tools ?? [],
      tool_choice: nonAscii.tool_choice ?? null,
    };

    expect(long).toBeGreaterThan(short);
    expect(estimateAnthropicInputTokens(nonAscii)).toBe(
      Math.max(1, Math.ceil(Buffer.byteLength(JSON.stringify(shape), "utf8") / 4)),
    );
  });

  it("always returns a positive integer using the bytes-over-four floor", () => {
    const body: AnthropicRequest = { model: "codex", messages: [] };
    const shape = {
      system: body.system ?? "",
      messages: body.messages ?? [],
      tools: body.tools ?? [],
      tool_choice: body.tool_choice ?? null,
    };
    const estimate = estimateAnthropicInputTokens(body);

    expect(estimate).toBe(Math.max(1, Math.ceil(Buffer.byteLength(JSON.stringify(shape), "utf8") / 4)));
    expect(estimate).toBeGreaterThanOrEqual(1);
    expect(Number.isInteger(estimate)).toBe(true);
  });
});

describe("registerAnthropicTokenCountRoute", () => {
  it("serves count_tokens independently from the main messages route", async () => {
    const app = Fastify({ logger: false });
    registerAnthropicTokenCountRoute(app);
    app.post("/v1/messages", async () => ({ route: "messages" }));

    const body: AnthropicRequest = {
      model: "codex",
      system: "stable instructions",
      messages: [{ role: "user", content: "hello" }],
    };
    const countResponse = await app.inject({
      method: "POST",
      url: "/v1/messages/count_tokens",
      payload: body,
    });
    const messagesResponse = await app.inject({
      method: "POST",
      url: "/v1/messages",
      payload: body,
    });

    expect(countResponse.statusCode).toBe(200);
    expect(countResponse.json()).toEqual({ input_tokens: estimateAnthropicInputTokens(body) });
    expect(messagesResponse.statusCode).toBe(200);
    expect(messagesResponse.json()).toEqual({ route: "messages" });

    await app.close();
  });
});

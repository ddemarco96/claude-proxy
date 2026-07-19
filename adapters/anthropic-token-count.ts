import type { FastifyInstance } from "fastify";
import type { AnthropicRequest } from "./types.js";

/**
 * Cheap, deterministic advisory estimate for Anthropic-shaped request input.
 * This intentionally does not call a provider tokenizer or inspect model/auth state.
 */
export function estimateAnthropicInputTokens(body: AnthropicRequest): number {
  const shape = {
    system: body.system ?? "",
    messages: body.messages ?? [],
    tools: body.tools ?? [],
    tool_choice: body.tool_choice ?? null,
  };
  const bytes = Buffer.byteLength(JSON.stringify(shape), "utf8");
  return Math.max(1, Math.ceil(bytes / 4));
}

export function registerAnthropicTokenCountRoute(app: FastifyInstance): void {
  app.post("/v1/messages/count_tokens", async (request) => ({
    input_tokens: estimateAnthropicInputTokens(request.body as AnthropicRequest),
  }));
}

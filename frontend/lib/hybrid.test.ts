import { beforeEach, describe, expect, it } from "vitest";

import {
  cloudModels,
  formatUsd,
  getHybrid,
  requestFields,
  resetHybrid,
  setHybrid,
  transcriptForClaude,
} from "./hybrid";

beforeEach(() => resetHybrid());

describe("requestFields", () => {
  it("is read when the request is built, not when the body was made", () => {
    // What MyAssistant passes to the runtime: the fields copied as getters.
    const body = Object.defineProperties(
      { threadId: "t1" },
      Object.getOwnPropertyDescriptors(requestFields),
    );
    setHybrid({ mode: "auto", escalateNext: true });
    // The edge runtime spreads the body into the request at send time.
    const sent = JSON.parse(JSON.stringify({ ...body }));
    expect(sent).toEqual({ threadId: "t1", mode: "auto", allowCloudDocuments: false, escalate: true });
  });

  it("resets per chat", () => {
    setHybrid({ mode: "cloud", allowDocuments: true, escalateNext: true });
    resetHybrid("auto");
    expect(getHybrid()).toEqual({
      mode: "auto",
      allowDocuments: false,
      escalateNext: false,
      cloudModel: null,
    });
  });

  it("sends the chat's cloud model once one is picked", () => {
    const body = Object.defineProperties({}, Object.getOwnPropertyDescriptors(requestFields));
    setHybrid({ mode: "cloud", cloudModel: "kimi-k3.1-pro" });
    expect(JSON.parse(JSON.stringify({ ...body }))).toMatchObject({
      mode: "cloud",
      cloudModel: "kimi-k3.1-pro",
    });
  });
});

describe("cloudModels", () => {
  const claude = { name: "claude-sonnet", label: "Claude Sonnet 5.5", model: "claude-sonnet-5-5" };
  const kimi = { name: "kimi-k3.1-pro", label: "Kimi K3.1 Pro", model: "kimi-k3.1-pro" };
  const status = { configured: true, model: claude, budget_usd: 10, month_spent_usd: 0 };

  it("lists every model, or the default from an older backend", () => {
    expect(cloudModels({ ...status, models: [claude, kimi] })).toEqual([claude, kimi]);
    expect(cloudModels(status)).toEqual([claude]);
    expect(cloudModels({ ...status, configured: false })).toEqual([]);
    expect(cloudModels(null)).toEqual([]);
  });
});

describe("transcriptForClaude", () => {
  it("keeps the text of both sides and skips tool parts", () => {
    const text = transcriptForClaude([
      { role: "user", content: [{ type: "text", text: "What is 2+2?" }] },
      { role: "assistant", content: [{ type: "tool-call" }, { type: "text", text: "4" }] },
    ]);
    expect(text).toContain("User: What is 2+2?");
    expect(text).toContain("Assistant (local model): 4");
    expect(text).not.toContain("tool-call");
  });
});

describe("formatUsd", () => {
  it("shows small amounts precisely", () => {
    expect(formatUsd(0.0062)).toBe("$0.0062");
    expect(formatUsd(1.5)).toBe("$1.50");
    expect(formatUsd(0)).toBe("$0.00");
  });
});

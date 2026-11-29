import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

const thread = { messages: [{}], isRunning: false };
vi.mock("@assistant-ui/react", () => ({
  useThread: (select: (t: typeof thread) => unknown) => select(thread),
}));

import { ExportMarkdownButton } from "./ExportMarkdownButton";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("ExportMarkdownButton", () => {
  it("downloads the chat under the backend's file name", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => ({
      ok: true,
      headers: new Headers({
        "content-disposition": "attachment; filename=\"Kafka.md\"; filename*=UTF-8''Kafka%20retention.md",
      }),
      blob: async () => new Blob(["# Kafka"]),
    }) as unknown as Response));
    URL.createObjectURL = vi.fn(() => "blob:md");
    URL.revokeObjectURL = vi.fn();
    const names: string[] = [];
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (this: HTMLAnchorElement) {
      names.push(this.download);
    });
    render(<ExportMarkdownButton threadId="t1" />);
    await act(async () => fireEvent.click(screen.getByRole("button")));
    expect(fetch).toHaveBeenCalledWith("/api/chats/t1/export.md");
    expect(names).toEqual(["Kafka retention.md"]);
  });

  it("says when the export failed", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => ({ ok: false, status: 500 }) as Response));
    render(<ExportMarkdownButton threadId="t1" />);
    await act(async () => fireEvent.click(screen.getByRole("button")));
    expect(screen.getByRole("button").textContent).toBe("Export failed");
  });

  it("waits while an answer streams", () => {
    thread.isRunning = true;
    render(<ExportMarkdownButton threadId="t1" />);
    expect((screen.getByRole("button") as HTMLButtonElement).disabled).toBe(true);
    thread.isRunning = false;
  });
});

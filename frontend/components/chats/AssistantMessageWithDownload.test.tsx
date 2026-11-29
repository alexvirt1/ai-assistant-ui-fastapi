import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

let content: { type: string; text?: string }[] = [];
vi.mock("@assistant-ui/react", () => ({
  useMessage: (select: (m: { content: typeof content }) => unknown) => select({ content }),
  AssistantActionBar: {},
  AssistantMessage: {},
  BranchPicker: () => null,
}));

import { DownloadMarkdownButton } from "./AssistantMessageWithDownload";

afterEach(() => vi.restoreAllMocks());

describe("DownloadMarkdownButton", () => {
  it("saves the answer as a .md file named after its heading", async () => {
    content = [{ type: "text", text: "# Rotate the API key\n\n1. Open the Console" }];
    const blobs: Blob[] = [];
    URL.createObjectURL = vi.fn((b: Blob) => (blobs.push(b), "blob:md"));
    URL.revokeObjectURL = vi.fn();
    const names: string[] = [];
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (this: HTMLAnchorElement) {
      names.push(this.download);
    });
    render(<DownloadMarkdownButton />);
    fireEvent.click(screen.getByRole("button", { name: "Download as Markdown" }));
    expect(names).toEqual(["rotate-the-api-key.md"]);
    expect(blobs[0]!.type).toBe("text/markdown;charset=utf-8");
    expect(await blobs[0]!.text()).toBe("# Rotate the API key\n\n1. Open the Console\n");
  });

  it("is absent for an answer without text", () => {
    content = [{ type: "tool-call" }];
    render(<DownloadMarkdownButton />);
    expect(screen.queryByRole("button")).toBeNull();
  });
});

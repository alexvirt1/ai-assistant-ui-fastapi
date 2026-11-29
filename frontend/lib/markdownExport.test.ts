import { describe, expect, it } from "vitest";

import { answerMarkdown, markdownFilename } from "./markdownExport";

describe("answerMarkdown", () => {
  it("keeps the text parts as written and leaves tool calls out", () => {
    const md = answerMarkdown([
      { type: "tool-call" },
      { type: "text", text: "## Install\n\n1. Run `apt update`\n" },
      { type: "tool-call" },
      { type: "text", text: "```mermaid\ngraph TD; A-->B\n```" },
      { type: "text", text: "\n" },   // the line break that ends a reply after a badge
    ]);
    expect(md).toBe("## Install\n\n1. Run `apt update`\n\n```mermaid\ngraph TD; A-->B\n```\n");
  });

  it("is empty for an answer with no text", () => {
    expect(answerMarkdown([{ type: "tool-call" }])).toBe("");
  });
});

describe("markdownFilename", () => {
  it("uses the first heading", () => {
    expect(markdownFilename("Intro line\n\n# Set up **Ollama** on Ubuntu 24.04\n")).toBe(
      "set-up-ollama-on-ubuntu-24-04.md",
    );
  });

  it("keeps other alphabets readable", () => {
    expect(markdownFilename("## Установка Docker\n")).toBe("установка-docker.md");
  });

  it("falls back to the first line, then to a default", () => {
    expect(markdownFilename("Steps to rotate the key:\n- one")).toBe("steps-to-rotate-the-key.md");
    expect(markdownFilename("!!!")).toBe("answer.md");
  });

  it("stays short", () => {
    expect(markdownFilename(`# ${"word ".repeat(40)}`).length).toBeLessThanOrEqual(63);
  });
});

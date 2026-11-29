/**
 * An assistant answer as a Markdown file, for the "Download .md" button.
 *
 * The answer's text parts are already Markdown (headings, lists, code, math,
 * ```mermaid blocks), so the file is that text as written. Tool calls (web
 * searches, image cards, the cloud badge) are left out: they are not part of
 * the instructions the user wants to keep.
 */

type Part = { type: string; text?: string };

export function answerMarkdown(parts: readonly Part[]): string {
  const text = parts
    .filter((p) => p.type === "text" && typeof p.text === "string")
    .map((p) => p.text!.trim())
    .filter(Boolean)
    .join("\n\n");
  return text ? `${text}\n` : "";
}

/** "first-heading.md": the first heading, else the first line, kept readable in any language. */
export function markdownFilename(markdown: string): string {
  const lines = markdown.split("\n").map((l) => l.trim()).filter(Boolean);
  const heading = lines.find((l) => /^#{1,6}\s+\S/.test(l));
  const source = (heading ?? lines[0] ?? "").replace(/^#{1,6}\s+/, "");
  const slug = source
    .toLowerCase()
    // Markdown emphasis, links and code marks out of the name
    .replace(/[*_`~[\]()]/g, "")
    .replace(/[^\p{L}\p{N}]+/gu, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 60)
    .replace(/-+$/, "");
  return `${slug || "answer"}.md`;
}

export function markdownBlob(markdown: string): Blob {
  return new Blob([markdown], { type: "text/markdown;charset=utf-8" });
}

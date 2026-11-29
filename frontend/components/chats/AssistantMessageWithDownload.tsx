"use client";

import {
  AssistantActionBar,
  AssistantMessage,
  BranchPicker,
  useMessage,
} from "@assistant-ui/react";

import { saveBlob } from "@/lib/images";
import { answerMarkdown, markdownBlob, markdownFilename } from "@/lib/markdownExport";

/** Saves this answer as a .md file; absent when the answer has no text (an image only). */
export function DownloadMarkdownButton() {
  const markdown = useMessage((m) => answerMarkdown(m.content as { type: string; text?: string }[]));
  if (!markdown) return null;
  return (
    <button
      type="button"
      onClick={() => saveBlob(markdownBlob(markdown), markdownFilename(markdown))}
      title="Download as Markdown (.md)"
      className="aui-button aui-button-ghost aui-button-icon"
    >
      <svg
        xmlns="http://www.w3.org/2000/svg"
        width="24"
        height="24"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden="true"
      >
        <path d="M12 3v12" />
        <path d="m7 10 5 5 5-5" />
        <path d="M5 21h14" />
      </svg>
      <span className="aui-sr-only">Download as Markdown</span>
    </button>
  );
}

/**
 * assistant-ui's answer, with "Download .md" beside Copy and Refresh. The same
 * parts as its own AssistantMessage, so text, tools and the action bar's
 * hide-while-running behaviour stay as they were.
 */
export function AssistantMessageWithDownload() {
  return (
    <AssistantMessage.Root>
      <AssistantMessage.Avatar />
      <AssistantMessage.Content />
      <BranchPicker />
      <AssistantActionBar.Root hideWhenRunning autohide="not-last" autohideFloat="single-branch">
        <AssistantActionBar.Copy />
        <AssistantActionBar.Reload />
        <DownloadMarkdownButton />
      </AssistantActionBar.Root>
    </AssistantMessage.Root>
  );
}

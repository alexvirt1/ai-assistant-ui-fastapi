"use client";

import { useThread } from "@assistant-ui/react";
import { useEffect, useState } from "react";

import { fetchChatMarkdown } from "@/lib/chats";
import { saveBlob } from "@/lib/images";

const ERROR_VISIBLE_MS = 5000;

/**
 * Downloads the open conversation as Markdown, beside Export PDF.
 *
 * Built by the backend from the stored transcript, like the PDF: questions
 * and answers as written, attached files named, images as their prompts.
 * Unavailable while an answer streams, since it would be left out.
 */
export function ExportMarkdownButton({ threadId }: { threadId: string }) {
  const isEmpty = useThread((t) => t.messages.length === 0);
  const isRunning = useThread((t) => t.isRunning);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!error) return;
    const timer = setTimeout(() => setError(null), ERROR_VISIBLE_MS);
    return () => clearTimeout(timer);
  }, [error]);

  async function exportMarkdown() {
    setBusy(true);
    setError(null);
    try {
      const { blob, filename } = await fetchChatMarkdown(threadId);
      saveBlob(blob, filename);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Export failed");
    } finally {
      setBusy(false);
    }
  }

  const title = isRunning
    ? "Wait for the current response to finish"
    : isEmpty
      ? "Nothing to export yet"
      : (error ?? "Download this conversation as Markdown (.md)");

  return (
    <button
      type="button"
      onClick={exportMarkdown}
      disabled={isEmpty || isRunning || busy}
      title={title}
      aria-live="polite"
      className={`flex h-8 shrink-0 items-center rounded-md border px-2.5 text-xs font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
        error
          ? "border-amber-300 text-amber-700 dark:border-amber-800 dark:text-amber-500"
          : "border-gray-200 text-gray-700 hover:bg-gray-100 dark:border-gray-700 dark:text-gray-200 dark:hover:bg-gray-800"
      }`}
    >
      {busy ? "Exporting…" : error ? "Export failed" : (
        <>
          <span className="hidden sm:inline">Export&nbsp;</span>MD
        </>
      )}
    </button>
  );
}

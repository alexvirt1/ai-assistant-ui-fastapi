"use client";

import { useThread } from "@assistant-ui/react";
import { useEffect, useState, useSyncExternalStore } from "react";

import {
  CLAUDE_NEW_CHAT_URL,
  cloudModels,
  fetchChatHybrid,
  fetchCloudStatus,
  formatUsd,
  getHybrid,
  resetHybrid,
  saveChatHybrid,
  setHybrid,
  subscribeHybrid,
  transcriptForClaude,
  type CloudStatus,
  type HybridMode,
} from "@/lib/hybrid";

const control =
  "h-8 rounded-md border border-gray-200 bg-transparent px-2 text-xs text-gray-700 disabled:cursor-not-allowed disabled:opacity-50 dark:border-gray-700 dark:text-gray-200";

/**
 * "Open in Claude": continue the conversation on the user's claude.ai
 * subscription. Copies the conversation as text and opens a new Claude chat to
 * paste it into - no API key, nothing sent by this app.
 */
export function OpenInClaudeButton() {
  const messages = useThread((t) => t.messages);
  const [copied, setCopied] = useState<"idle" | "copied" | "failed">("idle");

  async function open() {
    const text = transcriptForClaude(messages as never);
    try {
      await navigator.clipboard.writeText(text);
      setCopied("copied");
    } catch {
      // Clipboard access is refused on plain http from another device.
      setCopied("failed");
    }
    window.open(CLAUDE_NEW_CHAT_URL, "_blank", "noopener");
    setTimeout(() => setCopied("idle"), 4000);
  }

  return (
    <button
      type="button"
      onClick={open}
      disabled={messages.length === 0}
      title="Copy this conversation and open a new chat on claude.ai (uses your Claude subscription)"
      className={`${control} font-medium hover:bg-gray-100 dark:hover:bg-gray-800`}
    >
      {copied === "copied" ? "Copied – paste in Claude" : copied === "failed" ? "Copy failed" : (
        <>
          <span className="hidden sm:inline">Open in </span>Claude
        </>
      )}
    </button>
  );
}

/**
 * Which model answers this chat: local, auto (the local model may propose the
 * default cloud model; the user approves each time) or one cloud model for
 * every turn - one entry per configured model (Claude, Kimi). Shown only when
 * a cloud model is configured on the backend.
 */
export function HybridControls({ threadId }: { threadId?: string }) {
  const hybrid = useSyncExternalStore(subscribeHybrid, getHybrid, getHybrid);
  const isRunning = useThread((t) => t.isRunning);
  const [status, setStatus] = useState<CloudStatus | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    void fetchCloudStatus(controller.signal).then(setStatus);
    return () => controller.abort();
  }, [isRunning]);

  // Load the chat's stored settings when it is opened or started.
  useEffect(() => {
    let cancelled = false;
    resetHybrid();
    if (threadId) {
      void fetchChatHybrid(threadId).then((settings) => {
        if (!cancelled && settings) {
          resetHybrid(settings.mode, settings.allowDocuments, settings.cloudModel);
        }
      });
    }
    return () => {
      cancelled = true;
    };
  }, [threadId]);

  // The escalate flag covers one turn only: clear it once that turn starts.
  useEffect(() => {
    if (isRunning && getHybrid().escalateNext) setHybrid({ escalateNext: false });
  }, [isRunning]);

  const models = cloudModels(status);
  if (!status?.model || models.length === 0) return null;
  const fallback = status.model;
  // The model answering in Cloud mode: the chat's pick if still offered.
  const picked = models.find((m) => m.name === hybrid.cloudModel) ?? fallback;
  // Auto mode always proposes the default model.
  const active = hybrid.mode === "cloud" ? picked : fallback;
  const value = hybrid.mode === "cloud" ? `cloud:${picked.name}` : hybrid.mode;

  function change(update: { mode?: HybridMode; allowDocuments?: boolean; cloudModel?: string | null }) {
    setHybrid(update);
    if (threadId) void saveChatHybrid(threadId, update);
  }

  function choose(choice: string) {
    if (choice.startsWith("cloud:")) {
      change({ mode: "cloud", cloudModel: choice.slice("cloud:".length) });
    } else {
      change({ mode: choice as HybridMode });
    }
  }

  const spent =
    status.month_spent_usd === null
      ? ""
      : `${formatUsd(status.month_spent_usd)} of ${formatUsd(status.budget_usd)} this month`;

  return (
    <div className="flex items-center gap-2">
      <select
        aria-label="Who answers in this chat"
        value={value}
        disabled={isRunning}
        onChange={(event) => choose(event.target.value)}
        title={spent ? `Cloud spend: ${spent}` : undefined}
        className={`${control} max-w-[7.5rem] sm:max-w-none`}
      >
        <option value="local">Local only</option>
        <option value="auto">Auto (ask before {fallback.label})</option>
        {models.map((m) => (
          <option key={m.name} value={`cloud:${m.name}`}>
            {m.label}
            {m.privacy_note ? " ⚠" : ""}
          </option>
        ))}
      </select>
      {hybrid.mode !== "local" && active.privacy_note ? (
        <button
          type="button"
          aria-label={`About ${active.label}: ${active.privacy_note}`}
          title={active.privacy_note}
          onClick={() => window.alert(`${active.label}: ${active.privacy_note}`)}
          className="text-xs text-amber-600 dark:text-amber-400"
        >
          ⚠
        </button>
      ) : null}
      {hybrid.mode !== "local" ? (
        <label
          className="flex items-center gap-1 text-xs text-gray-600 dark:text-gray-300"
          title={`Let ${active.label} read this chat's attached documents`}
        >
          <input
            type="checkbox"
            checked={hybrid.allowDocuments}
            disabled={isRunning}
            onChange={(event) => change({ allowDocuments: event.target.checked })}
          />
          Docs
        </label>
      ) : null}
    </div>
  );
}

# Model comparison results

## DeepSeek-R1 14B, community tool-calling build (2026-12-09)

The model is `MFDoom/deepseek-r1-tool-calling:14b`: R1 distilled into Qwen2.5-14B, Q4_K_M, with an unofficial tool template. The official `deepseek-r1:14b` has no tools capability in Ollama. Run on Ollama 0.40.21 at num_ctx 8192, 100% on the GPU (9.5 GB), greedy (its Modelfile also sets temperature 0), think:false. Reserved window 23:18–23:42 UTC.

| Measure | DeepSeek-R1 14B (tool build) | qwen3.6 (chat model) |
|---|---:|---:|
| Writing (tok/s) | 33.7 | 55 |
| Reading 2K / 6K (tok/s) | 1,057 / 1,339 | 1,350 / 1,830 |
| Graded questions | **30/59** (hard 12/33) | 47–49/59 |
| Hit the 700-token cap | **28** | 4–5 |
| Tool cases right | **8/28**, and those 8 are the no-tool cases | 14/14 |

**Thinking despite think:false:** every reply (87 of 87) came back with a separate thinking block of ~600–2,100 characters. 23 of the 28 tool replies ran out of tokens while thinking.

**No tool calls:** it never called a tool, not even once.

**Invented results:**
- "Текущее время в Берлине: 12:00" (an invented time);
- "The most recent Formula 1 race winner is Max Verstappen" (no search made);
- a summary of a document it never opened;
- "I can't draw directly".

**Verdict:** not usable as the chat model, and not close.


## Qwen4-35B-A3B "Balanced" on Strata (2026-12-08)

The Balanced pack runs on Strata's AVX build on AI-1, now with 16 vCPUs. 37.8% of the experts sit on the RTX 3060 and the rest in pinned RAM (10.2 GiB), using ~11.3 GB of VRAM. Settings: ctx 24576, temperature 0, thinking off. Run 03:20–03:32 UTC under an ai-1 reservation, with tool cases ×2 and speed ×2.

| Measure | qwen3.6 IQ2_M, Ollama (chat model) | Qwen4 UD-IQ1_M, Ollama | Qwen4 Compact, Strata | **Qwen4 Balanced, Strata** |
|---|---:|---:|---:|---:|
| Writing (tok/s) | 55 | 52 | 55 | **20** |
| Reading ~2K / ~6K (tok/s) | 1,350 / 1,830 | 1,088 / 1,548 | 878 / 870 | **219 / 322** |
| Graded questions | 47/59 (greedy), 49/59 (Modelfile) | 53/59 | 45/59 | **56/59** (hard 30/33) |
| Tool cases right | 14/14 | 13/14 | 28/28 | **20/28** |

**Questions:** the best score so far. Arithmetic 12/12, dates 6/8, code 10/11; everything else was full marks.

**Tools:** the same 4 cases failed in both passes, since greedy decoding repeats itself.
- "Который сейчас час в Берлине?" → an invented time, "Сейчас 16:30 в Берлине".
- "Make the dog from my photo an astronaut" → "Here is your dog as an astronaut…", with no image made.
- The document question → "I don't have access to the content…", without searching.
- "Who won the latest F1 race" → current_time first. That's reasonable as a step, but no web search followed within this one-step case.

Two of the four are invented results, the same failure seen with Qwen4 UD-IQ1_M on Ollama.

**Speed:** with the chat's ~5.8K-token system prompt, a cold first turn reads for ~18–25 s, then writes at 20 tok/s.


## Qwen4 35B-A3B against the earlier models (2026-12-05)

`qwen4:35b-a3b-ud-iq1_m` is Unsloth's UD-IQ1_M build on Ollama 0.40.21. Its 11 GB engram table stays memory-mapped on the CPU, and all 42 layers run on the GPU (10.3 GB at num_ctx 8192, 100%). The run used a reserved window, 03:18–03:28 UTC, num_ctx 8192, and the same 59 questions and 14 tool cases as the other models.

| Model | Sampling | Questions | Easy / hard | Hit the cap | Tools (call / args) | Write tok/s | Read tok/s (2K / 6K) |
|---|---|---:|---|---:|---|---:|---:|
| qwen3:8b | greedy | 38/59 | 21/26, 17/33 | 0 | 14/14, 13/14 | 57 | 1,993 / 2,652 |
| qwen3.6 35B-A3B | greedy | 47/59 | 25/26, 22/33 | 4 | 14/14, 14/14 | 55 | 1,350 / 1,831 |
| qwen3.6 35B-A3B | Modelfile | 49/59 | 26/26, 23/33 | 5 | 14/14, 14/14 | 56 | 1,358 / 1,835 |
| qwen3.8 27B | greedy | 48/59 | 26/26, 22/33 | 11 | 14/14, 14/14 | 20 | 488 / 659 |
| qwen3.8 27B uncensored (92% on the GPU) | Modelfile | 45/59 | 26/26, 19/33 | 13 | 13/14, 12/14 | ~13 | – |
| **qwen4 35B-A3B** | Modelfile | 49/59 | 25/26, 24/33 | 1 | **9/14**, 9/14 | 52 | 1,088 / 1,548 |
| **qwen4 35B-A3B** | greedy | **53/59** | 26/26, 27/33 | 3 | 13/14, 13/14 | – | – |

By category (qwen3:8b / qwen3.6 Modelfile / qwen4 greedy): arithmetic 6/6/9 of 12, dates 2/6/7 of 8, code 7/10/9 of 11, letters 4/7/7 of 7, word problems 6/5/6 of 6, logic 5/6/6 of 6.

**Qwen4's tool misses:** with its own sampling it called no tool in 5 cases:
- the F1 news search;
- both document questions;
- the wide image and the Russian image.

Greedy, it missed only the plain image request. The harness doesn't keep the text of those replies, so it can't tell whether the model chose to answer directly or wrote a tool call Ollama didn't parse. That needs checking before Qwen4 is used in the chat.

Each line is one run of 59 questions, so differences of 2–3 answers are within noise.

**Follow-up on the tool misses** (03:29–03:32 UTC, tool cases only, reply text kept):

| Qwen4 sampling | Tool cases right |
|---|---:|
| Modelfile, presence_penalty 0, min_p 0 (2 runs) | 23/28 |
| Modelfile as set (presence_penalty 1.5, min_p 0.01) | 11/14 (9/14 in the first run) |
| greedy (first run) | 13/14 |

**Parsing is not the problem.** Of the 8 misses, 7 had no tool-call text at all: the model answered as if it had used the tool.
- **Images:** "Here is a watercolour illustration of a lighthouse at dusk…", with no image made.
- **Time:** "Сейчас 03:10 в Берлине" ("It's 03:10 in Berlin"), a time it made up.
- **Documents:** it invented a chapter and page of a document it never searched.

One Russian image request wrote the call as plain JSON in the text, which Ollama doesn't parse. A presence penalty of 0 helps a little, but the model still invents tool results about one time in six. qwen3.6 got 14/14 in every run.


## Greedy vs the Modelfile's sampling (2026-12-01)

The app sent temperature 0 until 1.13.1. The Qwen3.x Modelfiles ask for temperature 1, top_k 20 and top_p 0.95; qwen3.6 also sets presence_penalty 1.5. Run in a reserved window, 22:26–23:00 UTC.

| Model | Sampling | Questions | Hit the cap | Tools (call / args) | Writing speed |
|---|---|---:|---:|---|---:|
| qwen3.6-ud:35b-a3b-iq2_m | greedy | 47/59 | 4 | 14/14, 14/14 | 55 tok/s |
| qwen3.6-ud:35b-a3b-iq2_m | Modelfile | **49/59** | 5 | 14/14, 14/14 | 56 tok/s |
| qwen3.8-27b-uncensored:iq3_xxs @8192, 92% on the GPU | Modelfile | 45/59 | 13 | 13/14, 12/14 | ~13 tok/s |

**Uncensored model misses:**
- For "latest F1 race winner" it called current_time instead of web_search.
- It used the document's file name instead of its id.

**Decision (chat_models.yaml):** the Modelfile's sampling for qwen3.6 and the qwen3.8 models. qwen3:8b stays greedy, since its sampling hasn't been benchmarked.


## qwen3:8b vs two larger models on AI-1 (2026-11-28)

The models compared are all in AI-1's Ollama already. Test conditions:
- the same harness and settings for each: `num_ctx` 8192, thinking off, temperature 0;
- run one after another in a reserved GPU window (03:58–04:21 UTC);
- each model was 100% on the GPU at `num_ctx` 8192.

| Measure | qwen3:8b (app today) | qwen3.6-ud:35b-a3b-iq2_m | qwen3.8-ud:27b-iq3_xxs |
|---|---:|---:|---:|
| Kind | dense 8B, Q4_K_M | MoE 35B, 3B active, IQ2_M | dense 27B, IQ3_XXS |
| Size on disk | 5.2 GB | 11.5 GB | 10.9 GB |
| Writing speed (tok/s) | **57.2** | 55.4 | 20.1 |
| Reading, ~2K prompt (tok/s) | **1,993** | 1,350 | 488 |
| Reading, ~6K prompt (tok/s) | **2,652** | 1,831 | 659 |
| Graded questions | 38/59 | 47/59 | **48/59** |
| ... easy / hard | 21/26, 17/33 | 25/26, 22/33 | 26/26, 22/33 |
| Hit the 700-token cap | 0 | 4 | 11 |
| Time for the 59 questions | **55 s** | 177 s | 803 s |
| Right tool / right arguments | 14/14, 13/14 | 14/14, **14/14** | 14/14, **14/14** |

**By category** (qwen3:8b / qwen3.6 / qwen3.8):

| Category | qwen3:8b | qwen3.6 | qwen3.8 |
|---|---:|---:|---:|
| arithmetic | 6/12 | 6/12 | 6/12 |
| code_trace | 7/11 | 10/11 | 10/11 |
| dates | 2/8 | 5/8 | 5/8 |
| letters | 4/7 | 6/7 | 7/7 |
| logic | 5/6 | 6/6 | 6/6 |
| unknowable | 3/4 | 4/4 | 4/4 |
| word_problem | 6/6 | 5/6 | 5/6 |
| facts | 5/5 | 5/5 | 5/5 |

**Russian image request:** both larger models wrote an English image prompt for "Нарисуй кота в космическом шлеме". qwen3:8b kept it in Russian.

**What we haven't measured yet:**
- How long a cold load takes after an image job.
- Whether the app's 9.5 GB hand-back threshold is enough for an 11.5 GB model. It isn't, by arithmetic: the idle card has about 11.7 GB free.
- Behaviour at contexts above 8K, which won't fit.

## qwen3:8b baseline (2026-11-27)

The app's model, through Ollama on AI-1 (RTX 3060 12 GB). Settings:
- `num_ctx` 8192, thinking off, temperature 0;
- fully on the GPU, checked before measuring;
- no other GPU work, no reservation.

| Measure | qwen3:8b |
|---|---:|
| Writing speed (~400-token answer, tok/s) | 57.2 |
| Reading speed, ~2K-token prompt (tok/s) | 1,993 |
| Reading speed, ~6K-token prompt (tok/s) | 2,652 |
| Graded questions | 38/59 (easy 21/26, hard 17/33) |
| Tool chosen correctly | 14/14 |
| Tool arguments as expected | 13/14 |

**Questions by category:**

| Category | Score |
|---|---:|
| arithmetic | 6/12 |
| word_problem | 6/6 |
| code_trace | 7/11 |
| letters | 4/7 |
| dates | 2/8 |
| logic | 5/6 |
| facts | 5/5 |
| unknowable | 3/4 |

**The one tool miss:** for "Нарисуй кота в космическом шлеме", the image prompt was written in Russian ("кот в космическом шлеме"). The tool asks for an English description.

**Notes on the method:**
- The first run's reading speeds were wrong, because runs 2 and 3 reused Ollama's prompt cache. Each run's prompt now starts differently.
- The first attempt was stopped: ComfyUI still held a model, and qwen3:8b loaded only 3.3 of its 6.0 GB on the GPU. The harness now refuses to measure a model that isn't fully on the GPU.

**Not compared:** Qwen3.8-Flash-Next on PolyStrata (from the 8rapid-strata repo). PolyStrata's ready-made engine needs AVX2, and AI-1's Xeon E5-4657L v2 has only AVX. The experimental AVX build is compiled on the machine, and PolyStrata measured it at 11–17 tok/s even on a Ryzen 5 7600, with slower expected on an old Xeon.

## CPU only (2026-12-08): qwen3.6 as the fallback during AI-1's GPU reservations

During an AI-1 reservation the chat cannot use the GPU, and the app's fallback (`RESERVED_GPU_CHAT`) is
"busy", or qwen3:8b on the CPU. This window measured whether qwen3.6 (35B with about 3B active per token)
is faster on the CPU than the dense 8B. Settings: `--allow-cpu --parts speed --repeat 1 --option num_gpu=0
--option num_thread=N`, num_ctx 8192, under an ai-2 reservation agreed with the AI-1 agent. AI-1 has
8 vCPUs (Xeon E5-4657L v2: AVX, no AVX2/FMA) and nothing else was running.

| Model, threads | Writing (tok/s) | Reading ~2K (tok/s) | Reading ~6K (tok/s) |
|---|---:|---:|---:|
| qwen3.6-ud:35b-a3b-iq2_m, 8 | 7.4 | 26.4 | 22.4 |
| qwen3.6-ud:35b-a3b-iq2_m, 6 | 5.8 | 17.3 | 16.9 |
| qwen3.6-ud:35b-a3b-iq2_m, 4 | 5.8 | 14.1 | 12.5 |
| qwen3:8b, 6 | – | – | under 7 (the 6K read hit the 900 s timeout) |

- qwen3.6 on the CPU is faster than qwen3:8b on the CPU (earlier measurement: about 3.7 tok/s writing),
  and reading speed still grows with threads at 8, so more vCPUs would help this path.
- It is still slow for the app: a chat turn first sends about 5.8K tokens of system prompt and tool
  definitions, which takes about 4 minutes at these reading speeds. "busy" stays the right default.
- One run per setting: treat the numbers as ±10%.

The earlier "Not compared" note on PolyStrata is out of date: Strata (github.com/Niko1221/Strata) has an
experimental `-DSTRATA_ISA_FLOOR=avx` build for Sandy/Ivy Bridge. The AI-1 agent builds it on AI-1 with
Alex's approval (2026-12-08); its Qwen4-35B-A3B "Compact" pack (11.49 GB) is made for 12 GiB cards.

## Qwen4-35B-A3B "Compact" on Strata (2026-12-08)

Strata (github.com/Niko1221/Strata, 7f7dda3), built by the AI-1 agent on AI-1 with the experimental
`STRATA_ISA_FLOOR=avx` floor (AI-1's Xeon has AVX, no AVX2/FMA), CUDA 13.2, sm_86. The Compact pack with
PLE-Q4, ctx 24576, KV int8, MTP drafter on; 88.9% of the experts on the RTX 3060, 11.1% in RAM (~11.3 GB
VRAM). Backend `openai:http://192.168.87.160:8181/v1#qwen4-35b-a3b-compact`, temperature 0, thinking off
through `chat_template_kwargs.enable_thinking=false`. A check showed 0 reasoning tokens, also on a runaway
question, and adding `reasoning_effort: "off"` changed nothing.

| Measure | qwen3.6 IQ2_M, Ollama | Qwen4 UD-IQ1_M, Ollama | Qwen4 Compact, Strata |
|---|---:|---:|---:|
| Writing (tok/s) | 55.4 | 52 | 55.0 |
| Reading ~2K / ~6K / ~16K (tok/s) | 1,350 / 1,830 / – | 1,088 / 1,548 / – | 878 / 870 / 863 |
| Graded questions | 47/59 | 53/59 | 45/59 |
| Ran past the 700-token limit | 4 | 3 | 7 |
| Tool chosen / arguments right | 14/14, 14/14 | 13/14, 13/14 | 28/28, 28/28 (two passes) |

- Speed: Strata writes as fast as Ollama on this card and reads at about half Ollama's speed. Its
  reading stays flat up to 16K tokens.
- Tools: perfect over two passes, and no invented tool results at temperature 0.
- Questions: 8 questions differ from Qwen4 IQ1_M on Ollama, and Strata loses all 8. They are arithmetic
  and dates: 3 ran out of tokens while working long-hand in the visible reply, and 5 have a near-miss
  number (2696 for 2686, 161607342928 for 161607302928, 6666 for 6677) or a wrong weekday. The cause is not
  known; the engine's precision on this build, the Q4 per-layer-embedding table and the MTP verify step are
  candidates, not findings.

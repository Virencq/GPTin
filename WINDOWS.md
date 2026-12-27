# GPTin on Windows

Install Git and 64-bit Python 3.11. Open PowerShell in this repository on main.

```powershell
.\GPTin.cmd setup
.\GPTin.cmd use Qwen/Qwen2.5-0.5B-Instruct
.\GPTin.cmd chat
```

Select N for CPU or Y for an NVIDIA system with a CUDA 12.8 compatible driver.
The small model above is a suggested first test. The first chat downloads weights.
The menu opens with ` .\GPTin.cmd `. Type /exit in chat to return.
If switching CPU and CUDA builds, uninstall torch in .venv before running setup again.

## Switch models

```powershell
.\GPTin.cmd use allenai/OLMoE-1B-7B-0125-Instruct
.\GPTin.cmd status
.\GPTin.cmd rollback
```

Use a Hugging Face causal language model ID or a quoted local directory with weights and tokenizer.
Choose a model supported by Transformers 4.57 with a chat template, max_position_embeddings
and q_proj, k_proj, v_proj, o_proj attention layers. Selection is local and takes effect on the
next launch. Loading verifies compatibility. Each model has its own release history.
The default is OLMoE Instruct. Standalone base training defaults to OLMoE Base until a model is selected.
Explicit --model overrides the saved selection. The Windows launcher requests NF4 on CUDA.
Run the Python modules directly without --4bit for unquantized operation.

## Daily learning

Run status once to create the inbox. Under %USERPROFILE%\.gptin (or GPTIN_HOME),
put UTF-8 question and answer pairs into inbox\facts.jsonl, one object per line.

```json
{"question":"What is the code for the test fixture?","answer":"F42"}
{"question":"Which rack holds test fixture F42?","answer":"R7"}
```

Create holdout.jsonl directly under .gptin. Keep evaluation separate from training.
Use at least two distinct questions with short exact answers. Replace these examples
with a representative set covering new knowledge and previously working behavior.

```json
{"question":"Return only the fixture code for the test fixture.","answer":"F42"}
{"question":"Return only the rack number for fixture F42.","answer":"R7"}
```

```powershell
.\GPTin.cmd collect
.\GPTin.cmd daily
.\GPTin.cmd schedule
```

Schedule registers GPTin Daily Learning for the current user at Windows sign-in
and at 02:00 local time while logged in. Check daily.log. Remove with
`Unregister-ScheduledTask -TaskName 'GPTin Daily Learning' -Confirm:$false`.
The task uses the same interpreter and repository. Persist any environment variables
needed by the scheduled task in the user account.

Each cycle checks the active release, deduplicates current inbox pairs and trains a
new LoRA candidate on the full inbox when inputs change. Keep existing files for replay.
Use daily --retry to retry unchanged data. Optional daily --rl adds GSM8K GRPO
on top of SFT before evaluation. Training can require significant GPU memory and disk.
Use a dedicated holdout with concise answers. Comparison ignores case and extra whitespace.
Promotion requires at least one new correct answer and no lost correct answers.
This measures only the supplied checks. Keep a separate final test set.
Unsuccessful candidates never replace the active model. A later scoring process failure
triggers rollback if the predecessor can be scored. A measured regression on the same
test set triggers rollback only when the predecessor strictly improves the passing set.
Otherwise training pauses for inspection. Manual rollback returns to the prior release.
Snapshots and intermediate checkpoints remain under models. Monitor disk usage.
Standalone training outputs require explicit --model to chain stages outside daily.

## Optional Kimi teacher

Set GPTIN_TEACHER_KEY securely in your environment. GPTIN_TEACHER_URL defaults to
https://api.moonshot.ai/v1/chat/completions and accepts an OpenAI-compatible full chat endpoint.
Use the exact available teacher model ID from your provider, separately from the local model.

```powershell
.\GPTin.cmd teacher YOUR_MODEL_ID
.\GPTin.cmd collect
.\GPTin.cmd teacher off
```

When enabled, collect and daily send every new inbox .txt document (up to 16,000
characters each) to the configured provider. API charges may apply. Use approved
documents only. Answers must be verbatim excerpts. Check cached results under
knowledge before scheduling. Generated questions may still be misleading.
JSONL pairs stay local. Teacher mode is off initially. Only enabled teacher and
current source documents contribute cached pairs. No web crawling is enabled.

## Local OpenAI-compatible chat server

After pulling this update, install the added dependencies once in the existing environment.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-olmoe.txt
.\GPTin.cmd serve
```

Use menu option 8 or serve. Wait for startup to finish. The local API base URL is
http://127.0.0.1:8080/v1 and the model ID is gptin. No API key is required.
For a client requiring a key field, enter a placeholder such as local.
GET /health shows readiness and busy status. GET /v1/models lists the alias.
POST /v1/chat/completions supports text messages, temperature, top_p, output
limits, and SSE streaming with optional usage. Tool calls are unsupported.
One generation runs at a time. Concurrent generations receive HTTP 429.
Use only on a trusted local machine. Stop with Ctrl+C and restart to load
a new selection or promoted checkpoint. Use --port to change the port.

In a second PowerShell window in the same folder run the following.

```powershell
Invoke-RestMethod http://127.0.0.1:8080/health
.\GPTin.cmd bench --tokens 64
```

The benchmark uses the running server, prints a warmup and a measured result,
and excludes model loading. First text measures the first nonempty streamed
chunk. End-to-end speed includes prompt processing, generation and local HTTP.

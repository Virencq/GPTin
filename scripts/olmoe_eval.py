from nanochat.releases import active_model
import argparse
import json
import time

def main(benchmark=False):
    import torch
    from nanochat.checkpoint_manager import load_olmoe_checkpoint, OLMOE_INSTRUCT
    from nanochat.engine import OLMoEEngine
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=None)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--4bit", dest="quantized", action="store_true")
    p.add_argument("--task", choices=["GSM8K","MMLU","ARC-Easy","ARC-Challenge"], default="GSM8K")
    p.add_argument("--max-problems", type=int, default=100)
    p.add_argument("--prompt", default="Explain how a solar panel works.")
    a = p.parse_args()
    a.model = a.model or active_model(OLMOE_INSTRUCT)
    kwargs = {"device_map":"auto", "torch_dtype":"auto"}
    if a.quantized:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
    model, tok = load_olmoe_checkpoint(a.model, **kwargs)
    model.eval()
    engine = OLMoEEngine(model, tok)
    if benchmark:
        messages = [{"role":"user","content":a.prompt}]
        engine.complete(messages, 8)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        _, n = engine.complete(messages, a.max_new_tokens)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        print(json.dumps({"generated_tokens":n,"elapsed_seconds":elapsed,"end_to_end_tokens_per_second":n/elapsed,"peak_cuda_bytes":torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None}))
        return
    from tasks.gsm8k import GSM8K
    from tasks.mmlu import MMLU
    from tasks.arc import ARC
    task = GSM8K("main","test") if a.task == "GSM8K" else MMLU("all","test") if a.task == "MMLU" else ARC(a.task,"test")
    n = min(len(task), a.max_problems)
    if n <= 0:
        p.error("max-problems must be positive")
    correct = 0
    for i in range(n):
        row = task[i]
        messages = [dict(m) for m in row["messages"][:-1]]
        if a.task == "GSM8K":
            messages[-1]["content"] += "\nEnd your answer with #### followed by the final number."
        else:
            messages[-1]["content"] += "\nReply with only the answer label."
        answer, _ = engine.complete(messages, a.max_new_tokens)
        answer = answer.strip()
        if task.eval_type == "categorical":
            answer = answer.rstrip(".")
            correct += int(answer in row["letters"] and task.evaluate(row, answer))
        else:
            correct += int(task.evaluate(row, answer))
    print(json.dumps({"task":a.task,"correct":correct,"total":n,"accuracy":correct/n,"protocol":"greedy chat generation"}))


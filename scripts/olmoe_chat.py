from nanochat.releases import active_model
"""Chat using pretrained OLMoE weights without nanochat pretraining."""
import argparse
from nanochat import memory
import torch
from nanochat.checkpoint_manager import load_olmoe_checkpoint, OLMOE_INSTRUCT
from nanochat.engine import OLMoEEngine

DEFAULT_MODEL = OLMOE_INSTRUCT

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=None)
    p.add_argument("--4bit", dest="quantized", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("-p", "--prompt", default=None)
    p.add_argument("--private", action="store_true", help="Disable memory retrieval and capture")
    args = p.parse_args()
    if args.prompt is not None and (not args.prompt.strip() or args.prompt.strip() in ("/reset", "/exit")):
        p.error("one-shot mode requires a non-empty question")
    args.model = args.model or active_model(DEFAULT_MODEL)
    kwargs = {"device_map": "auto", "torch_dtype": "auto"}
    if args.quantized:
        if not torch.cuda.is_available():
            p.error("--4bit requires a compatible CUDA installation")
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4")
    model, tokenizer = load_olmoe_checkpoint(args.model, **kwargs)
    model.eval()
    engine = OLMoEEngine(model, tokenizer)
    history = []
    last = None
    if not args.private and args.prompt is None:
        print("Local memory on. Use /good, /correct ANSWER, /remember QUESTION | ANSWER or /reset.")
    while True:
        try:
            prompt = args.prompt if args.prompt is not None else input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if prompt == "/exit":
            break
        if prompt == "/reset":
            history.clear()
            last = None
            continue
        if not prompt:
            continue
        if args.prompt is None and not args.private:
            if prompt == "/good" or prompt == "/correct" or prompt.startswith("/correct "):
                if not last:
                    print("No eligible turn to review.")
                    continue
                answer = None if prompt == "/good" else prompt[len("/correct"):].strip()
                try:
                    memory.approve(last, answer)
                except ValueError as exc:
                    print(exc)
                    continue
                if answer:
                    history[-1]["content"] = answer
                print("Approved", last)
                continue
            if prompt == "/remember" or prompt.startswith("/remember "):
                q, _, a = prompt[len("/remember"):].partition("|")
                result = memory.record(q, a, "manual", approved=True)
                print("Saved" if result else "Use /remember QUESTION | ANSWER with non-sensitive text")
                continue
        history.append({"role": "user", "content": prompt})
        try:
            context = history if args.private else memory.contextualize(history)
            try:
                reply, _ = engine.complete(context, args.max_new_tokens)
            except ValueError:
                if context is history:
                    raise
                reply, _ = engine.complete(history, args.max_new_tokens)
            else:
                if context is not history:
                    del history[:len(history) - len(context)]
        except ValueError as exc:
            if args.prompt is not None:
                p.error(str(exc))
            history.pop()
            print(exc)
            continue
        history.append({"role": "assistant", "content": reply})
        if not args.private:
            last = memory.capture(prompt, reply, "chat")
        print("GPTin:", reply)
        if args.prompt is not None:
            break

if __name__ == "__main__":
    main()


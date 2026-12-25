"""Chat using pretrained OLMoE weights without nanochat pretraining."""
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "allenai/OLMoE-1B-7B-0125-Instruct"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--4bit", dest="quantized", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=256)
    args = p.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    kwargs = {"device_map": "auto", "torch_dtype": "auto"}
    if args.quantized:
        if not torch.cuda.is_available():
            p.error("--4bit requires a compatible CUDA installation")
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4")
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs).eval()
    history = []
    while True:
        try:
            prompt = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if prompt == "/exit":
            break
        if prompt == "/reset":
            history.clear()
            continue
        if not prompt:
            continue
        history.append({"role": "user", "content": prompt})
        inputs = tokenizer.apply_chat_template(history, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(model.get_input_embeddings().weight.device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        reply = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        history.append({"role": "assistant", "content": reply})
        print("GPTin:", reply)

if __name__ == "__main__":
    main()

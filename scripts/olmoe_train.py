from nanochat.releases import active_model
"""Train pretrained OLMoE using Transformers Trainer and PEFT."""
import argparse

def main(mode):
    import torch
    from datasets import load_dataset
    from transformers import Trainer, TrainingArguments, DataCollatorForSeq2Seq
    from nanochat.checkpoint_manager import training_model, OLMOE_BASE, OLMOE_INSTRUCT
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=None)
    p.add_argument("--dataset", required=True, help="JSONL with text or messages")
    p.add_argument("--output", required=True)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--device-batch-size", type=int, default=1)
    p.add_argument("--gradient-accumulation", type=int, default=8)
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--full", action="store_true")
    p.add_argument("--4bit", dest="quantized", action="store_true")
    p.add_argument("--resume", default=None)
    a = p.parse_args()
    a.model = a.model or active_model(OLMOE_BASE if mode == "base" else OLMOE_INSTRUCT)
    model, tok = training_model(a.model, a.quantized, a.full)
    if mode == "sft" and not tok.chat_template:
        if a.model != OLMOE_BASE:
            p.error("Select an instruct model with a chat template for SFT")
        from nanochat.tokenizer import load_olmoe_tokenizer
        tok.chat_template = load_olmoe_tokenizer(OLMOE_INSTRUCT).chat_template
    ds = load_dataset("json", data_files=a.dataset, split="train")
    def encode(row):
        if mode == "base":
            ids = tok(row["text"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
            labels = ids[:]
        else:
            messages = row["messages"]
            if not messages or messages[-1]["role"] != "assistant":
                raise ValueError("SFT rows must end with an assistant message")
            prefix = tok.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
            ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
            if ids[:len(prefix)] != prefix:
                raise ValueError("Chat template prefix mismatch")
            labels = [-100]*len(prefix) + ids[len(prefix):]
        ids, labels = ids[:a.max_seq_len], labels[:a.max_seq_len]
        return {"input_ids": ids, "attention_mask": [1]*len(ids), "labels": labels}
    ds = ds.map(encode, remove_columns=ds.column_names).filter(lambda row: len(row["input_ids"]) > 1 and any(x != -100 for x in row["labels"][1:]))
    if not len(ds):
        raise ValueError("No usable training examples")
    args = TrainingArguments(output_dir=a.output, per_device_train_batch_size=a.device_batch_size, gradient_accumulation_steps=a.gradient_accumulation, num_train_epochs=a.epochs, learning_rate=a.learning_rate, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}, bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(), report_to="none", save_strategy="epoch")
    trainer = Trainer(model=model, args=args, train_dataset=ds, data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
    trainer.train(resume_from_checkpoint=a.resume)
    trainer.save_model(a.output)
    if trainer.is_world_process_zero():
        tok.save_pretrained(a.output)


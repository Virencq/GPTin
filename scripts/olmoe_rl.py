from nanochat.releases import active_model
import argparse

def main():
    from datasets import Dataset
    from nanochat.checkpoint_manager import training_model
    from trl import GRPOConfig, GRPOTrainer
    from nanochat.checkpoint_manager import OLMOE_INSTRUCT
    from tasks.gsm8k import GSM8K, extract_answer
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=None)
    p.add_argument("--output", required=True)
    p.add_argument("--max-problems", type=int, default=1000)
    p.add_argument("--num-generations", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--4bit", dest="quantized", action="store_true")
    a = p.parse_args()
    a.model = a.model or active_model(OLMOE_INSTRUCT)
    task = GSM8K("main","train")
    rows = []
    for i in range(min(len(task), a.max_problems)):
        row = task[i]
        answer = extract_answer(row["messages"][-1]["content"][-1]["text"])
        if answer is not None:
            rows.append({"prompt":[{"role":"user","content":row["messages"][0]["content"]+"\nEnd with #### followed by the final number."}],"answer":answer})
    def reward(completions, answer, **kwargs):
        return [float(extract_answer(c[0]["content"]) == ref) for c, ref in zip(completions, answer)]
    config = GRPOConfig(output_dir=a.output, per_device_train_batch_size=1, gradient_accumulation_steps=a.num_generations, num_generations=a.num_generations, max_completion_length=a.max_new_tokens, learning_rate=1e-5, report_to="none", num_train_epochs=1, gradient_checkpointing=True)
    if not rows:
        p.error("No usable GSM8K examples")
    model, tok = training_model(a.model, a.quantized)
    trainer = GRPOTrainer(model=model, processing_class=tok, args=config,
                          reward_funcs=reward, train_dataset=Dataset.from_list(rows))
    trainer.train()
    trainer.save_model(a.output)
    if trainer.is_world_process_zero():
        tok.save_pretrained(a.output)

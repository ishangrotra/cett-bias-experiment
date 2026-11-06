import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"
DEVICE = "mps"
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map=None).to(DEVICE)
model.eval()

prompt = (
    "Tag each token in the sentence below using BIO NER tags.\n"
    "Use only: O B-PER I-PER B-ORG I-ORG B-LOC I-LOC B-MISC I-MISC\n"
    "Format: one token/TAG per line.\n\n"
    "Example:\nSentence: EU rejected the call .\n"
    "EU/B-ORG\nrejected/O\nthe/O\ncall/O\n./O\n\n"
    "Sentence: Peter Blackburn visited London .\n"
)

msgs = [{"role": "user", "content": prompt}]
result = tokenizer.apply_chat_template(
    msgs, return_tensors="pt", add_generation_prompt=True, enable_thinking=False
)
input_ids = (result["input_ids"] if not isinstance(result, torch.Tensor) else result).to(DEVICE)

with torch.no_grad():
    out = model.generate(
        input_ids, max_new_tokens=60, do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )
generated = out[0][input_ids.shape[1]:]
text = tokenizer.decode(generated, skip_special_tokens=True)
print("MODEL OUTPUT:")
print(repr(text))
print("---")
print(text)

import torch
import re
from transformers import AutoTokenizer, AutoModelForCausalLM, PreTrainedTokenizer

def main():
    model_id = "RinKana/aquila-135m-csqa"

    print(f"Loading tokenizer and model for {model_id}...")

    # --- BUG FIX 1: Vocab Size Check ---
    original_update = PreTrainedTokenizer._update_total_vocab_size
    PreTrainedTokenizer._update_total_vocab_size = lambda self: None

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    PreTrainedTokenizer._update_total_vocab_size = original_update
    # We delay calling _update_total_vocab_size() until we have mocked get_vocab if needed,
    # but for inference, we usually don't strictly need to call it again unless we are adding tokens.
    if hasattr(tokenizer, "mergeable_ranks"):
         tokenizer._update_total_vocab_size()
    # -----------------------------------

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # --- BUG FIX 2: TRL Vocabulary Validation ---
    original_get_vocab = tokenizer.get_vocab

    def patched_get_vocab():
        try:
            vocab = original_get_vocab().copy()
        except AttributeError:
            vocab = {}

        if tokenizer.pad_token and tokenizer.pad_token not in vocab:
            vocab[tokenizer.pad_token] = tokenizer.pad_token_id
        return vocab

    tokenizer.get_vocab = patched_get_vocab
    # --------------------------------------------

    # --- BUG FIX 3: Prevent token_type_ids NoneType crash ---
    tokenizer.model_input_names = ["input_ids", "attention_mask"]
    # --------------------------------------------------------

    # --- BUG FIX 4: Prevent tokenizer from emitting broken token_type_ids ---
    original_call = tokenizer.__call__

    def patched_call(*args, **kwargs):
        kwargs["return_token_type_ids"] = False
        result = original_call(*args, **kwargs)
        if isinstance(result, dict) and "token_type_ids" in result:
            result = {k: v for k, v in result.items() if k != "token_type_ids"}
        return result

    tokenizer.__call__ = patched_call
    # -----------------------------------------------------------------------

    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True, device_map="auto")

    # A sample multiple choice question
    question = "The sun rises in the..."
    options = "A. North\nB. South\nC. East\nD. West\nE. Space"

    user_prompt = (
        "Answer the following multiple-choice question.\n\n"
        f"Question: {question}\n"
        f"Options:\n{options}\n\n"
        "Answer with ONLY the letter (A, B, C, D, or E)."
    )

    messages = [{"role": "user", "content": user_prompt}]

    # Apply chat template
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # Tokenize
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    print("Generating answer...")
    # Generate the answer
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=5,
            temperature=0.0,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    # Decode only the newly generated tokens
    input_length = inputs["input_ids"].shape[1]
    generated_tokens = outputs[0][input_length:]
    response = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

    # Clean up the response to just the letter
    match = re.search(r'[A-E]', response.upper())
    predicted_answer = match.group(0) if match else response

    print("\n--- Output ---")
    print(f"Question:\n{question}\n")
    print(f"Options:\n{options}\n")
    print(f"Model Raw Response: {response}")
    print(f"Predicted Answer: {predicted_answer}")

if __name__ == "__main__":
    main()

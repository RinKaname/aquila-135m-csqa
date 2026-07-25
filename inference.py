import torch
import re
from transformers import AutoTokenizer, AutoModelForCausalLM

def main():
    model_id = "RinKana/aquila-135m-csqa"

    print(f"Loading tokenizer and model for {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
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

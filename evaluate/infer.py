import json
import torch
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer

# Function to split a list into smaller batches
def batchify(lst, batch_size=8):
    for i in range(0, len(lst), batch_size):
        yield lst[i:i + batch_size]

def load_model(checkpoint):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        device_map="auto",  # Automatically map model to available devices
        torch_dtype=torch.float16,  # Use half-precision for faster inference
        trust_remote_code=True
    )
    return tokenizer, model

def generate_response(tokenizer, model, input_file_path):
    prompts = []  # List to store input prompts
    search_res = []  # List to store search results
    golden = []  # List to store golden (reference) responses

    # Read input data from the file
    with open(input_file_path, "r", encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            prompts.append(data["prompt"])
            search_res.append(data["search_res"])
            golden.append(data["golden"])

    all_responses = []  # List to store model-generated responses

    # Process prompts in batches
    for batch_prompts in batchify(prompts, batch_size):
        inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        # Generate responses without gradient computation
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=1280,
                do_sample=True,
                top_k=40,
                temperature=1.0
            )
        responses = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        all_responses.extend(responses)

    return prompts, search_res, golden, all_responses

if __name__=="__main__":
    parser = argparse.ArgumentParser(description="Infer from saved checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Model checkpoint to use")
    parser.add_argument("--input", type=str, help="Input text for the model")
    parser.add_argument("--output", type=str, help="Output file to save the response")
    args = parser.parse_args()

    tokenizer, model = load_model(args.checkpoint)

    # Generate responses using the model
    prompts, search_res, golden, all_responses = generate_response(tokenizer, model, args.input)

    # Save the generated responses to the output file
    with open(args.output, "w", encoding='utf-8') as f:
        for idx in range(len(prompts)):
            json.dump({
                "prompt": prompts[idx],
                "search_res": search_res[idx],
                "golden": golden[idx],
                "completion": all_responses[idx]
            }, f, ensure_ascii=False)
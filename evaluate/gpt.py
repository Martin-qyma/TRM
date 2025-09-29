import json
import openai
import os
from tqdm import tqdm

# Set your OpenAI API key (or set OPENAI_API_KEY in your environment)
openai.api_key = os.getenv("OPENAI_API_KEY")  # or replace with your key as a string

input_path = "" # input jsonl file path, need to have "prompt" as the key
output_path = "" # output file path
model_name = "gpt-4.1"

def get_gpt_response(prompt, model=model_name):
    completion = openai.ChatCompletion.create(
        model=model,
        messages=[{"role": "user", "content": prompt}]
    )
    return completion['choices'][0]['message']['content']

with open(input_path, "r", encoding="utf-8") as infile, open(output_path, "w", encoding="utf-8") as outfile:
    for line in tqdm(infile, desc="Processing prompts"):
        data = json.loads(line)
        prompt = data.get("prompt", "")
        if not prompt:
            data["completion"] = ""
        else:
            try:
                response = get_gpt_response(prompt)
                data["completion"] = response
            except Exception as e:
                data["completion"] = f"Error: {str(e)}"
        outfile.write(json.dumps(data, ensure_ascii=False) + "\n")

print(f"Finished. Responses are saved in {output_path}")
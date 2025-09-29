import os
import json
import argparse

# Function to process the input JSONL file and extract relevant fields
def process_input_file(input_path):
    query, search_res, golden, completion = [], [], [], []
    with open(input_path, 'r', encoding='utf-8') as input_file:
        for line in input_file:
            input_data = json.loads(line)
            query.append(input_data['query'])
            search_res.append(input_data['search_res'])
            golden.append(input_data['golden'])
            # Process the 'completion' field to remove unwanted tokens
            reply = input_data['completion']
            eos_token = "<｜end▁of▁sentence｜>"
            eos_index = reply.find(eos_token)
            if eos_index != -1:
                reply = reply[:eos_index]
            assis_token = "<｜Assistant｜>"
            assis_index = reply.find(assis_token)
            if assis_index != -1:
                reply = reply[:assis_index]
            completion.append(reply)
    return query, search_res, golden, completion

# Function to load anchor data from a JSON file
def load_anchor(anchor_file_path):
    with open(anchor_file_path, 'r', encoding='utf-8') as anchor_file:
        return json.load(anchor_file_path)

def load_prompt(prompt_path):
    with open(prompt_path, 'r', encoding='utf-8') as prompt_file:
        return prompt_file.read().strip()

# Function to write the processed data into an output JSONL file
def write_output(output_path, query, search_res, golden, completion, anchor_query_answer, system_prompt, mode):
    with open(output_path, 'w', encoding='utf-8') as output_file:
        for i in range(len(query)):
            data = {}
            data['query'] = query[i]
            # Prepare the content based on the mode
            if mode == "useful_first":
                content = {
                    "问题": query[i],
                    "回答1": completion[i],
                    "回答2": anchor_query_answer[query[i]]
                }
            elif mode == "useful_second":
                content = {
                    "问题": query[i],
                    "回答1": anchor_query_answer[query[i]],
                    "回答2": completion[i]
                }
            elif mode == "correct":
                data['search_res'] = search_res[i]
                data['golden'] = golden[i]
                content = {
                    "问题": query[i],
                    "参考文献": search_res[i],
                    "待分析回答": completion[i]
                }
            # Combine the system prompt with the content
            content = json.dumps(content, ensure_ascii=False, indent=4)
            data['prompt'] = system_prompt + '\n' + content
            if mode == "correct":
                data['answer_org'] = completion[i]
            # Write the data to the output file
            output_file.write(json.dumps(data, ensure_ascii=False) + '\n')

# Function to handle the "useful" prompt type
def add_useful_prompt(args):
    query, search_res, golden, completion = process_input_file(args.input)
    anchor_query_answer = load_anchor(args.anchor)
    system_prompt = load_prompt('useful_prompt.txt')

    write_output(
        f"{args.output}_first.jsonl", query, search_res, golden, completion, 
        anchor_query_answer, system_prompt, "useful_first"
    )
    print(f"output saved to {args.output}_first.jsonl")

    write_output(
        f"{args.output}_second.jsonl", query, search_res, golden, completion, 
        anchor_query_answer, system_prompt, "useful_second"
    )
    print(f"output saved to {args.output}_second.jsonl")

# Function to handle the "correct" prompt type
def add_correct_prompt(args):
    query, search_res, golden, completion = process_input_file(args.input)
    system_prompt = load_prompt('correct_prompt.txt')

    write_output(args.output, query, search_res, golden, completion, None, system_prompt, "correct")
    print(f"output saved to {args.output}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Feed prompts from a JSONL file into GPT and save responses.")
    parser.add_argument("--input", "-i", required=True, help="Path to input JSONL file")
    parser.add_argument("--output", "-o", required=True, help="Path to output JSONL file")
    parser.add_argument("--type", "-t", default="correct", help="correct, useful")
    parser.add_argument("--anchor", "-a", required=True, help="Path to anchor JSONL file")
    args = parser.parse_args()

    # Call the appropriate function based on the type argument
    if args.type == "correct":
        add_correct_prompt(args)
    elif args.type == "useful":
        add_useful_prompt(args)

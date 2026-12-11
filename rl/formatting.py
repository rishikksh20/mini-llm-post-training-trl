"""Validate JSONL rows and format conversations for the RL trainers."""
import json
from pathlib import Path

from common.tokenizer import PROTOCOL_MARKERS

from .rewards import TASKS, grade, validate_answer


EXAMPLE_DATA = Path(__file__).with_name('examples') / 'posttrain.jsonl'


def load_examples(path, method, tok, context, max_completion):
    from datasets import Dataset

    examples = []
    for line_number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row['prompt'], str) or not row['prompt'].strip():
                raise ValueError('prompt must be nonempty text')
            if any(marker in row['prompt'] for marker in PROTOCOL_MARKERS):
                raise ValueError('prompt contains a reserved chat marker')
            prompt = [{'role': 'user', 'content': row['prompt']}]
            prefix = tok.apply_chat_template(
                prompt, add_generation_prompt=True, return_dict=True)['input_ids']
            if method == 'dpo':
                example = {'prompt': prompt}
                for name in ('chosen', 'rejected'):
                    if not isinstance(row[name], str) or not row[name].strip():
                        raise ValueError(f'{name} must be nonempty text')
                    if any(marker in row[name] for marker in PROTOCOL_MARKERS):
                        raise ValueError(f'{name} contains a reserved chat marker')
                    completion = [{'role': 'assistant', 'content': row[name]}]
                    ids = tok.apply_chat_template(prompt + completion, return_dict=True)['input_ids']
                    if len(ids) > context or ids[:len(prefix)] != prefix or tok.eos_token_id not in ids[len(prefix):]:
                        raise ValueError(f'{name} must fit context, share the prompt prefix and include EOS')
                    example[name] = completion
                if row['chosen'].strip() == row['rejected'].strip():
                    raise ValueError('chosen and rejected must differ')
            else:
                task, answer = row['task'], row['answer']
                if task not in TASKS:
                    raise ValueError(f'task must be one of {TASKS}')
                validate_answer(task, answer)
                if len(prefix) + max_completion > context:
                    raise ValueError('prompt and rollout exceed the context budget')
                # A gold response is optional, and catches mismatched rewards when provided.
                if 'chosen' in row and not grade(task, row['chosen'], answer)[1]:
                    raise ValueError('chosen answer does not pass the task verifier')
                example = {'prompt': prompt, 'task': task, 'answer': json.dumps(answer)}
        except (ArithmeticError, AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f'{path}:{line_number}: {exc}') from exc
        examples.append(example)
    if not examples:
        raise ValueError(f'No examples in {path}')
    return Dataset.from_list(examples)

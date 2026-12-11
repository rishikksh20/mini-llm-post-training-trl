"""Small deterministic graders for the post-training examples."""
import ast
from fractions import Fraction
import json
import operator
import re

TASKS = ('math', 'logic', 'format', 'instruction', 'coding')
BINARY_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
}


def number(text):
    text = str(text).strip()
    latex = re.fullmatch(r'(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}', text)
    if latex:
        value = Fraction(int(latex[2]), int(latex[3]))
        return -value if latex[1] else value
    return Fraction(text)


def validate_answer(task, answer):
    if task == 'math':
        number(answer)
    elif task == 'logic':
        if not isinstance(answer, str) or answer.casefold() not in ('yes', 'no'):
            raise ValueError('logic answer must be Yes or No')
    elif task == 'format':
        if not isinstance(answer, dict):
            raise ValueError('format answer must be a JSON object')
        json.dumps(answer, allow_nan=False)
    elif task == 'instruction':
        if not isinstance(answer, str) or not answer.strip() or answer != answer.strip() or '\n' in answer:
            raise ValueError('instruction answer must be one nonempty line')
    elif task == 'coding':
        if not isinstance(answer, list) or not answer or not all(
            isinstance(pair, list) and len(pair) == 2 and all(type(x) is int and abs(x) <= 10**12 for x in pair)
            for pair in answer
        ):
            raise ValueError('coding answer must contain integer [input, expected] pairs')


def integer_expression(node, x):
    """Interpret the tiny integer expression used by the coding task."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        value = node.value
    elif isinstance(node, ast.Name) and node.id == 'x':
        value = x
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = -integer_expression(node.operand, x)
    elif isinstance(node, ast.BinOp) and type(node.op) in BINARY_OPS:
        value = BINARY_OPS[type(node.op)](integer_expression(node.left, x), integer_expression(node.right, x))
    else:
        raise ValueError('Unsupported integer expression')
    if abs(value) > 10**12:
        raise ValueError('Integer outside the example grader range')
    return value


def json_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('Duplicate JSON key')
    return obj


def grade(task, text, answer):
    """Return (valid output format, correct answer)."""
    text = text.strip()
    if not text or len(text) > 2048:
        return False, False
    try:
        if task == 'math':
            boxed = re.fullmatch(r'\\boxed\{(.+)\}', text)
            return (True, number(boxed[1]) == number(answer)) if boxed else (False, False)
        if task == 'logic':
            return text.casefold() in ('yes', 'no'), text.casefold() == answer.casefold()
        if task == 'format':
            value = json.loads(text, object_pairs_hook=json_object)
            return isinstance(value, dict), json.dumps(value, sort_keys=True) == json.dumps(answer, sort_keys=True)
        if task == 'instruction':
            return '\n' not in text, text == answer
        if task == 'coding':
            fence = re.fullmatch(r'```(?:python)?\s*\n(.*?)\n```', text, re.S)
            tree = ast.parse(fence[1] if fence else text)
            match tree.body:
                case [ast.FunctionDef(name='solve', args=args, body=[ast.Return(value=expr)], decorator_list=[])]:
                    if [arg.arg for arg in args.args] != ['x'] or args.defaults or args.kwonlyargs:
                        return False, False
                    if args.vararg or args.kwarg or args.posonlyargs:
                        return False, False
                    return True, all(integer_expression(expr, x) == expected for x, expected in answer)
                case _:
                    return False, False
    except (ArithmeticError, SyntaxError, ValueError, RecursionError):
        return False, False
    raise ValueError(f'Unknown reward task: {task}')


def make_reward(verifiable_only):
    def reward(completions, task, answer, **kwargs):
        scores = []
        for completion, kind, target in zip(completions, task, answer, strict=True):
            valid, correct = grade(kind, completion[0]['content'], json.loads(target))
            scores.append(float(correct) if verifiable_only else float(correct) + 0.1 * valid)
        return scores

    return reward

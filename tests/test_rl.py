import json

import pytest

from rl.formatting import EXAMPLE_DATA
from rl.rewards import grade, make_reward, validate_answer


def test_example_preferences_match_the_rewards():
    for row in map(json.loads, EXAMPLE_DATA.read_text().splitlines()):
        assert grade(row['task'], row['chosen'], row['answer']) == (True, True)
        assert not grade(row['task'], row['rejected'], row['answer'])[1]


def test_strict_rewards_check_json_types_and_interpret_only_integer_code():
    assert grade('format', '{"age":true}', {'age': 1}) == (True, False)
    assert grade('format', '{"age":2,"age":1}', {'age': 1}) == (False, False)
    assert grade('coding', 'def solve(x):\n    return print(x)', [[1, 1]]) == (False, False)
    assert grade('math', r'\boxed{\frac{3}{4}}', '0.75') == (True, True)
    completions = [[{'role': 'assistant', 'content': 'No'}]]
    keys = {'task': ['logic'], 'answer': ['"Yes"']}
    assert make_reward(True)(completions, **keys) == [0]
    assert make_reward(False)(completions, **keys) == [0.1]


def test_empty_unit_tests_are_invalid():
    with pytest.raises(ValueError, match='integer'):
        validate_answer('coding', [])

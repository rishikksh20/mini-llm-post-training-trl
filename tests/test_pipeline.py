import json
from collections import Counter
from io import StringIO
from pathlib import Path
import pytest
from jinja2 import Environment, nodes
from jinja2.ext import Extension
from sft import prepare
from sft.train import find_resume_checkpoint
from sft.collator import MaskedCollator
from sft.formatting import normalize_row
from sft.benchmark import parse_completion, summarize, evaluate_case
from sft.bench_cases import make_cases, score
from common.tokenizer import RESERVED_MAPPING

class Generation(Extension):
    tags={'generation'}
    def parse(self,parser):
        line=next(parser.stream).lineno
        body=parser.parse_statements(['name:endgeneration'],drop_needle=True)
        return nodes.CallBlock(self.call_method('_pass'),[],[],body).set_lineno(line)
    def _pass(self,caller): return caller()

def test_prefixes_and_tools():
    env=Environment(extensions=[Generation]); tpl=env.from_string((Path(__file__).parents[1]/'templates/chat_template.jinja').read_text())
    u={'role':'user','content':'Question'}
    for reason in ('','\nWork it out.'):
        a={'role':'assistant','content':'Answer','reasoning_content':reason}
        assert tpl.render(messages=[u,a],tools=[],add_generation_prompt=False).startswith(tpl.render(messages=[u],tools=[],add_generation_prompt=True,enable_thinking=bool(reason)))
    call={'role':'assistant','content':'','tool_calls':[{'function':{'name':'lookup','arguments':{'x':{'value':True},'city':'Noida'}}}]}
    tools=[{'function':{'name':'lookup','parameters':{}}}]
    msgs=[u,call,{'role':'tool','name':'lookup','content':'42'},a]
    rendered=tpl.render(messages=msgs,tools=tools,add_generation_prompt=False)
    assert '<tool_call>' in rendered and '<tool_response>' in rendered and '<function=lookup>' in rendered
    assert tpl.render(messages=msgs[:3],tools=tools,add_generation_prompt=True,enable_thinking=True) in rendered

def test_normalization_and_padding():
    messages,_=normalize_row({'messages':[{'role':'user','content':'Q'},{'role':'assistant','content':'<think>R</think>A'}]})
    assert messages[-1]['reasoning_content']=='R' and messages[-1]['content']=='A'
    with pytest.raises(ValueError): normalize_row({'messages':[{'role':'user','content':'<tool_call>'},{'role':'assistant','content':'A'}]})
    b=MaskedCollator(0)([{'input_ids':[1,2],'labels':[-100,2]},{'input_ids':[3,4,2],'labels':[-100,4,2]}])
    assert b['labels'].tolist()==[[-100,2,-100],[-100,4,2]]
    assert b['attention_mask'].tolist()==[[1,1,0],[1,1,1]]

def test_eval_scoring():
    assert parse_completion('reason</think>answer',True)==('answer',True)
    assert parse_completion('reason',True)==('',False)
    assert parse_completion('answer',False)==('answer',True)
    assert summarize([{'inst':[True,False]},{'inst':[True]}])['inst']==2/3
    assert score(make_cases('format')[0],'{"name":"Asha","age":21}')['correct']
    case=make_cases('tools')[0]
    assert evaluate_case('tools',case,'<tool_call><function=get_weather><parameter=city>Pune</parameter></function></tool_call>',True)['correct']
    assert not evaluate_case('tools',case,'broken',True)['correct']
    assert len(RESERVED_MAPPING)==8


def test_uniform_source_sampling_without_replacement():
    groups = {'a': [('a', i) for i in range(9)], 'b': [('b', i) for i in range(3)]}
    balanced = prepare.uniform_source_rows(groups, groups, 5, 42)
    assert sorted(Counter(source for source, _ in balanced).values()) == [2, 3]
    assert len(balanced) == len(set(balanced)) == 5
    assert balanced == prepare.uniform_source_rows(groups, groups, 5, 42)
    assert len(prepare.uniform_source_rows(groups, groups, None, 42)) == 6
    with pytest.raises(ValueError, match='between'):
        prepare.uniform_source_rows(groups, groups, 7, 42)
    with pytest.raises(ValueError, match='No eligible rows'):
        prepare.uniform_source_rows(groups, ['a', 'b', 'c'], None, 42)


def test_prepare_filters_overlap_and_reports_selected_tokens(monkeypatch):
    from datasets import Dataset

    def row(index, user):
        return {'id': str(index), 'source': 'source', 'category': 'category', 'messages': [
            {'role': 'user', 'content': user}, {'role': 'assistant', 'content': 'Answer'}]}

    overlap = row(1, 'Held out')
    raw = Dataset.from_list([overlap, row(2, 'Duplicate'), row(3, 'Duplicate'), row(4, 'Other')])
    monkeypatch.setattr(prepare, 'encode_row', lambda *_: {'input_ids': [1, 2], 'labels': [-100, 2]})
    monkeypatch.setattr(prepare, 'assert_prefixes', lambda *_: None)
    config = dict(train_limit=1, eval_limit=None, train_sampling='proportional',
                  seed=42, max_length=10, deduplicate=True)
    rejected = StringIO()
    selected, stats = prepare.prepare_split(
        raw, 'train', config, None, rejected, prepare.validation_keys([overlap]))
    assert len(selected) == 1 and selected[0]['id'] != '1'
    assert stats['scanned'] == 4 and stats['eligible'] == 2 and stats['accepted'] == 1
    assert stats['by_category']['category']['supervised_tokens'] == 1
    assert {json.loads(line)['reason'] for line in rejected.getvalue().splitlines()} == {
        'duplicate', 'validation_overlap'}


def test_fp16_resume_skips_checkpoint_without_scaler(tmp_path):
    for step in (1, 2):
        directory = tmp_path / f'checkpoint-{step}'
        directory.mkdir()
        (directory / 'trainer_state.json').write_text(json.dumps({'global_step': step}))
        for name in ('config.json', 'model.safetensors', 'optimizer.pt', 'scheduler.pt', 'rng_state.pth'):
            (directory / name).touch()
    (tmp_path / 'checkpoint-1/scaler.pt').touch()
    assert find_resume_checkpoint(tmp_path) == (str(tmp_path / 'checkpoint-1'), 1)

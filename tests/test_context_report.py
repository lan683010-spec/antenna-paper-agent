"""R1–R5 observation contracts; R6 runs the existing compaction suites."""
import copy

from antenna_agent.agent.run import _public_result
from antenna_agent.agent.state import initial_agent_state
from antenna_agent.agent.context import compact_state
from antenna_agent.agent.token_budget import TokenBudget, prepare_messages_for_send
from antenna_agent.llm.token_meter import InjectedTokenMeter

KEYS = {'mode','enabled','compaction_count','last_strategy','before_chars','after_chars','limit','warnings'}


def report(state):
    before = copy.deepcopy(state)
    result = _public_result(state, thread_id='observe')['context_report']
    assert state == before
    assert set(result) == KEYS
    return result


def test_r1_mock_char():
    state = initial_agent_state(mode='mock', status='answered')
    result = report(state)
    assert result['mode'] == 'char'
    assert result['limit'] == {'unit':'chars','soft':0,'hard':0}
    assert result['warnings'] == []


def token_state():
    state = initial_agent_state(token_budget_enabled=True, messages=[{'role':'user','content':'hello'}])
    patch = prepare_messages_for_send(state, meter=InjectedTokenMeter(),
        budget=TokenBudget(1_000_000, 8192, 16384), tools=[])
    return {**state, **patch}


def test_r2_injected_token():
    result = report(token_state())
    assert result['mode'] == 'token'
    assert result['limit']['unit'] == 'tokens'
    assert result['limit']['window'] == 1_000_000
    assert set(result['limit']) == {'unit','window','input_budget','ordinary_ratio','emergency_ratio'}


def test_r3_disabled_and_token_precedence():
    result = report(initial_agent_state(context_compaction=False))
    assert result['mode'] == 'disabled'
    assert result['enabled'] is False
    assert result['compaction_count'] == 0
    assert report({**token_state(), 'context_compaction':False})['mode'] == 'token'


def test_r4_dual_limits_warning_only():
    state = {**token_state(), 'max_context_chars':150000}
    warnings = report(state)['warnings']
    assert warnings == ['max_context_chars=150000 also set while token budget active (units differ: chars vs tokens)']
    assert report(initial_agent_state(max_context_chars=150000))['warnings'] == []


def test_r5_real_compaction_observation():
    import json
    messages = [{'role':'tool', 'content':json.dumps({'evidence_id':'e','text':'abc '*4000})}]
    state = initial_agent_state(messages=messages, evidence_blocks=[{'evidence_id':'e'}],
        context_soft_limit_chars=1000, context_hard_limit_chars=20000)
    patch = compact_state(state)
    result = report({**state, **patch})
    assert result['compaction_count'] >= 1
    assert result['last_strategy'] != 'none'
    assert result['after_chars'] <= result['before_chars']


def test_missing_meter_and_missing_numbers():
    assert report({'token_budget_enabled':True, 'token_meter':'unavailable'})['mode'] == 'char'
    assert report({'token_budget_enabled':True, 'context_compaction':False})['mode'] == 'disabled'
    result = report({'token_budget_enabled':True, 'token_meter':'conservative'})
    assert result['limit'] == {'unit':'tokens','window':0,'input_budget':0,'ordinary_ratio':0,'emergency_ratio':0}


def test_stage_agent_passes_context_report(monkeypatch):
    from pathlib import Path
    from antenna_agent.pipeline.mainline import _stage_agent
    state = initial_agent_state(status='answered', mode='mock')
    public = _public_result(state, thread_id='stage')
    monkeypatch.setattr('antenna_agent.agent.run.run_agent', lambda **kwargs: (public, 0))
    monkeypatch.setattr('antenna_agent.pipeline.proposal.extract_structured_proposal',
                        lambda **kwargs: {'skipped':True})
    step = _stage_agent(Path('.'), case_id='C', cfg={'run_agent':True,'question':'q'})
    assert step['context_report'] == public['context_report']

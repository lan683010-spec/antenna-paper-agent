"""P0 regressions: source registration, strict reopen, measured S11, batch gates."""
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

from antenna_agent.agent.state import initial_agent_state
from antenna_agent.agent.tools import ToolContext
from antenna_agent.agent.graph import build_agent_graph
from antenna_agent.agent.mock_model import ScriptedModelAdapter
from antenna_agent.agent.token_budget import TokenBudget, prepare_messages_for_send, measure_prompt
from antenna_agent.llm.token_meter import InjectedTokenMeter
from antenna_agent.papers.registry import register_case_source
from antenna_agent.papers.evidence import build_parameter_evidence_table
from antenna_agent.papers.report import write_parameter_evidence_reports
from antenna_agent.rag.documents import load_text_pages
from antenna_agent.hfss.live_backend import _export_s11_via_solution_data
from antenna_agent.modeling.builder import compare_reopen_to_plan

@pytest.mark.parametrize('emergency', [False, True])
@pytest.mark.parametrize('forged', [False, True])
def test_read_case_registered_before_compaction(tmp_path, emergency, forged):
    (tmp_path/'paper.txt').write_text('d1 = 0.35 mm\n', encoding='utf-8')
    register_case_source(tmp_path, case_id='demo', doc_id='paper', workspace_rel='paper.txt', media_type='text/plain')
    pages=load_text_pages(tmp_path, 'paper.txt', case_id='demo', doc_id='paper')
    write_parameter_evidence_reports(tmp_path, build_parameter_evidence_table(pages, case_id='demo', symbols=['d1']))
    call={'id':'read', 'type':'function', 'function':{'name':'read_case','arguments':'{"kind":"parameter_evidence"}'}}
    state=initial_agent_state(case_id='demo', messages=[{'role':'user','content':'read'}, {'role':'assistant','tool_calls':[call]}], pending_tool_calls=[call], pending_finish_reason='tool_calls')
    graph=build_agent_graph(tool_context_factory=lambda s: ToolContext(workspace=tmp_path, case_id='demo'), model_adapter=ScriptedModelAdapter())
    patch=graph.nodes['tools'].runnable.invoke(state)
    state.update(patch)
    ids={b['evidence_id'] for b in state['evidence_blocks']}
    assert ids and all(i.startswith('ev:') for i in ids)
    assert json.loads(state['messages'][-1]['content'])['ok']
    # Enough completed tool groups to actually fold read_case, not a no-op test.
    for i in range(7):
        state['messages'] += [{'role':'assistant','tool_calls':[{'id':str(i),'type':'function','function':{'name':'read_case','arguments':'{"kind":"parameter_evidence"}'}}]},
                              {'role':'tool','tool_call_id':str(i),'name':'read_case','content':json.dumps({'rows':[{'evidence_ids':list(ids), 'note':'x'*4000}]})}]
    if forged:
        payload=json.loads(state['messages'][2]['content']);payload['evidence_ids']=['ev:forged:unknown'];state['messages'][2]['content']=json.dumps(payload)
    state['model_requests']=8
    meter=InjectedTokenMeter(tokens_per_char=1.0)
    before=measure_prompt(meter,messages=state['messages'],tools=None).prompt_tokens
    budget=TokenBudget(context_window_tokens=int(before*2)+100,output_reserve_tokens=100,safety_margin_tokens=0,ordinary_ratio=.4,emergency_ratio=.98,model='test')
    out=prepare_messages_for_send(state,meter=meter,budget=budget,tools=None,enable_ordinary=True,force_emergency=emergency)
    if forged:
        assert out.get('stop_reason')=='context_exhausted'
        assert 'reconciliation' in str(out)
    else:
        assert out.get('compaction_count',0)>0
        assert out.get('stop_reason')!='context_exhausted'
        assert set(out.get('compacted_evidence_ids',[])) <= ids
        assert out['token_budget_trace']['tier']==('emergency' if emergency else 'ordinary')
        assert 'compaction needs evidence reconciliation' not in str(out)

@pytest.mark.parametrize('complex_data',[True,False])
def test_numpy_solution_contract(complex_data):
    import numpy as np
    class Sol:
        units_sweeps={'Freq':'MHz'}
        def get_expression_data(self,expression,formula):
            if expression.startswith('S('):
                assert complex_data
                return np.array([1000,2000,3000]), np.array([.1,.01,.2] if formula=='real' else [.2,.03,.1])
            return np.array([1000,2000,3000]), np.array([-5,-15,-8])
    def get(**kwargs):
        if kwargs['expressions'][0].startswith('S(') and not complex_data:return False
        return Sol()
    out=_export_s11_via_solution_data(SimpleNamespace(post=SimpleNamespace(get_solution_data=get)),setup_name='Setup1',sweep_candidates=['Sweep1'],port_order=['Port1'],reference_impedance_ohm=50)
    assert out['ok'] and out['sweep_completed']
    assert out['frequencies_ghz']==[1,2,3]
    assert out['phase_available'] is complex_data
    if complex_data:
        assert out['format']=='antenna_agent.sparam_v1'
        assert out['s_ri'][0][0][0]==[.1,.2]
    else:
        assert out['format']=='antenna_agent.s11_mag_db_v1'
        assert out['s_ri'] is None


def reopen_fixture():
    plan={'entities':[{'id':'sheet','size':{'x':1,'y':2},'origin':{'x':0,'y':0,'z':0},'material':'pec'}],
          'ports':[{'name':'P','entity_ref':'sheet','impedance_ohm':50,'integration_line':'x'}],
          'boundaries':[{'id':'rad','type':'Radiation','entity_ref':'sheet'}]}
    reopen={'objects':[{'plan_id':'sheet',**plan['entities'][0]}], 'ports':copy.deepcopy(plan['ports']), 'boundaries':copy.deepcopy(plan['boundaries'])}
    return plan,reopen

@pytest.mark.parametrize('mutation', ['port','boundary','thickness','line'])
def test_reopen_contradictions_fail(mutation):
    plan,reopen=reopen_fixture()
    if mutation=='port':reopen['ports'][0]['entity_ref']='other'
    if mutation=='boundary':reopen['boundaries'][0]['entity_ref']='other'
    if mutation=='thickness':reopen['objects'][0]['size']={"x":1,"y":2,"z":3}
    if mutation=='line':reopen['ports'][0]['integration_line']=[[0,0,0],[0,2,0]]
    out=compare_reopen_to_plan(plan,reopen)
    assert not out['ok'] and out['errors']

@pytest.mark.parametrize('field',['entity_ref','impedance_ohm','integration_line','material'])
def test_reopen_unknown_is_partial(field):
    plan,reopen=reopen_fixture()
    if field=='material':reopen['objects'][0].pop(field)
    else:reopen['ports'][0][field]='unknown'
    out=compare_reopen_to_plan(plan,reopen)
    assert not out['ok'] and out['partial'] and out['unknowns']

@pytest.fixture
def batch():
    script=Path(__file__).resolve().parents[2]/'十篇论文测试工作区/scripts/batch_10paper_runner.py'
    if not script.exists():pytest.skip('external batch workspace absent')
    spec=importlib.util.spec_from_file_location('p0_batch',script);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

@pytest.mark.parametrize('mode',['valid','expired','hash','replay'])
def test_execution_approval_consumption(tmp_path,batch,mode,monkeypatch):
    import antenna_agent.security.approval as a
    from antenna_agent.hashing import sha256_json
    from datetime import datetime,timedelta,timezone
    spec={'work_copy_rel':'hfss_projects/test.aedt','action_id':'run'}
    a.issue_approval('submit_live_solve',workspace=tmp_path,target=spec['work_copy_rel'],reason='test',content_hash=sha256_json(spec,compact=True))
    if mode=='hash':spec['action_id']='tampered'
    if mode=='expired':
        class Future(datetime):
            @classmethod
            def now(cls,tz=None):return datetime.now(tz)+timedelta(days=2)
        monkeypatch.setattr(a,'datetime',Future)
    calls=[]
    def submit(**kwargs):calls.append(kwargs);return {'ok':True}
    out=batch._consume_and_submit(tmp_path,spec,submit=submit,timeout_seconds=1)
    assert out['ok'] is (mode in {'valid','replay'})
    assert len(calls)==(1 if out['ok'] else 0)
    if mode=='replay':
        out=batch._consume_and_submit(tmp_path,spec,submit=submit,timeout_seconds=1)
        assert not out['ok'] and len(calls)==1


def test_batch_single_point_no_bandwidth(batch):
    out=batch._metrics_from_export({'frequencies_ghz':[2,2],'s11_db':[-20,-20],'sweep_name':'LastAdaptive'},f0=2,fmin=1,fmax=3)
    assert out['bw_10db_ghz'] is None and out['resonant_freq_ghz'] is None
    assert out['single_point_fallback'] and not out['sweep_completed']


def test_batch_bandwidth_interpolates_connected_interval(batch):
    out=batch._metrics_from_export({'frequencies_ghz':[1,2,3,4,5],'s11_db':[-5,-15,-20,-15,-5],'sweep_name':'Sweep1'},f0=3,fmin=1,fmax=5)
    assert out['bw_10db_ghz']==3 and out['band_10db_ghz']==[1.5,4.5]


def test_batch_counts_dedupe_reject_and_chinese(batch):
    good={'q':1,'ok':True,'answer':'text','model':'live','answer_status':'answered','citations':[{'evidence_id':'e'}],'evidence_verified':True}
    bad={**good,'q':2,'stop_reason':'citation_rejected'}
    sim={**good,'q':3,'label':'Cursor 子代理模拟（接管）'}
    out=batch.summarize_questions([good,good,bad,sim])
    assert [out[k] for k in ('live_nonempty','live_citation_accepted','evidence_verified','simulated','q_pass')]==[2,1,1,1,1]

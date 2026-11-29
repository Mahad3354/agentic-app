import json
from unittest.mock import Mock
from chat_service import ChatService, FALLBACK, RATE, ERROR
from chat_adapters import demo_retrieve
from document_registry import DemoIndex, Document

def setup_service():
    backend = DemoIndex()
    backend.ingest(Document('a','networks.pdf',2,('UDP is connectionless.', 'TCP uses acknowledgments.'),(1,2)))
    backend.ingest(Document('b','graphics.pdf',1,('Rasterization converts geometry into pixels.',),(1,)))
    generate = Mock(return_value=json.dumps({'answer':'UDP is connectionless.','source_ids':[1]}))
    summarize = Mock(return_value='Summary of notes.')
    retrieve = Mock(side_effect=lambda q,d: demo_retrieve(backend,q,d))
    return ChatService(retrieve,generate,summarize),retrieve,generate,summarize

def test_answer_sources():
    s,r,g,_=setup_service()
    reply=s.ask('What is UDP?')
    assert reply.text=='UDP is connectionless.' and reply.sources==(('networks.pdf',1),)
    assert 'ONLY' in g.call_args.args[0]

def test_scope():
    s,r,g,_=setup_service()
    assert s.ask('UDP','b').text==FALLBACK
    r.assert_called_once_with('UDP','b')
    g.assert_not_called()

def test_second_document():
    s,r,g,_=setup_service()
    g.return_value='{"answer":"Geometry becomes pixels.","source_ids":[1]}'
    assert s.ask('Rasterization','b').sources==(('graphics.pdf',1),)

def test_unrelated():
    s,r,g,_=setup_service()
    assert s.ask('Who invented chocolate?').text==FALLBACK
    g.assert_not_called()

def test_model_fallback():
    s,r,g,_=setup_service()
    g.return_value=json.dumps({'answer':FALLBACK,'source_ids':[]})
    assert s.ask('UDP').text==FALLBACK

def test_bad_citation():
    s,r,g,_=setup_service()
    g.return_value='{"answer":"Unsupported","source_ids":[99]}'
    assert s.ask('UDP').text==FALLBACK

def test_rate_recovery():
    s,r,g,_=setup_service()
    g.side_effect=RuntimeError('429')
    assert s.ask('UDP').text==RATE
    g.side_effect=None
    assert s.ask('UDP').status=='ok'

def test_retrieval_rate():
    s,r,g,_=setup_service();r.side_effect=RuntimeError('RESOURCE_EXHAUSTED')
    assert s.ask('UDP').text==RATE

def test_summary():
    s,r,g,m=setup_service()
    assert s.summary('a').text=='Summary of notes.'
    m.assert_called_once_with('a')
    assert s.summary(None).status=='error'
    m.side_effect=RuntimeError('429')
    assert s.summary('a').text==RATE

def test_secret_not_rendered():
    s,r,g,_=setup_service();g.side_effect=RuntimeError('private-key-example')
    assert s.ask('UDP').text==ERROR

def test_summary_agent_rate_message():
    from summarizer_agent.agent import RATE_MESSAGE
    s,r,g,m=setup_service()
    m.return_value=RATE_MESSAGE
    reply=s.summary('a')
    assert reply.text==RATE and reply.status=='rate_limit'

def test_summary_mentioning_rate_limit_is_not_error():
    s,r,g,m=setup_service()
    m.return_value='The lab explains how a server is rate limited by a token bucket.'
    assert s.summary('a').status=='ok'

def test_unrelated_with_matching_word_uses_model_fallback():
    s,r,g,_=setup_service()
    g.return_value=json.dumps({'answer':FALLBACK,'source_ids':[]})
    reply=s.ask('Is UDP used for baking cakes?')
    assert reply.text==FALLBACK and reply.status=='not_found'

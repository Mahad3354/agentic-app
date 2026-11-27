"updated"
from unittest.mock import Mock
from summarizer_agent.agent import SummarizerAgent, RATE_MESSAGE

SUMMARY = 'Overview: ' + 'Source material explains the main concept and its practical applications. ' * 15 + '\nKey points:\n- Main concept\n- Practical applications'

def test_document(tmp_path):
    api = Mock(return_value=SUMMARY)
    agent = SummarizerAgent(api, cache_dir=tmp_path)
    output = agent.summarize_document('doc', ['source text'])
    assert 150 <= len(output.split()) <= 250
    assert 'Key points' in output
    assert 'ONLY the supplied text' in api.call_args.args[0]
    assert api.call_count == 1

def test_cache(tmp_path):
    api = Mock(return_value=SUMMARY)
    for _ in range(2):
        assert SummarizerAgent(api, cache_dir=tmp_path).summarize_document('doc', ['same']) == SUMMARY
    assert api.call_count == 1
    SummarizerAgent(api, cache_dir=tmp_path).summarize_document('doc', ['changed'])
    assert api.call_count == 2

def test_map_reduce(tmp_path):
    api = Mock(return_value=SUMMARY)
    agent = SummarizerAgent(api, cache_dir=tmp_path, group_chars=10)
    assert agent.summarize_document('long', ['x'*100]) == SUMMARY
    assert api.call_count == 5
    assert 'Combine these partial summaries' in api.call_args.args[0]


def test_topic(tmp_path):
    api = Mock(return_value=SUMMARY)

    retrieve = Mock(return_value=[
        {
            'text': 'fact one',
            'page': 3,
            'document_name': 'Networks.pdf'
        },
        {
            'text': 'fact two',
            'page': 1,
            'document_name': 'Networks.pdf'
        }
    ])

    agent = SummarizerAgent(api, retrieve, tmp_path)

    result = agent.summarize_topic('networks')

    assert result.endswith(
        'Source pages: Networks.pdf - Page 1, Networks.pdf - Page 3'
    )

    retrieve.assert_called_once_with('networks')
    api.assert_called_once()

def test_rate_limit(tmp_path):
    api = Mock(side_effect=RuntimeError('429 RESOURCE_EXHAUSTED'))
    agent = SummarizerAgent(api, lambda q: [{'text':'fact','page':1}], tmp_path)
    assert agent.summarize_document('doc', ['text']) == RATE_MESSAGE
    assert agent.summarize_topic('topic') == RATE_MESSAGE
    assert not list(tmp_path.iterdir())

def test_empty(tmp_path):
    api = Mock()
    agent = SummarizerAgent(api, lambda q: [], tmp_path)
    assert 'No source' in agent.summarize_document('doc', [])
    assert 'No relevant' in agent.summarize_topic('topic')
    api.assert_not_called()

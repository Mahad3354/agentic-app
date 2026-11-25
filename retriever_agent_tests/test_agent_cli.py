"""CLI and calibration tool tests (mocked embeddings)."""

from fakes_agent import FakeLibrary, KeywordEmbedder
from retriever_agent import RetrieverAgent, calibrate, cli
from retriever_agent.calibrate import suggest_threshold


def test_cli_prints_top3_with_document_page_score(agent, capsys):
    assert cli.main(["How does the TCP three-way handshake work?"], agent=agent) == 0
    out = capsys.readouterr().out
    assert "Searched: all documents" in out
    assert "1. Computer Networks.pdf  page 1  score " in out and out.count(" score ") == 3


def test_cli_filter(agent, capsys):
    assert cli.main(["sliding window", "--doc", "Data Structures.pdf"], agent=agent) == 0
    out = capsys.readouterr().out
    assert "Computer Networks.pdf" not in out.split("Searched:")[1].split("\n", 1)[1]
    assert "1. Data Structures.pdf  page 5" in out


def test_cli_no_relevant_content_exit_2(agent, capsys):
    assert cli.main(["good biryani recipe"], agent=agent) == 2
    assert "no relevant content found (best score" in capsys.readouterr().out


def test_cli_unknown_document_is_one_error_line(agent, capsys):
    assert cli.main(["tcp", "--doc", "Nope.pdf"], agent=agent) == 1
    err = capsys.readouterr().err
    assert err.startswith("ERROR: Document 'Nope.pdf' is not in the library") and "Traceback" not in err


def test_suggest_threshold():
    assert suggest_threshold([0.71, 0.66], [0.41, 0.52]) == (0.59, "Related questions scored >= 0.6600, unrelated <= 0.5200.")
    value, note = suggest_threshold([0.5], [0.6])
    assert value is None and "overlap" in note
    assert suggest_threshold([], [0.1])[0] is None


def test_calibrate_main(agent, capsys):
    code = calibrate.main(["--related", "tcp three-way handshake", "--related", "hash table collisions",
                           "--unrelated", "biryani recipe"], agent=agent)
    out = capsys.readouterr().out
    assert code == 0 and "Suggested: RETRIEVER_MIN_SCORE=" in out


def test_calibrate_empty_library_is_a_clear_error(capsys):
    empty = RetrieverAgent(FakeLibrary([]), KeywordEmbedder(), min_score=-1.0)
    assert calibrate.main(["--related", "a", "--unrelated", "b"], agent=empty) == 1
    assert capsys.readouterr().err.startswith("ERROR: The library is empty")

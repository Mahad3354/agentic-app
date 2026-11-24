"""CLI tests - ingest / list, output and exit codes (mocked pipeline)."""

from multi_ingest import cli
from multi_ingest.library import INDEX_FILE


def run(args, library_dir, pipeline, capsys):
    code = cli.main([*args, "--library", str(library_dir)], pipeline=pipeline)
    out = capsys.readouterr()
    return code, out.out, out.err


def test_ingest_prints_one_line_per_file(course_pdfs, bad_files, library_dir, fake_pipeline, capsys):
    code, out, _ = run(["ingest", str(course_pdfs.algorithms), str(bad_files / "notes.txt"), str(course_pdfs.networks)],
                       library_dir, fake_pipeline, capsys)
    assert code == 1  # not every file made it in
    assert "ingested   algorithms.pdf" in out and "ingested   networks.pdf" in out
    assert "rejected   notes.txt" in out and "The file is not a PDF" in out
    assert "Summary: 2 ingested, 1 rejected" in out and "(2 documents," in out


def test_rerun_is_all_skipped_exit_0(course_pdfs, library_dir, fake_pipeline, capsys):
    run(["ingest", str(course_pdfs.algorithms)], library_dir, fake_pipeline, capsys)
    code, out, _ = run(["ingest", str(course_pdfs.algorithms)], library_dir, fake_pipeline, capsys)
    assert code == 0 and "skipped" in out and "| 0 API requests |" in out


def test_replace_flag(course_pdfs, library_dir, fake_pipeline, capsys):
    from fakes_multi import write_fake_pdf

    run(["ingest", str(course_pdfs.networks)], library_dir, fake_pipeline, capsys)
    write_fake_pdf(course_pdfs.networks, ["second edition: tcp handshake"])
    code, out, _ = run(["ingest", str(course_pdfs.networks), "--replace"], library_dir, fake_pipeline, capsys)
    assert code == 0 and "updated    networks.pdf" in out and "(1 documents" in out


def test_list(course_pdfs, library_dir, fake_pipeline, capsys):
    run(["ingest", str(course_pdfs.signals), str(course_pdfs.algorithms)], library_dir, fake_pipeline, capsys)
    code, out, _ = run(["list"], library_dir, fake_pipeline, capsys)
    lines = out.splitlines()
    assert code == 0 and "(2 documents" in lines[0]
    assert lines[2].lstrip().startswith("algorithms.pdf") and "20 pages" in lines[2]


def test_list_empty(library_dir, fake_pipeline, capsys):
    code, out, _ = run(["list"], library_dir, fake_pipeline, capsys)
    assert code == 0 and "is empty" in out


def test_damaged_library_is_one_error_line(course_pdfs, library_dir, fake_pipeline, capsys):
    run(["ingest", str(course_pdfs.algorithms)], library_dir, fake_pipeline, capsys)
    (library_dir / INDEX_FILE).write_bytes(b"junk")
    code, _, err = run(["list"], library_dir, fake_pipeline, capsys)
    assert code == 1 and err.startswith("ERROR: The saved library") and "Traceback" not in err


def test_warnings_are_shown(tmp_path, library_dir, fake_pipeline, capsys):
    from fakes_multi import write_fake_pdf

    long_pdf = write_fake_pdf(tmp_path / "long.pdf", [f"page {n}" for n in range(22)])
    _, out, _ = run(["ingest", str(long_pdf)], library_dir, fake_pipeline, capsys)
    assert "warning: PDF has 22 pages; only the first 20 were extracted" in out

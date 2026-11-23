"""Subtask 4 tests - the benchmark tool and local performance (mocked embeddings)."""

import time

import pytest

from multi_ingest import benchmark
from multi_ingest.benchmark import OfflineEmbedder, format_stats, run_benchmark, verdict
from multi_ingest.library import Library


def test_benchmark_3_pdfs_cold_rerun_reload(course_pdfs, library_dir, fake_pipeline):
    files = [course_pdfs.algorithms, course_pdfs.networks, course_pdfs.signals]
    stats = run_benchmark(files, fake_pipeline, library_dir)
    assert stats["cold"].count("ingested") == 3 and stats["cold"].api_calls > 0
    assert stats["rerun"].count("skipped") == 3 and stats["rerun"].api_calls == 0
    assert len(stats["reloaded"]) == sum(r.chunks for r in stats["cold"].results)
    assert verdict(stats, files) == []
    lines = format_stats(stats, files, offline=True)
    assert lines[-1] == "PASS" and any("Cold reload" in line for line in lines)


@pytest.mark.performance
def test_local_pipeline_speed_for_3_x_20_pages(course_pdfs, library_dir, fake_pipeline):
    files = [course_pdfs.algorithms, course_pdfs.networks, course_pdfs.signals]
    start = time.perf_counter()
    stats = run_benchmark(files, fake_pipeline, library_dir)
    elapsed = time.perf_counter() - start
    print(f"\n3 x 20 pages: cold {stats['cold'].seconds:.3f}s, re-run {stats['rerun'].seconds:.3f}s, "
          f"reload {stats['reload_s'] * 1000:.1f} ms (mocked embeddings)")
    assert elapsed < 5 and stats["reload_s"] < 1


def test_verdict_reports_problems(course_pdfs, bad_files, library_dir, fake_pipeline):
    files = [course_pdfs.algorithms, bad_files / "notes.txt"]
    problems = verdict(run_benchmark(files, fake_pipeline, library_dir), files)
    assert problems and "only 1 of 2" in problems[0]


def test_offline_embedder_is_deterministic():
    e = OfflineEmbedder(dim=32)
    chunks = [{"chunk_id": f"d_p1_c{i}", "page_number": 1, "text": f"text {i}"} for i in range(20)]
    out, calls = e(chunks)
    assert calls == 2 and len(out[0]["embedding"]) == 32 and e(chunks)[0] == out


def test_main_with_files(course_pdfs, fake_pipeline, capsys):
    code = benchmark.main([str(course_pdfs.algorithms), str(course_pdfs.networks)], pipeline=fake_pipeline)
    out = capsys.readouterr().out
    assert code == 0 and out.strip().endswith("PASS") and "Re-ingest" in out


def test_main_needs_files(capsys):
    assert benchmark.main([]) == 1
    assert "give up to 3 PDFs" in capsys.readouterr().err


def test_generate_sample_pdfs(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    paths = benchmark.generate_sample_pdfs(tmp_path, pages=20)
    assert len(paths) == 3
    for p in paths:
        with pymupdf.open(str(p)) as doc:
            assert doc.page_count == 20 and "lecture 1" in doc[0].get_text()


def test_benchmark_does_not_touch_the_real_library(course_pdfs, fake_pipeline, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    benchmark.main([str(course_pdfs.algorithms)], pipeline=fake_pipeline)
    assert not Library.exists(tmp_path / "data" / "library")

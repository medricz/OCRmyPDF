# SPDX-FileCopyrightText: 2022 James R. Barlow
# SPDX-FileCopyrightText: 2026 medricz
# SPDX-License-Identifier: MPL-2.0

"""Tests for the --sidecar text file output."""

from __future__ import annotations

import os
import sys

import pytest

from ocrmypdf import ExitCode
from ocrmypdf._options import OcrOptions
from ocrmypdf._validation import check_requested_output_file
from ocrmypdf.pdfinfo import PdfInfo

from .conftest import check_ocrmypdf, run_ocrmypdf_api


def test_sidecar_pagecount(resources, outpdf):
    sidecar = outpdf.with_suffix('.txt')
    check_ocrmypdf(
        resources / '3small.pdf',
        outpdf,
        '--skip-text',
        '--sidecar',
        sidecar,
        '--output-type',
        'pdf',
        '--plugin',
        'tests/plugins/tesseract_cache.py',
    )

    pdfinfo = PdfInfo(resources / '3small.pdf')
    num_pages = len(pdfinfo)

    with sidecar.open(encoding='utf-8') as f:
        ocr_text = f.read()

    # There should a formfeed between each pair of pages, so the count of
    # formfeeds is the page count less one
    assert ocr_text.count('\f') == num_pages - 1, (
        "Sidecar page count does not match PDF page count"
    )


def test_sidecar_nonempty(resources, outpdf):
    sidecar = outpdf.with_suffix('.txt')
    check_ocrmypdf(
        resources / 'ccitt.pdf',
        outpdf,
        '--sidecar',
        sidecar,
        '--output-type',
        'pdf',
        '--plugin',
        'tests/plugins/tesseract_cache.py',
    )

    with sidecar.open(encoding='utf-8') as f:
        ocr_text = f.read()
    assert 'the' in ocr_text


@pytest.mark.parametrize(
    'location', ['missing/out.txt', '.', 'x' * 300], ids=['missing', 'folder', 'long']
)
def test_sidecar_not_writable(resources, outdir, caplog, location):
    """A sidecar that cannot be written is reported before any OCR is done."""
    exitcode = run_ocrmypdf_api(
        resources / 'ccitt.pdf',
        outdir / 'out.pdf',
        '--sidecar',
        outdir / location,
        '--plugin',
        'tests/plugins/tesseract_crash.py',
    )
    assert exitcode == ExitCode.file_access_error
    assert 'Sidecar file location' in caplog.text


def test_sidecar_empty_name(resources, outpdf):
    """An empty name means no sidecar, for example from an empty shell variable."""
    check_ocrmypdf(
        resources / 'ccitt.pdf',
        outpdf,
        '--sidecar',
        '',
        '--plugin',
        'tests/plugins/tesseract_noop.py',
    )


@pytest.mark.skipif(sys.platform == 'win32', reason="needs POSIX named pipes")
def test_sidecar_named_pipe(resources, outpdf, tmp_path):
    pipe = tmp_path / 'pipe'
    os.mkfifo(pipe)
    # Without O_NONBLOCK, this waits until the pipe is opened for writing. The text
    # of this file is short, so it fits into any pipe.
    with os.fdopen(os.open(pipe, os.O_RDONLY | os.O_NONBLOCK), 'rb') as reader:
        check_ocrmypdf(
            resources / 'aspect.pdf',
            outpdf,
            '--sidecar',
            pipe,
            '--output-type',
            'pdf',
            '--plugin',
            'tests/plugins/tesseract_cache.py',
        )
        assert b'perfect circle' in reader.read()


@pytest.mark.skipif(sys.platform == 'win32', reason="needs POSIX named pipes")
def test_sidecar_broken_link_is_not_tested(tmp_path):
    """Resolving a broken link can lead to another file, which must be kept."""
    pipe = tmp_path / 'pipe'
    os.mkfifo(pipe)
    link = tmp_path / 'link'
    link.symlink_to('missing/../pipe')
    with os.fdopen(os.open(pipe, os.O_RDONLY | os.O_NONBLOCK), 'rb'):
        check_requested_output_file(
            OcrOptions(
                input_file=tmp_path / 'in.pdf',
                output_file=tmp_path / 'out.pdf',
                sidecar=link,
            )
        )
    assert pipe.is_fifo()

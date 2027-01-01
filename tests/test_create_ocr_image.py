# SPDX-FileCopyrightText: 2026 James R. Barlow
# SPDX-FileCopyrightText: 2027 medricz
# SPDX-License-Identifier: MPL-2.0

"""Tests for create_ocr_image, especially when it can avoid re-encoding."""

from __future__ import annotations

import shutil
from types import SimpleNamespace

import pikepdf
import pytest
from pikepdf import Dictionary, Name
from PIL import Image, ImageChops
from PIL.PngImagePlugin import PngInfo

from ocrmypdf._exec import unpaper
from ocrmypdf._jobcontext import PageContext, PdfContext
from ocrmypdf._options import OcrOptions, ProcessingMode
from ocrmypdf._pipeline import create_ocr_image
from ocrmypdf._pipelines import _common
from ocrmypdf.api import setup_plugin_infrastructure
from ocrmypdf.builtin_plugins.tesseract_ocr import TesseractOcrEngine
from ocrmypdf.pdfinfo import PageInfo, PdfInfo

# Pillow reads PNG text chunks but only writes the ones it is handed, so a chunk
# that survives into the OCR image proves the raster file was passed through, and
# one that disappears proves it was decoded and written back out. Unlike
# comparing inodes, this reads the same on Windows, where safe_symlink() copies.
MARKER = 'ocrmypdf-test-provenance'


def is_passed_through(path) -> bool:
    """Report whether this file is the raster itself rather than a re-encoding."""
    with Image.open(path) as im:
        return im.info.get(MARKER) == 'raster'


@pytest.fixture
def raster(tmp_path):
    """A page image of the kind rasterize() produces."""
    path = tmp_path / 'rasterize.png'
    pnginfo = PngInfo()
    pnginfo.add_text(MARKER, 'raster')
    # Black, so that a white mask rectangle is detectable.
    Image.new('RGB', (300, 400), 'black').save(
        path, dpi=(150.0, 150.0), pnginfo=pnginfo
    )
    return path


def make_context(tmp_path, *, textareas=(), mode=ProcessingMode.skip, filter_ocr_image):
    """Build the smallest context create_ocr_image needs."""
    return SimpleNamespace(
        options=SimpleNamespace(
            mode=mode,
            is_force_mode=mode
            in (ProcessingMode.force, ProcessingMode.force_ocr_no_links),
            max_ocr_image_mpixels=None,
        ),
        pageinfo=SimpleNamespace(
            images=[],
            has_vector=True,
            get_textareas=lambda visible, corrupt: iter(textareas),
        ),
        plugin_manager=SimpleNamespace(filter_ocr_image=filter_ocr_image),
        get_path=lambda name: tmp_path / name,
    )


def test_passes_the_raster_through_when_nothing_changes(tmp_path, raster):
    """No masking and no filtering means the raster already is the OCR image."""
    ctx = make_context(tmp_path, filter_ocr_image=lambda page, image: None)

    out = create_ocr_image(raster, ctx)

    assert is_passed_through(out), "should reuse the raster, not re-encode it"
    assert out.read_bytes() == raster.read_bytes()


def test_grayscale_when_only_text_or_annotations_are_in_color(tmp_path, raster):
    ctx = make_context(tmp_path, filter_ocr_image=lambda page, image: None)
    ctx.pageinfo.has_vector = False

    with Image.open(create_ocr_image(raster, ctx)) as im:
        assert im.mode == 'L'


def test_reencodes_when_a_text_area_is_masked(tmp_path, raster):
    ctx = make_context(
        tmp_path,
        textareas=[(10, 10, 50, 50)],
        mode=ProcessingMode.redo,
        filter_ocr_image=lambda page, image: None,
    )

    out = create_ocr_image(raster, ctx)

    assert not is_passed_through(out)
    with Image.open(out) as im:
        # 150 dpi means PDF points scale by 150/72, and y is measured from the
        # bottom, so the box at (10, 10, 50, 50) pt covers roughly x 21..104,
        # y 296..379 in pixels.
        assert im.getpixel((60, 340)) == (255, 255, 255), "text area not blanked"
        assert im.getpixel((200, 50)) == (0, 0, 0), "blanked outside the text area"


def test_reencodes_when_a_plugin_replaces_the_image(tmp_path, raster):
    def replace(page, image):
        return image.convert('L')

    ctx = make_context(tmp_path, filter_ocr_image=replace)

    out = create_ocr_image(raster, ctx)

    assert not is_passed_through(out)
    with Image.open(out) as im:
        assert im.mode == 'L'


def test_reencodes_when_a_plugin_reads_the_image(tmp_path, raster):
    """A filter that inspects pixels and returns the same object still decodes."""
    seen = []

    def inspect(page, image):
        seen.append(image.getpixel((0, 0)))
        return image

    ctx = make_context(tmp_path, filter_ocr_image=inspect)

    out = create_ocr_image(raster, ctx)

    assert seen, "the filter should have run"
    assert not is_passed_through(out), (
        "decoding the image means we can no longer prove the file is unchanged"
    )


@pytest.mark.parametrize('page_rotate', [0, 90])
@pytest.mark.parametrize('correction', [0, 90, 180, 270])
def test_redo_masks_visible_text_on_a_page_turned_upright(
    tmp_path, monkeypatch, page_rotate, correction
):
    """The mask turns with the page when --rotate-pages corrects its orientation."""
    # White text on black, so that the text and its white mask are both the only
    # pixels that are not black
    with pikepdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(200, 300))
        page.Rotate = page_rotate
        page.Resources = Dictionary(
            Font=Dictionary(
                F1=Dictionary(
                    Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica
                )
            )
        )
        page.Contents = pdf.make_stream(
            b'0 g 0 0 200 300 re f BT 1 g /F1 20 Tf 30 50 Td (HHHH) Tj ET'
        )
        pdf.save(tmp_path / 'in.pdf')

    options = OcrOptions(
        input_file=tmp_path / 'in.pdf',
        output_file=tmp_path / 'out.pdf',
        mode=ProcessingMode.redo,
        rotate_pages=True,
        rasterizer='pypdfium',
    )
    pdfinfo = PdfInfo(tmp_path / 'in.pdf', detailed_analysis=True, max_workers=1)
    context = PdfContext(
        options, tmp_path, tmp_path / 'in.pdf', pdfinfo, setup_plugin_infrastructure([])
    )
    monkeypatch.setattr(
        _common, 'get_orientation_correction', lambda preview, page_context: correction
    )

    page_context = PageContext(context, 0)
    images = _common.process_page(page_context)

    with (
        Image.open(page_context.get_path('rasterize.png')) as before,
        Image.open(images.ocr_image) as after,
    ):
        text = before.convert('L').getbbox()
        mask = after.convert('L').getbbox()
        five_points = 5 / 72 * after.info['dpi'][0]
    assert mask == pytest.approx(text, abs=five_points)


@pytest.fixture
def scan_with_drawing(tmp_path):
    """Make a page with a 1-bit scan below the given drawing."""

    def make(drawing: bytes, name: str, **options) -> PageContext:
        scan = Image.new('1', (300, 400), 1)
        for y in range(200, 350, 10):
            scan.paste(0, (50, y, 250, y + 3))
        workdir = tmp_path / name
        workdir.mkdir()
        # The page is a little narrower than the scan at 100 dpi, as if its size
        # had been rounded
        with pikepdf.new() as pdf:
            page = pdf.add_blank_page(page_size=(215.6, 288))
            image = pdf.make_stream(
                scan.tobytes(),
                Type=Name.XObject,
                Subtype=Name.Image,
                Width=300,
                Height=400,
                BitsPerComponent=1,
                ColorSpace=Name.DeviceGray,
            )
            gradient = Dictionary(
                ShadingType=2,
                ColorSpace=Name.DeviceRGB,
                Coords=[0, 0, 215.6, 0],
                Function=Dictionary(
                    FunctionType=2, Domain=[0, 1], C0=[1, 0.5, 0], C1=[0, 0.4, 1], N=1
                ),
            )
            page.Resources = Dictionary(
                XObject=Dictionary(Im0=image), Shading=Dictionary(Sh1=gradient)
            )
            page.Contents = pdf.make_stream(
                b'q 215.6 0 0 288 0 0 cm /Im0 Do Q ' + drawing
            )
            pdf.save(workdir / 'in.pdf')
        context = PdfContext(
            OcrOptions(
                input_file=workdir / 'in.pdf',
                output_file=workdir / 'out.pdf',
                mode=ProcessingMode.force,
                **options,
            ),
            workdir,
            workdir / 'in.pdf',
            PdfInfo(workdir / 'in.pdf', max_workers=1),
            setup_plugin_infrastructure([]),
        )
        return PageContext(context, 0)

    return make


@pytest.mark.parametrize('rasterizer', ['pypdfium', 'ghostscript'])
@pytest.mark.parametrize('deskew', [False, True])
def test_gradient_keeps_its_color_but_ocr_image_stays_the_same(
    scan_with_drawing, monkeypatch, rasterizer, deskew
):
    measured = []

    def get_deskew(input_file, _options):
        with Image.open(input_file) as im:
            measured.append(im.mode)
        return 3.0

    monkeypatch.setattr(TesseractOcrEngine, 'get_deskew', staticmethod(get_deskew))
    drawing = b'q 20 200 170 70 re W n /Sh1 sh Q'
    options = dict(rasterizer=rasterizer, deskew=deskew)
    images = _common.make_intermediate_images(
        scan_with_drawing(drawing, 'gradient', **options), 0
    )
    # A second measurement could fail and give another angle
    assert measured == (['1'] if deskew else [])
    monkeypatch.setattr(PageInfo, 'has_shading', False, raising=False)
    expected = _common.make_intermediate_images(
        scan_with_drawing(drawing, 'ignored', **options), 0
    )

    with (
        Image.open(images.visible_image) as visible,
        Image.open(images.ocr_image) as ocr,
        Image.open(expected.ocr_image) as expected_ocr,
    ):
        assert visible.mode == 'RGB'
        red, _green, blue = visible.getpixel((60, 75))
        assert red > blue
        assert ocr.mode == expected_ocr.mode == '1'
        assert ocr.size == expected_ocr.size
        assert ocr.info['dpi'] == expected_ocr.info['dpi']
        assert not ImageChops.logical_xor(ocr, expected_ocr).getbbox()
        # Both are turned by the same angle
        below_gradient = (0, 160, 300, 400)
        lines, ocr_lines = (
            im.crop(below_gradient).convert('L').point(lambda p: p < 128).getbbox()
            for im in (visible, ocr)
        )
        assert lines == pytest.approx(ocr_lines, abs=2)


@pytest.mark.parametrize(
    ('options', 'too_large'),
    [
        ({'deskew': True}, False),
        ({'clean_final': True}, False),
        ({'clean_final': True, 'unpaper_args': '--layout single'}, True),
    ],
    ids=['deskew', 'clean_final', 'cleaning_skipped'],
)
def test_remove_vectors_keeps_visible_vectors(
    scan_with_drawing, monkeypatch, options, too_large
):
    """The images for OCR and for the page must not overwrite each other."""
    monkeypatch.setattr(
        unpaper,
        'clean',
        lambda image, output, **kwargs: (
            image if too_large else shutil.copyfile(image, output)
        ),
    )
    page_context = scan_with_drawing(
        b'1 0 0 rg 20 200 170 70 re f', 'red', remove_vectors=True, **options
    )
    images = _common.make_intermediate_images(page_context, 0)
    with Image.open(images.visible_image) as im:
        assert im.getpixel((im.width // 2, im.height // 5)) == (255, 0, 0)
    with Image.open(images.ocr_image) as im:
        im = im.convert('RGB')
        assert im.getpixel((im.width // 2, im.height // 5)) == (255, 255, 255)


@pytest.mark.parametrize(
    ('drawing', 'remove_vectors'),
    [
        (b'q 20 200 170 70 re W n /Sh1 sh Q', False),
        (b'1 0 0 rg 20 200 170 70 re f', True),
    ],
    ids=['gradient', 'vectors'],
)
def test_same_image_if_unpaper_may_move_the_text(
    scan_with_drawing, monkeypatch, drawing, remove_vectors
):
    """OCR decides what the shared image looks like, or it could lose words."""
    monkeypatch.setattr(
        unpaper, 'clean', lambda image, output, **kwargs: shutil.copyfile(image, output)
    )
    page_context = scan_with_drawing(
        drawing,
        'custom',
        clean_final=True,
        unpaper_args='--layout single',
        remove_vectors=remove_vectors,
    )
    images = _common.make_intermediate_images(page_context, 0)
    assert images.ocr_image == images.visible_image
    with Image.open(images.visible_image) as im:
        im = im.convert('RGB')
        assert im.getpixel((im.width // 5, im.height // 5)) == (255, 255, 255)

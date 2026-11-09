import os

from ocr.semantic import TypographyCache
from schemas.typography import TypographyAnalysis


def test_typography_cache_reuses_identical_content_from_a_new_run(tmp_path):
    cache = TypographyCache(tmp_path / 'cache')
    first = tmp_path / 'first.jpg'
    second = tmp_path / 'second.jpg'
    first.write_bytes(b'identical-frame')
    second.write_bytes(first.read_bytes())
    box, model = (.1, .2, .3, .4), {'model_id': 'local', 'digest': 'one'}
    cache.set(first, box, 'TITLE', model, TypographyAnalysis(role='title', confidence=.9))
    assert cache.get(second, box, 'TITLE', model).role == 'title'
    assert cache.get(second, box, 'DIFFERENT', model) is None
    assert cache.get(second, box, 'TITLE', {**model, 'digest': 'two'}) is None


def test_typography_cache_rejects_same_size_content_replacement(tmp_path):
    cache = TypographyCache(tmp_path / 'cache')
    image = tmp_path / 'frame.jpg'
    image.write_bytes(b'first-frame')
    stat = image.stat()
    box, model = (.1, .2, .3, .4), {'model_id': 'local'}
    cache.set(image, box, 'TITLE', model, TypographyAnalysis(role='title', confidence=.9))
    image.write_bytes(b'other-frame')
    os.utime(image, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert cache.get(image, box, 'TITLE', model) is None

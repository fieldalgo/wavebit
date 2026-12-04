"""Source-page backlinks reach both public aliases and implementation names."""
from html.parser import HTMLParser
from pathlib import Path
import subprocess
import sys
from urllib.parse import unquote, urlsplit

import pytest


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.backlinks = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if 'id' in attrs:
            self.ids.append(attrs['id'])
        if tag == 'a' and 'viewcode-back' in attrs.get('class', '').split():
            self.backlinks.append(attrs['href'])


@pytest.mark.parametrize('parallel', [1, 2])
@pytest.mark.parametrize('markup', ['rst', 'myst'])
def test_source_backlinks_resolve_public_aliases(tmp_path, parallel, markup):
    pytest.importorskip('sphinx')
    if markup == 'myst':
        pytest.importorskip('myst_parser')
    from sphinx.util.parallel import parallel_available
    if parallel > 1 and not parallel_available:
        pytest.skip('Sphinx parallel HTML builds require POSIX process forking')
    source = tmp_path / 'source'
    source.mkdir()
    package = source / 'viewcode_fixture'
    package.mkdir()
    (package / '__init__.py').write_text('from .engine import Exported\n', encoding='utf-8')
    (package / 'engine.py').write_text(
        'class Canonical:\n'
        '    """An object documented at its implementation name."""\n\n'
        'class Exported:\n'
        '    """An object documented at its public import."""\n'
        '    def evaluate(self):\n'
        '        """A method exposed through the same public alias."""\n'
        '        return 1\n\n'
        'class Historical:\n'
        '    """A source-linked object omitted from the API index."""\n', encoding='utf-8')
    extension = Path(__file__).resolve().parents[2] / 'docs' / '_ext'
    extensions = ['sphinx.ext.autodoc', 'wavebit_viewcode']
    if markup == 'myst':
        extensions.append('myst_parser')
    (source / 'conf.py').write_text(
        'import sys\n'
        f'sys.path[:0] = [{str(source)!r}, {str(extension)!r}]\n'
        f'extensions = {extensions!r}\n'
        "master_doc = 'index'\n", encoding='utf-8')
    (source / 'index.rst').write_text(
        'API\n===\n\n.. toctree::\n\n   internal\n   public\n', encoding='utf-8')
    declarations = {
        'Internal': '.. autoclass:: viewcode_fixture.engine.Canonical\n\n'
                    '.. autoclass:: viewcode_fixture.engine.Historical\n   :no-index:\n',
        'Public': '.. autoclass:: viewcode_fixture.Exported\n   :members:\n',
    }
    for title, declaration in declarations.items():
        if markup == 'myst':
            text = f'# {title}\n\n```{{eval-rst}}\n{declaration}```\n'
            suffix = 'md'
        else:
            text = f'{title}\n{"=" * len(title)}\n\n{declaration}'
            suffix = 'rst'
        (source / f'{title.lower()}.{suffix}').write_text(text, encoding='utf-8')
    output = tmp_path / 'html'
    built = subprocess.run(
        [sys.executable, '-m', 'sphinx', '-W', '-b', 'html', '-j', str(parallel),
         str(source), str(output)], capture_output=True, text=True, encoding='utf-8')
    assert built.returncode == 0, built.stdout + built.stderr
    pages = {}
    for path in output.rglob('*.html'):
        parsed = _Links()
        parsed.feed(path.read_text(encoding='utf-8'))
        assert len(parsed.ids) == len(set(parsed.ids)), path
        pages[path.resolve()] = parsed
    source_page = output / '_modules' / 'viewcode_fixture' / 'engine.html'
    backlinks = pages[source_page.resolve()].backlinks
    assert len(backlinks) == 4
    for href in backlinks:
        target = urlsplit(href)
        page = (source_page.parent / unquote(target.path)).resolve()
        assert unquote(target.fragment) in pages[page].ids, href
    assert 'viewcode_fixture.Exported' in pages[(output / 'public.html').resolve()].ids
    assert 'viewcode_fixture.engine.Canonical' in pages[(output / 'internal.html').resolve()].ids

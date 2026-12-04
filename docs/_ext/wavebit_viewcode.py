"""Give viewcode backlinks an anchor when objects are documented through aliases.

Sphinx records one reference-module name per source module, even when that module's
objects are documented under several public imports. Its source page then builds
every ``[docs]`` target from that one name. Keep the public API IDs and add the
expected backlink ID to the corresponding signature. Resolve after reading all
pages so parallel readers use the merged viewcode module table.
"""
from docutils import nodes
from sphinx import addnodes
from sphinx.ext.viewcode import viewcode_anchor


def _remember_source(app, doctree):
    for anchor in doctree.findall(viewcode_anchor):
        anchor.parent['wavebit_viewcode_source'] = (
            anchor['reftarget'].removeprefix('_modules/').replace('/', '.'),
            anchor['refid'],
        )


def _backlink_anchors(app, doctree, docname):
    modules = getattr(app.env, '_viewcode_modules', {})
    # MyST's embedded reStructuredText retains IDs on the nodes without adding
    # every one to document.ids. Read the nodes to avoid emitting duplicate IDs.
    known_ids = {id for node in doctree.findall(nodes.Element) for id in node.get('ids', [])}
    for signature in doctree.findall(addnodes.desc_signature):
        source = signature.get('wavebit_viewcode_source')
        if source is None:
            continue
        module, name = source
        entry = modules.get(module)
        if not entry or entry[2].get(name) != docname:
            continue
        anchor = entry[3] + '.' + name
        if anchor not in known_ids:
            signature['ids'].append(anchor)
            doctree.set_id(signature)
            known_ids.add(anchor)


def setup(app):
    app.setup_extension('sphinx.ext.viewcode')
    # viewcode creates its source nodes at the default priority, 500.
    app.connect('doctree-read', _remember_source, priority=600)
    app.connect('doctree-resolved', _backlink_anchors)
    return {'version': '1', 'parallel_read_safe': True, 'parallel_write_safe': True}

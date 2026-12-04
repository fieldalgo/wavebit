# Documentation extensions

| Extension | Question it answers |
| --- | --- |
| `wavebit_i18n.py` | How do Korean builds select translated chapters and assets and label untranslated pages? |
| `wavebit_pycode.py` | How can Sphinx read source containing an unpacked dictionary in a decorator argument? |
| `wavebit_viewcode.py` | How do source-page backlinks reach API objects documented through public aliases? |

`wavebit_i18n.py` overlays complete Korean Markdown chapters, selects localized teaching assets and labels untranslated pages. It does not translate text or execute numerical examples.

`wavebit_pycode.py` works around a Sphinx source-analyzer failure on a `**`-unpacked dict in a decorator argument, which otherwise leaves `wavebit.observations.contracts` listed in the module index without a `[source]` page. It patches nothing once Sphinx unparses the construct itself.

`wavebit_viewcode.py` keeps public API anchors and adds the alias anchors that Sphinx's
source-page backlinks expect. It resolves them after the parallel readers' source
tables are merged; it does not change the documented names or rewrite source HTML.

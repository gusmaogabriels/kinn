"""Documentation-only build. Do not import JAX or execute numerical examples."""
project = 'kinn'
author = 'Gabriel S. Gusmão'
copyright = '2026, kinn contributors'
extensions = ['myst_parser', 'sphinx.ext.mathjax']
myst_enable_extensions = ['dollarmath', 'colon_fence']
myst_heading_anchors = 3
math_numfig = True
numfig = True
html_theme = 'sphinx_rtd_theme'
html_theme_options = {'navigation_depth': 3, 'collapse_navigation': False, 'logo_only': True}
html_static_path = ['_static']
templates_path = ['_templates']
html_css_files = ['scientific.css', 'navigation.css', 'decay-refinement.css', 'playground-layout.css']
html_js_files = ['navigation.js', 'kinetics.js', 'playground-export.js']
html_title = 'kinn manual'

html_show_sourcelink = True
html_context = {'display_github': False}
exclude_patterns = []
mathjax_path = 'https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-mml-chtml.js'
mathjax3_config = {
    'tex': {'tags': 'ams', 'useLabelIds': True},
}
rst_prolog = ''


version = release = '1.0'
html_logo = '_static/kinns-logo.svg'

html_baseurl = "https://gusmaogabriels.github.io/kinn/docs/1.0/"

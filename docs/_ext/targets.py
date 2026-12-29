"""Where the pages about functions and labels are, for links that extensions draw."""

from __future__ import annotations

from sphinx.application import Sphinx


def addresses(
    app: Sphinx, docname: str, *, function: str | None = None, ref: str | None = None
) -> list[str]:
    """Addresses, relative to *docname*, of a function of nx_backbone or a label.

    One address if all is well, none if it is not documented.
    """
    if function:
        found = [
            (entry.docname, entry.node_id)
            for full, entry in app.env.domains["py"].objects.items()
            if full.startswith("nx_backbone.") and full.split(".")[-1] == function
        ]
    else:
        place = app.env.domains["std"].anonlabels.get(ref)
        found = [place[:2]] if place else []
    return [
        f"{app.builder.get_relative_uri(docname, page)}#{anchor}"
        for page, anchor in found
    ]

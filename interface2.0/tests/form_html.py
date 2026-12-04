"""Reads a rendered HTML form the way a browser does (stdlib only), for tests that submit the real form."""

from html.parser import HTMLParser
from typing import Any, Dict, List, Optional, Tuple


class _FormParser(HTMLParser):
    """Collects the controls of the first form whose hx-post (or action) ends with `target`."""

    def __init__(self, target: str):
        super().__init__(convert_charrefs=True)
        self.target = target
        self.inside = False
        self.form: Optional[Dict[str, Any]] = None
        self._select: Optional[Dict[str, Any]] = None

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        a = {k: ("" if v is None else v) for k, v in attrs}
        if tag == "form" and self.form is None:
            url = a.get("hx-post") or a.get("action") or ""
            if url.endswith(self.target):
                self.inside = True
                self.form = {"url": url, "attrs": a, "inputs": [], "selects": []}
            return
        if not self.inside or self.form is None:
            return
        if tag == "input":
            self.form["inputs"].append(a)
        elif tag == "select":
            self._select = {"attrs": a, "options": []}
            self.form["selects"].append(self._select)
        elif tag == "option" and self._select is not None:
            self._select["options"].append(a)

    def handle_endtag(self, tag: str) -> None:
        if tag == "form" and self.inside:
            self.inside = False
        elif tag == "select":
            self._select = None


def parse_form(html_text: str, target: str) -> Dict[str, Any]:
    """The form posting to `target`: {'url', 'attrs', 'inputs', 'selects'}. Fails if there is none."""
    parser = _FormParser(target)
    parser.feed(html_text)
    assert parser.form is not None, f"No form posting to {target!r} in the HTML"
    return parser.form


def submitted_fields(form: Dict[str, Any]) -> List[Tuple[str, str]]:
    """The (name, value) pairs a browser sends for the form as rendered."""
    fields: List[Tuple[str, str]] = []
    for a in form["inputs"]:
        name = a.get("name")
        if not name or "disabled" in a:
            continue
        kind = a.get("type", "text")
        if kind in ("radio", "checkbox"):
            if "checked" in a:
                fields.append((name, a.get("value", "on")))
        else:
            fields.append((name, a.get("value", "")))
    for sel in form["selects"]:
        name = sel["attrs"].get("name")
        if not name or not sel["options"] or "disabled" in sel["attrs"]:
            continue
        chosen = [o for o in sel["options"] if "selected" in o] or sel["options"][:1]
        fields.append((name, chosen[0].get("value", "")))
    return fields


def with_values(fields: List[Tuple[str, str]], **changes: Any) -> List[Tuple[str, str]]:
    """
    The fields with some changed, as a user would: a value replaces the field's value
    (adding the field if it is absent, like ticking a box or a radio), None removes it
    (unticking a box), and a list sends one field per item (several ticked boxes).
    """
    kept = [(n, v) for n, v in fields if n not in changes]
    for name, value in changes.items():
        if value is None:
            continue
        for item in value if isinstance(value, list) else [value]:
            kept.append((name, str(item)))
    return kept


def number_input_problem(attrs: Dict[str, str], value: Optional[str] = None) -> Optional[str]:
    """
    Why a browser calls a number input's value invalid (None when it is valid): below min,
    above max, or off the step grid. The grid starts at min (or 0) and steps by `step`
    (1 when the attribute is absent; none when it is "any").
    """
    raw = attrs.get("value", "") if value is None else value
    if raw == "":
        return None
    number = float(raw)
    low = float(attrs["min"]) if attrs.get("min") not in (None, "") else None
    high = float(attrs["max"]) if attrs.get("max") not in (None, "") else None
    if low is not None and number < low:
        return f"{raw} is below min {attrs['min']}"
    if high is not None and number > high:
        return f"{raw} is above max {attrs['max']}"
    step = attrs.get("step", "1")
    if step != "any":
        offset = (number - (low or 0.0)) / float(step)
        if abs(offset - round(offset)) > 1e-9:
            return f"{raw} is not on the step grid (min {attrs.get('min', '0')}, step {step})"
    return None


def invalid_number_inputs(form: Dict[str, Any]) -> List[str]:
    """Every number input of the form whose rendered value a browser would refuse."""
    problems = []
    for a in form["inputs"]:
        if a.get("type") == "number":
            problem = number_input_problem(a)
            if problem:
                problems.append(f"{a.get('name')}: {problem}")
    return problems

"""
Any Lambda container gives the same result.

A Lambda function runs in several containers that share no memory. These tests drive one
browser (one cookie jar) against two separate app instances, alternating between them, and
then against a third that has just started. Only S3 is shared, as in AWS.
"""

import json
import re

import pytest
from fake_aws import FakeS3
from fakes import FakeBacktestInvoker, sample_wrds_result
from fastapi.testclient import TestClient

from fl_web import catalog, ui_state
from fl_web.login import LoginGate
from fl_web.main import create_app
from fl_web.run_store import S3RunStore
from fl_web.storage import RESULTS_DIR, ReadOnlyS3Store

BUCKET = "test-bucket"
PREFIX = "factor-lake-data"
SAVED_ID = "c" * 64


def _saved_analysis():
    job = {"kind": "backtest", "data_mode": "wrds", "factors": ["f_roe"], "factor_directions": {"f_roe": "top"},
           "factor_labels": {"f_roe": "ROE"}, "frequency": "monthly", "start_year": 2018, "end_year": 2020,
           "initial_aum": 1000.0, "top_pct": 10.0, "use_market_cap_weight": False, "factor_combination": "mixing",
           "restrict_fossil_fuels": False, "selected_sectors": []}
    return json.dumps({"job": job, "result": sample_wrds_result()}).encode("utf-8")


class Browser:
    """One browser talking to several containers: each request goes to the next one, with the browser's cookies."""

    def __init__(self, password=None, containers=2):
        self.s3 = FakeS3()
        self.s3.put_object(Bucket=BUCKET, Key=f"{PREFIX}/{RESULTS_DIR}/{SAVED_ID}.json", Body=_saved_analysis())
        self.invoker = FakeBacktestInvoker()
        self.password = password
        self.clients = [self.new_container() for _ in range(containers)]
        self.cookies = {}
        self.turn = 0
        self.set_cookie_names = []

    def new_container(self):
        """A fresh app: its own memory, the shared S3, the same settings."""
        gate = LoginGate(self.password, iterations=10) if self.password else None
        app = create_app(root_path="", store=S3RunStore(bucket=BUCKET, prefix=PREFIX, client=self.s3),
                         invoker=self.invoker, s3_store=ReadOnlyS3Store(bucket=BUCKET, prefix=PREFIX, client=self.s3),
                         self_lambda_name="", background_launcher=lambda fn: fn(), login_gate=gate)
        return TestClient(app, follow_redirects=False)

    def request(self, method, path, client=None, **kwargs):
        client = client or self.clients[self.turn % len(self.clients)]
        self.turn += 1
        client.cookies.clear()                    # the only cookies are the ones this browser sends
        headers = {**kwargs.pop("headers", {}), "cookie": "; ".join(f"{k}={v}" for k, v in self.cookies.items())}
        response = client.request(method, path, headers=headers, **kwargs)
        self.set_cookie_names = []
        for header in response.headers.get_list("set-cookie"):
            name, _, value = header.split(";")[0].partition("=")
            self.cookies[name] = value
            self.set_cookie_names.append(name)
        return response

    def get(self, path, **kwargs):
        return self.request("GET", path, **kwargs)

    def post(self, path, data=None, **kwargs):
        return self.request("POST", path, data=data or {}, **kwargs)


def _field(html_text, name):
    """The value of the input called `name` in the page."""
    return re.search(rf'name="{name}"[^>]*value="([^"]*)"', html_text).group(1)


# ---- Settings ----------------------------------------------------------------------


def test_settings_made_on_one_container_are_there_on_the_other():
    browser = Browser()
    browser.post("/partials/factors/add", {"name": "ROE"})                               # container 1
    browser.post("/partials/sidebar", {"has_sidebar": "1", "frequency": "monthly",       # container 2
                                       "start_year": "2010", "end_year": "2020", "initial_aum": "250000",
                                       "trading_cost_bps": "25", "weighting": "rank", "liquidity_limit": "10.0"})
    browser.post("/partials/factors/add", {"name": "12-1 Mo Momentum"})                  # container 1
    browser.post("/partials/sidebar", {"has_sidebar": "1", "hold_mode": "count"})        # container 2
    browser.post("/partials/sidebar", {"has_sidebar": "1", "hold_mode": "count", "top_n": "20"})

    for _ in range(2):                                                                   # both containers
        page = browser.get("/").text
        assert (_field(page, "start_year"), _field(page, "end_year")) == ("2010", "2020")
        assert (_field(page, "initial_aum"), _field(page, "trading_cost_bps"), _field(page, "top_n")) == (
            "250000", "25", "20")
        assert '<option value="monthly" selected>' in page
        assert 'value="rank" checked' in page
        assert "2 factor(s) selected" in browser.get("/partials/runbar").text


def test_the_job_is_the_same_whichever_container_builds_it():
    jobs = []
    for first_container in (0, 1):
        browser = Browser()
        browser.turn = first_container
        browser.post("/partials/factors/add", {"name": "ROE"})
        browser.post("/partials/sidebar", {"has_sidebar": "1", "start_year": "2010", "end_year": "2020",
                                           "trading_cost_bps": "25", "sector_filter_enabled": "1"})
        codes = sorted(catalog.GICS_TABLES["industry"])[:2]
        browser.post("/partials/sidebar", {"has_sidebar": "1", "sector_filter_enabled": "1",
                                           "has_gics_list": "1", "gics_level": "industry"})
        browser.post("/partials/sidebar", {"has_sidebar": "1", "sector_filter_enabled": "1", "has_gics_list": "1",
                                           "gics_level": "industry", "gics_codes": [str(c) for c in codes]})
        assert browser.post("/runs", {"next_run_name": "Same job"}).status_code == 202
        jobs.append(browser.invoker.calls[-1])
    assert jobs[0] == jobs[1]
    assert jobs[0]["start_year"] == 2010 and jobs[0]["trading_cost_bps"] == 25.0
    assert jobs[0]["gics_filter"]["level"] == "industry" and len(jobs[0]["gics_filter"]["codes"]) == 2


def test_a_container_that_just_started_shows_the_same_page():
    browser = Browser()
    browser.post("/partials/factors/add", {"name": "ROE"})
    browser.post("/partials/sidebar", {"has_sidebar": "1", "start_year": "2012", "restrict_fossil_fuels": "1"})
    warm = browser.get("/", client=browser.clients[0]).text
    cold = browser.get("/", client=browser.new_container()).text
    assert warm == cold and _field(cold, "start_year") == "2012"


def test_clear_parameters_keeps_the_saved_runs_on_every_container():
    browser = Browser()
    browser.post("/partials/factors/add", {"name": "ROE"})
    browser.post("/runs", {"next_run_name": "Kept"})
    (key,) = [k for k in browser.s3.keys(BUCKET) if "/interface2-runs/" in k]
    run_id = key.rsplit("/", 1)[1][:-len(".json")]
    browser.get(f"/runs/{run_id}")                       # the poll that registers the finished run
    browser.post("/partials/clear")

    for _ in range(2):
        assert "0 factor(s)" in browser.get("/partials/runbar").text or "Select at least one factor" in \
            browser.get("/partials/runbar", client=browser.clients[0]).text
        assert "Kept" in browser.get("/results").text


# ---- Runs and saved analyses ---------------------------------------------------------


def test_a_run_started_on_one_container_is_polled_and_shown_by_the_other():
    browser = Browser()
    browser.post("/partials/factors/add", {"name": "ROE"})                 # container 1
    submitted = browser.post("/runs", {"next_run_name": "Across containers"})   # container 2
    assert submitted.status_code == 202
    (key,) = [k for k in browser.s3.keys(BUCKET) if "/interface2-runs/" in k]
    run_id = key.rsplit("/", 1)[1][:-len(".json")]

    poll = browser.get(f"/runs/{run_id}")                                  # container 1
    assert poll.headers["HX-Redirect"] == f"/results?run_id={run_id}"
    for _ in range(2):                                                     # container 2, then 1
        page = browser.get(f"/results?run_id={run_id}")
        assert page.status_code == 200 and "Across containers" in page.text
    # The Results tabs list the run without a run ID in the address, on either container
    assert "Across containers" in browser.get("/results").text
    assert "Across containers" in browser.get("/results").text


def test_a_saved_analysis_opened_on_one_container_is_shown_and_compared_on_the_other():
    browser = Browser()
    opened = browser.post("/partials/results/open", {"analysis_id": SAVED_ID})      # container 1
    assert opened.headers["HX-Redirect"] == f"/results?run_id={SAVED_ID}"
    assert "Monthly" in browser.get(f"/results?run_id={SAVED_ID}").text             # container 2
    assert f"run_id={SAVED_ID}" in browser.get("/results").text                     # its tab, container 1

    browser.post("/partials/compare/update", {"slot_0": SAVED_ID, "slot_1": ""})    # container 2
    for _ in range(2):
        compare_page = browser.get("/compare").text
        assert f'value="{SAVED_ID}"' in compare_page and "Monthly" in compare_page


def test_results_are_never_in_the_cookie():
    browser = Browser()
    browser.post("/partials/results/open", {"analysis_id": SAVED_ID})
    browser.post("/partials/factors/add", {"name": "ROE"})
    browser.post("/runs", {"next_run_name": "x"})
    state = ui_state.decode(browser.cookies[ui_state.COOKIE_NAME], ui_state.OPEN_KEY)
    assert set(state) == set(ui_state.default_state())
    assert state["saved_run_ids"] == [SAVED_ID]
    assert len(browser.cookies[ui_state.COOKIE_NAME]) < 400


def test_no_container_keeps_anything_about_a_user():
    browser = Browser()
    browser.post("/partials/factors/add", {"name": "ROE"})
    for client in browser.clients:
        assert not hasattr(client.app.state, "sessions")
    # A browser without the cookie sees the defaults on the very containers that served the first one
    stranger = TestClient(browser.clients[0].app)
    assert "Select at least one factor" in stranger.get("/partials/runbar").text


# ---- The cookie -------------------------------------------------------------------------


def test_the_cookie_is_written_only_when_the_settings_change():
    browser = Browser()
    browser.get("/")
    assert ui_state.COOKIE_NAME not in browser.cookies                 # defaults: nothing to remember

    browser.post("/partials/factors/add", {"name": "ROE"})
    assert ui_state.COOKIE_NAME in browser.set_cookie_names
    for path in ("/", "/partials/runbar", "/results", "/about", "/health"):
        browser.get(path)
        assert ui_state.COOKIE_NAME not in browser.set_cookie_names, path


def test_a_status_poll_cannot_undo_a_change_made_while_it_was_in_flight():
    browser = Browser()
    browser.post("/partials/factors/add", {"name": "ROE"})
    stale = dict(browser.cookies)                                # what a poll already on its way carries

    browser.post("/partials/factors/add", {"name": "12-1 Mo Momentum"})      # the user's next click
    current = browser.cookies[ui_state.COOKIE_NAME]

    browser.cookies = dict(stale)
    browser.get("/runs/000000000000")                            # the poll's answer arrives last
    assert ui_state.COOKIE_NAME not in browser.set_cookie_names  # and writes no state cookie
    browser.cookies[ui_state.COOKIE_NAME] = current
    assert "2 factor(s) selected" in browser.get("/partials/runbar").text


def test_htmx_sends_one_request_at_a_time():
    page = Browser().get("/").text
    assert '<body hx-sync="this:queue all">' in page


@pytest.mark.parametrize("bad", ["", "garbage", "abc.def", "a" * 5000, "e30.x", "%00.%00", "é.é", "....", None])
def test_a_damaged_cookie_value_decodes_to_nothing(bad):
    assert ui_state.decode(bad, ui_state.OPEN_KEY) is None


@pytest.mark.parametrize("bad", ["garbage", "abc.def", "a" * 5000, "e30.x", "%00.%00"])
def test_a_damaged_cookie_means_the_defaults_not_an_error(bad):
    browser = Browser()
    browser.cookies[ui_state.COOKIE_NAME] = bad
    page = browser.get("/")
    assert page.status_code == 200
    assert _field(page.text, "start_year") == str(catalog.WRDS_FIRST_YEAR)


def test_a_cookie_with_an_altered_signature_or_body_is_ignored():
    browser = Browser()
    browser.post("/partials/sidebar", {"has_sidebar": "1", "start_year": "2015"})
    body, signature = browser.cookies[ui_state.COOKIE_NAME].split(".")
    for forged in (f"{body}.{signature[:-2]}AA", f"{body[:-2]}AA.{signature}", body, f".{signature}"):
        browser.cookies[ui_state.COOKIE_NAME] = forged
        assert _field(browser.get("/").text, "start_year") == str(catalog.WRDS_FIRST_YEAR), forged


def test_values_in_a_validly_signed_cookie_are_still_checked():
    # Without a login the signing key is in the code, so the values must stand on their own
    hostile = {
        "v": 1, "frequency": "hourly", "start_year": 1900, "end_year": "2020", "initial_aum": -5,
        "use_market_cap_weight": True, "use_rank_weight": True, "factor_combination": "<script>",
        "gics_level": "industry", "gics_codes": [1, "401010", 401010, 401010, True], "hold_mode": "all",
        "top_pct": 500, "top_n": -3, "liquidity_limit": 99.0, "trading_cost_bps": 10**9,
        "selected_factors": [["ROE", "top"], ["Not a factor", "top"], ["Book/Price", "sideways"], "x"],
        "next_run_name": "n" * 500, "next_run_note": 7, "saved_run_ids": ["../../etc", "ok-1", "ok-1", 5] + ["a"] * 9,
        "compare_ids": ["x" * 500, 3, "b", "c", "d", "e"], "opened_saved": {"x": {"result": "big"}},
    }
    state = ui_state.decode(ui_state._pack({k: v for k, v in hostile.items() if k != "v"}, ui_state.OPEN_KEY),
                            ui_state.OPEN_KEY)
    defaults = ui_state.default_state()
    assert set(state) == set(defaults)
    for unchanged in ("frequency", "initial_aum", "factor_combination", "hold_mode", "top_pct", "top_n",
                      "liquidity_limit", "next_run_note", "end_year"):
        assert state[unchanged] == defaults[unchanged], unchanged
    assert state["start_year"] == catalog.WRDS_FIRST_YEAR
    assert (state["use_rank_weight"], state["use_market_cap_weight"]) == (True, False)
    assert state["gics_codes"] == [401010]
    assert state["trading_cost_bps"] == catalog.MAX_TRADING_COST_BPS
    assert state["selected_factors"] == {"ROE": "top"}
    assert len(state["next_run_name"]) == 100
    assert state["saved_run_ids"] == ["ok-1", "a"]
    assert state["compare_ids"] == ["x" * 80, "b", "c", "d"]

    browser = Browser()
    browser.cookies[ui_state.COOKIE_NAME] = ui_state._pack(
        {k: v for k, v in hostile.items() if k != "v"}, ui_state.OPEN_KEY)
    assert browser.get("/").status_code == 200 and browser.get("/results").status_code == 200


def test_with_the_login_on_the_cookie_is_signed_with_a_key_from_the_password():
    password = "correct horse battery staple"
    browser = Browser(password=password)
    signed_in = browser.post("/login", {"password": password})
    assert signed_in.status_code == 303
    browser.post("/partials/sidebar", {"has_sidebar": "1", "start_year": "2015"})
    for _ in range(2):                                           # both containers derive the same key
        assert _field(browser.get("/").text, "start_year") == "2015"

    value = browser.cookies[ui_state.COOKIE_NAME]
    assert ui_state.decode(value, ui_state.OPEN_KEY) is None                         # not the fixed key
    assert ui_state.decode(value, ui_state.signing_key(LoginGate(password, iterations=10)))["start_year"] == 2015
    other = ui_state.signing_key(LoginGate("another long password", iterations=10))
    assert ui_state.decode(value, other) is None                 # a changed password forgets the settings


def test_the_largest_real_state_fits_in_one_cookie():
    state = ui_state.default_state()
    state.update({
        "selected_factors": {label: "bottom" for label in catalog.WRDS_FACTOR_METADATA},
        "sector_filter_enabled": True, "gics_level": "sub_industry",
        "gics_codes": sorted(catalog.GICS_TABLES["sub_industry"]),
        "next_run_name": "Quality and value, small caps, " + "x" * 60,
        "next_run_note": ("Rebalanced monthly with a 25 bps cost and a 10% liquidity limit. " * 16)[:1000],
        "saved_run_ids": [f"{i:x}" * 64 for i in range(1, 6)],
        "compare_ids": [f"{i:x}" * 64 for i in range(6, 10)],
        "hold_mode": "count", "top_n": 137, "start_year": 2005, "end_year": 2019, "initial_aum": 1234567.89,
        "trading_cost_bps": 37, "liquidity_limit": 5.0, "use_rank_weight": True, "frequency": "monthly",
        "factor_combination": "integrating", "restrict_fossil_fuels": True,
    })
    value = ui_state.encode(state, ui_state.OPEN_KEY)
    assert len(value) <= ui_state.MAX_COOKIE_VALUE_BYTES
    assert ui_state.decode(value, ui_state.OPEN_KEY) == ui_state.sanitize(state)     # nothing was dropped
    assert ui_state.encode(state, ui_state.OPEN_KEY) == value                        # the same state, the same value


def test_a_state_too_large_for_a_cookie_drops_the_note_and_keeps_the_settings():
    state = ui_state.default_state()
    state.update({
        "selected_factors": {label: "top" for label in catalog.WRDS_FACTOR_METADATA},
        "start_year": 2010, "trading_cost_bps": 25,
        "next_run_note": "".join(chr(0x4E00 + (i * 7919) % 20000) for i in range(1000)),     # hard to compress
        "next_run_name": "Kept name",
    })
    value = ui_state.encode(state, ui_state.OPEN_KEY)
    assert len(value) <= ui_state.MAX_COOKIE_VALUE_BYTES
    kept = ui_state.decode(value, ui_state.OPEN_KEY)
    assert kept["next_run_note"] == "" and kept["next_run_name"] == "Kept name"
    assert kept["start_year"] == 2010 and kept["trading_cost_bps"] == 25
    assert len(kept["selected_factors"]) == len(catalog.WRDS_FACTOR_METADATA)

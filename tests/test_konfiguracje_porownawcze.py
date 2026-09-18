"""The four comparison configurations of table 2.3, and what must stay true of them.

Table 2.3 lists six; C-RAG and C-LLM are not run (docs/decyzje.md). The four that
remain differ from one another in exactly four fields, and a difference anywhere
else would make them incomparable rather than merely different -- section 2.4
makes a common instruction structure and identical decoding a condition of the
comparison, not a nicety.

The load-bearing test here is `test_no_generator_shares_the_judges_provider`. The
judge grades Hit@5, Hit@20 and faithfulness for every configuration; a generator
from the judge's provider would have its answers graded by its own vendor's
model, and any advantage would be indistinguishable from a judge preferring its
own style. That condition currently holds because Gemini is only ever the judge,
which is easy to break silently by pointing one config at the gemini profile.
"""

from pathlib import Path

import pytest
import yaml

from src.generation.config import load_config
from src.generation.proba_openai import projekcja

WARIANTY = {
    "b_rag": ("bielik", True),
    "b_llm": ("bielik", False),
    "g_rag": ("openai", True),
    "g_llm": ("openai", False),
}
SCIEZKI = {name: Path(f"config/generation_{name}.yaml") for name in WARIANTY}

# Which vendor stands behind each adapter profile. `bielik` is the open model run
# on our own hardware, so it shares a vendor with nobody.
DOSTAWCA_PROFILU = {"bielik": "speakleash", "openai": "openai",
                    "anthropic": "anthropic", "gemini": "google"}


@pytest.fixture(scope="module")
def konfiguracje():
    return {name: load_config(path) for name, path in SCIEZKI.items()}


@pytest.mark.parametrize("name", sorted(WARIANTY))
def test_each_configuration_validates_and_matches_its_name(konfiguracje, name):
    config = konfiguracje[name]
    profile, retrieval = WARIANTY[name]
    assert (config["model_profile"], config["retrieval"]) == (profile, retrieval)
    assert config["run_id"] == f"testowy-{name.replace('_', '-')}-001"
    assert config["journal"] == f"data/runs/{config['run_id']}.jsonl"


def test_the_four_cover_both_generators_in_both_modes(konfiguracje):
    """Two generators times two retrieval modes, with nothing repeated."""
    pairs = {(c["model_profile"], c["retrieval"]) for c in konfiguracje.values()}
    assert pairs == {("bielik", True), ("bielik", False),
                     ("openai", True), ("openai", False)}


def test_only_the_four_intended_fields_differ(konfiguracje):
    """Everything else identical: prompts, decoding, transport, every model profile.

    Compared on the parsed configs rather than on the file text, so a reordering
    or a comment does not fail the test and a changed value cannot pass it.
    """
    zmienne = {"run_id", "model_profile", "retrieval", "journal"}
    wzorzec = konfiguracje["b_rag"]
    for name, config in konfiguracje.items():
        wspolne = {k: v for k, v in config.items() if k not in zmienne}
        assert wspolne == {k: v for k, v in wzorzec.items() if k not in zmienne}, name


def test_all_four_use_the_verdict_prompt_that_was_kept(konfiguracje):
    """v1, after v2 and v3 were measured and rejected (docs/decyzje.md)."""
    for name, config in konfiguracje.items():
        assert config["prompts"]["rag"] == "prompts/verdict_rag_v1.md", name
        assert config["prompts"]["repair"] == "prompts/verdict_repair_v1.md", name


def test_decoding_is_greedy_and_identical_everywhere(konfiguracje):
    for name, config in konfiguracje.items():
        assert config["generation"]["temperature"] == 0, name
        assert config["generation"]["max_tokens"] == 512, name


def test_no_generator_shares_the_judges_provider(konfiguracje):
    """The construction condition: the judge never grades its own vendor's output."""
    judge = yaml.safe_load(Path("config/ewaluacja.yaml").read_text(encoding="utf-8"))
    dostawca_sedziego = judge["sedzia"]["dostawca"]
    for name, config in konfiguracje.items():
        profile = config["models"][config["model_profile"]]["provider"]
        assert DOSTAWCA_PROFILU[profile] != dostawca_sedziego, (
            f"{name} uses the judge's provider ({dostawca_sedziego})")


def test_openai_sends_no_reasoning_effort_beyond_none(konfiguracje):
    """A reasoning phase would be a decoding difference on top of a model difference.

    Bielik runs greedily with no such phase; the comparison is between models, so
    the decoding has to stay the same. `validate_config` refuses anything else,
    and this pins the value the four configurations actually carry.
    """
    for name in ("g_rag", "g_llm"):
        assert konfiguracje[name]["models"]["openai"]["reasoning_effort"] == "none"


def test_projection_scales_medians_rather_than_summing_the_sample():
    """Four hundred claims priced from a ten-claim median, not from its total."""
    result = projekcja("X", [1000, 2000, 3000], [100, 100, 100], znakow_na_token=2.0,
                       twierdzen=400, cena=(2.0, 12.0), sekund_na_wywolanie=3.0)
    assert result["tokenow_wejscia"] == 400 * 1000   # median 2000 chars / 2.0
    assert result["tokenow_wyjscia"] == 400 * 50     # median 100 chars / 2.0
    assert result["koszt_usd"] == pytest.approx(0.4 * 2.0 + 0.02 * 12.0)
    assert result["sekund"] == 1200

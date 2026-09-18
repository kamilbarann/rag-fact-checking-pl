"""Tests for the runtime block of the Bielik deployment manifest.

The block exists because a frozen configuration that records the quantization
but not the context window cannot tell two different computations apart: a run
at 4096 and a run at 8192 produced identical manifests, while the first was
silently truncating the prompt.
"""

import copy

import pytest

from src.generation.config import (
    ANSWER_TOKENS,
    RUNTIME_KEYS,
    load_config,
    validate_bielik_deployment,
)

RUNTIME = {"context_window": 8192, "batch_size": 512, "flash_attention": "auto",
           "kv_cache_type": "f16", "gpu_layers": 51}
MANIFEST = {"quantization_bits": 4, "weights_sha256": None, "server_version": None,
            "runtime": RUNTIME}


def manifest(**runtime_overrides):
    value = copy.deepcopy(MANIFEST)
    value["runtime"].update(runtime_overrides)
    return value


def test_the_project_configuration_still_validates():
    config = load_config("config/generation.yaml")
    runtime = config["models"]["bielik"]["deployment"]["runtime"]
    assert runtime["context_window"] >= 8192


def test_the_three_original_keys_are_unchanged():
    """Original deployment contract: quantization_bits, weights_sha256, server_version."""
    assert {"quantization_bits", "weights_sha256", "server_version"} < set(MANIFEST)
    validate_bielik_deployment(MANIFEST)


def test_a_manifest_without_the_runtime_block_is_refused():
    without = {k: v for k, v in MANIFEST.items() if k != "runtime"}
    with pytest.raises(ValueError, match="runtime block"):
        validate_bielik_deployment(without)


def test_every_runtime_key_is_required():
    for missing in RUNTIME_KEYS:
        value = copy.deepcopy(MANIFEST)
        del value["runtime"][missing]
        with pytest.raises(ValueError, match="requires exactly"):
            validate_bielik_deployment(value)


def test_an_unknown_runtime_key_is_refused():
    """A setting nobody validates is a setting nobody freezes."""
    value = copy.deepcopy(MANIFEST)
    value["runtime"]["temperature"] = 0
    with pytest.raises(ValueError, match="requires exactly"):
        validate_bielik_deployment(value)


def test_a_window_that_cannot_hold_the_answer_is_refused():
    with pytest.raises(ValueError, match="room for the answer"):
        validate_bielik_deployment(manifest(context_window=ANSWER_TOKENS))


def test_nonpositive_numbers_are_refused():
    with pytest.raises(ValueError, match="positive"):
        validate_bielik_deployment(manifest(gpu_layers=0))


def test_a_boolean_is_not_an_integer_here():
    with pytest.raises(ValueError, match="must be int"):
        validate_bielik_deployment(manifest(batch_size=True))


def test_text_settings_must_be_text():
    with pytest.raises(ValueError, match="must be str"):
        validate_bielik_deployment(manifest(kv_cache_type=16))


def test_four_bit_quantization_is_still_enforced():
    value = copy.deepcopy(MANIFEST)
    value["quantization_bits"] = 8
    with pytest.raises(ValueError, match="four-bit"):
        validate_bielik_deployment(value)


def test_observed_micro_batch_is_validated_without_backfilling_old_runs():
    validate_bielik_deployment(manifest(micro_batch_size=512))
    assert 'micro_batch_size' not in MANIFEST['runtime']
    for value in [0, -1, True, '512']:
        with pytest.raises(ValueError):
            validate_bielik_deployment(manifest(micro_batch_size=value))

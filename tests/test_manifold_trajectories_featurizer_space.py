"""The first explorer tab seen through the SAE / BSF of pre-registration 03 (descriptive export + page wiring)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from src.analysis.manifold_trajectory_export import (  # noqa: E402
    FEATURIZER_GEOMETRY_DIRECTORY,
    FEATURIZER_REPRESENTATION_SPACE,
    export_gate_featurizer_space_run,
    featurizer_chain_of_gate_run,
)

FEATURIZER_RESULTS = REPO_ROOT / "results/featurizers_gpt2"
DECISION = REPO_ROOT / "results/sae_vs_bsf_decision/decision.json"
RUN = "seeds__T-lora16__april_august__seed0"  # the shortest chain: links at steps 100 and 200


def _real_inputs_present() -> bool:
    geometry = FEATURIZER_RESULTS / FEATURIZER_GEOMETRY_DIRECTORY
    return DECISION.exists() and geometry.is_dir() and any(geometry.glob(f"*{RUN}*.npz"))


@pytest.mark.skipif(not _real_inputs_present(), reason="pre-registration 03 featurizer-space geometry (*.npz) not synced")
@pytest.mark.parametrize("kind", sorted(FEATURIZER_REPRESENTATION_SPACE))
def test_featurizer_space_export_matches_the_preregistered_record(kind):
    decision = json.loads(DECISION.read_text())
    _, chain = featurizer_chain_of_gate_run(decision, RUN)
    payload = export_gate_featurizer_space_run(FEATURIZER_RESULTS, DECISION, REPO_ROOT / "data/gate_runs" / RUN, kind,
                                               methods=("pca",), dimensions=(2,))
    links = chain["links_by_kind"][kind]
    assert payload["activation_space"] == FEATURIZER_REPRESENTATION_SPACE[kind]
    assert payload["experiment"] == "gate" and payload["featurizer_support"] == "statistical"
    assert payload["steps"] == [0] + [link["step"] for link in links]
    months = payload["concepts"]["months"]
    assert months["highlight_pair"] and months["metrics_arm"] == "april_august"
    # step 0: the base featurizer on the base model; the featurizer-space swap score is 0 by construction
    assert abs(months["metrics"][0]["featurizer_swap_score_S"]) < 1e-9
    # the links: exactly the pre-registered featurizer-space swap scores and circle tests
    for row, link in zip(months["metrics"][1:], links):
        point = link["concepts"]["months"]
        assert row["featurizer_swap_score_S"] == pytest.approx(point["S_feat_statistical"])
        assert row["circle_present_featurizer_selected_units"] == point["circle_present_restricted_statistical"]
        assert row["units_to_90pct_capture"] == point["U90_statistical"]
    # the raw swap score at the same checkpoints comes from the gate run itself
    raw = {json.loads(line)["step"]: json.loads(line) for line in
           (REPO_ROOT / "data/gate_runs" / RUN / "geometry_metrics_by_checkpoint.jsonl").read_text().splitlines() if line.strip()}
    for step, row in zip(payload["steps"], months["metrics"]):
        expected = raw[step]["sites"]["blocks.6.hook_resid_post"]["months"]["april_august"]["S"]
        assert row["swap_score_S"] == pytest.approx(expected)
    for key in ("centroids|pca", "prompts|pca"):
        frames = months["embeddings"][key]["frames"]
        assert len(frames) == len(payload["steps"])
        assert {len(frame) for frame in frames} == ({12} if key.startswith("centroids") else {12 * 24})
        assert np.isfinite(np.asarray(frames, dtype=float)).all()


def test_featurizer_chain_lookup_and_kind_are_checked(tmp_path):
    decision = {"rq4": {"gpt2": {"chains": {"G5_chain__x": {"gate_run": "seeds__T-full__april_august__seed0"},
                                            "G6_chain__base_null": {"gate_run": None}}}}}
    assert featurizer_chain_of_gate_run(decision, "seeds__T-full__april_august__seed0")[0] == "G5_chain__x"
    with pytest.raises(KeyError, match="no featurizer chain"):
        featurizer_chain_of_gate_run(decision, "seeds__T-full__april_august__seed1")
    with pytest.raises(ValueError, match="unknown featurizer kind"):
        export_gate_featurizer_space_run(tmp_path, tmp_path / "decision.json", tmp_path / "seeds__T-full__april_august__seed0",
                                         "matryoshka_sae")


def test_explorer_page_and_builder_offer_the_featurizer_spaces():
    from build_manifold_explorer_data import FEATURIZER_SPACE_EXPERIMENT, FEATURIZER_SPACES

    assert set(FEATURIZER_SPACES) == set(FEATURIZER_REPRESENTATION_SPACE.values())
    page = (REPO_ROOT / "results/manifold_explorer/index.html").read_text()
    for space in FEATURIZER_SPACES:
        assert f'<option value="{space}">' in page  # selectable, no longer a disabled placeholder
    assert "after pre-registration 03 runs" not in page
    assert f"FEATURIZER_INDEX = \"{FEATURIZER_SPACE_EXPERIMENT}\"" in page
    assert "Every view here is raw activations" not in page

from pathlib import Path

from ghxtox import local_web_api


def test_default_asset_root_is_inside_research_snapshot(monkeypatch):
    monkeypatch.delenv("GHXTOX_WEB_ASSET_ROOT", raising=False)
    root = local_web_api._asset_root()
    assert root == Path(local_web_api._repo_root()) / "runs"
    assert "dachuang2026" not in str(root)


def test_canonical_manifest_is_repo_relative(monkeypatch):
    monkeypatch.delenv("GHXTOX_WEB_ASSET_ROOT", raising=False)
    roles = {asset.role: Path(asset.path) for asset in local_web_api.canonical_assets()}
    assert roles["fold_manifest"] == (
        Path(local_web_api._repo_root()) / "data" / "folds" / "train_cdhit080_fallback_folds.csv"
    )
    explicit_missing = local_web_api.quick_assets(Path("missing-assets"))
    manifest = next(asset for asset in explicit_missing if asset.role == "fold_manifest")
    assert manifest.present is False


def test_web_boundary_is_explicitly_research_only():
    assert local_web_api.CANONICAL_MODEL == "GHXTox-Research-SixSeed-Candidate"
    assert local_web_api.CANONICAL_WEIGHT_1D == 0.72
    assert local_web_api.CANONICAL_THRESHOLD == 0.47022256531284556
    status = local_web_api.runtime_status(asset_root=Path("missing-assets"), runner=None)
    assert status["model"]["status"] == "research_only"
    assert status["model"]["public_default_unchanged"] is True

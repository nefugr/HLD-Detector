import ast
from pathlib import Path


SOURCE = Path(__file__).parents[1] / "src" / "hld_detector"


def test_paper_core_dependencies_and_components_are_present():
    imports = set()
    classes = set()
    for path in SOURCE.glob("*.py"):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ClassDef):
                classes.add(node.name)
    assert {"faiss", "optuna", "xgboost"} <= imports
    assert {"PairedNGram", "SemanticDistribution", "HLDClassifier", "HLDModel"} <= classes


def test_lightgbm_is_not_a_runtime_dependency():
    source = "\n".join(path.read_text(encoding="utf-8") for path in SOURCE.glob("*.py"))
    assert "lightgbm" not in source
    assert "lgb." not in source

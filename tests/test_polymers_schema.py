"""Schema validation of the polymer / peptide / nucleic-acid wire
forms against the asciichem-model v1 schemas - the Python mirror of
the reference gem's "validates emitted model JSON against the
vendored v1 schemas" specs.

The model checkout is located the same way the conformance suite
locates it: `ASCIICHEM_MODEL`, or a sibling `../asciichem-model`
checkout. Skips when the schemas are absent (or predate the polymer
schemas)."""
import json
import os
from pathlib import Path

import pytest

from asciichem import parse_text
from asciichem.wire import to_model_json

SCHEMAS = Path(os.environ.get(
    "ASCIICHEM_MODEL",
    Path.cwd().parent / "asciichem-model")) / "schemas" / "v1"

pytestmark = pytest.mark.skipif(
    not (SCHEMAS / "formula.yaml").is_file(),
    reason="asciichem-model schemas not available (set ASCIICHEM_MODEL)")


def _needs_schema(name):
    return pytest.mark.skipif(
        not (SCHEMAS / f"{name}.yaml").is_file(),
        reason=f"asciichem-model checkout predates {name}.yaml")


def _load():
    import yaml
    from jsonschema import Draft202012Validator
    from referencing import Registry, Resource
    from referencing.jsonschema import DRAFT202012

    schemas = {}
    id_by_file = {}
    for path in sorted(SCHEMAS.glob("*.yaml")):
        schema = yaml.safe_load(path.read_text())
        schemas[path.stem] = schema
        id_by_file[path.stem] = schema["$id"]

    def rewrite(node):
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str):
                file, _, pointer = ref.partition("#")
                target = id_by_file.get(file.removesuffix(".yaml"))
                if target:
                    node["$ref"] = f"{target}#/{pointer}" if pointer else target
            for value in node.values():
                rewrite(value)
        elif isinstance(node, list):
            for item in node:
                rewrite(item)

    for schema in schemas.values():
        rewrite(schema)
    registry = Registry().with_resources(
        (schema["$id"],
         Resource.from_contents(schema, default_specification=DRAFT202012))
        for schema in schemas.values())

    def validator_for(name):
        return Draft202012Validator(schemas[name], registry=registry)

    return validator_for


_validator_for = _load()


def _validate_formula(source):
    validator = _validator_for("formula")
    tree = json.loads(to_model_json(parse_text(source)))
    errors = sorted(validator.iter_errors(tree), key=lambda e: e.json_path)
    assert not errors, source + ": " + "; ".join(
        f"{e.json_path} {e.message[:80]}" for e in errors[:3])


@pytest.mark.parametrize("source", [
    "polymer[PE](n=1000,head=H,tail=H){CH_2-CH_2}",
    "polymer[PS-b-PMMA](n=2){block[PS](n=100){CH_2-CH(C_6H_5)} . "
    "block[PMMA](n=200){CH_2-C(CH_3)(CO_2CH_3)}}",
    "polymer[PE](n=unknown){CH_2-CH_2}",
    "polymer[PE]{CH_2-CH_2}",
])
@_needs_schema("polymer")
def test_emitted_polymer_json_validates_against_the_schema(source):
    _validate_formula(source)


@pytest.mark.parametrize("source", [
    "peptide[glucagon](direction=N->C){His-Ser-Gln}",
    "peptide[d-Ala-d-Ala](direction=C->N,N=H,C=OH){D-Ala-Gly-NH2}",
    "peptide{His-Ser}",
])
@_needs_schema("peptide")
def test_emitted_peptide_json_validates_against_the_schema(source):
    _validate_formula(source)


@pytest.mark.parametrize("source", [
    "nucleic[DNA](direction=5->3){A-G-C-T}",
    "nucleic[siRNA](direction=3->5,N=OH,C=OH){A-U-G-C(m6A)}",
    "nucleic{A-G-C-T}",
])
@_needs_schema("nucleic-acid")
def test_emitted_nucleic_acid_json_validates_against_the_schema(source):
    _validate_formula(source)


@pytest.mark.parametrize("name", ["polymer", "peptide", "nucleic-acid"])
def test_vendored_example_validates_against_its_schema(name):
    import yaml
    if not (SCHEMAS / f"{name}.yaml").is_file():
        pytest.skip(f"asciichem-model checkout predates {name}.yaml")
    examples = sorted((SCHEMAS / "examples").glob(f"*-{name}.yaml"))
    if not examples:
        pytest.skip("no vendored node example in the schema checkout")
    validator = _validator_for(name)
    for path in examples:
        example = yaml.safe_load(path.read_text())
        errors = list(validator.iter_errors(example))
        assert not errors, f"{path.name}: " + "; ".join(
            f"{e.json_path} {e.message[:80]}" for e in errors[:3])


def test_authored_degree_values_are_accepted_by_the_polymer_schema():
    # The wire schema carries the authored strings; the polymer_count
    # linter is the layer that rejects non-integer degrees (model v0.13.1).
    if not (SCHEMAS / "polymer.yaml").is_file():
        pytest.skip("asciichem-model checkout predates polymer.yaml")
    validator = _validator_for("formula")
    for source in ("polymer[PE](n=many){CH_2-CH_2}",
                   "polymer[PE](n=2){block[PS](n=x){CH_2}}"):
        tree = json.loads(to_model_json(parse_text(source)))
        assert not list(validator.iter_errors(tree)), source

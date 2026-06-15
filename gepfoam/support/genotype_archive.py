"""Replayable JSON-friendly records for native ``gepfoam`` genotypes.

The archive preserves the genotype that created a model, not only the final
expression string. Tensor individuals are assembled from plasmid genes, host
genes, and a homeotic linker, so the record stores those layers separately and
can replay them into live individuals when the matching primitive sets are
available.
"""

from __future__ import annotations

import copy
import functools
import re
from typing import Any, Dict, Iterable, List, Mapping

from ..core import entity
from ..core import symbol
from .simplification import (
    _is_chromosome_like,
    _is_homeotic_gene_like,
    _is_tensor_chromosome_like,
)


def _index_from_name(name: str, prefix: str) -> int | None:
    match = re.fullmatch(rf"{re.escape(prefix)}_(\d+)", name)
    if match is None:
        return None
    return int(match.group(1))


def serialize_primitive(primitive: Any, *, role: str | None = None) -> Dict[str, Any]:
    """Serialize one primitive/token from a native genotype."""
    if primitive is None:
        return {"type": "none"}

    if isinstance(primitive, symbol.EphemeralTerminal):
        return {
            "type": "ephemeral",
            "name": primitive.name,
            "value": primitive.value,
        }

    if isinstance(primitive, symbol.PTerminal):
        return {
            "type": "plasmid",
            "name": primitive.name,
            "index": _index_from_name(primitive.name, "Plasmid"),
        }

    if isinstance(primitive, symbol.HomeoticTerminal):
        return {
            "type": "homeotic_terminal",
            "name": primitive.name,
            "index": _index_from_name(primitive.name, "Gene"),
        }

    if isinstance(primitive, symbol.Function):
        token_type = {
            "host": "host_function",
            "homeotic": "homeotic_function",
        }.get(role, "function")
        return {
            "type": token_type,
            "name": primitive.name,
            "arity": primitive.arity,
        }

    if isinstance(primitive, symbol.Terminal):
        token_type = "tensor" if role == "host" else "feature"
        return {
            "type": token_type,
            "name": primitive.name,
        }

    return {
        "type": "unknown",
        "class": primitive.__class__.__name__,
        "name": getattr(primitive, "name", str(primitive)),
        "repr": repr(primitive),
    }


def serialize_tokens(tokens: Iterable[Any], *, role: str | None = None) -> List[Dict[str, Any]]:
    """Serialize a linear token sequence."""
    return [serialize_primitive(token, role=role) for token in tokens]


def serialize_gene(gene: entity.Gene) -> Dict[str, Any]:
    """Serialize a scalar/plasmid gene."""
    return {
        "kind": "Gene",
        "head_length": gene.head_length,
        "tail_length": gene.tail_length,
        "tokens": serialize_tokens(gene),
        "kexpression": serialize_tokens(gene.kexpression),
        "expression": str(gene),
    }


def serialize_p_gene(gene: entity.PGene) -> Dict[str, Any]:
    """Serialize a plasmid-mask gene used inside a host main gene."""
    return {
        "kind": "PGene",
        "head_length": gene.head_length,
        "tail_length": gene.tail_length,
        "tokens": serialize_tokens(gene, role="host"),
    }


def serialize_host_gene(gene: entity.HostGene) -> Dict[str, Any]:
    """Serialize the tensor-valued host gene component."""
    return {
        "kind": "HostGene",
        "head_length": gene.head_length,
        "tail_length": gene.tail_length,
        "tokens": serialize_tokens(gene, role="host"),
    }


def serialize_main_gene(gene: entity.MainGene) -> Dict[str, Any]:
    """Serialize one host chromosome main gene.

    A ``MainGene`` contains the ``PGene`` mask and the actual tensor host gene.
    Its expression still contains ``Plasmid_i`` placeholders; the enclosing
    ``TensorChromosome`` performs final substitution.
    """
    return {
        "kind": "MainGene",
        "head_length": gene.head_length,
        "tail_length": gene.tail_length,
        "p_gene": serialize_p_gene(gene.p_gene),
        "host_gene": serialize_host_gene(gene.host_gene),
        "extended_gene": serialize_tokens(gene.extended_gene, role="host"),
        "kexpression": serialize_tokens(gene.kexpression, role="host"),
        "expression": str(gene),
    }


def serialize_homeotic_gene(gene: entity.HomeoticGene | None) -> Dict[str, Any] | None:
    """Serialize the homeotic linker gene."""
    if gene is None:
        return None
    return {
        "kind": "HomeoticGene",
        "head_length": gene.head_length,
        "tail_length": gene.tail_length,
        "tokens": serialize_tokens(gene, role="homeotic"),
        "kexpression": serialize_tokens(gene.kexpression, role="homeotic"),
        "expression": str(gene),
    }


def serialize_tensor_chromosome(individual: entity.TensorChromosome) -> Dict[str, Any]:
    """Serialize a tensor chromosome without modifying it."""
    return {
        "kind": "TensorChromosome",
        "deployment_expression": str(individual),
        "plasmid_genes": [serialize_gene(gene) for gene in individual],
        "host_genes": [serialize_main_gene(gene) for gene in individual.host],
        "homeotic_gene": serialize_homeotic_gene(individual.linker),
        "sizes": _chromosome_size(individual),
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    return value


def _object_names(values: Iterable[Any]) -> List[str]:
    return [getattr(value, "name", str(value)) for value in values]


def serialize_estimator_context(estimator: Any) -> Dict[str, Any]:
    """Serialize structural settings needed to judge replay compatibility."""
    context_keys = (
        "n_genes",
        "n_genes_host",
        "head_length",
        "head_length_host",
        "head_length_homeotic",
        "function_set",
        "host_function_set",
        "homeotic_function_set",
        "ephemeral_constant",
        "n_rnc",
        "range_gen_rnc",
        "number_of_case",
        "reporting_path",
    )
    context = {
        key: _jsonable(getattr(estimator, key))
        for key in context_keys
        if hasattr(estimator, key)
    }

    if hasattr(estimator, "features"):
        context["feature_names"] = _object_names(estimator.features)
    elif getattr(estimator, "feature_names", None) is not None:
        context["feature_names"] = _jsonable(estimator.feature_names)

    if hasattr(estimator, "tensors"):
        context["tensor_names"] = _object_names(estimator.tensors)
    elif getattr(estimator, "tensor_names", None) is not None:
        context["tensor_names"] = _jsonable(estimator.tensor_names)

    return context


def serialize_archive_record(
    individual: Any,
    *,
    estimator: Any | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Build a top-level archive record for one individual."""
    record = {
        "schema": "gepfoam.native_genotype.v1",
        "individual": serialize_individual(individual),
    }
    if estimator is not None:
        record["context"] = serialize_estimator_context(estimator)
    if metadata is not None:
        record["metadata"] = _jsonable(dict(metadata))
    return record


def serialize_chromosome(individual: entity.Chromosome) -> Dict[str, Any]:
    """Serialize a scalar chromosome."""
    return {
        "kind": "Chromosome",
        "deployment_expression": str(individual),
        "genes": [serialize_gene(gene) for gene in individual],
        "homeotic_gene": (
            serialize_homeotic_gene(individual.linker)
            if _is_homeotic_gene_like(individual.linker)
            else None
        ),
        "sizes": _chromosome_size(individual),
    }


def _chromosome_size(individual: Any) -> int:
    """Return chromosome size for native or structurally compatible individuals."""
    if hasattr(individual, "sizes"):
        return individual.sizes
    return sum(getattr(gene, "size", len(gene.kexpression)) for gene in individual) + 1


def serialize_individual(individual: Any) -> Dict[str, Any]:
    """Serialize any currently supported native gepfoam individual."""
    if _is_tensor_chromosome_like(individual):
        return serialize_tensor_chromosome(individual)
    if _is_chromosome_like(individual):
        return serialize_chromosome(individual)
    raise TypeError(f"Unsupported individual type: {type(individual).__name__}")


def _lookup_by_name(items: Iterable[Any], name: str, label: str) -> Any:
    matches = [item for item in items if getattr(item, "name", None) == name]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise ValueError(f"Archived genotype uses unknown {label} {name!r}.")
    raise ValueError(f"Archived genotype found duplicate {label} {name!r}.")


def _lookup_first_by_name(
    items: Iterable[Any],
    name: str,
    label: str,
    *,
    arity: int | None = None,
) -> Any:
    for item in items:
        if getattr(item, "name", None) == name and (
            arity is None or getattr(item, "arity", None) == arity
        ):
            return item
    details = f"{name!r}" if arity is None else f"{name!r} with arity {arity}"
    raise ValueError(f"Archived genotype uses unknown {label} {details}.")


def _lookup_function(items: Iterable[Any], token: Mapping[str, Any], label: str) -> Any:
    return _lookup_first_by_name(
        items,
        token["name"],
        label,
        arity=token.get("arity"),
    )




def _validate_kind(record: Mapping[str, Any], expected: str) -> None:
    actual = record.get("kind")
    if actual != expected:
        raise ValueError(f"Expected archived {expected}, got {actual!r}.")


def deserialize_primitive(
    token: Mapping[str, Any],
    *,
    pset: symbol.PrimitiveSet,
    hset: symbol.PrimitiveSet | None = None,
) -> Any:
    """Resolve one archived token against the active primitive sets."""
    token_type = token.get("type")
    name = token.get("name")

    if token_type == "none":
        return None
    if token_type == "function":
        return _lookup_function(pset.functions, token, "plasmid function")
    if token_type == "homeotic_function":
        return _lookup_function(pset.homeotic_functions, token, "homeotic function")
    if token_type == "feature":
        return _lookup_by_name(pset.terminals, name, "scalar feature")
    if token_type == "homeotic_terminal":
        return _lookup_by_name(pset.homeotic_terminals, name, "homeotic terminal")
    if token_type == "ephemeral":
        template = _lookup_first_by_name(pset.ephemerals, name, "ephemeral terminal")
        terminal = copy.copy(template)
        terminal.value = token["value"]
        return terminal

    if hset is None:
        raise ValueError(f"Archived token {token!r} requires a host primitive set.")

    if token_type == "host_function":
        return _lookup_function(hset.host_functions, token, "host function")
    if token_type == "tensor":
        return _lookup_by_name(hset.host_terminals, name, "tensor terminal")
    if token_type == "plasmid":
        return _lookup_by_name(hset.p_terminals, name, "plasmid terminal")

    raise ValueError(f"Unsupported archived token type {token_type!r}.")


def deserialize_tokens(
    tokens: Iterable[Mapping[str, Any]],
    *,
    pset: symbol.PrimitiveSet,
    hset: symbol.PrimitiveSet | None = None,
) -> List[Any]:
    """Resolve a serialized token sequence into native primitive objects."""
    return [deserialize_primitive(token, pset=pset, hset=hset) for token in tokens]


def deserialize_gene(record: Mapping[str, Any], *, pset: symbol.PrimitiveSet) -> entity.Gene:
    """Rebuild a scalar/plasmid gene from an archive record."""
    _validate_kind(record, "Gene")
    return entity.Gene.from_genome(
        deserialize_tokens(record["tokens"], pset=pset),
        head_length=record["head_length"],
    )


def deserialize_p_gene(
    record: Mapping[str, Any],
    *,
    pset: symbol.PrimitiveSet,
    hset: symbol.PrimitiveSet,
) -> entity.PGene:
    """Rebuild a plasmid-mask gene from an archive record."""
    _validate_kind(record, "PGene")
    return entity.PGene.from_genome(
        deserialize_tokens(record["tokens"], pset=pset, hset=hset),
        head_length=record["head_length"],
    )


def deserialize_host_gene(
    record: Mapping[str, Any],
    *,
    pset: symbol.PrimitiveSet,
    hset: symbol.PrimitiveSet,
) -> entity.HostGene:
    """Rebuild a tensor host gene from an archive record."""
    _validate_kind(record, "HostGene")
    return entity.HostGene.from_genome(
        deserialize_tokens(record["tokens"], pset=pset, hset=hset),
        head_length=record["head_length"],
    )


def deserialize_main_gene(
    record: Mapping[str, Any],
    *,
    pset: symbol.PrimitiveSet,
    hset: symbol.PrimitiveSet,
) -> entity.MainGene:
    """Rebuild a host main gene from archived p-gene and host-gene parts."""
    _validate_kind(record, "MainGene")
    p_gene = deserialize_p_gene(record["p_gene"], pset=pset, hset=hset)
    host_gene = deserialize_host_gene(record["host_gene"], pset=pset, hset=hset)
    return entity.MainGene(
        p_gene_gen=lambda: p_gene,
        host_gene_gen=lambda: host_gene,
    )


def deserialize_homeotic_gene(
    record: Mapping[str, Any] | None,
    *,
    pset: symbol.PrimitiveSet,
) -> entity.HomeoticGene | None:
    """Rebuild a homeotic linker gene from an archive record."""
    if record is None:
        return None
    _validate_kind(record, "HomeoticGene")
    return entity.HomeoticGene.from_genome(
        deserialize_tokens(record["tokens"], pset=pset),
        head_length=record["head_length"],
        n_genes=0,
    )


def _assert_deployment_matches(record: Mapping[str, Any], individual: Any) -> None:
    expected = record.get("deployment_expression")
    if expected is None:
        return
    actual = str(individual)
    if actual != expected:
        raise ValueError(
            "Replayed genotype deployment expression does not match archive: "
            f"expected {expected!r}, got {actual!r}."
        )


def deserialize_tensor_chromosome(
    record: Mapping[str, Any],
    *,
    pset: symbol.PrimitiveSet,
    hset: symbol.PrimitiveSet,
    individual_cls: type | None = None,
    validate_expression: bool = True,
) -> entity.TensorChromosome:
    """Rebuild a tensor chromosome from a serialized native genotype."""
    _validate_kind(record, "TensorChromosome")
    cls = individual_cls or entity.TensorChromosome

    plasmid_genes = [deserialize_gene(gene, pset=pset) for gene in record["plasmid_genes"]]
    main_genes = [
        deserialize_main_gene(gene, pset=pset, hset=hset)
        for gene in record["host_genes"]
    ]
    linker = deserialize_homeotic_gene(record.get("homeotic_gene"), pset=pset)

    plasmid_iter = iter(plasmid_genes)
    main_iter = iter(main_genes)
    host = entity.HostChromosome(gene_gen=lambda: next(main_iter), n_hosts=len(main_genes))
    linker_factory = None if linker is None else functools.partial(lambda: linker)
    individual = cls(
        gene_gen=lambda: next(plasmid_iter),
        n_genes=len(plasmid_genes),
        host=functools.partial(lambda: host),
        linker=linker_factory,
    )

    if validate_expression:
        _assert_deployment_matches(record, individual)
    return individual


def deserialize_chromosome(
    record: Mapping[str, Any],
    *,
    pset: symbol.PrimitiveSet,
    individual_cls: type | None = None,
    validate_expression: bool = True,
) -> entity.Chromosome:
    """Rebuild a scalar chromosome from a serialized native genotype."""
    _validate_kind(record, "Chromosome")
    cls = individual_cls or entity.Chromosome
    genes = [deserialize_gene(gene, pset=pset) for gene in record["genes"]]
    linker = deserialize_homeotic_gene(record.get("homeotic_gene"), pset=pset)
    gene_iter = iter(genes)
    linker_factory = None if linker is None else functools.partial(lambda: linker)
    individual = cls(
        gene_gen=lambda: next(gene_iter),
        n_genes=len(genes),
        linker=linker_factory,
    )

    if validate_expression:
        _assert_deployment_matches(record, individual)
    return individual


def deserialize_individual(
    record: Mapping[str, Any],
    *,
    pset: symbol.PrimitiveSet,
    hset: symbol.PrimitiveSet | None = None,
    individual_cls: type | None = None,
    validate_expression: bool = True,
) -> Any:
    """Deserialize any currently supported single native gepfoam individual."""
    kind = record.get("kind")
    if kind == "TensorChromosome":
        if hset is None:
            raise ValueError("TensorChromosome replay requires hset.")
        return deserialize_tensor_chromosome(
            record,
            pset=pset,
            hset=hset,
            individual_cls=individual_cls,
            validate_expression=validate_expression,
        )
    if kind == "Chromosome":
        return deserialize_chromosome(
            record,
            pset=pset,
            individual_cls=individual_cls,
            validate_expression=validate_expression,
        )
    raise TypeError(f"Unsupported archived individual kind: {kind!r}.")


def deserialize_archive_record(
    record: Mapping[str, Any],
    *,
    pset: symbol.PrimitiveSet,
    hset: symbol.PrimitiveSet | None = None,
    individual_cls: type | None = None,
    validate_expression: bool = True,
) -> Any:
    """Deserialize the individual stored in a top-level archive record."""
    schema = record.get("schema")
    if schema != "gepfoam.native_genotype.v1":
        raise ValueError(f"Unsupported archive schema {schema!r}.")
    return deserialize_individual(
        record["individual"],
        pset=pset,
        hset=hset,
        individual_cls=individual_cls,
        validate_expression=validate_expression,
    )


__all__ = [
    "deserialize_archive_record",
    "deserialize_chromosome",
    "deserialize_gene",
    "deserialize_homeotic_gene",
    "deserialize_host_gene",
    "deserialize_individual",
    "deserialize_main_gene",
    "deserialize_p_gene",
    "deserialize_primitive",
    "deserialize_tensor_chromosome",
    "deserialize_tokens",
    "serialize_archive_record",
    "serialize_chromosome",
    "serialize_estimator_context",
    "serialize_gene",
    "serialize_homeotic_gene",
    "serialize_host_gene",
    "serialize_individual",
    "serialize_main_gene",
    "serialize_p_gene",
    "serialize_primitive",
    "serialize_tensor_chromosome",
    "serialize_tokens",
]

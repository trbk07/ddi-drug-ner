"""XML parser for DDI Corpus 2013 (SemEval-2013 Task 9.1) to canonical schema.

Key design invariants:
1. Raw sentence text is preserved verbatim (no whitespace stripping or Unicode
   normalization) so character offsets remain exact.
2. DDI XML ``charOffset`` uses 0-based inclusive character indices (``start-end``)
   with semicolon-separated segments (``s1-e1;s2-e2``) for discontinuous mentions.
   This parser converts every segment independently into 0-based half-open
   intervals ``[start, end + 1)`` so ``sentence_text[start:end_excl]`` yields
   the exact annotated substring.
3. All entities—including discontinuous, nested, and overlapping mentions—are
   preserved intact without silent dropping. Relation ``<pair>`` tags (Task 9.2)
   are ignored because this pipeline targets Drug NER (Task 9.1) only.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

from src.data.corpus_inventory import enumerate_xml_directory

VALID_ENTITY_TYPES: tuple[str, ...] = ("drug", "brand", "group", "drug_n")
VALID_SOURCES: tuple[str, ...] = ("DrugBank", "MedLine")


@dataclass(frozen=True)
class CanonicalEntity:
    """Canonical representation of a single gold pharmacological entity mention."""

    id: str
    type: str
    text: str
    spans: tuple[tuple[int, int], ...]
    raw_char_offset: str

    @property
    def is_discontinuous(self) -> bool:
        """Return True if the entity consists of multiple non-contiguous segments."""
        return len(self.spans) > 1

    def to_dict(self) -> dict[str, Any]:
        """Serialize to canonical JSONL dictionary format."""
        return {
            "id": self.id,
            "type": self.type,
            "text": self.text,
            "spans": [[start, end] for start, end in self.spans],
            "raw_char_offset": self.raw_char_offset,
            "is_discontinuous": self.is_discontinuous,
        }


@dataclass(frozen=True)
class CanonicalSentence:
    """Canonical representation of a single DDI Corpus sentence."""

    document_id: str
    sentence_id: str
    source: str
    source_file: str
    text: str
    entities: tuple[CanonicalEntity, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to canonical JSONL dictionary format."""
        return {
            "document_id": self.document_id,
            "sentence_id": self.sentence_id,
            "source": self.source,
            "source_file": self.source_file,
            "text": self.text,
            "entities": [entity.to_dict() for entity in self.entities],
        }


def parse_char_offset(
    raw_offset: str,
    sentence_length: int,
    entity_id: str,
) -> tuple[tuple[int, int], ...]:
    """Convert DDI XML inclusive ``charOffset`` into half-open ``[start, end)`` spans.

    Args:
        raw_offset: Raw XML ``charOffset`` attribute (e.g. ``"0-11"`` or
            ``"150-153;187-195"``).
        sentence_length: Exact character length of the parent sentence text.
        entity_id: Entity identifier used for contextual error reporting.

    Returns:
        Tuple of ``(start, end_exclusive)`` integer pairs in XML segment order.

    Raises:
        ValueError: If ``raw_offset`` is empty, malformed, inverted, or out of
            sentence character bounds.
    """
    if not raw_offset or not raw_offset.strip():
        raise ValueError(f"Empty charOffset for entity '{entity_id}'")

    segments = raw_offset.strip().split(";")
    parsed_spans: list[tuple[int, int]] = []
    prev_end_excl: int | None = None

    for segment in segments:
        seg_clean = segment.strip()
        if not seg_clean:
            raise ValueError(
                f"Empty charOffset segment in '{raw_offset}' for entity '{entity_id}'"
            )
        parts = seg_clean.split("-")
        if len(parts) != 2:
            raise ValueError(
                f"Malformed charOffset segment '{segment}' in '{raw_offset}' "
                f"for entity '{entity_id}'"
            )
        try:
            start_incl = int(parts[0])
            end_incl = int(parts[1])
        except ValueError as exc:
            raise ValueError(
                f"Non-integer charOffset segment '{segment}' in '{raw_offset}' "
                f"for entity '{entity_id}'"
            ) from exc

        if start_incl < 0 or end_incl < start_incl:
            raise ValueError(
                f"Invalid inclusive span [{start_incl}, {end_incl}] in '{raw_offset}' "
                f"for entity '{entity_id}'"
            )

        end_excl = end_incl + 1
        if end_excl > sentence_length:
            raise ValueError(
                f"Span [{start_incl}, {end_excl}) exceeds sentence length {sentence_length} "
                f"for entity '{entity_id}' (raw charOffset='{raw_offset}')"
            )

        if prev_end_excl is not None and start_incl < prev_end_excl:
            raise ValueError(
                f"Unsorted, duplicate, or self-overlapping segments in '{raw_offset}' "
                f"for entity '{entity_id}': segment [{start_incl}, {end_excl}) follows end {prev_end_excl}"
            )
        prev_end_excl = end_excl
        parsed_spans.append((start_incl, end_excl))

    return tuple(parsed_spans)


def reconstruct_entity_text(
    sentence_text: str,
    spans: Sequence[tuple[int, int]],
    joiner: str = " ",
) -> str:
    """Reconstruct entity surface text by slicing ``sentence_text`` with half-open spans."""
    return joiner.join(sentence_text[start:end] for start, end in spans)


def parse_xml_document(
    xml_path: Path,
    source: str,
    *,
    allow_empty_documents: bool = False,
    allow_duplicate_annotations: bool = False,
) -> list[CanonicalSentence]:
    """Parse a single DDI Corpus XML document into canonical sentence records.

    Args:
        xml_path: Path to the ``.xml`` document.
        source: Corpus domain label (``"DrugBank"`` or ``"MedLine"``).
        allow_empty_documents: If False (default), raises ValueError when a
            ``<document>`` contains zero ``<sentence>`` children.
        allow_duplicate_annotations: If False (default), raises ValueError if
            two entity elements in the same sentence carry identical
            ``(spans, type)`` signatures.

    Returns:
        List of :class:`CanonicalSentence` instances in document order.

    Raises:
        ValueError: If the XML structure, entity type, offset bounds, or ID
            uniqueness invariants are violated.
    """
    if source not in VALID_SOURCES:
        raise ValueError(f"Invalid source '{source}'; expected one of {VALID_SOURCES}")

    tree = ET.parse(xml_path)
    root = tree.getroot()
    if root.tag != "document":
        raise ValueError(f"Expected <document> root tag in {xml_path}, found <{root.tag}>")

    document_id = root.attrib.get("id")
    if not document_id or not document_id.strip():
        raise ValueError(f"Missing or empty document id attribute in {xml_path}")

    sentence_elems = root.findall("sentence")
    if not sentence_elems and not allow_empty_documents:
        raise ValueError(f"Empty document '{document_id}' contains zero <sentence> tags ({xml_path})")

    sentences: list[CanonicalSentence] = []
    seen_sentence_ids: set[str] = set()

    for sent_elem in sentence_elems:
        sentence_id = sent_elem.attrib.get("id")
        if not sentence_id or not sentence_id.strip():
            raise ValueError(f"Missing sentence id in document '{document_id}' ({xml_path})")
        if sentence_id in seen_sentence_ids:
            raise ValueError(f"Duplicate sentence id '{sentence_id}' in {xml_path}")
        seen_sentence_ids.add(sentence_id)

        # Preserve raw sentence text verbatim; never strip whitespace or line breaks.
        sentence_text = sent_elem.attrib.get("text")
        if sentence_text is None:
            raise ValueError(f"Missing text attribute for sentence '{sentence_id}' ({xml_path})")

        entities: list[CanonicalEntity] = []
        seen_entity_ids: set[str] = set()
        seen_annotations: set[tuple[tuple[tuple[int, int], ...], str]] = set()

        for ent_elem in sent_elem.findall("entity"):
            entity_id = ent_elem.attrib.get("id")
            if not entity_id or not entity_id.strip():
                raise ValueError(f"Missing entity id in sentence '{sentence_id}' ({xml_path})")
            if entity_id in seen_entity_ids:
                raise ValueError(
                    f"Duplicate entity id '{entity_id}' in sentence '{sentence_id}' ({xml_path})"
                )
            seen_entity_ids.add(entity_id)

            entity_type = ent_elem.attrib.get("type", "")
            if entity_type not in VALID_ENTITY_TYPES:
                raise ValueError(
                    f"Invalid entity type '{entity_type}' for entity '{entity_id}' "
                    f"in {xml_path}; expected one of {VALID_ENTITY_TYPES}"
                )

            entity_text = ent_elem.attrib.get("text")
            if entity_text is None or not entity_text.strip():
                raise ValueError(
                    f"Missing or empty text attribute for entity '{entity_id}' ({xml_path})"
                )

            raw_offset = ent_elem.attrib.get("charOffset", "")
            spans = parse_char_offset(
                raw_offset=raw_offset,
                sentence_length=len(sentence_text),
                entity_id=entity_id,
            )

            ann_key = (spans, entity_type)
            if ann_key in seen_annotations and not allow_duplicate_annotations:
                raise ValueError(
                    f"Duplicate entity annotation {ann_key!r} at entity '{entity_id}' "
                    f"in sentence '{sentence_id}' ({xml_path})"
                )
            seen_annotations.add(ann_key)

            entities.append(
                CanonicalEntity(
                    id=entity_id,
                    type=entity_type,
                    text=entity_text,
                    spans=spans,
                    raw_char_offset=raw_offset,
                )
            )

        sentences.append(
            CanonicalSentence(
                document_id=document_id,
                sentence_id=sentence_id,
                source=source,
                source_file=xml_path.name,
                text=sentence_text,
                entities=tuple(entities),
            )
        )

    return sentences


def parse_xml_document_text_only(
    xml_path: Path,
    source: str,
    *,
    allow_empty_documents: bool = False,
) -> list[CanonicalSentence]:
    """Parse ONLY document/sentence IDs and raw sentence text from an XML file.

    Explicitly never inspects ``<entity>`` or ``<pair>`` elements. Intended for
    label-blind text-only decontamination against held-out partitions so gold
    annotations are architecturally inaccessible.
    """
    if source not in VALID_SOURCES:
        raise ValueError(f"Invalid source '{source}'; expected one of {VALID_SOURCES}")

    tree = ET.parse(xml_path)
    root = tree.getroot()
    if root.tag != "document":
        raise ValueError(f"Expected <document> root tag in {xml_path}, found <{root.tag}>")

    document_id = root.attrib.get("id")
    if not document_id or not document_id.strip():
        raise ValueError(f"Missing or empty document id attribute in {xml_path}")

    sentence_elems = root.findall("sentence")
    if not sentence_elems and not allow_empty_documents:
        raise ValueError(f"Empty document '{document_id}' contains zero <sentence> tags ({xml_path})")

    sentences: list[CanonicalSentence] = []
    seen_sentence_ids: set[str] = set()
    for sent_elem in sentence_elems:
        sentence_id = sent_elem.attrib.get("id")
        if not sentence_id or not sentence_id.strip():
            raise ValueError(f"Missing sentence id in document '{document_id}' ({xml_path})")
        if sentence_id in seen_sentence_ids:
            raise ValueError(f"Duplicate sentence id '{sentence_id}' in {xml_path}")
        seen_sentence_ids.add(sentence_id)

        sentence_text = sent_elem.attrib.get("text")
        if sentence_text is None:
            raise ValueError(f"Missing text attribute for sentence '{sentence_id}' ({xml_path})")

        sentences.append(
            CanonicalSentence(
                document_id=document_id,
                sentence_id=sentence_id,
                source=source,
                source_file=xml_path.name,
                text=sentence_text,
                entities=(),
            )
        )
    return sentences


def parse_corpus_split(
    extract_root: Path,
    split_spec: dict[str, Any],
    *,
    allow_empty_documents: bool = False,
    allow_duplicate_annotations: bool = False,
) -> list[CanonicalSentence]:
    """Parse all XML documents in a configured corpus split into canonical sentences.

    Args:
        extract_root: Root directory of the extracted DDI Corpus archive.
        split_spec: Split mapping from ``configs/data.yaml`` containing
            ``drugbank`` and ``medline`` relative directory paths.

    Returns:
        List of all :class:`CanonicalSentence` records sorted deterministically
        by domain and filename.

    Raises:
        ValueError: If duplicate document IDs or sentence IDs occur across files.
    """
    domain_map = (("DrugBank", split_spec["drugbank"]), ("MedLine", split_spec["medline"]))
    all_sentences: list[CanonicalSentence] = []
    seen_document_ids: set[str] = set()
    seen_sentence_ids: set[str] = set()

    for source_label, rel_dir in domain_map:
        xml_files, _ = enumerate_xml_directory(extract_root / rel_dir)
        for xml_path in xml_files:
            doc_sentences = parse_xml_document(
                xml_path=xml_path,
                source=source_label,
                allow_empty_documents=allow_empty_documents,
                allow_duplicate_annotations=allow_duplicate_annotations,
            )
            if not doc_sentences:
                continue

            doc_id = doc_sentences[0].document_id
            if doc_id in seen_document_ids:
                raise ValueError(f"Duplicate document id '{doc_id}' encountered at {xml_path}")
            seen_document_ids.add(doc_id)

            for sentence in doc_sentences:
                if sentence.sentence_id in seen_sentence_ids:
                    raise ValueError(
                        f"Duplicate sentence id '{sentence.sentence_id}' across corpus ({xml_path})"
                    )
                seen_sentence_ids.add(sentence.sentence_id)
                all_sentences.append(sentence)

    return all_sentences


def parse_corpus_split_text_only(
    extract_root: Path,
    split_spec: dict[str, Any],
    *,
    allow_empty_documents: bool = False,
) -> list[CanonicalSentence]:
    """Parse all XML documents in a split with text-only records (zero gold entity access)."""
    domain_map = (("DrugBank", split_spec["drugbank"]), ("MedLine", split_spec["medline"]))
    all_sentences: list[CanonicalSentence] = []
    seen_document_ids: set[str] = set()
    seen_sentence_ids: set[str] = set()

    for source_label, rel_dir in domain_map:
        xml_files, _ = enumerate_xml_directory(extract_root / rel_dir)
        for xml_path in xml_files:
            doc_sentences = parse_xml_document_text_only(
                xml_path=xml_path,
                source=source_label,
                allow_empty_documents=allow_empty_documents,
            )
            if not doc_sentences:
                continue

            doc_id = doc_sentences[0].document_id
            if doc_id in seen_document_ids:
                raise ValueError(f"Duplicate document id '{doc_id}' encountered at {xml_path}")
            seen_document_ids.add(doc_id)

            for sentence in doc_sentences:
                if sentence.sentence_id in seen_sentence_ids:
                    raise ValueError(
                        f"Duplicate sentence id '{sentence.sentence_id}' across corpus ({xml_path})"
                    )
                seen_sentence_ids.add(sentence.sentence_id)
                all_sentences.append(sentence)

    return all_sentences


def write_canonical_jsonl(
    sentences: Sequence[CanonicalSentence],
    output_path: Path,
) -> None:
    """Write canonical sentences to a UTF-8 JSONL file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for sentence in sentences:
            handle.write(json.dumps(sentence.to_dict(), ensure_ascii=False) + "\n")


def read_canonical_jsonl(
    input_path: Path,
    *,
    validate: bool = True,
) -> list[CanonicalSentence]:
    """Read canonical sentences back from a UTF-8 JSONL file and re-verify invariants.

    Args:
        input_path: Path to canonical JSONL file.
        validate: When True (default), re-verifies schema keys, valid sources
            and entity types, unique sentence/entity IDs, span bounds and
            monotonicity, and ``is_discontinuous`` consistency on load.
    """
    required_sent_keys = ("document_id", "sentence_id", "source", "source_file", "text", "entities")
    required_ent_keys = ("id", "type", "text", "spans", "raw_char_offset")

    sentences: list[CanonicalSentence] = []
    seen_sentence_ids: set[str] = set()
    doc_sources: dict[str, str] = {}

    with input_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {input_path}:{line_no}: {exc}") from exc

            if not isinstance(record, dict):
                raise ValueError(f"Expected JSON object at {input_path}:{line_no}")
            if validate:
                missing_keys = [k for k in required_sent_keys if k not in record]
                if missing_keys:
                    raise ValueError(
                        f"Missing required sentence key(s) {missing_keys} at {input_path}:{line_no}"
                    )
                if not isinstance(record["entities"], list):
                    raise ValueError(
                        f"'entities' must be a list at {input_path}:{line_no}"
                    )

            text = record["text"]
            if validate and not isinstance(text, str):
                raise ValueError(f"'text' must be str at {input_path}:{line_no}")
            text_len = len(text)

            entities_list: list[CanonicalEntity] = []
            seen_entity_ids: set[str] = set()
            seen_ann_keys: set[tuple[tuple[tuple[int, int], ...], str]] = set()

            for ent in record["entities"]:
                if validate:
                    if not isinstance(ent, dict):
                        raise ValueError(f"Entity entry is not an object at {input_path}:{line_no}")
                    missing_ek = [k for k in required_ent_keys if k not in ent]
                    if missing_ek:
                        raise ValueError(
                            f"Missing required entity key(s) {missing_ek} at {input_path}:{line_no}"
                        )
                    if not isinstance(ent["spans"], list) or not ent["spans"]:
                        raise ValueError(
                            f"Invalid or empty 'spans' for entity '{ent.get('id')}' at {input_path}:{line_no}"
                        )
                    for pair in ent["spans"]:
                        if (
                            not isinstance(pair, (list, tuple))
                            or len(pair) != 2
                            or isinstance(pair[0], bool)
                            or isinstance(pair[1], bool)
                            or not isinstance(pair[0], int)
                            or not isinstance(pair[1], int)
                        ):
                            raise ValueError(
                                f"Malformed span {pair!r} for entity '{ent['id']}' at {input_path}:{line_no}"
                            )

                spans = tuple((int(s), int(e)) for s, e in ent["spans"])
                entity = CanonicalEntity(
                    id=ent["id"],
                    type=ent["type"],
                    text=ent["text"],
                    spans=spans,
                    raw_char_offset=ent["raw_char_offset"],
                )
                if validate:
                    if not entity.id or not str(entity.id).strip():
                        raise ValueError(f"Empty entity id at {input_path}:{line_no}")
                    if entity.id in seen_entity_ids:
                        raise ValueError(
                            f"Duplicate entity id '{entity.id}' at {input_path}:{line_no}"
                        )
                    seen_entity_ids.add(entity.id)
                    if entity.type not in VALID_ENTITY_TYPES:
                        raise ValueError(
                            f"Invalid entity type '{entity.type}' for '{entity.id}' at {input_path}:{line_no}"
                        )
                    if not isinstance(entity.text, str) or not entity.text.strip():
                        raise ValueError(
                            f"Empty/whitespace entity text for '{entity.id}' at {input_path}:{line_no}"
                        )
                    prev_end: int | None = None
                    for s, e in entity.spans:
                        if s < 0 or e <= s or e > text_len:
                            raise ValueError(
                                f"Out-of-bounds or invalid span [{s}, {e}) for text len {text_len} "
                                f"in '{entity.id}' at {input_path}:{line_no}"
                            )
                        if prev_end is not None and s < prev_end:
                            raise ValueError(
                                f"Unsorted/overlapping spans {entity.spans!r} in '{entity.id}' "
                                f"at {input_path}:{line_no}"
                            )
                        prev_end = e
                    if "is_discontinuous" in ent and bool(ent["is_discontinuous"]) != entity.is_discontinuous:
                        raise ValueError(
                            f"Inconsistent is_discontinuous flag for '{entity.id}' at {input_path}:{line_no}"
                        )
                    ann_key = (entity.spans, entity.type)
                    if ann_key in seen_ann_keys:
                        raise ValueError(
                            f"Duplicate annotation {ann_key!r} in '{record['sentence_id']}' "
                            f"at {input_path}:{line_no}"
                        )
                    seen_ann_keys.add(ann_key)
                entities_list.append(entity)

            sent = CanonicalSentence(
                document_id=record["document_id"],
                sentence_id=record["sentence_id"],
                source=record["source"],
                source_file=record["source_file"],
                text=text,
                entities=tuple(entities_list),
            )
            if validate:
                if not sent.document_id or not str(sent.document_id).strip():
                    raise ValueError(f"Empty document_id at {input_path}:{line_no}")
                if not sent.sentence_id or not str(sent.sentence_id).strip():
                    raise ValueError(f"Empty sentence_id at {input_path}:{line_no}")
                if sent.sentence_id in seen_sentence_ids:
                    raise ValueError(
                        f"Duplicate sentence_id '{sent.sentence_id}' at {input_path}:{line_no}"
                    )
                seen_sentence_ids.add(sent.sentence_id)
                if sent.source not in VALID_SOURCES:
                    raise ValueError(
                        f"Invalid source '{sent.source}' at {input_path}:{line_no}"
                    )
                prev_src = doc_sources.get(sent.document_id)
                if prev_src is not None and prev_src != sent.source:
                    raise ValueError(
                        f"Inconsistent source for document '{sent.document_id}' at {input_path}:{line_no}"
                    )
                doc_sources[sent.document_id] = sent.source
            sentences.append(sent)
    return sentences

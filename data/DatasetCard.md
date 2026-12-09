# Emergency-EE Dataset Card

## Dataset Overview

Emergency-EE is a Chinese document-level event extraction dataset for emergency-related texts. It supports research on event identification, trigger recognition, argument extraction and instance-level argument attribution. Documents may contain multiple related events, distinct events of the same type and arguments distributed across sentences.

## Dataset Statistics

The following statistics describe the collection reported in the study and previously checked by a reviewer against the released corpus.

| Statistic | Value |
| --- | ---: |
| Documents | 4,518 |
| Event instances | 21,144 |
| Argument values | 88,594 |
| Event types | 16 |
| Argument roles | 42 |
| Average events per document | 4.68 |

## Data Format

The dataset uses JSON Lines (JSONL), with one document per record. The main fields are:

| Field | Description |
| --- | --- |
| `doc_id` | Document identifier |
| `sentences` | Ordered sentences of the document |
| `events` | Event instances associated with the document |
| `event_type` | Event category |
| `trigger` | Text identifying the event occurrence or action |
| `arguments` | Mapping from argument roles to lists of text values |
| `evidence` | Sentence identifiers supporting the event and its arguments |

Sentence identifiers are zero-based: `S0` refers to the first sentence. An empty `events` list represents a document with no in-scope event. The following constructed example illustrates the representation rather than reproducing a corpus record:

```json
{
  "doc_id": "example_001",
  "sentences": ["上午，某仓库发生火灾。", "事故造成2人受伤。"],
  "events": [
    {
      "event_type": "FireExplosion",
      "trigger": "发生火灾",
      "arguments": {
        "time": ["上午"],
        "location": ["某仓库"],
        "injury_count": ["2人"]
      },
      "evidence": ["S0", "S1"]
    }
  ]
}
```

## Data Construction

The study describes a collection drawn from public news reports, emergency bulletins, government materials and related texts, harmonized under a common event ontology. The available development materials also document model-assisted text rewriting and a synthetic-document augmentation procedure; these procedures do not establish the provenance of every record in the released collection.

The documented annotation protocol uses DeepSeek-V3.2 to propose event records, followed by human review, correction and adjudication. Annotation emphasizes documentary support, distinct event identities and correct argument ownership. The [Annotation Guidelines](ANNOTATION_GUIDELINES.md) describe the relevant conventions and quality checks.

## Dataset Version

Use the distributed JSONL records as the reference for the available corpus. Keep the exact data version and document identifiers when reporting derived results. Aggregate counts alone do not establish identity with an experimental partition or a previous release.

## Intended Use and License

The dataset is intended for noncommercial research and education in structured information extraction. Its emergency-domain focus and model-assisted annotation may affect transfer to other domains and extraction architectures. It is not an authoritative source of incident facts or a substitute for operational emergency information. Users should respect applicable privacy and third-party rights. See the repository [LICENSE](../LICENSE) for the dataset's noncommercial license terms.

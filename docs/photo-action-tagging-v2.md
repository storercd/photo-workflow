# Photo Action Tagging V2

## Status

V2 is the required contract for local sports tagging and external label
producers. It supersedes the V1 import format; production tooling does not need
to continue accepting V1 records.

The first supported sport is volleyball. Implementations must reject an
unsupported or missing sport rather than guessing.

## Normative rules for autonomous agents

1. Produce V2, not V1. Do not emit `primary_player` or `involved_players`.
2. Emit `action`, not `action_family`. The importer derives `action_family` from
   the approved mapping below. An input containing `action_family` is invalid.
3. Treat `observed_players` as the complete set of readable jersey numbers in
   the frame. Do not include a number that is not legible.
4. Never turn `abstained`, uncertainty, or a processing error into a made-up
   action.
5. Reject unknown fields. Do not silently ignore additional data.
6. Preserve the original `file` identifier and include provenance sufficient to
   reproduce the result.
7. Emit all images in the selected input set in stable order, including
   abstained records. A failed record must identify the failure; callers halt
   the batch according to the writer policy.

## Record format

A V2 label file is one JSON array:

```json
[
  {
    "file": "20261104_213031_03_CDS11261-212d3b7b89a70d22.jpg",
    "sport": "volleyball",
    "status": "ok",
    "action": "dig",
    "confidence_action": 0.91,
    "action_notes": "fully extended defensive contact",
    "observed_players": ["06", "10", "11"],
    "ball_in_frame": true,
    "provenance": {
      "run_id": "20261126T082000Z-a1b2c3d4",
      "source": "local",
      "model": "mlx-community/Qwen2.5-VL-7B-Instruct-4bit",
      "revision": "fdcc572e8b05ba9daeaf71be8c9e4267c826ff9b",
      "pipeline": "volleyball-v2",
      "action_prompt_version": "action-baseline",
      "action_prompt_sha256": "<sha256>",
      "player_prompt_version": "player-scene-tiles-v1",
      "player_prompt_sha256": "<sha256>",
      "created_at": "2026-11-26T16:20:00Z",
      "orientation": "normalized",
      "selection": {
        "min_stars": 2
      }
    }
  }
]
```

`file` is a stable opaque record key. It must uniquely identify the analyzed
image/export. Production matching remains implementation-specific, but the V1
camera-name-to-sidecar strategy may be reused.

### Required fields

| Field | Type | Rules |
| --- | --- | --- |
| `file` | string | Exact input/export identifier; nonempty and unique within the file. |
| `sport` | string | Initially `volleyball`; unsupported values are errors. |
| `status` | string enum | `ok`, `abstained`, or `error`. |
| `action` | string or null | Required V2 detailed action when `status=ok`; otherwise null. |
| `confidence_action` | number or null | Finite value in 0–1 for an action; null otherwise. |
| `action_notes` | string or null | Concise visible evidence; null when none. |
| `observed_players` | string array | Unique, readable jersey numbers; zero-padded to at least two characters. |
| `ball_in_frame` | boolean or null | `null` is allowed only when visibility is genuinely uncertain. |
| `provenance` | object | Required run, model/prompt, processing, and selection metadata. |
| `error` | string, optional | Required only for `status=error`; forbidden for `ok` and `abstained`. |

### Status semantics

| Status | `action` | `confidence_action` | `observed_players` | Meaning |
| --- | --- | --- | --- | --- |
| `ok` | V2 action | 0.7–1.0 in production | any valid list, including `[]` | Analysis completed and passed the action threshold. |
| `abstained` | `null` | `null` | any valid list | Analysis completed but no action is safely classifiable. |
| `error` | `null` | `null` | `[]` | The record failed; batch processing halts immediately. |

An action at confidence below 0.7 is represented as `status=abstained`, not as a
low-confidence successful action. A player-free result is still successful:
`status=ok` or `status=abstained` may both carry `observed_players: []`.

The importer treats an invalid record, malformed output, unknown field, or
failed XMP write as a batch-stopping error. It never continues past an error.

## Action vocabulary

`action` remains detailed. `action_family` is derived by the writer/importer and
must not be supplied:

| Derived `action_family` | V2 `action` values |
| --- | --- |
| `net` | `attack`, `block`, `tip` |
| `setup` | `pass`, `set` |
| `backcourt` | `dig` |
| `serve` | `serve` |
| `inactive` | `reset` |
| `reaction` | `celebration`, `huddle` |
| `crowd` | `crowd` |
| `unknown` | `null` when `action` is absent/abstained |

Definitions retain V1's volleyball semantics. In particular, attack and block
are perspective-sensitive, and a still frame may make attack/tip or pass/set
ambiguous. Use `abstained` rather than forcing those distinctions. Family
grouping is for retrieval and coarse evaluation; it does not erase the detailed
action.

## Player semantics

`observed_players` is the only player-number field:

- includes every legible jersey number visible in the frame;
- does not imply primary status, action involvement, team, or confirmed
  cross-image identity;
- uses unique zero-padded strings so values such as `"06"` remain numbers as
  identifiers rather than quantities;
- excludes partially read or guessed values.

Two players may share a number on opposing teams. V2 does not yet infer team or
identity without separate game context.

## XMP output

V2 owns these managed Lightroom keywords:

```text
Sport: Volleyball
Action: Dig
ActionFamily: Backcourt
ObservedPlayers: 06, 10, 11
```

Action and family values use display capitalization. Player values are joined
with `", "` into one `ObservedPlayers` keyword, preserving zero padding.

The writer updates all Lightroom keyword collections used by V1:

- `dc:subject`
- `lr:weightedFlatSubject`
- `lr:hierarchicalSubject`

On a successful V2 update:

- existing `Action`, `ActionFamily`, `ObservedPlayers`, and `Sport` values are
  replaced;
- V1's `PrimaryPlayer`, `InvolvedPlayer`, and `Player` values are deleted;
- unrelated keywords, including `Project`, `ActionNotes`, ratings, and color
  labels, are preserved.

A successful abstention clears stale `Action` and `ActionFamily`. A successful
empty player result clears stale `ObservedPlayers`. A processing/error result
halts the batch and changes no XMP for that record.

Confidence, raw model evidence, run identity, prompt details, and selection
criteria stay in the JSON run record. They are not written as XMP keywords by
default.

## Selection, sport, and orientation

- A `--sport` override is authoritative and writes/replaces the `Sport` tag.
- Without an override, existing `Sport` metadata is required. Missing or
  unsupported sport halts the batch.
- The selected sport is currently `volleyball`.
- A UI selection uses the editor's minimum-rating semantics: 2+ means 2, 3, 4,
  or 5 stars. CLI equivalent: `--min-stars 2`.
- Process supported RAW files with matching sidecars in stable filename order;
  exclude `_Rejected` folders and JPEG companions unless explicitly included.
- The run manifest records the exact filter and file list.
- Inputs must be EXIF-normalized to upright display orientation before inference.
  Provenance records the orientation policy.

## One-time V1 to V2 migration

V1-to-V2 migration is a data conversion procedure, not an ongoing production
input mode:

| V1 field | V2 treatment |
| --- | --- |
| `file` | Copy unchanged. |
| `action` | Copy if in the V2 vocabulary; otherwise halt. |
| `action_notes` | Copy as nullable `action_notes`. |
| `primary_player` | Do not carry as an owned V2 field; preserve only in migration audit data if desired. |
| `involved_players` | Do not carry as an owned V2 field; preserve only in migration audit data if desired. |
| `observed_players` | Convert every value to a unique zero-padded string and use as V2 `observed_players`. |
| `ball_in_frame` | Copy. |
| `confidence_action` | Copy. |
| `confidence_primary_player` | Do not carry as V2 model data. Preserve only in migration audit data if desired. |

Migration must then derive `action_family` from `action` and run the normal V2
writer. On a successful migrated record, remove V1's `PrimaryPlayer`,
`InvolvedPlayer`, and `Player` XMP keywords. Future external systems must emit V2
only; the production importer does not promise continued V1 compatibility.

## Write safety

- Require an existing sidecar with a `Project:` keyword.
- Read, merge, write, and verify one sidecar before continuing.
- Retain XMP originals until the batch completes successfully.
- On any error, halt immediately. Earlier verified writes remain, and a later
  rerun must be idempotent.
- A run result is not considered written until the managed keywords have been
  read back and verified.
- Normal production tagging does not require human approval. The review portal
  is an optional post-run correction tool; human corrections become authoritative
  while original model output remains in provenance.

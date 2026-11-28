# Photo Action Tagging V1

## Status and purpose

V1 is the volleyball label format produced by the outside process named Luna.
It is the existing comparison baseline for action and player-identification
experiments. Luna analyzes the photos and emits a JSON label file;
`photo-workflow` imports selected fields into Lightroom XMP sidecars.

The external process's pilot specification is dated 2026-11-10. Its status is
descriptive: future versions may deliberately change the schema, vocabulary,
or importer behavior.

## Scope

V1 describes **volleyball still images**. It records:

- the primary action in the frame;
- the primary, involved, and observed jersey numbers;
- whether the ball is visible;
- confidence in the action and primary-player identification.

Team is deliberately not a field. Both teams' jersey numbers occur in the same
arrays, and team attribution is assigned separately from game/session context.

## Label files

Each JSON file represents one game and is named:

```text
labels-<home>-<opponent>-<YYYY-MM-DD>.json
```

The top level is an array in collection order. There are no session-level header
fields.

Every record has this shape:

```json
{
  "file": "20261104_213031_03_CDS11261-212d3b7b89a70d22.jpg",
  "action": "dig",
  "action_notes": "pancake dig",
  "primary_player": 6,
  "involved_players": [11],
  "observed_players": [6, 10, 11],
  "ball_in_frame": true,
  "confidence_action": 0.9,
  "confidence_primary_player": 0.95
}
```

| Field | Type | Meaning |
| --- | --- | --- |
| `file` | string, required | Exact full basename of the published JPEG and record key. |
| `action` | string, required | Exactly one value from the V1 action vocabulary. |
| `action_notes` | string, optional | A short specific note that is not a separate action. |
| `primary_player` | integer or `null`, required | Readable jersey number of the main actor; never guessed. |
| `involved_players` | integer array, required | Other clearly readable and involved players; excludes the primary player. |
| `observed_players` | integer array, required | Every readable jersey number in the frame. |
| `ball_in_frame` | boolean, required | Whether the ball is visible anywhere in the frame. |
| `confidence_action` | number 0–1, required | Confidence in `action`. |
| `confidence_primary_player` | number 0–1 or `null`, required | `null` exactly when `primary_player` is `null`. |

`observed_players` is a superset of `primary_player` and `involved_players`.
Numbers are sorted, unique, and included only when readable. A primary player is
not repeated in `involved_players`.

The exact `file` key follows:

```text
<YYYYMMDD>_<HHMMSS>_<ff>_CDS#####-<16 lowercase hex>.jpg
```

The hash is part of the published identifier. V1's external producer treats
the whole value as opaque. The local importer derives the corresponding camera
base name by removing the hash/extension suffix so it can locate the RAW XMP
sidecar.

## Action vocabulary

| Value | V1 definition |
| --- | --- |
| `serve` | Ball toss, serving motion, contact, or immediate follow-through. |
| `pass` | First-contact reception directing the ball toward the setter, without the emergency character of a dig. |
| `set` | Second-contact setup for an attacker, normally with hands overhead. |
| `attack` | A forceful approach, jump, and swing at the ball. |
| `dig` | Emergency defense against an attack, often low, diving, sprawling, or fully extended. |
| `block` | One or more net players jumping with hands over the net to stop or deflect an attack. |
| `tip` | A soft-touch attack, dink, off-speed shot, or setter dump. |
| `reset` | Transition with no primary contact: regrouping, scrambling, repositioning, or chasing a loose ball. |
| `celebration` | An animated, visibly excited reaction to a won point. |
| `huddle` | A non-celebratory team gathering. |
| `crowd` | Spectators, bench, or crowd are the subject rather than on-court play. |

The producer assigns exactly one action. Notable details go in `action_notes`,
but never replace the action.

## Confidence

- `1.0`: certain and unambiguous.
- `0.8`–`0.9`: clear with at most minor ambiguity.
- `0.5`–`0.7`: plausible but reasonably contestable.
- below `0.5`: best available guess among the allowed values.

Action and player confidence are independent.

## Current importer behavior

The current `photo-workflow` importer:

- resolves the camera base name from `file`;
- searches `workflow.camera_root`, then `workflow.archive_root`;
- requires an existing `Project:` XMP keyword;
- removes and replaces its managed `Action`, `ActionNotes`, `PrimaryPlayer`,
  `InvolvedPlayer`, `Player`, and `BallInFrame` keywords in the three Lightroom
  keyword collections;
- ignores `file` and the two confidence fields;
- currently rejects unknown JSON fields.

The first four player/output behaviors have intentional semantics:

```text
primary_player    -> PrimaryPlayer: <two digits>
involved_players  -> InvolvedPlayer: <two digits> (repeated)
observed_players  -> Player: <two digits> (repeated)
ball_in_frame     -> BallInFrame: True|False
```

Nulls are omitted, numbers are zero-padded to two digits, and action values are
capitalized.

Import command:

```bash
uv run photo-workflow-import-action-tags labels.json
```

Use `--dry-run` to validate without writing. When multiple records map to one
sidecar, `action_tags.duplicate_record_winner` chooses `first` or `last`.

## Known V1 limitations

- The external spec says additional producer fields should be harmless, but the
  current importer rejects unknown fields.
- Jersey numbers carry no team identity.
- Player lists certify readable numbers but have no per-number confidence.
- `involved_players` excludes the primary player; the desired semantics remain
  open to change.
- Luna is a comparison baseline, not ground truth.

## Out of scope

V1 does not analyze pixels inside `photo-workflow`, infer a sport, recognize
jersey numbers, identify teams or libero roles, or process a UI-selected filter.
Those are separate candidates for a future version or replacement contract.

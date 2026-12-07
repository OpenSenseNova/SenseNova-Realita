# Prompt Switching: Usage & Observations

Prompt switching changes a subject's actions and expressions over time within one continuous generation. Instead of describing the entire video in one prompt, each sample separates a persistent **global prompt** (`global_text`) from an ordered sequence of **motion prompts** (`segments`):

- **`global_text`** defines what stays constant throughout the video — subject identity, appearance, framing, lighting, and background. Keep it free of specific action sequences or constraints that contradict later segments.
- **`segments`** specify what changes over time. Each entry pairs a frame boundary (`end_frame`) with a `motion_text`. Keeping the shot and subject description consistent across entries and changing only the action (and dialogue, when speaking) gives the cleanest transitions.

## How to Use

At **24 fps**, prompt switches are aligned to chunks of **17 frames (0.708 s)**:

| Mode | Interval | Typical use |
|---|---|---|
| **1 chunk** | **17 frames (0.708 s)** | Rapid pose / action switching |
| **5 chunks** | **85 frames (3.54 s)** | Conversational talking gestures (`examples/examples.json`) |

Prompt changes take effect at chunk boundaries; a new prompt cannot start in the middle of a chunk.

### Example: 1-Chunk (0.708 s) Switching JSON

```json
{
  "sample_id": "prompt_switch_1chunk_example",
  "task": "Ref2VA",
  "fps": 24,
  "height": 1344,
  "width": 768,
  "reference_image": ["subject/reference.jpg"],
  "global_text": "...",
  "segments": [
    {
      "end_frame": 16,
      "motion_text": "[Shot 1] Static Shot. <Subject 1>, <consistent appearance and scene>. She raises both arms straight overhead and holds them there. She stays silent and keeps facing the camera."
    },
    {
      "end_frame": 33,
      "motion_text": "[Shot 1] Static Shot. <Subject 1>, <consistent appearance and scene>. She places both hands firmly on her hips and holds them there. She stays silent and keeps facing the camera."
    },
    {
      "end_frame": 50,
      "motion_text": "[Shot 1] Static Shot. <Subject 1>, <consistent appearance and scene>. She raises both fists in front of her chest in a guard stance and holds them there. She stays silent and keeps facing the camera."
    },
    {
      "end_frame": 72,
      "motion_text": "[Shot 1] Static Shot. <Subject 1>, <consistent appearance and scene>. She claps both hands together in front of her chest repeatedly. She stays silent and keeps facing the camera."
    }
  ]
}
```

> For 5-chunk switching (~3.54 s per segment), step `end_frame` by 85 frames (`84, 169, 254, ...`), as in `examples/examples.json`.

### What Works Most Reliably

- **Large, distinct two-arm upper-body poses** (e.g., arms overhead, hands on hips, guard stance, flexing, clapping) with unobstructed hands and elbows inside the frame.
- **Choosing segment duration:** Use **1 chunk (0.708 s)** for rapid pose switching on distinct upper-body actions, and **5 chunks (~3.54 s)** for natural conversational talking gestures or harder transitions.

---

## Observations & Known Limitations

### What Counts as a Success

A prompt switch from action **A** to action **B** is considered a hit if, within **0.708 s** after the switch:

1. **Arrival:** Action **B**'s defining pose is clearly visible.
2. **Clearance:** Action **A**'s defining pose is gone.
3. **Recognizability:** Action **B** can be identified from the video alone without reading the prompt.

Switches where the subject is already in pose **B** before the change are excluded.

### Common Failure Types

| Failure | What it looks like |
|---|---|
| **Residual** | The subject stays in the previous action **A** through the entire 0.708 s window. |
| **Blend** | Part of **B** appears while features of **A** remain (e.g., one arm switches while the other lingers). |
| **Substitution** | A visually similar pose appears instead of **B**'s defining detail (e.g., palm on head instead of back of hand on forehead). |
| **Late** | Action **B** completes cleanly, but only after 0.708 s. |

### Cases That Work Less Reliably

- **Depends on the previous pose.** The same action can land after one pose and miss after another. Moving the arms up is usually fast; bringing them down from overhead, or moving into a pose where the hands meet or fold onto the body (clasped hands, folded arms, hugging the shoulders), often stays in the old pose or arrives late. Putting a mid-height pose such as hands on hips or a guard stance before them usually helps.
- **Arms hidden or out of frame.** When a half-body framing crops raised hands, or long sleeves, shawls and loose garments cover the elbows and wrists, poses are both harder to produce and harder to read. Results vary across reference images for this reason.
- **Object words in the prompt.** Phrases like *"as if holding a sword"* or *"like playing air guitar"* often make the model draw the named object. Describe where the limbs go instead.

# Recorded G4 Showcase & Methodology

These recordings and stills complement the [visual showcase](../index.html) and [full technical report](../technical.html). All videos are silent 1280×720 MP4s.

## Included clips

| File | Length | Description |
|---|---:|---|
| `demo.mp4` | 1:00 | Highlights reel covering cold start, loading speed jump (0:27), routing map, and fast generation (8×/16× time-lapses labeled on screen). |
| `cold-start.mp4` | 1:04 | Real-time replay of logged launch events from submission to first visible answer (`42`) in 60.80 s (SSH tunnel opens and loading progress appears at 0:52). |
| `context.mp4` | 0:29 | Reading a 100,282-token telescope log in 24.94 s, then answering a cached follow-up in 343 ms (0:26). |
| `thinking.mp4` | 0:13 | Real-time reasoning problem followed by a Python merge function at 127.2 tok/s with thinking enabled. |

## Interactive cutaway

`system/index.html` replays the recorded 223.9-second launch and background Engram download trace (`system/trace.js`) across the G4 hardware topology (~14 seconds at the default 16× speed).

## How to read the numbers

- **Hardware & image:** Recorded December 21, 2026 on a `g4-standard-48` Spot VM in Iowa (`us-central1-b`) running DeepSeek-V4.1-Flash-1214 with FMX1 row weights, `--kv fp8` (FP4 latents, FP8 local rings), DSpark 8, and one active slot.
- **Launch clock (`60.80 s`):** Uses the `1221m` development image from submission to first visible text (earlier Spot stockouts are outside the clock; a separate successful launch during filming took 88.37 s due to 43.5 s VM provisioning).
- **Engram fill (`16.31 → 119.05 tok/s`):** The follow-up database-chapter prompt began immediately after the first answer while the 202.8 GB Engram lookup table streamed to local RAID 0. Client delivery averaged **16.31 tok/s** over the first 140.81 s (including remote-read stalls), then **119.05 tok/s** over the 20 s after local SSD handoff was confirmed (ending after 4,947 tokens).
- **Console counters:** Console shots used the FMX1 console reporting fix on the filming VM with the browser layout adjusted side-by-side. The hexagonal map displays recent routing activity; the VRAM / CPU / PCIe percentages describe the previous completed request. The hardware view reports **5,216** experts in VRAM (5,240 initial paired slots minus 344 displaced packets plus 320 compact VRAM seats) and **10,144** in RAM. During generation, **Decode** shows a two-second rate; once complete, it shows the request average.

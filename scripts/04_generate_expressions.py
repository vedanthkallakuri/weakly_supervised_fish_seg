"""Stage 2 — motion / position language expressions from the tracked points.

For each video, samples first / middle / last tracked frames and asks
``gpt-4o-mini`` for a single short referring expression:

  * videos with exactly ONE scored frame  -> a static *position* description
    (no fabricated motion — LMPM++ only ever sees that one frame)
  * videos with 2+ scored frames           -> a *positional-movement* description
  * frames with 2+ tracked points          -> the prompt states "multiple fish"
    explicitly (omitting this made LMPM++ segment only one of the two)

Writes a MeViS-format ``meta_expressions.json``. The shipped
``assets/meta_expressions.json`` is exactly this output for the paper's tracked
points; regenerate here to reproduce from your own.

Requires ``OPENAI_API_KEY`` in the environment.

Usage:
    python scripts/04_generate_expressions.py [points_csv] [output_json]

    points_csv   default: assets/points_cotracker_pred_test.csv
    output_json  default: $FISHSEG_OUTPUTS/meta_expressions.json
"""
import csv
import json
import os
import sys
from collections import defaultdict

from openai import OpenAI

_d = os.path.dirname(os.path.abspath(__file__))
while _d != os.path.dirname(_d) and not os.path.isdir(os.path.join(_d, "fishseg")):
    _d = os.path.dirname(_d)
if _d not in sys.path:
    sys.path.insert(0, _d)

from fishseg import config  # noqa: E402

client = OpenAI()


def parse_points(points_str):
    pts = []
    for pt in points_str.split(";"):
        pt = pt.strip()
        if not pt:
            continue
        try:
            x, y = pt.split(",")
            pts.append((int(x), int(y)))
        except ValueError:
            print(f"Warning: skipping malformed point '{pt}'")
    return pts


def gpt(prompt):
    try:
        r = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "system", "content": "You are a helpful assistant."},
                      {"role": "user", "content": prompt}],
        )
        return r.choices[0].message.content.strip()
    except Exception as e:  # noqa: BLE001
        return f"Error: {e}"


def build_static_prompt(target_frame_num, all_points_per_frame):
    by_frame = {int(name[1:]): pts for name, pts in all_points_per_frame}
    points = by_frame.get(target_frame_num, [])
    if not points:
        candidates = [fn for fn, pts in by_frame.items() if pts]
        if candidates:
            points = by_frame[min(candidates, key=lambda fn: abs(fn - target_frame_num))]
    if not points:
        return None

    if len(points) >= 2:
        coords = " and ".join(f"({x},{y})" for x, y in points)
        return (f"I have a single 1920x1080 pixel underwater video frame showing {len(points)} fish "
                f"swimming. The fish are at pixel coordinates {coords} in this frame -- there is no "
                f"motion information available, only this one frame. "
                f"Give me a single 5-15 word description that makes clear there are multiple fish and "
                f"describes their general positions in the frame "
                f"(e.g. top-left, center, bottom-right, near the surface, near the bottom), "
                f"with no numbers, coordinates, or movement/motion language.")
    x, y = points[0]
    return (f"I have a single 1920x1080 pixel underwater video frame of a fish swimming. "
            f"The fish is at pixel coordinate ({x},{y}) in this frame -- there is no motion "
            f"information available, only this one frame. "
            f"Give me a single 5-10 word description of the fish's general position in the frame "
            f"(e.g. top-left, center, bottom-right, near the surface, near the bottom), "
            f"with no numbers, coordinates, or movement/motion language.")


def build_video_prompt(all_points_per_frame):
    n = len(all_points_per_frame)
    indices = [0] if n == 1 else ([0, 1] if n == 2 else [0, n // 2, n - 1])
    descs = []
    for i in indices:
        _, points = all_points_per_frame[i]
        if points:
            descs.append(f"frame {i+1} of {n}: fish at " + ", ".join(f"({x},{y})" for x, y in points))
        else:
            descs.append(f"frame {i+1} of {n}: no visible fish")
    frames_str = ". ".join(descs)
    max_points = max((len(p) for _, p in all_points_per_frame), default=0)

    if max_points >= 2:
        return (f"I have a 1920x1080 pixel underwater video showing {max_points} fish swimming together. "
                f"Each frame below lists one coordinate per fish. Across the video: {frames_str}. "
                f"Give me a single 5-15 word description that makes clear there are multiple fish and "
                f"focuses only on their positional movement across the video, "
                f"with no numbers, coordinates, or extra adjectives.")
    return (f"I have a 1920x1080 pixel underwater video of fish swimming. "
            f"Across the video: {frames_str}. "
            f"Give me a single 5-10 word description, focusing only on the fish's positional movement "
            f"across the video, with no numbers, coordinates, or extra adjectives.")


def main():
    points_csv = sys.argv[1] if len(sys.argv) > 1 else str(config.POINTS_PRED_TEST_CSV)
    output_json = sys.argv[2] if len(sys.argv) > 2 else str(config.OUTPUTS / "meta_expressions.json")

    with open(config.GT_FRAMES_JSON) as f:
        gt_frames_by_video = json.load(f)

    points_by_video = defaultdict(list)
    with open(points_csv, newline="") as f:
        for row in csv.DictReader(f):
            stem, frame_part = row["filename"].rsplit("_f", 1)
            frame_num = int(frame_part.split(".")[0])
            points_by_video[stem].append((frame_num, parse_points(row["points"])))
    for stem in points_by_video:
        points_by_video[stem].sort(key=lambda x: x[0])

    videos_dict, vid_counter = {}, 0
    for video_name in sorted(points_by_video):
        all_points_per_frame = [(f"f{fn:06d}", pts) for fn, pts in points_by_video[video_name]]
        if not any(pts for _, pts in all_points_per_frame):
            print(f"Skipping {video_name}: no predicted points.")
            continue
        gt_frames = gt_frames_by_video.get(video_name, [])
        if not gt_frames:
            print(f"Skipping {video_name}: no scored frames.")
            continue

        if len(gt_frames) == 1:
            target = int(gt_frames[0].rsplit("_f", 1)[1])
            prompt = build_static_prompt(target, all_points_per_frame)
            if prompt is None:
                print(f"Skipping {video_name}: no point to describe.")
                continue
        else:
            prompt = build_video_prompt(all_points_per_frame)

        expression = gpt(prompt)
        videos_dict[video_name] = {
            "expressions": {"0": {"exp": expression, "obj_id": [0], "anno_id": [0]}},
            "vid_id": vid_counter,
            "frames": gt_frames,
        }
        vid_counter += 1
        print(f"[{vid_counter}] {video_name}: {expression}")

    os.makedirs(os.path.dirname(output_json) or ".", exist_ok=True)
    with open(output_json, "w") as f:
        json.dump({"videos": videos_dict}, f, indent=2)
    print(f"\nDone. {vid_counter} videos -> {output_json}")


if __name__ == "__main__":
    main()

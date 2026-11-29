"""Read MEVA Kitware annotations (activities / geom / types YAML) for one 5-minute clip.

Each clip gives per-frame person boxes with a track id that is stable inside the clip,
and activities with their actor track ids and frame spans. This is the exact ground
truth used to build within-clip MEVA-Link sessions.
"""
import os
import re
import glob
from collections import defaultdict
from dataclasses import dataclass, field

ROOT = "/Volumes/Extreme/CV_Project/data/meva_mevid"
KITWARE = ROOT + "/meva-data-repo/annotation/DIVA-phase-2/MEVA/kitware"
VIDEO_DIR = ROOT + "/videos"
URL_BASE = "https://mevadata-public-01.s3.amazonaws.com/drops-123-r13"

_GEOM = re.compile(r"id1: (\d+), id0: \d+, ts0: (\d+),.*?g0: (\d+) (\d+) (\d+) (\d+)")
_TYPE = re.compile(r"id1: (\d+), cset3: \{ (\w+):")
_ACT = re.compile(r"act2: \{(\w+):.*?tsr0: \[(\d+), (\d+)\]\}\], src_status: \w+, actors: \[(.*)\]")
_ACTOR = re.compile(r"id1: (\d+), timespan: \[\{tsr0: \[(\d+), (\d+)\]")


@dataclass
class Activity:
    name: str
    start: int
    end: int
    actors: list  # [(track_id, start, end)]


@dataclass
class Clip:
    name: str  # e.g. 2018-03-11.11-15-00.11-20-00.school.G299
    boxes: dict = field(default_factory=dict)  # track_id -> {frame: (x1, y1, x2, y2)}
    kind: dict = field(default_factory=dict)  # track_id -> 'person' | 'vehicle' | ...
    activities: list = field(default_factory=list)

    @property
    def camera(self):
        return self.name.rsplit(".", 1)[1]

    @property
    def video_path(self):
        return os.path.join(VIDEO_DIR, self.name + ".r13.avi")

    @property
    def url(self):
        date, hour = self.name[:10], self.name[11:13]
        return f"{URL_BASE}/{date}/{hour}/{self.name}.r13.avi"

    def persons(self):
        return [t for t, k in self.kind.items() if k == "person" and t in self.boxes]


def annotated_clips():
    """Names of all clips with Kitware annotations (skips macOS '._' files)."""
    out = []
    for p in glob.glob(KITWARE + "/*/*/*.activities.yml"):
        b = os.path.basename(p)
        if not b.startswith("._"):
            out.append(b[: -len(".activities.yml")])
    return sorted(out)


def _path(name, suffix):
    date, hour = name[:10], name[11:13]
    p = f"{KITWARE}/{date}/{hour}/{name}.{suffix}.yml"
    if os.path.exists(p):
        return p
    hits = [h for h in glob.glob(f"{KITWARE}/*/*/{name}.{suffix}.yml") if "/._" not in h]
    return hits[0]


def load_clip(name, with_boxes=True):
    clip = Clip(name)
    for line in open(_path(name, "types")):
        m = _TYPE.search(line)
        if m:
            clip.kind[int(m.group(1))] = m.group(2)
    for line in open(_path(name, "activities")):
        m = _ACT.search(line)
        if m:
            actors = [(int(a), int(s), int(e)) for a, s, e in _ACTOR.findall(m.group(4))]
            clip.activities.append(Activity(m.group(1), int(m.group(2)), int(m.group(3)), actors))
    if with_boxes:
        boxes = defaultdict(dict)
        for line in open(_path(name, "geom")):
            m = _GEOM.search(line)
            if m:
                t, f, x1, y1, x2, y2 = map(int, m.groups())
                boxes[t][f] = (x1, y1, x2, y2)
        clip.boxes = dict(boxes)
    else:
        clip.boxes = {t: None for t in clip.kind}
    return clip

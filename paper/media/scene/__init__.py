"""Shared code of the rendered figures and the video: the scene builder and the
export (holdfast environment), and the Blender scene, look and camera code
(render environment)."""
from pathlib import Path

MEDIA = Path(__file__).resolve().parents[1]  # paper/media
REPO = MEDIA.parents[1]  # the repository root
OUT = REPO / "outputs" / "media"  # finished figures and the video
WORK = OUT / "work"  # exports, raw renders and other intermediate files
INPUTS = REPO / "outputs" / "media_inputs"  # the recorded inputs (make_media.py download)
TEXTURES = WORK / "textures"  # conveyor textures written by the scene builder

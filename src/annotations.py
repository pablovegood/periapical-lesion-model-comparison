"""Parsing of the Do et al. (2024) Pascal-VOC-style annotation files.

Each XML in ``Image Annots`` describes one *local* image file (either an
original radiograph or one of its geometric augmentations - scaling,
mirroring, flipping) and lists one or more annotated periapical lesions
(``<object>``) as a PAI score (3/4/5) plus a bounding box.

The same source radiograph can appear as several local files (the original
plus its augmented copies): the VOC ``<filename>`` tag identifies the shared
source, and is what later code must group by when splitting data, to avoid
leaking augmented copies of a training image into validation/test.
"""

from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

from src.config import ANNOTATIONS_DIR, AUGMENTED_IMAGES_DIR, ORIGINAL_IMAGES_DIR


@dataclass(frozen=True)
class LesionBox:
    xml_stem: str
    image_path: Path
    source_filename: str
    object_index: int
    label: str
    xmin: int
    ymin: int
    xmax: int
    ymax: int
    img_width: int
    img_height: int


def _resolve_image_path(xml_stem: str) -> Path | None:
    for directory in (ORIGINAL_IMAGES_DIR, AUGMENTED_IMAGES_DIR):
        candidate = directory / f"{xml_stem}.jpg"
        if candidate.exists():
            return candidate
    return None


def parse_annotation_file(xml_path: Path) -> list[LesionBox]:
    image_path = _resolve_image_path(xml_path.stem)
    if image_path is None:
        return []

    root = ET.parse(xml_path).getroot()
    source_filename = root.findtext("filename", default="").strip()
    size = root.find("size")
    img_width = int(size.findtext("width"))
    img_height = int(size.findtext("height"))

    boxes = []
    for object_index, obj in enumerate(root.findall("object")):
        label = obj.findtext("name").strip()
        bnd = obj.find("bndbox")
        boxes.append(
            LesionBox(
                xml_stem=xml_path.stem,
                image_path=image_path,
                source_filename=source_filename,
                object_index=object_index,
                label=label,
                xmin=int(float(bnd.findtext("xmin"))),
                ymin=int(float(bnd.findtext("ymin"))),
                xmax=int(float(bnd.findtext("xmax"))),
                ymax=int(float(bnd.findtext("ymax"))),
                img_width=img_width,
                img_height=img_height,
            )
        )
    return boxes


def parse_all_annotations() -> list[LesionBox]:
    boxes = []
    for xml_path in sorted(ANNOTATIONS_DIR.glob("*.xml")):
        boxes.extend(parse_annotation_file(xml_path))
    return boxes
